"""AVA recipes -> rock properties, on any RPM with the recipe interface.

Split from ``datagenerator.ava`` (labels, classification and the recipe
library live there). An RPM supports recipes when it sets
``supports_recipes = True`` and implements
``RPMABC.recipe_sand_properties`` (``rockphysics.rpm_physical.RPMPhysical``).
"""
import contextlib

import numpy as np

from datagenerator.ava import (
    AVA_V0_RECIPES,
    AVARecipe,
    _canonical_ava_class_name,
    AVA_CLASS_CODES,
    classify_ig,
    zoeppritz_pp,
)


#: Angles (deg) of the 1-D forward model that admits a recipe: dense over
#: 9-30 deg so the two-term Shuey fit is not driven by three points.
AVA_V0_CALIBRATION_ANGLES_DEG = tuple(float(a) for a in np.linspace(9.0, 30.0, 8))
#: Burial depths (m below mudline) at which a recipe must hit its class.
AVA_V0_CALIBRATION_DEPTHS_M = (1500.0, 2000.0, 2500.0)


def supports_recipes(rpm):
    return bool(getattr(rpm, "supports_recipes", False))


def _require_recipe_rpm(rpm):
    if not supports_recipes(rpm):
        raise TypeError(
            f"{type(rpm).__name__} does not support AVA recipes (RPMABC.recipe_sand_properties); "
            "use e.g. the 'physical' RPM"
        )


def recipe_sand_properties(rpm, recipe, z):
    """(rho, vp, vs) of the recipe's sand at depths ``z`` (m below mudline)."""
    _require_recipe_rpm(rpm)
    saturation = {"gas": recipe.gas_saturation, "oil": recipe.oil_saturation}.get(recipe.fluid_type)
    props = rpm.recipe_sand_properties(
        np.asarray(z, dtype=np.float64), recipe.fluid_type, saturation, recipe.porosity_shift
    )
    return np.asarray(props.rho), np.asarray(props.vp), np.asarray(props.vs)


def shuey_fit(angles_deg, reflectivities):
    """Least-squares Shuey (A, B, rms residual) of reflectivities over angles."""
    sin2 = np.sin(np.deg2rad(np.asarray(angles_deg, dtype=np.float64))) ** 2
    r = np.asarray(reflectivities, dtype=np.float64)
    mean_x = sin2.mean()
    gradient = float(((sin2 - mean_x) * (r - r.mean())).sum() / ((sin2 - mean_x) ** 2).sum())
    intercept = float(r.mean() - gradient * mean_x)
    rms = float(np.sqrt(np.mean((r - intercept - gradient * sin2) ** 2)))
    return intercept, gradient, rms


def forward_model_recipe_at_depth(recipe, depth, rpm, angles_deg=AVA_V0_CALIBRATION_ANGLES_DEG,
                                  zoeppritz_form="exact", class_scheme="textbook"):
    """Shale-over-recipe-sand 1-D Zoeppritz model at one depth.

    Returns a dict with the Shuey intercept / gradient, the resulting class
    (``classify_ig`` under ``class_scheme``), ``match`` against the target
    class and the end-member properties. ``zoeppritz_form`` should match the
    run's (``Parameters.zoeppritz_form``). No cubes are allocated.
    """
    if not isinstance(recipe, AVARecipe):
        raise TypeError(f"forward_model_recipe_at_depth expects AVARecipe, got {type(recipe)!r}")
    _require_recipe_rpm(rpm)
    z = np.asarray([float(depth)], dtype=np.float64)
    shale = rpm.calc_shale_properties(z, z, z)
    shale_rho = float(np.asarray(shale.rho).reshape(-1)[0])
    shale_vp = float(np.asarray(shale.vp).reshape(-1)[0]) * recipe.shale_vp_factor
    shale_vs = float(np.asarray(shale.vs).reshape(-1)[0]) * recipe.shale_vp_factor
    s_rho, s_vp, s_vs = (float(a.reshape(-1)[0]) for a in recipe_sand_properties(rpm, recipe, z))

    refl = np.array([
        zoeppritz_pp(shale_vp, shale_vs, shale_rho * 1000.0, s_vp, s_vs, s_rho * 1000.0, a,
                     exact=zoeppritz_form == "exact")
        for a in angles_deg
    ])
    intercept, gradient, residual = shuey_fit(angles_deg, refl)
    actual = classify_ig(intercept, gradient, class_scheme)
    return {
        "mechanism": recipe.mechanism,
        "target_class": recipe.target_class,
        "depth_m": float(depth),
        "intercept": intercept,
        "gradient": gradient,
        "fit_rms": residual,
        "actual_class": actual,
        "match": actual == recipe.target_class,
        "shale_vp": shale_vp,
        "shale_vs": shale_vs,
        "shale_rho": shale_rho,
        "sand_vp": s_vp,
        "sand_vs": s_vs,
        "sand_rho": s_rho,
    }


def admit_v0_recipe(recipe, rpm, depths=AVA_V0_CALIBRATION_DEPTHS_M, **forward_kwargs):
    """Forward-model rows for ``recipe`` at ``depths``; admitted when every row
    matches. ``forward_kwargs`` go to ``forward_model_recipe_at_depth``."""
    return [forward_model_recipe_at_depth(recipe, d, rpm, **forward_kwargs) for d in depths]


def recipe_is_admitted(recipe, rpm, depths=AVA_V0_CALIBRATION_DEPTHS_M, **forward_kwargs):
    return all(row["match"] for row in admit_v0_recipe(recipe, rpm, depths, **forward_kwargs))


def admitted_recipes(rpm, recipes=None, depths=AVA_V0_CALIBRATION_DEPTHS_M, **forward_kwargs):
    """``recipes`` (default ``AVA_V0_RECIPES``) filtered to those admitted on
    ``rpm``; classes with none are dropped. The library holds recipes
    calibrated for several rock-physics set-ups; a run uses the ones that
    work for its own."""
    recipes = AVA_V0_RECIPES if recipes is None else recipes
    out = {}
    for name, lst in recipes.items():
        ok = [r for r in lst if recipe_is_admitted(r, rpm, depths, **forward_kwargs)]
        if ok:
            out[name] = ok
    return out


def apply_v0_recipe_to_voxels(rpm, recipe, z, shale_rho, shale_vp, shale_vs, net_to_gross,
                              mixing_method="inv_vel"):
    """Recipe-driven (rho, vp, vs) for voxels at depths ``z``.

    The recipe sand is mixed with the voxels' shale (``shale_vp`` /
    ``shale_vs`` scaled by ``recipe.shale_vp_factor``) by net-to-gross with
    the run's mixing method (``EndMemberMixing``, as ``Seismic.calculate_sands``).
    Returns float32 arrays.
    """
    from rockphysics.RockPropertyModels import EndMemberMixing, RockProperties

    if not isinstance(recipe, AVARecipe):
        raise TypeError(f"apply_v0_recipe_to_voxels expects AVARecipe, got {type(recipe)!r}")
    sand = RockProperties(*recipe_sand_properties(rpm, recipe, z))
    shale = RockProperties(
        np.asarray(shale_rho, dtype=np.float64),
        np.asarray(shale_vp, dtype=np.float64) * recipe.shale_vp_factor,
        np.asarray(shale_vs, dtype=np.float64) * recipe.shale_vp_factor,
    )
    mix = EndMemberMixing(shale, sand, np.asarray(net_to_gross, dtype=np.float64))
    if mixing_method == "inv_vel":
        mix.inverse_velocity_mixing()
    else:
        mix.backus_moduli_mixing()
    return (np.asarray(mix.rho, np.float32), np.asarray(mix.vp, np.float32),
            np.asarray(mix.vs, np.float32))


def _overburden_cells(labels, age, ci, cj, k_top):
    """Voxels of the layer directly above each closure column: from
    ``k_top - 1`` upwards while the age stays that of ``k_top - 1`` and the
    voxel is outside every closure. Without ``age`` only ``k_top - 1``."""
    if age is None:
        keep = labels[ci, cj, k_top - 1] == 0
        return ci[keep], cj[keep], (k_top - 1)[keep]
    out_i, out_j, out_k = [], [], []
    for i, j, kt in zip(ci.tolist(), cj.tolist(), k_top.tolist()):
        k = kt - 1
        layer = age[i, j, k]
        while k >= 0 and age[i, j, k] == layer and labels[i, j, k] == 0:
            out_i.append(i)
            out_j.append(j)
            out_k.append(k)
            k -= 1
    return np.array(out_i, int), np.array(out_j, int), np.array(out_k, int)


def apply_v0_recipes_to_cube(props, closure_id_labels, closure_ava_assignments, rpm,
                             depth, net_to_gross, shale_props, mixing_method="inv_vel",
                             age=None):
    """Override ``props.rho/vp/vs`` at the sand voxels (``net_to_gross > 0``)
    of each recipe closure.

    ``shale_props`` holds the voxels' pure shale properties (``rho``, ``vp``,
    ``vs`` cubes; the pipeline passes the ``*_ff`` volumes, which only ever
    hold shale) so the recipe sand is re-mixed with shale. ``*_ff`` is left
    alone. Where ``shale_vp_factor != 1``, the caprock is scaled too: with
    ``age`` (integer layer ids), the whole overlying layer of each closure
    column, matching the half-space the recipes are calibrated on; without
    it only the voxel above the top (geocrawler's one-sample caprock).
    Returns ``{closure_id: voxel_count}``.
    """
    from scipy import ndimage

    if not closure_ava_assignments or closure_id_labels is None:
        return {}
    labels = np.asarray(closure_id_labels)
    ng_all = np.asarray(net_to_gross)
    boxes = ndimage.find_objects(labels)
    counts = {}
    for closure_id, recipe in closure_ava_assignments.items():
        cid = int(closure_id)
        if cid < 1 or cid > len(boxes) or boxes[cid - 1] is None:
            continue
        box = boxes[cid - 1]
        li, lj, lk = np.where((labels[box] == cid) & (ng_all[box] > 0))
        if li.size == 0:
            continue
        i, j, k = li + box[0].start, lj + box[1].start, lk + box[2].start
        ctx = rpm.voxel_context(i, j, k) if hasattr(rpm, "voxel_context") else contextlib.nullcontext()
        with ctx:
            rho, vp, vs = apply_v0_recipe_to_voxels(
                rpm, recipe, depth[i, j, k],
                shale_props.rho[i, j, k], shale_props.vp[i, j, k], shale_props.vs[i, j, k],
                ng_all[i, j, k], mixing_method=mixing_method,
            )
        props.rho[i, j, k] = rho
        props.vp[i, j, k] = vp
        props.vs[i, j, k] = vs
        counts[cid] = int(i.size)

        if recipe.shale_vp_factor != 1.0:
            cols = np.stack([i, j], axis=1)
            uniq, inv = np.unique(cols, axis=0, return_inverse=True)
            k_top = np.full(len(uniq), np.iinfo(np.int64).max)
            np.minimum.at(k_top, inv.ravel(), k)
            keep = k_top > 0
            ci, cj, ck = _overburden_cells(labels, age, uniq[keep, 0], uniq[keep, 1], k_top[keep])
            props.vp[ci, cj, ck] *= np.float32(recipe.shale_vp_factor)
            props.vs[ci, cj, ck] *= np.float32(recipe.shale_vp_factor)
    return counts


def unadmitted_ava_classes(rpm, class_names, recipes=None, depths=AVA_V0_CALIBRATION_DEPTHS_M,
                           **forward_kwargs):
    """Classes in ``class_names`` with no recipe that hits its class on ``rpm``
    at every admission depth. Used to reject an ``ava_control`` whose target
    labels the rock physics could not honour."""
    ok = admitted_recipes(rpm, recipes, depths, **forward_kwargs)
    names = sorted({_canonical_ava_class_name(c) for c in class_names}, key=AVA_CLASS_CODES.get)
    return [n for n in names if n not in ok]


#: A recipe closure is certified when at least this share of its columns
#: shows the target class at the top interface of the rendered properties.
CERTIFY_MIN_FRACTION = 0.5


def certify_recipe_closures(rho, vp, vs, closure_id_labels, assignments,
                            angles_deg=AVA_V0_CALIBRATION_ANGLES_DEG,
                            zoeppritz_form="exact", class_scheme="textbook",
                            min_fraction=CERTIFY_MIN_FRACTION):
    """Check each recipe closure's class on the *final* properties.

    For every column of a closure, the top interface (the voxel above the
    closure's shallowest voxel over that voxel) is forward-modelled with the
    run's Zoeppritz form at ``angles_deg``, Shuey-fitted and classified with
    ``class_scheme``. Returns ``{closure_id: (hit_fraction, certified)}``.
    Catches what the 1-D admission cannot see: jitter, layer depth shifts,
    net-to-gross mixing and the scaling factors applied after the recipes.
    """
    from datagenerator.zoeppritz_kernel import compute_rfc_volumes

    labels = np.asarray(closure_id_labels)
    sin2 = np.sin(np.deg2rad(np.asarray(angles_deg, dtype=np.float64))) ** 2
    out = {}
    for cid, recipe in assignments.items():
        i, j, k = np.where(labels == int(cid))
        if i.size == 0:
            continue
        cols = np.stack([i, j], axis=1)
        uniq, inv = np.unique(cols, axis=0, return_inverse=True)
        k_top = np.full(len(uniq), np.iinfo(np.int64).max)
        np.minimum.at(k_top, inv.ravel(), k)
        keep = k_top > 0
        ci, cj, ck = uniq[keep, 0], uniq[keep, 1], k_top[keep]
        if ci.size == 0:
            out[int(cid)] = (0.0, False)
            continue
        pair = lambda a: np.stack([a[ci, cj, ck - 1], a[ci, cj, ck]], axis=1)[:, None, :]
        refl = np.zeros((len(angles_deg), ci.size, 1, 1), dtype=np.float32)
        compute_rfc_volumes(pair(vp), pair(vs), pair(rho), angles_deg, refl,
                            exact=zoeppritz_form == "exact")
        r = refl[:, :, 0, 0].astype(np.float64)
        mx = sin2.mean()
        b = ((sin2 - mx)[:, None] * (r - r.mean(axis=0))).sum(axis=0) / ((sin2 - mx) ** 2).sum()
        a = r.mean(axis=0) - b * mx
        hits = np.mean([classify_ig(x, y, class_scheme) == recipe.target_class for x, y in zip(a, b)])
        out[int(cid)] = (float(hits), bool(hits >= min_fraction))
    return out
