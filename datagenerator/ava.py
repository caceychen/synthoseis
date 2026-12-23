"""AVA (amplitude-versus-angle) class labels, intercept/gradient and v0 recipes.

Pure-numpy reference implementation ported from geocrawler-datagenerator
(``datagenerator/ava.py`` on ``fork/refactormodel``). Authorship there
(``git log -S``): labels, intercept/gradient, closure semantics/assignment,
the ``AVARecipe`` dataclass, the scalar Zoeppritz helper and
``classify_intercept_gradient`` are by Antoine Vial-Aussavy (Stream E,
2026-04-22..23); the five-class recipe library, ``shale_vp_factor``,
``sample_recipe``, the depth windows and ``classify_ava_from_ig`` are by
Cacey Chen (2026-05-13..14).

The recipe -> rock-physics functions (``forward_model_recipe_at_depth``,
``admit_v0_recipe``, ``apply_v0_recipe_to_voxels``, ``apply_v0_recipes_to_cube``,
certification) live in ``datagenerator.ava_recipes`` and use the RPM recipe
interface of ``rockphysics.rpm_abc.RPMABC`` instead of geocrawler's WATM model. The public ``rockphysics.rpm_physical.RPMPhysical``
is such an RPM, and ``AVA_V0_RECIPES`` is calibrated against it (see
``docs/ava-recipes-public-rpm.md``). Recipes drive rock properties only with
``ava_control.enabled`` (off by default).

``Parameters`` imports this module to normalise ``ava_control``; the label
and recipe functions only run when ``ava_labels`` / ``ava_control`` are on.

Class encoding used throughout (``AVA_CLASS_CODES``)::

    0 background, 1 Class I, 2 Class IIp, 3 Class II, 4 Class III, 5 Class IV
"""
from dataclasses import dataclass

import numpy as np
from skimage import measure


AVA_CLASS_CODES = {
    "I": 1,
    "IIp": 2,
    "II": 3,
    "III": 4,
    "IV": 5,
}

_CODE_TO_CANONICAL_NAME = {code: name for name, code in AVA_CLASS_CODES.items()}

#: Human-readable encoding written to output attrs.
AVA_LABEL_ENCODING = {"0": "background", "1": "I", "2": "IIp", "3": "II", "4": "III", "5": "IV"}

# Mechanism encoding for an ``ava_mechanism_body`` volume. 0 is reserved for
# background (no recipe applied).
AVA_V0_MECHANISM_CODES = {
    "transition_brine": 1,
    "clean_gas": 2,
    "hard_gas": 3,
    "near_critical_gas": 4,
    "soft_gas": 5,
    "oil_iip": 6,
    # hydrocarbon mechanisms for classes II and I, so fluid_policy "match"
    # (recipe fluid = closure fluid) can still reach them
    "dim_gas": 7,
    "dim_oil": 8,
    "hard_oil": 9,
}

#: ``fluid_policy`` values of ``ava_control``: "match" keeps the closure's
#: fluid (fluid labels stay true); "relabel" lets the recipe change it (the
#: recipe fluid is then the fluid truth, ``ava_recipe_fluid``).
AVA_FLUID_POLICIES = ("match", "relabel")
#: Codes of the ``ava_recipe_fluid`` volume.
AVA_FLUID_CODES = {"brine": 1, "oil": 2, "gas": 3}
#: Gas saturation below which a gas recipe is "fizz" gas (``ava_fizz_gas``).
FIZZ_GAS_MAX_SATURATION = 0.3

# Depth-range validity windows (metres) for each recipe mechanism. Recipes
# outside these ranges produce implausible AVO responses; see
# ``get_depth_valid_recipes``.
DEPTH_RANGES_V0: dict = {
    "transition_brine": (500.0, 5000.0),
    "clean_gas": (800.0, 5000.0),
    "hard_gas": (1500.0, 5000.0),
    "near_critical_gas": (1200.0, 4500.0),
    "soft_gas": (500.0, 4000.0),
    "oil_iip": (800.0, 4500.0),
    "dim_gas": (800.0, 5000.0),
    "dim_oil": (800.0, 5000.0),
    "hard_oil": (1500.0, 5000.0),
}

_AVA_CLASS_ALIASES = {
    "1": "I",
    "2": "IIp",
    "3": "II",
    "4": "III",
    "5": "IV",
    "I": "I",
    "IIP": "IIp",
    "II": "II",
    "III": "III",
    "IV": "IV",
}


def _canonical_ava_class_name(class_name):
    if isinstance(class_name, (int, np.integer)):
        class_name = str(int(class_name))

    alias = _AVA_CLASS_ALIASES.get(str(class_name).strip().upper())
    if alias is None:
        raise ValueError(f"Unsupported AVA class key: {class_name}")
    return alias


def normalise_ava_class_distribution(class_distribution):
    """Return class weights keyed by canonical name, normalised to sum to 1.

    Accepts canonical names, case variants (``"iip"``) and integer codes.
    Zero weights are dropped; negative weights raise ``ValueError``.
    """
    weights = {}
    for class_name, raw_weight in (class_distribution or {}).items():
        weight = float(raw_weight)
        if weight < 0.0:
            raise ValueError(f"AVA class weights must be non-negative: {class_name}={raw_weight}")
        if weight == 0.0:
            continue

        canonical_name = _canonical_ava_class_name(class_name)
        weights[canonical_name] = weights.get(canonical_name, 0.0) + weight

    total_weight = sum(weights.values())
    if total_weight == 0.0:
        return {}

    ordered_names = [
        class_name for class_name, _ in sorted(AVA_CLASS_CODES.items(), key=lambda item: item[1])
        if class_name in weights
    ]
    return {class_name: weights[class_name] / total_weight for class_name in ordered_names}


def normalise_ava_control_config(config):
    """Normalise an ``ava_control`` mapping (enabled, recipe_applied, class weights, depth overrides)."""
    config = dict(config or {})
    depth_overrides = []
    for index, override in enumerate(config.get("depth_overrides") or []):
        override = dict(override)
        min_depth = override.get("min_depth", override.get("z_min"))
        max_depth = override.get("max_depth", override.get("z_max"))
        depth_overrides.append(
            {
                "name": override.get("name") or f"override_{index + 1}",
                "min_depth": None if min_depth is None else float(min_depth),
                "max_depth": None if max_depth is None else float(max_depth),
                "class_distribution": normalise_ava_class_distribution(override.get("class_distribution")),
            }
        )

    depth_overrides.sort(key=lambda item: (item["min_depth"] is None, item["min_depth"], item["name"]))
    scheme = config.get("class_scheme", "textbook")
    if scheme not in AVA_CLASS_SCHEMES:
        raise ValueError(f"ava_control.class_scheme must be one of {AVA_CLASS_SCHEMES}, got {scheme!r}")
    fluid_policy = config.get("fluid_policy", "match")
    if fluid_policy not in AVA_FLUID_POLICIES:
        raise ValueError(
            f"ava_control.fluid_policy must be one of {AVA_FLUID_POLICIES}, got {fluid_policy!r}"
        )
    return {
        "enabled": bool(config.get("enabled", False)),
        "recipe_applied": bool(config.get("recipe_applied", False)),
        "class_scheme": scheme,
        "fluid_policy": fluid_policy,
        "class_distribution": normalise_ava_class_distribution(config.get("class_distribution")),
        "depth_overrides": depth_overrides,
    }


def mute_above_horizon(values, depth_maps, horizon_index=1, margin=5):
    """Zero ``values[i, j, :stop]`` with ``stop = int(depth_maps[i, j, horizon_index]) - margin``.

    ``depth_maps`` must be in **samples** of the last axis of ``values``.
    Vectorised equivalent of geocrawler's per-trace ``_mute_above_water_bottom``
    loop, with two deliberate differences, both on inputs where geocrawler
    misbehaved: a negative ``stop`` mutes nothing (geocrawler sliced ``[:stop]``
    with the negative value, which zeroes all but the last ``|stop|`` samples
    of the trace), and a non-finite depth mutes nothing (geocrawler raised in
    ``int(nan)``). ``depth_maps=None`` returns ``values`` unchanged; otherwise
    a muted copy is returned.
    """
    if depth_maps is None:
        return values

    horizon = np.asarray(depth_maps, dtype=np.float64)[..., horizon_index]
    finite = np.isfinite(horizon)
    stop = np.where(finite, horizon, 0.0).astype(np.int64) - int(margin)
    stop = np.where(finite, np.maximum(stop, 0), 0)
    muted = np.array(values, copy=True)
    k = np.arange(muted.shape[-1])
    muted[k[None, None, :] < stop[..., None]] = 0
    return muted


def compute_legacy_ava_class(near, far, depth_maps=None):
    """Legacy AVAEDA near/far encoding (float32, Class IIp = 1.5)."""
    avo_class = np.zeros_like(near, dtype=np.float32)

    avo_class[(far > 0.0) & (near > far)] = 1.0
    avo_class[(near < 0.0) & (far < 2.5 * near)] = 2.0
    avo_class[(near > 0.0) & (far < 0.0)] = 1.5
    avo_class[(near < 0.0) & (far < near) & (far > 2.5 * near)] = 3.0
    avo_class[(near < 0.0) & (far > near)] = 4.0

    return mute_above_horizon(avo_class, depth_maps)


def compute_ava_class_labels(near, far, depth_maps=None):
    """Canonical uint8 AVA labels from near- and far-angle amplitudes.

    Rules (applied in this order, later rules win; the masks are disjoint
    except at exact equalities):

    * Class I   (1): ``far > 0`` and ``near > far``
    * Class IIp (2): ``near > 0`` and ``far < 0``
    * Class II  (3): ``near < 0`` and ``far < 2.5 * near``
    * Class III (4): ``near < 0`` and ``2.5 * near < far < near``
    * Class IV  (5): ``near < 0`` and ``far > near``

    This is the legacy AVAEDA near/far encoding kept verbatim from geocrawler
    (it is *not* the textbook Rutherford-Williams intercept/gradient scheme).
    """
    ava_labels = np.zeros_like(near, dtype=np.uint8)

    ava_labels[(far > 0.0) & (near > far)] = 1
    ava_labels[(near > 0.0) & (far < 0.0)] = 2
    ava_labels[(near < 0.0) & (far < 2.5 * near)] = 3
    ava_labels[(near < 0.0) & (far < near) & (far > 2.5 * near)] = 4
    ava_labels[(near < 0.0) & (far > near)] = 5

    return mute_above_horizon(ava_labels, depth_maps)


def compute_interface_top_mask(body_mask):
    """Mark the top interface of each contiguous body segment along the last axis.

    Output has one sample fewer than the input (it lives on the reflectivity
    axis): ``out[..., k] = body[..., k + 1] and not body[..., k]``.
    """
    body = np.asarray(body_mask) > 0
    if body.shape[-1] < 2:
        return np.zeros(body.shape[:-1] + (0,), dtype=np.uint8)

    interface_top = np.logical_and(body[..., 1:], np.logical_not(body[..., :-1]))
    return interface_top.astype(np.uint8, copy=False)


def build_baseline_ava_semantic_labels(oil_closures, gas_closures):
    """Baseline AVA semantics before any target control.

    Returns ``(interface_top, ava_target_interface, ava_target_body,
    ava_validity_body)``; the two target arrays are zero-filled and
    ``ava_validity_body`` marks hydrocarbon (oil or gas) closure voxels.
    """
    hydrocarbon_body = np.logical_or(np.asarray(oil_closures) > 0, np.asarray(gas_closures) > 0)
    interface_top = compute_interface_top_mask(hydrocarbon_body)
    ava_target_interface = np.zeros_like(interface_top, dtype=np.uint8)
    ava_target_body = np.zeros_like(hydrocarbon_body, dtype=np.uint8)
    ava_validity_body = hydrocarbon_body.astype(np.uint8, copy=False)
    return interface_top, ava_target_interface, ava_target_body, ava_validity_body


def _select_ava_distribution(ava_control, top_depth):
    for override in ava_control.get("depth_overrides", ()):
        min_depth = override.get("min_depth")
        max_depth = override.get("max_depth")
        if min_depth is not None and top_depth < min_depth:
            continue
        if max_depth is not None and top_depth > max_depth:
            continue
        if override.get("class_distribution"):
            return override["class_distribution"]

    return ava_control.get("class_distribution", {})


def _draw_target_ava_label(rng, class_distribution):
    if not class_distribution:
        return np.uint8(0)

    class_names = list(class_distribution)
    probabilities = np.array([class_distribution[class_name] for class_name in class_names], dtype=np.float64)
    probabilities /= probabilities.sum()
    selected_class = rng.choice(class_names, p=probabilities)
    return np.uint8(AVA_CLASS_CODES[selected_class])


#: Jittered-recipe draws per closure before giving up on its target.
MAX_RECIPE_DRAWS = 20


def _choose_recipe(rng, recipe_list, closure_fluid, fluid_policy, top_depth, depth_gate, recipe_check):
    """A jittered recipe for one closure, or ``None``.

    Filters by fluid (``fluid_policy`` "match") and by the mechanism depth
    window (``depth_gate``); with ``recipe_check`` redraws up to
    ``MAX_RECIPE_DRAWS`` times until a jittered recipe passes.
    """
    if fluid_policy == "match":
        recipe_list = [r for r in recipe_list if r.fluid_type == closure_fluid]
    if recipe_list and depth_gate:
        recipe_list = [r for r in recipe_list if _recipe_depth_valid(r, top_depth)] or recipe_list
    if not recipe_list:
        return None
    for _ in range(MAX_RECIPE_DRAWS if recipe_check else 1):
        recipe = sample_recipe(rng, recipe_list[int(rng.integers(len(recipe_list)))])
        if recipe_check is None or recipe_check(recipe, top_depth):
            return recipe
    return None


def build_ava_semantic_labels(oil_closures, gas_closures, ava_control=None, rng=None, digi=1,
                              recipes=None, depth_bml=None, recipe_check=None):
    """Build AVA semantic labels, optionally with per-closure target classes.

    Returns ``(interface_top, ava_target_interface, ava_target_body,
    ava_validity_body)`` when ``recipes`` is ``None``.

    With ``recipes`` (dict keyed by canonical class name, e.g.
    ``AVA_V0_RECIPES``) returns a 7-tuple adding ``ava_mechanism_body``,
    ``closure_ava_assignments`` (closure id -> jittered ``AVARecipe``; oil
    closures are numbered first, then gas) and ``closure_id_labels``.

    Target classes are only drawn when ``ava_control`` has both ``enabled``
    and ``recipe_applied`` set; otherwise target arrays stay zero-filled so
    baseline output cannot be mistaken for target control. Each closure's
    class is drawn from ``rng`` using the class distribution selected by the
    closure's top depth against ``depth_overrides``: ``k_min * digi`` (depth
    from the cube top), or, when ``depth_bml`` (a depth-below-mudline cube in
    metres) is given, the closure's shallowest ``depth_bml``. With
    ``depth_bml``, recipes are also limited to those whose ``DEPTH_RANGES_V0``
    window contains that depth (``get_depth_valid_recipes``).

    ``ava_control["fluid_policy"] == "match"`` (default) only uses recipes
    whose fluid is the closure's (oil or gas); a class with no such recipe
    leaves the closure without a target when ``recipe_check`` is given.

    ``recipe_check(recipe, depth_m) -> bool`` (optional) certifies each
    jittered recipe at the closure's top depth; a miss is redrawn up to
    ``MAX_RECIPE_DRAWS`` times. If no recipe of the drawn class passes, the
    class is drawn again from the other requested classes; if none passes,
    the closure gets no target and keeps its baseline properties.
    """
    interface_top, ava_target_interface, ava_target_body, ava_validity_body = build_baseline_ava_semantic_labels(
        oil_closures, gas_closures
    )

    ava_control = ava_control or {}
    want_recipes = recipes is not None

    if not ava_control.get("enabled") or not ava_control.get("recipe_applied"):
        if want_recipes:
            ava_mechanism_body = np.zeros_like(ava_target_body, dtype=np.uint8)
            return (interface_top, ava_target_interface, ava_target_body,
                    ava_validity_body, ava_mechanism_body, {}, None)
        return interface_top, ava_target_interface, ava_target_body, ava_validity_body

    oil_mask = np.asarray(oil_closures) > 0
    gas_mask = np.asarray(gas_closures) > 0
    hydrocarbon_body = np.logical_or(oil_mask, gas_mask)
    ava_target_body = np.zeros_like(hydrocarbon_body, dtype=np.uint8)
    ava_target_interface = np.zeros_like(interface_top, dtype=np.uint8)
    ava_validity_body = np.zeros_like(hydrocarbon_body, dtype=np.uint8)
    ava_mechanism_body = np.zeros_like(hydrocarbon_body, dtype=np.uint8)
    closure_id_labels = np.zeros_like(hydrocarbon_body, dtype=np.int32)
    closure_ava_assignments = {}

    if rng is None:
        rng = np.random.default_rng(0)

    # Label each fluid mask independently (same connectivity as the closure
    # ledger) so adjacent oil and gas closures keep distinct ids.
    fluid_policy = ava_control.get("fluid_policy", "match")
    next_global_id = 1
    for closure_fluid, fluid_mask in (("oil", oil_mask), ("gas", gas_mask)):
        if not np.any(fluid_mask):
            continue
        fluid_labels = measure.label(fluid_mask.astype(np.uint8), connectivity=2, background=0)
        for label_value in range(1, int(fluid_labels.max()) + 1):
            closure_mask = fluid_labels == label_value
            if not np.any(closure_mask):
                continue

            if depth_bml is None:
                top_depth = float(np.min(np.where(closure_mask)[2]) * digi)
            else:
                top_depth = float(np.min(np.asarray(depth_bml)[closure_mask]))
            class_distribution = dict(_select_ava_distribution(ava_control, top_depth))
            target_label = _draw_target_ava_label(rng, class_distribution)
            recipe = None
            while want_recipes and target_label != 0:
                canonical_class = _CODE_TO_CANONICAL_NAME.get(int(target_label))
                recipe = _choose_recipe(rng, recipes.get(canonical_class) or [], closure_fluid,
                                        fluid_policy, top_depth, depth_bml is not None, recipe_check)
                if recipe is not None or recipe_check is None:
                    break
                # No recipe of this class works at this closure's depth: draw
                # again from the other requested classes (renormalised).
                class_distribution.pop(canonical_class, None)
                target_label = _draw_target_ava_label(rng, class_distribution)
            if target_label == 0:
                continue

            global_id = next_global_id
            next_global_id += 1
            closure_id_labels[closure_mask] = global_id

            ava_target_body[closure_mask] = target_label
            ava_validity_body[closure_mask] = 1
            closure_interface = compute_interface_top_mask(closure_mask)
            ava_target_interface[closure_interface > 0] = target_label

            if recipe is not None:
                closure_ava_assignments[global_id] = recipe
                mechanism_code = AVA_V0_MECHANISM_CODES.get(recipe.mechanism, 0)
                if mechanism_code:
                    ava_mechanism_body[closure_mask] = mechanism_code

    if want_recipes:
        return (interface_top, ava_target_interface, ava_target_body,
                ava_validity_body, ava_mechanism_body, closure_ava_assignments,
                closure_id_labels)
    return interface_top, ava_target_interface, ava_target_body, ava_validity_body


def lsq(x, y, axis=-1):
    """Intercept, slope and Pearson r of a least-squares line fit along ``axis``."""
    r = np.sum(x * y, axis=axis) - np.sum(x, axis=axis) * np.sum(y, axis=axis) / y.shape[axis]
    r /= np.sqrt(
        (np.sum(x ** 2, axis=axis) - np.sum(x, axis=axis) ** 2 / y.shape[axis])
        * (np.sum(y ** 2, axis=axis) - np.sum(y, axis=axis) ** 2 / y.shape[axis])
    )

    slope = r * y.std(axis=axis) / x.std(axis=axis)
    intercept = y.mean(axis=axis) - slope * x.mean(axis=axis)
    return intercept, slope, r


#: Default working-set size of :func:`compute_intercept_gradient`, in input
#: samples per chunk (all angles). Each chunk creates a few float64
#: temporaries of this many samples (~32 MiB each), instead of temporaries of
#: the whole 4-D angle volume.
AVA_FIT_CHUNK_SAMPLES = 2 ** 22


def _shuey_fit(sin2_angles, seismic_data):
    """Intercept/gradient of one block (the former whole-volume body)."""
    # The divide-by-zero / invalid warnings on flat traces are expected; their
    # NaN results are mapped to 0 below (same values as without errstate).
    with np.errstate(divide="ignore", invalid="ignore"):
        intercept, slope, _ = lsq(sin2_angles, seismic_data, axis=0)
    intercept = np.nan_to_num(intercept, nan=0.0, posinf=0.0, neginf=0.0)
    slope = np.nan_to_num(slope, nan=0.0, posinf=0.0, neginf=0.0)
    return intercept.astype(np.float32, copy=False), slope.astype(np.float32, copy=False)


def compute_intercept_gradient(angles_deg, seismic_data, chunk_inlines=None):
    """Shuey two-term intercept and gradient of an angle volume.

    Fits ``R(theta) = A + B sin^2(theta)`` along axis 0 of ``seismic_data``
    (shape ``(n_angles, ...)``). Traces with zero variance (e.g. muted
    samples) give NaN in the fit and are returned as 0. Output is float32.

    The fit is computed ``chunk_inlines`` inlines (axis 1) at a time into
    preallocated float32 outputs, so peak memory is the outputs plus the
    float64 temporaries of one chunk. Every output sample is reduced over
    axis 0 independently, so the result is bit-identical to fitting the whole
    volume at once. ``None`` picks the chunk from :data:`AVA_FIT_CHUNK_SAMPLES`.
    """
    if chunk_inlines is not None and (
        isinstance(chunk_inlines, bool) or not isinstance(chunk_inlines, (int, np.integer))
        or chunk_inlines < 1
    ):
        raise ValueError(f"chunk_inlines must be a positive integer, got {chunk_inlines!r}")
    seismic_data = np.asarray(seismic_data)
    incident_angles = np.asarray(angles_deg, dtype=np.float64)
    incident_angles = np.sin(incident_angles * np.pi / 180.0) ** 2
    reshape = (len(incident_angles),) + (1,) * (seismic_data.ndim - 1)
    incident_angles = incident_angles.reshape(reshape)

    if seismic_data.ndim < 2:
        return _shuey_fit(incident_angles, seismic_data)

    n_inlines = seismic_data.shape[1]
    if chunk_inlines is None:
        per_inline = seismic_data.shape[0] * int(np.prod(seismic_data.shape[2:]))
        chunk_inlines = max(1, AVA_FIT_CHUNK_SAMPLES // max(per_inline, 1))
    if chunk_inlines >= n_inlines:
        # One chunk covers the volume: no preallocated outputs needed.
        return _shuey_fit(incident_angles, seismic_data)
    intercept = np.empty(seismic_data.shape[1:], dtype=np.float32)
    gradient = np.empty(seismic_data.shape[1:], dtype=np.float32)
    for start in range(0, n_inlines, chunk_inlines):
        block = slice(start, start + chunk_inlines)
        intercept[block], gradient[block] = _shuey_fit(incident_angles, seismic_data[:, block])
    return intercept, gradient


# ---------------------------------------------------------------------------
# AVA recipe library (v0)
# ---------------------------------------------------------------------------
#
# A recipe carries the rock-physics override needed to drive one AVO class:
#   - ``target_class``  canonical AVA class name.
#   - ``mechanism``     label, encoded in ``AVA_V0_MECHANISM_CODES``.
#   - ``fluid_type``    "gas" | "oil" | "brine".
#   - ``gas_saturation`` / ``oil_saturation`` in [0, 1].
#   - ``porosity_shift`` additive porosity shift, |shift| <= 0.10.
#   - ``shale_vp_factor`` multiplier on the overlying shale Vp/Vs, [0.8, 1.2].
#
# Values are calibrated against the public ``RPMPhysical`` model (default
# parameters) with ``scripts/calibrate_ava_recipes.py``; the evidence is in
# ``config/benchmarks/ava_calibration_physical.csv``. They are not the
# geocrawler WATM values.

_V0_VALID_TARGET_CLASSES = frozenset({"I", "IIp", "II", "III", "IV"})
_V0_VALID_FLUID_TYPES = frozenset({"brine", "oil", "gas"})
_V0_POROSITY_SHIFT_LIMIT = 0.10


@dataclass(frozen=True)
class AVARecipe:
    """Immutable rock-physics override used by AVA target control.

    ``__post_init__`` enforces the admission invariants so an invalid recipe
    cannot be constructed.
    """

    target_class: str
    mechanism: str
    fluid_type: str
    gas_saturation: float = 0.0
    oil_saturation: float = 0.0
    porosity_shift: float = 0.0
    shale_vp_factor: float = 1.0

    def __post_init__(self):
        if self.target_class not in _V0_VALID_TARGET_CLASSES:
            raise ValueError(
                f"AVARecipe target_class must be one of {sorted(_V0_VALID_TARGET_CLASSES)}; "
                f"got {self.target_class!r}"
            )
        if not isinstance(self.mechanism, str) or not self.mechanism:
            raise ValueError("AVARecipe mechanism must be a non-empty string")
        if self.fluid_type not in _V0_VALID_FLUID_TYPES:
            raise ValueError(
                f"AVARecipe fluid_type must be one of {sorted(_V0_VALID_FLUID_TYPES)}; "
                f"got {self.fluid_type!r}"
            )

        for name in ("gas_saturation", "oil_saturation"):
            value = getattr(self, name)
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"AVARecipe {name} must be in [0, 1]; got {value!r}")

        if self.gas_saturation > 0.0 and self.oil_saturation > 0.0:
            raise ValueError(
                "AVARecipe cannot have both gas_saturation and oil_saturation > 0 in v0"
            )
        if self.fluid_type == "gas" and self.gas_saturation <= 0.0:
            raise ValueError("AVARecipe fluid_type='gas' requires gas_saturation > 0")
        if self.fluid_type == "oil" and self.oil_saturation <= 0.0:
            raise ValueError("AVARecipe fluid_type='oil' requires oil_saturation > 0")
        if self.fluid_type == "brine" and (
            self.gas_saturation > 0.0 or self.oil_saturation > 0.0
        ):
            raise ValueError(
                "AVARecipe fluid_type='brine' cannot carry non-zero hydrocarbon saturations"
            )

        if abs(float(self.porosity_shift)) > _V0_POROSITY_SHIFT_LIMIT:
            raise ValueError(
                f"AVARecipe porosity_shift must be within +/-{_V0_POROSITY_SHIFT_LIMIT}; "
                f"got {self.porosity_shift!r}"
            )

        if not 0.80 <= float(self.shale_vp_factor) <= 1.20:
            raise ValueError(
                f"AVARecipe shale_vp_factor must be in [0.80, 1.20]; got {self.shale_vp_factor!r}"
            )


# Each key maps to a list of recipes; when a class has several, assignment
# picks one at random and jitters it via ``sample_recipe``.
AVA_V0_RECIPES: dict = {
    # Generated by scripts/calibrate_ava_recipes.py --write; do not edit by hand.
    # Each entry: set-up/class scheme it was calibrated for, pooled/worst-depth
    # hit rate (config/benchmarks/ava_calibration_physical.csv). A run keeps the
    # recipes admitted on its own RPM, scheme and Zoeppritz form.
    "III": [
        AVARecipe(  # default/textbook 0.90/0.70
            target_class="III", mechanism="clean_gas", fluid_type="gas",
            gas_saturation=0.9, oil_saturation=0.0,
            porosity_shift=-0.04, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/legacy 0.52/0.05
            target_class="III", mechanism="clean_gas", fluid_type="gas",
            gas_saturation=0.95, oil_saturation=0.0,
            porosity_shift=-0.06, shale_vp_factor=0.98,
        ),
        AVARecipe(  # stiff_mudrock/legacy 0.59/0.28
            target_class="III", mechanism="clean_gas", fluid_type="gas",
            gas_saturation=0.75, oil_saturation=0.0,
            porosity_shift=0.04, shale_vp_factor=1.06,
        ),
        AVARecipe(  # stiff_mudrock/textbook 0.95/0.72
            target_class="III", mechanism="clean_gas", fluid_type="gas",
            gas_saturation=1.0, oil_saturation=0.0,
            porosity_shift=0.04, shale_vp_factor=1.0,
        ),
    ],
    "II": [
        AVARecipe(  # default/textbook 0.62/0.00
            target_class="II", mechanism="transition_brine", fluid_type="brine",
            gas_saturation=0.0, oil_saturation=0.0,
            porosity_shift=-0.1, shale_vp_factor=1.14,
        ),
        AVARecipe(  # stiff_mudrock/textbook 0.65/0.33
            target_class="II", mechanism="transition_brine", fluid_type="brine",
            gas_saturation=0.0, oil_saturation=0.0,
            porosity_shift=0.0, shale_vp_factor=1.1,
        ),
        AVARecipe(  # stiff_mudrock/legacy 0.76/0.57
            target_class="II", mechanism="transition_brine", fluid_type="brine",
            gas_saturation=0.0, oil_saturation=0.0,
            porosity_shift=0.0, shale_vp_factor=1.16,
        ),
        AVARecipe(  # stiff_mudrock/textbook 0.56/0.00
            target_class="II", mechanism="dim_gas", fluid_type="gas",
            gas_saturation=0.35, oil_saturation=0.0,
            porosity_shift=-0.02, shale_vp_factor=1.08,
        ),
        AVARecipe(  # default/textbook 0.44/0.00
            target_class="II", mechanism="dim_gas", fluid_type="gas",
            gas_saturation=0.1, oil_saturation=0.0,
            porosity_shift=-0.1, shale_vp_factor=0.98,
        ),
        AVARecipe(  # default/legacy 0.59/0.00
            target_class="II", mechanism="dim_gas", fluid_type="gas",
            gas_saturation=0.65, oil_saturation=0.0,
            porosity_shift=-0.1, shale_vp_factor=1.0,
        ),
        AVARecipe(  # stiff_mudrock/legacy 0.75/0.00
            target_class="II", mechanism="dim_gas", fluid_type="gas",
            gas_saturation=0.65, oil_saturation=0.0,
            porosity_shift=0.03, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/textbook 0.60/0.05
            target_class="II", mechanism="dim_oil", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.15,
            porosity_shift=-0.05, shale_vp_factor=0.98,
        ),
        AVARecipe(  # default/legacy 0.52/0.05
            target_class="II", mechanism="dim_oil", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=1.0,
            porosity_shift=-0.08, shale_vp_factor=1.02,
        ),
        AVARecipe(  # stiff_mudrock/textbook 0.58/0.25
            target_class="II", mechanism="dim_oil", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.1,
            porosity_shift=0.02, shale_vp_factor=1.02,
        ),
        AVARecipe(  # stiff_mudrock/legacy 0.81/0.17
            target_class="II", mechanism="dim_oil", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.8,
            porosity_shift=0.04, shale_vp_factor=1.0,
        ),
    ],
    "I": [
        AVARecipe(  # stiff_mudrock/textbook 1.00/1.00
            target_class="I", mechanism="hard_oil", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.1,
            porosity_shift=-0.07, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/textbook 1.00/1.00
            target_class="I", mechanism="hard_oil", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.1,
            porosity_shift=-0.1, shale_vp_factor=0.96,
        ),
    ],
    "IIp": [
        AVARecipe(  # stiff_mudrock/legacy 1.00/0.97
            target_class="IIp", mechanism="near_critical_gas", fluid_type="gas",
            gas_saturation=0.1, oil_saturation=0.0,
            porosity_shift=-0.03, shale_vp_factor=1.0,
        ),
        AVARecipe(  # stiff_mudrock/textbook 0.99/0.93
            target_class="IIp", mechanism="near_critical_gas", fluid_type="gas",
            gas_saturation=0.5, oil_saturation=0.0,
            porosity_shift=-0.04, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/legacy 1.00/1.00
            target_class="IIp", mechanism="near_critical_gas", fluid_type="gas",
            gas_saturation=0.1, oil_saturation=0.0,
            porosity_shift=-0.1, shale_vp_factor=0.88,
        ),
        AVARecipe(  # default/textbook 0.58/0.00
            target_class="IIp", mechanism="near_critical_gas", fluid_type="gas",
            gas_saturation=0.35, oil_saturation=0.0,
            porosity_shift=-0.1, shale_vp_factor=0.86,
        ),
        AVARecipe(  # stiff_mudrock/legacy 1.00/0.97
            target_class="IIp", mechanism="oil_iip", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.1,
            porosity_shift=-0.02, shale_vp_factor=1.0,
        ),
        AVARecipe(  # stiff_mudrock/textbook 0.97/0.72
            target_class="IIp", mechanism="oil_iip", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.45,
            porosity_shift=-0.02, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/legacy 1.00/1.00
            target_class="IIp", mechanism="oil_iip", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=0.1,
            porosity_shift=-0.1, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/textbook 0.68/0.03
            target_class="IIp", mechanism="oil_iip", fluid_type="oil",
            gas_saturation=0.0, oil_saturation=1.0,
            porosity_shift=-0.1, shale_vp_factor=0.94,
        ),
    ],
    "IV": [
        AVARecipe(  # default/legacy 1.00/0.95
            target_class="IV", mechanism="soft_gas", fluid_type="gas",
            gas_saturation=1.0, oil_saturation=0.0,
            porosity_shift=0.0, shale_vp_factor=1.0,
        ),
        AVARecipe(  # default/textbook 0.78/0.00
            target_class="IV", mechanism="soft_gas", fluid_type="gas",
            gas_saturation=1.0, oil_saturation=0.0,
            porosity_shift=0.04, shale_vp_factor=1.0,
        ),
        AVARecipe(  # stiff_mudrock/legacy 0.84/0.00
            target_class="IV", mechanism="soft_gas", fluid_type="gas",
            gas_saturation=1.0, oil_saturation=0.0,
            porosity_shift=0.1, shale_vp_factor=1.0,
        ),
    ],
}


def sample_recipe(rng, recipe):
    """Return a copy of ``recipe`` with parameters jittered within admissible bounds.

    Draw order (fixed, so results are reproducible for a given ``rng``):
    porosity_shift (+/-0.02), shale_vp_factor (+/-0.02), then the hydrocarbon
    saturation (+/-0.05) for gas or oil recipes.
    """
    jitter_scale = 1.0

    def jitter(base, half_width, lo, hi):
        return float(np.clip(base + rng.uniform(-half_width, half_width) * jitter_scale, lo, hi))

    porosity_shift = jitter(recipe.porosity_shift, 0.02, -0.10, 0.10)
    shale_vp_factor = jitter(recipe.shale_vp_factor, 0.02, 0.80, 1.20)

    if recipe.fluid_type == "brine":
        gas_saturation = 0.0
        oil_saturation = 0.0
    elif recipe.fluid_type == "gas":
        gas_saturation = jitter(recipe.gas_saturation, 0.05, 0.0, 1.0)
        oil_saturation = 0.0
    elif recipe.fluid_type == "oil":
        gas_saturation = 0.0
        oil_saturation = jitter(recipe.oil_saturation, 0.05, 0.0, 1.0)
    else:
        gas_saturation = recipe.gas_saturation
        oil_saturation = recipe.oil_saturation

    return AVARecipe(
        target_class=recipe.target_class,
        mechanism=recipe.mechanism,
        fluid_type=recipe.fluid_type,
        gas_saturation=gas_saturation,
        oil_saturation=oil_saturation,
        porosity_shift=porosity_shift,
        shale_vp_factor=shale_vp_factor,
    )


# ---------------------------------------------------------------------------
# Scalar Zoeppritz + intercept/gradient classification (no RPM needed)
# ---------------------------------------------------------------------------

def zoeppritz_pp(vp1, vs1, rho1, vp2, vs2, rho2, angle_deg, exact=True):
    """Zoeppritz P-P reflection coefficient (real part) at one angle.

    Scalar helper for 1-D forward models; layer 1 is the upper medium. Units
    must be consistent (e.g. m/s and kg/m^3). ``exact=True`` (default) is
    Aki & Richards (1980) eq. 5.40; ``exact=False`` is the legacy expression
    (``det`` in place of ``d``, see ``docs/zoeppritz-fix.md``).
    geocrawler name: ``_zoeppritz_pp``.
    """
    theta = np.deg2rad(np.float64(angle_deg)) + 0j
    p = np.sin(theta) / vp1
    theta2 = np.arcsin(p * vp2)
    phi1 = np.arcsin(p * vs1)
    phi2 = np.arcsin(p * vs2)

    sin_phi1_sq = np.sin(phi1) ** 2
    sin_phi2_sq = np.sin(phi2) ** 2
    cos_theta = np.cos(theta)
    cos_theta2 = np.cos(theta2)
    cos_phi1 = np.cos(phi1)
    cos_phi2 = np.cos(phi2)

    a = rho2 * (1 - 2 * sin_phi2_sq) - rho1 * (1 - 2 * sin_phi1_sq)
    b = rho2 * (1 - 2 * sin_phi2_sq) + 2 * rho1 * sin_phi1_sq
    c = rho1 * (1 - 2 * sin_phi1_sq) + 2 * rho2 * sin_phi2_sq
    d = 2 * (rho2 * vs2 ** 2 - rho1 * vs1 ** 2)

    e = b * cos_theta / vp1 + c * cos_theta2 / vp2
    f = b * cos_phi1 / vs1 + c * cos_phi2 / vs2
    g = a - d * cos_theta / vp1 * cos_phi2 / vs2
    h = a - d * cos_theta2 / vp2 * cos_phi1 / vs1

    det = e * f + g * h * p ** 2

    zoep_pp = (
        f * (b * cos_theta / vp1 - c * cos_theta2 / vp2)
        - h * p ** 2 * (a + (d if exact else det) * cos_theta / vp1 * cos_phi2 / vs2)
    ) / det
    return float(np.real(zoep_pp))


#: Supported values of ``zoeppritz_form`` and ``ava_control.class_scheme``.
ZOEPPRITZ_FORMS = ("legacy", "exact")
AVA_CLASS_SCHEMES = ("legacy", "textbook")

#: Textbook scheme parameters: |A| at or below this is "near-zero intercept"
#: (Class II), and IIp needs a polarity reversal by this angle.
TEXTBOOK_INTERCEPT_TOL = 0.02
TEXTBOOK_REVERSAL_ANGLE_DEG = 30.0


def classify_intercept_gradient_textbook(intercept, gradient,
                                         tol=TEXTBOOK_INTERCEPT_TOL,
                                         reversal_angle_deg=TEXTBOOK_REVERSAL_ANGLE_DEG):
    """Rutherford & Williams (1989) classes with Class IIp (Ross & Kinman 1995)
    and Class IV (Castagna & Swan 1997), on Shuey A, B. Scalar; ``None`` = background.

    * II : |A| <= tol and B < 0 (near-zero intercept, dimming to negative)
    * I  : A > tol, B < 0, no polarity reversal by ``reversal_angle_deg``
    * IIp: A > tol, B < 0, A + B sin^2(angle) < 0 (polarity reversal)
    * III: A < -tol, B < 0 (brightening negative)
    * IV : A < -tol, B >= 0 (dimming negative)
    """
    s2 = np.sin(np.deg2rad(reversal_angle_deg)) ** 2
    if abs(intercept) <= tol:
        return "II" if gradient < 0.0 else None
    if intercept > 0.0:
        if gradient >= 0.0:
            return None
        return "IIp" if intercept + gradient * s2 < 0.0 else "I"
    return "III" if gradient < 0.0 else "IV"


def textbook_ava_class_labels(intercept, gradient, depth_maps=None,
                              tol=TEXTBOOK_INTERCEPT_TOL,
                              reversal_angle_deg=TEXTBOOK_REVERSAL_ANGLE_DEG):
    """uint8 labels (``AVA_CLASS_CODES``) of ``classify_intercept_gradient_textbook``
    on intercept / gradient volumes, muted like ``compute_ava_class_labels``."""
    a = np.asarray(intercept)
    b = np.asarray(gradient)
    s2 = np.sin(np.deg2rad(reversal_angle_deg)) ** 2
    out = np.zeros(a.shape, dtype=np.uint8)
    near_zero = np.abs(a) <= tol
    out[near_zero & (b < 0)] = AVA_CLASS_CODES["II"]
    pos = (a > tol) & (b < 0)
    out[pos & (a + b * s2 >= 0)] = AVA_CLASS_CODES["I"]
    out[pos & (a + b * s2 < 0)] = AVA_CLASS_CODES["IIp"]
    out[(a < -tol) & (b < 0)] = AVA_CLASS_CODES["III"]
    out[(a < -tol) & (b >= 0)] = AVA_CLASS_CODES["IV"]
    return mute_above_horizon(out, depth_maps)


def classify_ig(intercept, gradient, scheme="textbook"):
    """Scalar class of Shuey A, B under ``scheme`` ("legacy" or "textbook")."""
    if scheme == "textbook":
        return classify_intercept_gradient_textbook(intercept, gradient)
    if scheme == "legacy":
        return classify_intercept_gradient(intercept, gradient)
    raise ValueError(f"class scheme must be one of {AVA_CLASS_SCHEMES}, got {scheme!r}")


def classify_intercept_gradient(intercept, gradient):
    """Scalar class name ("I", "IIp", "II", "III", "IV") or ``None`` for background.

    Same thresholds as ``compute_ava_class_labels`` with intercept in the role
    of ``near`` and gradient in the role of ``far``; IIp takes precedence.
    geocrawler name: ``_classify_intercept_gradient``.
    """
    if intercept > 0.0 and gradient < 0.0:
        return "IIp"
    if gradient > 0.0 and intercept > gradient:
        return "I"
    if intercept < 0.0 and gradient < 2.5 * intercept:
        return "II"
    if intercept < 0.0 and gradient < intercept and gradient > 2.5 * intercept:
        return "III"
    if intercept < 0.0 and gradient > intercept:
        return "IV"
    return None


# Integer encoding for ``classify_ava_from_ig`` (adds UNKNOWN = 0).
AVO_IG_CLASS_CODES: dict = {"I": 1, "IIp": 2, "II": 3, "III": 4, "IV": 5, "UNKNOWN": 0}


def classify_ava_from_ig(intercept, gradient):
    """Map intercept/gradient arrays to int8 AVO class codes (quadrant scheme).

    * 1 Class I   (A > 0, B >= 0)
    * 2 Class IIp (A > 0, B < 0)
    * 4 Class III (A < 0, B < 0)
    * 5 Class IV  (A < 0, B > 0)
    * 3 Class II  (|A| <= 0.02 and |B| <= 0.03), applied last
    * 0 otherwise

    Note this quadrant scheme differs from ``compute_ava_class_labels`` /
    ``classify_intercept_gradient``; both are kept as in geocrawler.
    geocrawler name: ``_classify_ava_from_ig``.
    """
    intercept = np.asarray(intercept)
    gradient = np.asarray(gradient)
    out = np.zeros_like(intercept, dtype=np.int8)
    out = np.where((intercept > 0) & (gradient >= 0), AVO_IG_CLASS_CODES["I"], out)
    out = np.where((intercept > 0) & (gradient < 0), AVO_IG_CLASS_CODES["IIp"], out)
    out = np.where((intercept < 0) & (gradient < 0), AVO_IG_CLASS_CODES["III"], out)
    out = np.where((intercept < 0) & (gradient > 0), AVO_IG_CLASS_CODES["IV"], out)
    out = np.where(
        (np.abs(intercept) <= 0.02) & (np.abs(gradient) <= 0.03),
        AVO_IG_CLASS_CODES["II"],
        out,
    )
    return out.astype(np.int8)


# ---------------------------------------------------------------------------
# Depth-aware recipe filtering
# ---------------------------------------------------------------------------

def _recipe_depth_valid(recipe: "AVARecipe", depth_m: float) -> bool:
    """True if ``recipe``'s mechanism is plausible at ``depth_m`` (no entry = always valid)."""
    window = DEPTH_RANGES_V0.get(recipe.mechanism, None)
    if window is None:
        return True
    return window[0] <= depth_m <= window[1]


def get_depth_valid_recipes(target_class: str, depth_m: float, rpm_name: str = "") -> list:
    """Recipes for ``target_class`` valid at ``depth_m``.

    Falls back to all recipes of the class when none passes the depth gate.
    Class I is never admitted for the WATM RPMs (soft-shale exclusion, kept
    from geocrawler; synthoseis has no WATM RPM).
    """
    _watm_rpms = {"watm", "watm_quick"}
    if target_class == "I" and rpm_name.lower() in _watm_rpms:
        return []

    all_recipes = AVA_V0_RECIPES.get(target_class, [])
    if not all_recipes:
        return []

    valid = [r for r in all_recipes if _recipe_depth_valid(r, depth_m)]
    return valid if valid else all_recipes


# ---------------------------------------------------------------------------
# Pipeline helper (used only when the ``ava_labels`` config flag is true)
# ---------------------------------------------------------------------------

def measure_ava_volumes(angles_deg, angle_data, depth_maps_samples=None):
    """Intercept, gradient and near/far class labels of an angle volume.

    ``angle_data`` has shape ``(n_angles, il, xl, nt)``; near = ``angle_data[0]``
    and far = ``angle_data[-1]`` (as in geocrawler's ``measure_clean_ava`` /
    ``measure_final_ava``). ``depth_maps_samples`` (``(il, xl, n_horizons)`` in
    samples, or ``None``) mutes the labels above horizon 1 minus 5 samples.
    Returns ``(intercept, gradient, labels)``; pure function, no RNG.
    """
    angle_data = np.asarray(angle_data)
    if angle_data.ndim < 2 or angle_data.shape[0] != len(angles_deg):
        raise ValueError(
            f"angle_data first axis ({angle_data.shape[0] if angle_data.ndim else 0}) "
            f"must match the {len(angles_deg)} angles"
        )
    intercept, gradient = compute_intercept_gradient(angles_deg, angle_data)
    labels = compute_ava_class_labels(angle_data[0], angle_data[-1], depth_maps=depth_maps_samples)
    return intercept, gradient, labels


# geocrawler names, kept so code and tests ported from geocrawler work unchanged.
_zoeppritz_pp = zoeppritz_pp
_classify_intercept_gradient = classify_intercept_gradient
_classify_ava_from_ig = classify_ava_from_ig
_AVO_CLASS_CODES = AVO_IG_CLASS_CODES
