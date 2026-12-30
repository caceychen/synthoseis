import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numpy.random import default_rng

from tqdm import trange
from datagenerator.histogram_equalizer import normalize_seismic
from datagenerator.Geomodels import Geomodel
from datagenerator.output_writer import write_volume_to_zarr
from datagenerator.util import plot_3D_faults_plot
from datagenerator.wavelets import generate_wavelet, plot_wavelets
from datagenerator.zoeppritz_kernel import compute_rfc_volumes as _numba_compute_rfc
from rockphysics.RockPropertyModels import select_rpm, RockProperties, EndMemberMixing


class SeismicVolume(Geomodel):
    """
    SeismicVolume Class
    -------------------

    This class initializes the seismic volume that contains everything.
    """

    def __init__(self, parameters, faults, closures) -> None:
        """
        __init__
        --------

        The initialization function.

        Parameters
        ----------
        parameters : datagenerator.Parameters
            The parameters object of the project.
        faults : np.ndarray
            The faults array.
        closures : np.ndarray
            The closures array.

        Returns
        -------
        None
        """
        self.cfg = parameters
        self.faults = faults
        self.traps = closures
        self.rng = default_rng(parameters.noise_ss.spawn(1)[0])

        if self.cfg.model_qc_volumes:
            # Add 0 and 45 degree angles to the list of user-input angles
            self.angles = tuple(sorted(set((0,) + self.cfg.incident_angles + (45,))))
        else:
            self.angles = self.cfg.incident_angles
        # Channels of self.angles holding the requested stacks, in incident_angles order.
        # With model_qc_volumes the 0 and 45 degree QC channels are interleaved, so the
        # requested stacks are not simply the first ones.
        self.stack_idx = [self.angles.index(a) for a in self.cfg.incident_angles]
        if self.cfg.verbose:
            print(f"Angles: {self.angles}")

        self.first_random_lyr = 20  # do not randomise shallow layers

        self.rho = self.cfg.create_array(
            "rho", shape=self.cfg.model_store["faulted_depth"].shape
        )
        self.vp = self.cfg.create_array(
            "vp", shape=self.cfg.model_store["faulted_depth"].shape
        )
        self.vs = self.cfg.create_array(
            "vs", shape=self.cfg.model_store["faulted_depth"].shape
        )
        self.rho_ff = self.cfg.create_array(
            "rho_ff", shape=self.cfg.model_store["faulted_depth"].shape
        )
        self.vp_ff = self.cfg.create_array(
            "vp_ff", shape=self.cfg.model_store["faulted_depth"].shape
        )
        self.vs_ff = self.cfg.create_array(
            "vs_ff", shape=self.cfg.model_store["faulted_depth"].shape
        )

        seis_shape = (
            len(self.angles),
            *self.cfg.model_store["faulted_depth"].shape,
        )
        rfc_shape = (seis_shape[0], seis_shape[1], seis_shape[2], seis_shape[3] - 1)
        self.rfc_raw = self.cfg.create_array("rfc_raw", shape=rfc_shape)
        self.rfc_noise_added = self.cfg.create_array("rfc_noise_added", shape=rfc_shape)

    def build_elastic_properties(self, mixing_method="inv_vel"):
        """
        Build Elastic Properties
        ------------------------

        Creates Rho, Vp, Vs volumes using depth trends.

        Parameters
        ----------
        mixing_method : str, optional
            Method for mixing Velocities. Defaults to "inv_vel".

        """
        rpm = select_rpm(self.cfg)
        if hasattr(rpm, "set_column_fields"):
            self._set_rpm_column_fields(rpm)
        self.build_property_models_randomised_depth(rpm, mixing_method=mixing_method)

    def _set_rpm_column_fields(self, rpm):
        """Water depth per column (and, with ``pressure: column``, effective
        pressure per voxel from the real overburden) for the physical RPM."""
        from rockphysics.rpm_physical import column_effective_pressure

        # faulted_depth_maps is in samples; the RPM needs metres
        seabed = np.asarray(self.faults.faulted_depth_maps[..., 0], dtype=np.float64) * self.cfg.digi
        water_map = None
        if not rpm.water_depth_from_config and np.any(np.isfinite(seabed)):
            rpm.set_water_depth(float(np.nanmean(seabed)))  # 1-D checks / fallback
            water_map = np.where(np.isfinite(seabed), seabed, np.nanmean(seabed))
        peff = None
        if rpm.params.pressure == "column":
            peff = column_effective_pressure(
                self.cfg.model_store["faulted_depth"][:], self.faults.faulted_net_to_gross[:], rpm.params
            )
        rpm.set_column_fields(water_map, peff)

    def bandlimit_volumes_wavelets(self, n_wavelets=10):
        # Pre-prepared n, m, f filter_specs from npy file
        fs_nr = np.load(self.cfg.wavelets[0])
        fs_md = np.load(self.cfg.wavelets[1])
        fs_fr = np.load(self.cfg.wavelets[2])

        for wavelet_count in range(n_wavelets):
            low_freq_pctile = self.rng.uniform(0, 100)
            mid_freq_pctile = self.rng.uniform(0, 100)
            high_freq_pctile = self.rng.uniform(0, 100)
            low_med_high_percentiles = (
                low_freq_pctile,
                mid_freq_pctile,
                high_freq_pctile,
            )
            print(f"low_med_high_percentiles: {low_med_high_percentiles}")
            f_nr, a_nr, w_nr = generate_wavelet(fs_nr, low_med_high_percentiles)
            f_md, a_md, w_md = generate_wavelet(fs_md, low_med_high_percentiles)
            f_fr, a_fr, w_fr = generate_wavelet(fs_fr, low_med_high_percentiles)
            _f = (f_nr, f_md, f_fr)
            _a = (a_nr, a_md, a_fr)
            _w = (w_nr, w_md, w_fr)
            labels = ["Near", "Mid", "Far"]
            pngname = os.path.join(
                self.cfg.work_subfolder, f"random_wavelets_{wavelet_count}.png"
            )
            plot_wavelets(_f, _a, _w, labels, pngname)

            rfc_bandlimited_wavelet = np.zeros(self.rfc_noise_added.shape, dtype=self.rfc_noise_added.dtype)
            if self.cfg.model_qc_volumes:
                wavelets = [
                    w_nr,
                    w_nr,
                    w_md,
                    w_fr,
                    w_fr,
                ]  # use near for 0 and far for 45 deg cubes
            else:
                wavelets = [w_nr, w_md, w_fr]

            for idx in range(rfc_bandlimited_wavelet.shape[0]):
                rfc_bandlimited_wavelet[idx, ...] = apply_wavelet(
                    self.rfc_noise_added[idx, ...], wavelets[idx]
                )
            if self.cfg.lateral_filter_size > 1:
                # Apply lateral smoothing filter
                rfc_bandlimited_wavelet = self.apply_lateral_filter(
                    rfc_bandlimited_wavelet
                )
            cumsum_wavelet_noise_added = self.apply_cumsum(rfc_bandlimited_wavelet)
            _ = self.write_final_cubes_to_disk(
                rfc_bandlimited_wavelet, f"seismicCubes_RFC_Wavelet_{wavelet_count}_"
            )
            _ = self.write_final_cubes_to_disk(
                cumsum_wavelet_noise_added,
                f"seismicCubes_cumsum_Wavelet_{wavelet_count}_",
            )

    def postprocess_rfc_cubes(
        self, rfc_data, filename_suffix="", bb=False, stack=False
    ):
        """Postprocess the RFC cubes."""
        if bb:
            bandlimited = self.apply_bandlimits(rfc_data, (4.0, 90.0))
        else:
            bandlimited = self.apply_bandlimits(rfc_data)
        if self.cfg.lateral_filter_size > 1:
            bandlimited = self.apply_lateral_filter(bandlimited)
        if filename_suffix == "":
            fname = "seismicCubes_RFC_"
        else:
            fname = f"seismicCubes_RFC_{filename_suffix}_"
        _ = self.write_final_cubes_to_disk(bandlimited, fname)
        if stack:
            rfc_fullstack = self.stack_substacks([bandlimited[x, ...] for x in self.stack_idx])
            rfc_fullstack_scaled = self._scale_seismic(rfc_fullstack)
            self.write_cube_to_disk(
                rfc_fullstack_scaled,
                f"{fname}fullstack",
            )

        cumsum = self.apply_cumsum(bandlimited)
        if filename_suffix == "":
            fname = "seismicCubes_cumsum_"
        else:
            fname = f"seismicCubes_cumsum_{filename_suffix}_"
        normalised_cumsum = self.write_final_cubes_to_disk(cumsum, fname)
        if stack:
            rai_fullstack = self.stack_substacks([cumsum[x, ...] for x in self.stack_idx])
            rai_fullstack_scaled = self._scale_seismic(rai_fullstack)
            self.write_cube_to_disk(
                rai_fullstack_scaled,
                f"{fname}fullstack",
            )
        return normalised_cumsum

    def apply_augmentations(self, data, name="cumsum"):
        # faulted_depth_maps is already in samples (tz_stretch wants samples);
        # runs before this fix divided by digi again (seabed 4x too shallow).
        seabed = self.horizon_samples()[..., 0]
        if getattr(self.cfg, "legacy_augmentation_seabed", False):
            seabed = seabed / self.cfg.digi  # before 23 Dec 2026: samples divided by digi again (4x too shallow)
        augmented_data, augmented_labels = self.augment_data_and_labels(data, seabed)
        for i, ang in enumerate(self.cfg.incident_angles):
            data = augmented_data[i, ...]
            fname = f"seismicCubes_{name}_{ang}_degrees_normalized_augmented"
            self.write_cube_to_disk(data, fname)
            self.write_cube_to_disk(augmented_labels, "hc_closures_augmented")

    def apply_rmo(self, data, name="cumsum_RMO"):
        """Apply RMO to the cumsum with noise. Note rmo application expects angle in last dimension"""
        rmo_indices = self.compute_randomRMO_1D(
            data.shape[-1], self.cfg.incident_angles, velocity_fraction=0.015
        )
        rmo_applied_data = np.zeros_like(np.moveaxis(data, 0, -1))
        for iline in range(self.cfg.cube_shape[0]):
            for xline in range(self.cfg.cube_shape[1]):
                rmo_applied_data[iline, xline, ...] = self.apply_rmo_augmentation(
                    np.moveaxis(data, 0, -1)[iline, xline, ...],
                    rmo_indices,
                    remove_mean_rmo=True,
                )
        rmo_applied_data = np.moveaxis(
            rmo_applied_data, -1, 0
        )  # Put the angles back into 1st dimension
        normalised_rmo_applied_data = self.write_final_cubes_to_disk(
            rmo_applied_data, f"seismicCubes_{name}_"
        )
        return normalised_rmo_applied_data

    def build_seismic_volumes(self):
        """Build Seismic volumes.

        * Use Zoeppritz to create RFC volumes for each required angle, add 0 & 45 degree stacks for QC
        * Add exponential weighted noise to the angle stacks
        * Apply bandpass filter
        * Apply lateral filter
        * Calculate cumsum
        * Create full stacks by stacking the user-input angles (i.e. not including 0, 45 degree stacks)
        * Write seismic volumes to disk
        """
        if self.cfg.verbose:
            print(
                f"Generating 3D Rock Properties Rho, Vp and Vs using depth trends for project {self.cfg.project}"
            )
        # Depth-to-time conversion of everything the seismic step produces
        # (legacy_depth_as_time: depth samples are used as time samples, as before).
        self.d2t = None
        if not getattr(self.cfg, "legacy_depth_as_time", False):
            from datagenerator.depth_to_time import DepthToTime

            self.d2t = DepthToTime(self.vp[:], self.cfg.digi, self.cfg.digi)
            self.cfg.vertical_domain = "twt"
        # Calculate Raw RFC from rho, vp, vs using Zoeppritz & write to HdF
        self.create_rfc_volumes()
        self.add_weighted_noise(self.horizon_samples())
        self.build_angle_gathers()
        if hasattr(self.cfg, "wavelets"):
            self.bandlimit_volumes_wavelets(n_wavelets=1)
        normalised_cumsum = self.postprocess_rfc_cubes(
            self.rfc_noise_added[:], "", stack=True
        )
        if getattr(self.cfg, "ava_labels", False) or hasattr(self, "ava_targets"):
            # Opt-in, read-only on existing volumes; no RNG draws.
            self.write_ava_label_volumes(normalised_cumsum)
        self.apply_augmentations(normalised_cumsum, name="cumsum")
        if self.cfg.model_qc_volumes:
            _ = self.postprocess_rfc_cubes(self.rfc_raw[:], "noise_free", bb=False)
            if self.cfg.broadband_qc_volume:
                _ = self.postprocess_rfc_cubes(
                    self.rfc_raw[:], "noise_free_bb", bb=True
                )
            normalised_cumsum_rmo = self.apply_rmo(normalised_cumsum)
            self.apply_augmentations(normalised_cumsum_rmo, name="cumsum_RMO")

    def build_angle_gathers(self):
        """Write the opt-in pre-stack angle gather (config ``angle_gathers``).

        For every gather angle: Zoeppritz PP reflectivity of the same elastic
        model as the angle stacks, plus noise built from the stacks' two noise
        fields, noise level and angle weights (``hilterman_noise_weights``),
        then the stacks' Butterworth bandpass and lateral filter. Angles are
        processed one at a time so memory stays at about one angle volume.
        Amplitudes are scaled by one factor for the whole gather (mean
        per-angle standard deviation = 100), which preserves AVO.
        Draws no random numbers: stack outputs are unchanged.
        """
        settings = getattr(self.cfg, "angle_gathers", None) or {}
        if not settings.get("enabled"):
            return None
        from datagenerator.output_writer import create_angle_gather_store, finalize_store

        angles = settings["angles"]
        vp = np.ascontiguousarray(self.vp[:], dtype=np.float32)
        vs = np.ascontiguousarray(self.vs[:], dtype=np.float32)
        rho = np.ascontiguousarray(self.rho[:], dtype=np.float32)
        noise_0 = np.asarray(self.noise_0deg[:])
        noise_45 = np.asarray(self.noise_45deg[:])

        seismic_dir = os.path.join(self.cfg.work_subfolder, "seismic")
        os.makedirs(seismic_dir, exist_ok=True)
        path = os.path.join(seismic_dir, f"angle_gather_{self.cfg.date_stamp}.zarr")
        attrs = {
            "description": "Pre-stack angle gather: bandlimited PP reflectivity with noise",
            "sample_rate_ms": self.cfg.digi,
            "angle_min": settings["angle_min"],
            "angle_max": settings["angle_max"],
            "angle_step": settings["angle_step"],
            "bandpass_low_hz": float(self.cfg.lowfreq),
            "bandpass_high_hz": float(self.cfg.highfreq),
            "bandpass_order": int(self.cfg.order),
            "sn_db": float(self.cfg.sn_db),
            "lateral_filter_size": int(self.cfg.lateral_filter_size),
            "zoeppritz_form": getattr(self.cfg, "zoeppritz_form", "exact"),
            "vertical_domain": getattr(self.cfg, "vertical_domain", "depth"),
        }
        gather = create_angle_gather_store(path, angles, self.rfc_raw.shape[1:], attrs=attrs)
        stds = []
        for n, angle in enumerate(angles):
            out = np.zeros((1, *self.rfc_raw.shape[1:]), dtype=np.float32)
            out = self._reflectivity(vp, vs, rho, (angle,), out)
            if self.d2t is not None:
                out = self.d2t.reflectivity_to_time(out)
            w_near, w_far = hilterman_noise_weights(angle, legacy=getattr(self.cfg, "legacy_noise_angle_weights", False))
            noise = noise_0 * w_near + noise_45 * w_far
            out[0] += (noise * (self.noise_data_std / noise.std()) / self.noise_std_ratio).astype(np.float32)
            out = self.apply_bandlimits(out)
            if self.cfg.lateral_filter_size > 1:
                out = self.apply_lateral_filter(out)
            stds.append(float(out.std()))
            gather[n, ...] = out[0]
        scale = 100.0 / np.mean(stds) if np.mean(stds) > 0 else 1.0
        for n in range(len(angles)):
            gather[n, ...] = gather[n, ...] * np.float32(scale)
        finalize_store(path)
        self.cfg.write_to_logfile(
            f"angle_gather_angles: {list(angles)}",
            mainkey="model_parameters",
            subkey="angle_gather_angles",
            val=list(angles),
        )
        return path

    def _final_in_angle_order(self, final_data, idx):
        """``final_data`` channels for ``self.angles[idx]``; it holds the requested stacks in incident_angles order."""
        final = np.asarray(final_data)
        order = [float(a) for a in self.cfg.incident_angles]
        return final[[order.index(float(self.angles[i])) for i in idx]]

    def horizon_samples(self):
        """Horizon maps in samples of the seismic axis (TWT samples unless legacy_depth_as_time)."""
        maps = self.faults.faulted_depth_maps[:]
        d2t = getattr(self, "d2t", None)
        return maps if d2t is None else d2t.depth_samples_to_time(maps)

    def to_seismic_axis(self, vol):
        """A cell volume (labels) on the seismic axis: resampled to TWT unless legacy_depth_as_time."""
        d2t = getattr(self, "d2t", None)
        vol = np.asarray(vol)
        return vol if d2t is None or vol.shape != d2t.shape else d2t.volume_to_time(vol)

    def _reflectivity(self, vp, vs, rho, angles, out):
        """Zoeppritz PP reflectivity into ``out``, with the phase of post-critical coefficients kept.

        Past a critical angle the coefficient is complex; ``fold_postcritical_phase``
        turns its imaginary part into the quadrature (90 degree phase-rotated)
        response, so the band-limited trace equals the true phase-shifted reflection.
        ``legacy_postcritical_real_part`` keeps only the real part, as before.
        """
        exact = getattr(self.cfg, "zoeppritz_form", "exact") == "exact"
        if getattr(self.cfg, "legacy_postcritical_real_part", False):
            _numba_compute_rfc(vp, vs, rho, angles, out, exact=exact)
            return out
        imag = np.zeros_like(out)
        _numba_compute_rfc(vp, vs, rho, angles, out, exact=exact, out_imag=imag)
        return fold_postcritical_phase(out, imag)

    def write_ava_label_volumes(self, final_data):
        """Write measured AVA labels and AVA semantics (opt-in ``ava_labels``).

        Ported from geocrawler's ``measure_clean_ava`` / ``measure_final_ava`` /
        ``write_ava_semantic_labels``; output goes to ``<run>/ava/`` instead of
        the scratch model store. Reads ``rfc_raw`` (clean path), ``final_data``
        (the normalised cumsum volumes, final path) and the oil/gas closure
        volumes; draws no random numbers and modifies nothing.

        Labels use the user ``incident_angles`` only (near/far = first/last
        of them); the 0 and 45 degree QC angles added by ``model_qc_volumes``
        no longer redefine the classes. Labels are muted above horizon 1
        minus 5 samples (``faulted_depth_maps`` is already in samples).
        With ``ava_control``, the recipe targets, their certified and
        observed versions, the recipe fluid and fizz-gas labels are added.
        """
        from datagenerator.ava import (
            AVA_LABEL_ENCODING,
            build_baseline_ava_semantic_labels,
            measure_ava_volumes,
            textbook_ava_class_labels,
        )
        from datagenerator.output_writer import write_ava_volumes

        scheme = (getattr(self.cfg, "ava_control", None) or {}).get("class_scheme", "textbook")
        user = [float(a) for a in self.cfg.incident_angles]
        idx = [i for i, a in enumerate(self.angles) if float(a) in user]
        angles = [int(self.angles[i]) if float(self.angles[i]).is_integer() else float(self.angles[i])
                  for i in idx]
        depth_samples = np.asarray(self.horizon_samples(), dtype=np.float64)  # on the seismic axis
        common = {
            "angles_deg": angles,
            "near_angle_deg": angles[0],
            "far_angle_deg": angles[-1],
            "sample_rate_ms": self.cfg.digi,
            "vertical_domain": getattr(self.cfg, "vertical_domain", "depth"),
        }
        label_attrs = {
            "encoding": AVA_LABEL_ENCODING,
            "classification": (
                "textbook intercept/gradient rules of datagenerator.ava.textbook_ava_class_labels"
                if scheme == "textbook"
                else "near/far amplitude rules of datagenerator.ava.compute_ava_class_labels"
            ),
            "mute": "zero above depth horizon 1 minus 5 samples",
        }
        volumes = {}
        measured = {}
        for tag, source, data in (
            ("clean", "rfc_raw (noise-free reflectivity)", self.rfc_raw[:][idx]),
            ("final", "normalised cumsum (noise added, band-limited)", self._final_in_angle_order(final_data, idx)),
        ):
            intercept, gradient, labels = measure_ava_volumes(angles, data, depth_samples)
            if scheme == "textbook":
                labels = textbook_ava_class_labels(intercept, gradient, depth_samples)
            volumes[f"intercept_{tag}"] = (
                intercept, "intercept",
                {"source": source, "description": "Shuey intercept A of R = A + B sin^2(theta)"},
            )
            volumes[f"gradient_{tag}"] = (
                gradient, "gradient",
                {"source": source, "description": "Shuey gradient B of R = A + B sin^2(theta)"},
            )
            volumes[f"ava_measured_{tag}"] = (
                labels, "label",
                {"source": source, "description": f"measured AVA class ({tag} path)", **label_attrs},
            )
            measured[tag] = labels

        interface_top, _, _, validity_body = build_baseline_ava_semantic_labels(
            self.to_seismic_axis(self.traps.oil_closures[:]), self.to_seismic_axis(self.traps.gas_closures[:])
        )
        volumes["interface_top"] = (
            interface_top, "label",
            {"description": "1 at the top interface of each oil/gas closure body, on the "
                            "reflectivity axis (same length as the seismic time axis)"},
        )
        volumes["ava_validity_body"] = (
            validity_body, "label",
            {"description": "1 inside oil or gas closures (model time axis, as closures/)"},
        )
        targets = getattr(self, "ava_targets", None)
        if targets is not None:
            from datagenerator.ava import AVA_V0_MECHANISM_CODES

            targets = {k: (self.to_seismic_axis(v) if np.ndim(v) == 3 else v) for k, v in targets.items()}

            target_attrs = {"encoding": AVA_LABEL_ENCODING, "source": "ava_control recipe assignment"}
            volumes["ava_target_body"] = (
                targets["ava_target_body"], "label",
                {**target_attrs, "description": "target AVA class of each recipe closure body"},
            )
            volumes["ava_target_interface"] = (
                targets["ava_target_interface"], "label",
                {**target_attrs, "description": "target AVA class at the top interface of each recipe closure"},
            )
            volumes["ava_recipe_body"] = (
                targets["ava_validity_body"], "label",
                {"description": "1 inside closures that carry a recipe"},
            )
            volumes["ava_mechanism_body"] = (
                targets["ava_mechanism_body"], "label",
                {"encoding": {str(v): k for k, v in AVA_V0_MECHANISM_CODES.items()},
                 "description": "recipe mechanism of each recipe closure body (0 none)"},
            )
            volumes["ava_target_certified"] = (
                targets["ava_target_certified"], "label",
                {**target_attrs, "description": "ava_target_body where the final properties "
                 "show the target class at the closure top (>= half of its columns); "
                 "use this as training truth"},
            )
            observed = self._observed_targets(targets, measured["final"])
            volumes["ava_target_observed"] = (
                observed, "label",
                {**target_attrs, "description": "ava_target_certified where the final stacks "
                 "(noise, band limit, tuning) show the target class at the closure top "
                 "(>= half of its top-interface samples): observable-event truth"},
            )
            volumes["ava_recipe_fluid"] = (
                targets["recipe_fluid"], "label",
                {"encoding": {"0": "none", "1": "brine", "2": "oil", "3": "gas"},
                 "description": "pore fluid of the applied recipe: the fluid truth inside recipe "
                                "closures (differs from closures/ only with fluid_policy relabel)"},
            )
            volumes["ava_fizz_gas"] = (
                targets["fizz_gas"], "label",
                {"description": "1 where a gas recipe has gas saturation below "
                                "datagenerator.ava.FIZZ_GAS_MAX_SATURATION (low-saturation gas)"},
            )
            volumes["ava_closure_id"] = (
                targets["closure_id"], "label",
                {"description": "recipe closure id (matches the ava_recipes log entry; 0 none)"},
            )
        return write_ava_volumes(self.cfg.work_subfolder, volumes, common)

    def _scale_seismic(self, data):
        """Apply scaling factor to final seismic data volumes"""
        if data.ndim == 4:
            avg_stdev = np.mean([data[x, ...].std() for x in range(data.shape[0])])
        elif data.ndim == 3:
            avg_stdev = data.std()
        else:
            print(
                f"Input Data has {data.ndim} dimensions, should have 3 or 4 dimensions"
            )
        scaled_data = data * 100 / avg_stdev
        return scaled_data

    def write_final_cubes_to_disk(self, dat, name):
        """Write the requested angle stacks (raw and normalised); return the normalised ones.

        ``dat`` holds either every channel of ``self.angles`` (then the requested
        stacks are picked with ``stack_idx``; the 0/45 degree QC channels are not
        written here) or only the requested stacks, in ``incident_angles`` order.
        Runs before this fix wrote channels 0, 1, 2 under the requested angle names,
        so with model_qc_volumes the files named 7/15/24 degrees held 0/7/15 degrees.
        """
        if dat.shape[0] == len(self.angles):
            dat = dat[self.stack_idx]
        scaled_data = self._scale_seismic(dat)

        # Apply scaling factors to N, M, F cubes from csv file before determining clip limits
        scaled_data[0, ...] *= self.cfg.rpm_scaling_factors["nearfactor"]
        scaled_data[1, ...] *= self.cfg.rpm_scaling_factors["midfactor"]
        scaled_data[2, ...] *= self.cfg.rpm_scaling_factors["farfactor"]

        seismic_dir = os.path.join(self.cfg.work_subfolder, "seismic")
        os.makedirs(seismic_dir, exist_ok=True)
        dims = ("inline", "crossline", "time")
        for i, ang in enumerate(self.cfg.incident_angles):
            data = scaled_data[i, ...]
            fname = f"{name}_{ang}_degrees"
            write_volume_to_zarr(
                data,
                os.path.join(seismic_dir, f"{fname}_{self.cfg.date_stamp}.zarr"),
                name="amplitude",
                dims=dims,
                attrs={"angle_deg": ang, "sample_rate_ms": self.cfg.digi,
                       "vertical_domain": getattr(self.cfg, "vertical_domain", "depth")},
            )
        normed_data = normalise_stacks(scaled_data, legacy=getattr(self.cfg, "legacy_histogram_normalization", False))
        for i, ang in enumerate(self.cfg.incident_angles):
            data = normed_data[i, ...]
            fname = f"{name}_{ang}_degrees_normalized"
            write_volume_to_zarr(
                data,
                os.path.join(seismic_dir, f"{fname}_{self.cfg.date_stamp}.zarr"),
                name="amplitude",
                dims=dims,
                attrs={"angle_deg": ang, "sample_rate_ms": self.cfg.digi,
                       "vertical_domain": getattr(self.cfg, "vertical_domain", "depth")},
            )
        return normed_data

    def random_z_rho_vp_vs(self, dmin=-7, dmax=7):
        delta_z_rho = int(self.rng.uniform(dmin, dmax))
        delta_z_vp = int(self.rng.uniform(dmin, dmax))
        delta_z_vs = int(self.rng.uniform(dmin, dmax))
        return delta_z_rho, delta_z_vp, delta_z_vs

    def create_rfc_volumes(self):
        """
        Build a 3D array of PP-Reflectivity using Zoeppritz for each incident angle given.

        Uses the Numba parallel kernel for performance.

        :return: 4D array of PP-Reflectivity. First dimension holds reflectivities of each incident angle provided
        """
        _rho = np.ascontiguousarray(self.rho[:], dtype=np.float32)
        _vp = np.ascontiguousarray(self.vp[:], dtype=np.float32)
        _vs = np.ascontiguousarray(self.vs[:], dtype=np.float32)
        if self.cfg.verbose:
            print("Checking for null values inside create_rfc_volumes:\n")
            print(f"Rho: {np.min(_rho)}, {np.max(_rho)}")
            print(f"Vp: {np.min(_vp)}, {np.max(_vp)}")
            print(f"Vs: {np.min(_vs)}, {np.max(_vs)}")

        n_ang = len(self.angles)
        il, xl, z = _rho.shape
        out = np.zeros((n_ang, il, xl, z - 1), dtype=np.float32)
        out = self._reflectivity(_vp, _vs, _rho, self.angles, out)
        del _rho, _vp, _vs
        # Closure statistics pair depth-domain closures with depth-domain reflectivity.
        self.traps.write_closure_info_to_log(out[self.stack_idx])
        if getattr(self, "d2t", None) is not None:
            out = self.d2t.reflectivity_to_time(out)

        self.rfc_raw[:] = out

        if self.cfg.model_qc_volumes:
            # Write raw RFC values to disk
            _ = [
                self.write_cube_to_disk(
                    self.rfc_raw[x, ...],
                    f"qc_volume_rfc_raw_{self.angles[x]}_degrees",
                )
                for x in range(self.rfc_raw.shape[0])
            ]

    def noise_3d(self, cube_shape, verbose=False):
        if verbose:
            print("   ... inside noise3D")

        noise_seed = self.rng.integers(1, high=(2 ** (32 - 1)))
        sign_seed = self.rng.integers(1, high=(2 ** (32 - 1)))

        # np.random.seed(noise_seed)
        noise3d = self.rng.exponential(
            1.0 / 100.0, size=cube_shape[0] * cube_shape[1] * cube_shape[2]
        )
        # np.random.seed(sign_seed)
        sign = self.rng.binomial(
            1, 0.5, size=cube_shape[0] * cube_shape[1] * cube_shape[2]
        )

        sign[sign == 0] = -1
        noise3d *= sign
        noise3d = noise3d.reshape((cube_shape[0], cube_shape[1], cube_shape[2]))
        return noise3d

    def add_weighted_noise(self, depth_maps):
        """
        Apply 3D weighted random noise to ndarray.

        :return: Sum of rfc_volumes and 3D noise model, weighted by angle
        """

        from datagenerator.util import mute_above_seafloor
        from datagenerator.util import infill_surface

        # Calculate standard deviation ratio to use based on user-input sn_db parameter
        if self.cfg.verbose:
            print(f"\n...adding random noise to {self.rfc_raw.shape[0]} cubes...")
            print(f"S/N ratio = {self.cfg.sn_db:.4f}")
        std_ratio = np.sqrt(10 ** (self.cfg.sn_db / 10.0))

        # Compute standard deviation in bottom half of cube, and use this to scale the noise
        # if wb has holes (i.e. Nan or 0 values), fill holes using replacement with interpolated (NN) values
        wb_map = depth_maps[..., 0]
        # Add test for all 0's in wb_map in case z_shift has been applied
        if (
            np.isnan(np.min(wb_map)) or 0 in wb_map and not np.all(wb_map == 0)
        ):  # If wb contains nan's or at least one 0, this will return True
            wb_map = infill_surface(wb_map)
        legacy_seabed = getattr(self.cfg, "legacy_noise_seabed", False)
        mask_top = noise_mask_top(wb_map, self.cfg.digi, legacy=legacy_seabed)

        # Use the Middle angle cube for normalisation
        norm_cube = self.rfc_raw[self.stack_idx[1], ...]
        data_below_seafloor = norm_cube[
            mute_above_seafloor(mask_top, np.ones(norm_cube.shape, "float"))
            != 0.0
        ]
        data_std = data_below_seafloor.std()
        # Kept for the angle gathers, which reuse this noise level and these noise fields.
        self.noise_data_std = data_std
        self.noise_std_ratio = std_ratio

        # Create array to store the 3D noise model for each angle
        noise3d_cubes = np.zeros(self.rfc_raw.shape, dtype=self.rfc_raw.dtype)

        # Add weighted stack of noise using Hilterman equation to each angle substack
        noise_0deg = self.noise_3d(self.rfc_raw.shape[1:], verbose=False)
        noise_45deg = self.noise_3d(self.rfc_raw.shape[1:], verbose=False)
        # Store the noise models
        self.noise_0deg = self.cfg.create_array("noise_0deg", shape=noise_0deg.shape)
        self.noise_45deg = self.cfg.create_array("noise_45deg", shape=noise_45deg.shape)
        self.noise_0deg[:] = noise_0deg
        self.noise_45deg[:] = noise_45deg

        legacy = getattr(self.cfg, "legacy_noise_angle_weights", False)
        for x, ang in enumerate(self.angles):
            w_near, w_far = hilterman_noise_weights(ang, legacy=legacy)
            weighted_noise = noise_0deg * w_near + noise_45deg * w_far
            noise_std = weighted_noise.std()
            noise3d_cubes[x, ...] = weighted_noise * (data_std / noise_std) / std_ratio
            if self.cfg.verbose:
                print(
                    f"\t...Normalised noise3d for angle {ang}:\tMin: {noise3d_cubes[x, ...].min():.4f},"
                    f" mean: {noise3d_cubes[x, ...].mean():.4f}, max: {noise3d_cubes[x, ...].max():.4f},"
                    f" std: {noise3d_cubes[x, ...].std():.4f}"
                )
                print(
                    f"\tS/N ratio = {self.cfg.sn_db:3.1f} dB.\n\tstd_ratio = {std_ratio:.4f}"
                    f"\n\tdata_std = {data_std:.4f}\n\tnoise_std = {noise_std:.4f}"
                )

        # Add noise per-angle to avoid a temporary 4D array (noise3d_cubes + rfc_raw[:]).
        # Each slice is a 3D array — much cheaper than materialising two full 4D copies.
        for x in range(self.rfc_noise_added.shape[0]):
            self.rfc_noise_added[x, ...] = noise3d_cubes[x, ...] + self.rfc_raw[x, ...]

    def apply_bandlimits(self, data, frequencies=None):
        """
        Apply Butterworth Bandpass Filter to data
        :param data: 4D array of RFC values
        :param frequencies: Explicit frequency bounds (lower, upper)
        :return: 4D array of band-limited RFC
        """
        if self.cfg.verbose:
            print(f"Data Min: {np.min(data):.2f}, Data Max: {np.max(data):.2f}")
        dt = self.cfg.digi / 1000.0
        if (
            data.shape[-1] / self.cfg.infill_factor - self.cfg.pad_samples
            == self.cfg.cube_shape[-1]
        ):
            # Input data is infilled
            dt /= self.cfg.infill_factor
        if frequencies:  # if frequencies explicitly defined
            low = frequencies[0]
            high = frequencies[1]
        else:
            low = self.cfg.lowfreq
            high = self.cfg.highfreq
        b, a = derive_butterworth_bandpass(
            low, high, (dt * 1000.0), order=self.cfg.order
        )
        if self.cfg.verbose:
            print(f"\t... Low Frequency; {low:.2f} Hz, High Frequency: {high:.2f} Hz")
            print(
                f"\t... start_width: {1.0 / (dt * low):.4f}, end_width: {1.0 / (dt * high):.4f}"
            )

        # Loop over 3D angle stack arrays
        if self.cfg.verbose:
            print(" ... shape of data being bandlimited = ", data.shape, "\n")
        num = data.shape[0]
        if self.cfg.verbose:
            print(f"Applying Bandpass to {num} cubes")

        def _process(idx):
            data[idx, ...] = apply_butterworth_bandpass(data[idx, ...], b, a)

        with ThreadPoolExecutor(max_workers=min(num, (os.cpu_count() or 1))) as executor:
            list(executor.map(_process, range(num)))

        return data

    def apply_lateral_filter(self, data):
        from scipy.ndimage import uniform_filter

        n_filt = self.cfg.lateral_filter_size
        return uniform_filter(data, size=(0, n_filt, n_filt, 0))

    def apply_cumsum(self, data):
        """Calculate cumulative sum on the Z-axis of input data
        Sipmap's cumsum also applies an Ormsby filter to the cumulatively summed data
        To replicate this, apply a butterworth filter to the data using 2, 100Hz frequency limits
        todo: make an ormsby function"""
        cumsum = data.cumsum(axis=-1)
        # 100 Hz is above Nyquist from 5 ms sampling (filter design fails); cap it at
        # 0.8 x Nyquist, which is exactly 100 Hz at 4 ms (unchanged there).
        return self.apply_bandlimits(cumsum, (2.0, min(100.0, 0.8 * 500.0 / self.cfg.digi)))

    @staticmethod
    def stack_substacks(cube_list):
        """Stack cubes by taking mean"""
        return np.mean(cube_list, axis=0)

    def augment_data_and_labels(self, normalised_seismic, seabed):
        from datagenerator.Augmentation import tz_stretch, uniform_stretch

        hc_labels = self.to_seismic_axis(self.cfg.model_store["hc_labels"][:])
        data, labels = tz_stretch(
            normalised_seismic,
            hc_labels[..., : self.cfg.cube_shape[2] + self.cfg.pad_samples - 1],
            seabed,
        )
        seismic, hc = uniform_stretch(data, labels)
        return seismic, hc

    def compute_randomRMO_1D(
        self, nsamples, inc_angle_list, velocity_fraction=0.015, return_plot=False
    ):
        """
        compute 1D indices for to apply residual moveout via interpolation
        - nsamples is the array length in depth
        - inc_angle_list is a list of angle in degrees for angle stacks to which
        results will be applied
        - velocity_fraction is the maximum percent error in absolute value.
        for example, .03 would generate RMO based on velocity from .97 to 1.03 times correct velocity
        """
        from scipy.interpolate import UnivariateSpline

        input_indices = np.arange(nsamples)
        if self.cfg.qc_plots:
            from datagenerator.util import import_matplotlib

            plt = import_matplotlib()
            plt.close(1)
            plt.figure(1, figsize=(4.75, 6.0), dpi=150)
            plt.clf()
            plt.grid()
            plt.xlim((-10, 10))
            plt.ylim((nsamples, 0))
            plt.ylabel("depth (samples)")
            plt.xlabel("RMO (samples)")
            plt.savefig(
                os.path.join(self.cfg.work_subfolder, "rmo_1d.png"), format="png"
            )
        # generate 1 to 3 randomly located velocity fractions at random depth indices
        for _ in range(250):
            num_tie_points = self.rng.integers(low=1, high=4)
            tie_fractions = self.rng.uniform(
                low=-velocity_fraction, high=velocity_fraction, size=num_tie_points
            )
            if num_tie_points > 1:
                tie_indices = self.rng.uniform(
                    low=0.25 * nsamples, high=0.75 * nsamples, size=num_tie_points
                ).astype("int")

            else:
                tie_indices = int(
                    self.rng.uniform(low=0.25 * nsamples, high=0.75 * nsamples)
                )
            tie_fractions = np.hstack(([0.0, 0.0], tie_fractions, [0.0, 0.0]))
            tie_indices = np.hstack(([0, 1], tie_indices, [nsamples - 2, nsamples - 1]))
            tie_indices = np.sort(tie_indices)
            if np.diff(tie_indices).min() <= 0.0:
                continue
            s = UnivariateSpline(tie_indices, tie_fractions, s=0.0)
            tie_fraction_array = s(input_indices)
            output_indices = np.zeros((nsamples, len(inc_angle_list)))
            for i, iangle in enumerate(inc_angle_list):
                output_indices[:, i] = input_indices * (
                    1.0
                    + tie_fraction_array * np.tan(float(iangle) * np.pi / 180.0) ** 2
                )
            if np.abs(output_indices[:, i] - input_indices).max() < 10.0:
                break
        for i, iangle in enumerate(inc_angle_list):
            if self.cfg.qc_plots:
                plt.plot(
                    output_indices[:, i] - input_indices,
                    input_indices,
                    label=str(inc_angle_list[i]),
                )

                if i == len(inc_angle_list) - 1:
                    output_tie_indices = tie_indices * (
                        1.0
                        + tie_fraction_array[tie_indices]
                        * np.tan(float(iangle) * np.pi / 180.0) ** 2
                    )
                    plt.plot(output_tie_indices - tie_indices, tie_indices, "ko")
                    rmo_min = (output_indices[:, -1] - input_indices).min()
                    rmo_max = (output_indices[:, -1] - input_indices).max()
                    rmo_range = np.array((rmo_min, rmo_max)).round(1)
                    plt.title(
                        "simultated RMO arrival time offsets\n"
                        + "rmo range = "
                        + str(rmo_range),
                        fontsize=11,
                    )
                    plt.legend()
                    plt.tight_layout()
                plt.savefig(
                    os.path.join(self.cfg.work_subfolder, "rmo_arrival_time.png"),
                    format="png",
                )

        if return_plot:
            return output_indices, plt
        else:
            return output_indices

    def apply_rmo_augmentation(self, angle_gather, rmo_indices, remove_mean_rmo=False):
        """
        apply residual moveout via interpolation
        applied to 'angle_gather' with results from compute_randomRMO_1D in rmo_indices
        angle_gather and rmo_indices need to be 2D arrays with the same shape (n_samples x n_angles)
        - angle_gather is the array to which RMO is applied
        - rmo_indices is the array used to modify the two-way-times of angle_gather
        - remove_mean_rmo can be used to (when True) to apply relative RMO that keeps
        event energy at roughly the same TWT. for example to avoid applying RMO
        to both data and labels
        """
        if remove_mean_rmo:
            # apply de-trending to ensure that rmo does not change TWT
            # after rmo compared to before rmo 'augmentation'
            residual_times = rmo_indices.mean(axis=-1) - np.arange(
                angle_gather.shape[0]
            )
            _rmo_indices = rmo_indices - residual_times[:, None]
        else:
            _rmo_indices = rmo_indices

        rmo_angle_gather = np.zeros_like(angle_gather)
        for iangle in range(len(rmo_indices[-1])):
            rmo_angle_gather[:, iangle] = np.interp(
                range(angle_gather.shape[0]),
                _rmo_indices[:, iangle],
                angle_gather[:, iangle],
            )

        return rmo_angle_gather

    def build_property_models_randomised_depth(self, rpm, mixing_method="inv_vel"):
        """
        Build property models with randomised depth
        -------------------------------------------
        Builds property models with randomised depth.

        v2 but with Backus moduli mixing instead of inverse velocity mixing
        mixing_method one of ["InverseVelocity", "BackusModuli"]

        Parameters
        ----------
        rpm : str
            Rock properties model.
        mixing_method : str
            Mixing method for randomised depth.

        Returns
        -------
        None
        """
        layer_half_range = self.cfg.rpm_scaling_factors["layershiftsamples"]
        property_half_range = self.cfg.rpm_scaling_factors["RPshiftsamples"]

        depth = self.cfg.model_store["faulted_depth"][:]
        lith = self.faults.faulted_lithology[:]
        net_to_gross = self.faults.faulted_net_to_gross[:]

        oil_closures = self.cfg.model_store["oil_closures"][:]
        gas_closures = self.cfg.model_store["gas_closures"][:]

        integer_faulted_age = (
            self.cfg.model_store["faulted_age_volume"][:] + 0.00001
        ).astype(int)

        # Use empty class object to store all Rho, Vp, Vs volumes (randomised, fluid factor and non randomised)
        mixed_properties = ElasticProperties3D()
        mixed_properties.rho = np.zeros_like(lith)
        mixed_properties.vp = np.zeros_like(lith)
        mixed_properties.vs = np.zeros_like(lith)
        mixed_properties.sum_net = np.zeros_like(lith)
        cube_shape = lith.shape

        if self.cfg.verbose:
            mixed_properties.rho_not_random = np.zeros_like(lith)
            mixed_properties.vp_not_random = np.zeros_like(lith)
            mixed_properties.vs_not_random = np.zeros_like(lith)

        # water layer
        mixed_properties = self.water_properties(lith, mixed_properties)

        mixed_properties.rho_ff = np.copy(mixed_properties.rho)
        mixed_properties.vp_ff = np.copy(mixed_properties.vp)
        mixed_properties.vs_ff = np.copy(mixed_properties.vs)

        ava_recipes_on = bool(getattr(self.cfg, "ava_control", {}).get("enabled"))

        delta_z_lyrs = []
        delta_z_shales = []
        delta_z_brine_sands = []
        delta_z_oil_sands = []
        delta_z_gas_sands = []

        for z in range(1, integer_faulted_age.max()):
            __i, __j, __k = np.where(integer_faulted_age == z)

            if len(__k) > 0:
                if self.cfg.verbose:
                    print(
                        f"\n\n*********************\n ... layer number = {z}"
                        f"\n ... n2g (min,mean,max) = "
                        f"({np.min(net_to_gross[__i, __j, __k]).round(3)},"
                        f"{np.mean(net_to_gross[__i, __j, __k]).round(3)},"
                        f"{np.max(net_to_gross[__i, __j, __k]).round(3)},)"
                    )

                delta_z_layer = self.get_delta_z_layer(z, layer_half_range, __k)
                delta_z_lyrs.append(delta_z_layer)

            # shale required for all voxels
            i, j, k = np.where((net_to_gross >= 0.0) & (integer_faulted_age == z))

            shale_voxel_count = len(k)
            delta_z_rho, delta_z_vp, delta_z_vs = self.get_delta_z_properties(
                z, property_half_range
            )
            delta_z_shales.append((delta_z_rho, delta_z_vp, delta_z_vs))

            if len(k) > 0:
                _k_rho = list(
                    np.array(k + delta_z_layer + delta_z_rho).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vp = list(
                    np.array(k + delta_z_layer + delta_z_vp).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vs = list(
                    np.array(k + delta_z_layer + delta_z_vs).clip(
                        0, cube_shape[-1] - 10
                    )
                )

                if self.cfg.verbose:
                    print(
                        f" ... shale: (delta_z_rho, delta_z_vp, delta_z_vs) = {delta_z_rho, delta_z_vp, delta_z_vs}"
                    )
                    print(f" ... shale: i = {np.mean(i)}")
                    print(f" ... shale: k = {np.mean(k)}")
                    print(f" ... shale: _k = {np.mean(_k_rho)}")

                mixed_properties = self.calculate_shales(
                    xyz=(i, j, k),
                    shifts=(_k_rho, _k_vp, _k_vs),
                    props=mixed_properties,
                    rpm=rpm,
                    depth=depth,
                    z=z,
                )

            # brine sand or mixture of brine sand and shale in same voxel
            i, j, k = np.where(
                (net_to_gross > 0.0)
                & (oil_closures == 0.0)
                & (gas_closures == 0.0)
                & (integer_faulted_age == z)
            )
            brine_voxel_count = len(k)
            delta_z_rho, delta_z_vp, delta_z_vs = self.get_delta_z_properties(
                z, property_half_range
            )
            delta_z_brine_sands.append((delta_z_rho, delta_z_vp, delta_z_vs))

            if len(k) > 0:
                _k_rho = list(
                    np.array(k + delta_z_layer + delta_z_rho).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vp = list(
                    np.array(k + delta_z_layer + delta_z_vp).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vs = list(
                    np.array(k + delta_z_layer + delta_z_vs).clip(
                        0, cube_shape[-1] - 10
                    )
                )

                if self.cfg.verbose:
                    print(
                        f"\n ... brine: (delta_z_rho, delta_z_vp, delta_z_vs) = {delta_z_rho, delta_z_vp, delta_z_vs}"
                    )
                    print(f" ... brine: i = {np.mean(i)}")
                    print(f" ... brine: k = {np.mean(k)}")
                    print(f" ... brine: _k = {np.mean(_k_rho)}")

                mixed_properties = self.calculate_sands(
                    xyz=(i, j, k),
                    shifts=(_k_rho, _k_vp, _k_vs),
                    props=mixed_properties,
                    rpm=rpm,
                    depth=depth,
                    ng=net_to_gross,
                    z=z,
                    fluid="brine",
                    mix=mixing_method,
                )

            # oil sands
            i, j, k = np.where(
                (net_to_gross > 0.0)
                & (oil_closures == 1.0)
                & (gas_closures == 0.0)
                & (integer_faulted_age == z)
            )
            oil_voxel_count = len(k)
            delta_z_rho, delta_z_vp, delta_z_vs = self.get_delta_z_properties(
                z, property_half_range
            )
            delta_z_oil_sands.append((delta_z_rho, delta_z_vp, delta_z_vs))

            if len(k) > 0:
                _k_rho = list(
                    np.array(k + delta_z_layer + delta_z_rho).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vp = list(
                    np.array(k + delta_z_layer + delta_z_vp).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vs = list(
                    np.array(k + delta_z_layer + delta_z_vs).clip(
                        0, cube_shape[-1] - 10
                    )
                )

                if self.cfg.verbose:
                    print(
                        "\n\n ... Perform fluid substitution for oil sands. ",
                        "\n ... Number oil voxels in closure = ",
                        mixed_properties.rho[i, j, k].shape,
                    )
                    print(
                        " ... closures_oil min/mean/max =  ",
                        oil_closures.min(),
                        oil_closures.mean(),
                        oil_closures.max(),
                    )
                    print(
                        "\n\n ... np.all(oil_sand_rho[:,:,:] == brine_sand_rho[:,:,:]) ",
                        np.all(
                            rpm.calc_oil_sand_properties(
                                depth[:], depth[:], depth[:]
                            ).rho
                            == rpm.calc_brine_sand_properties(
                                depth[:], depth[:], depth[:]
                            ).rho
                        ),
                    )
                    print(
                        " ... oil: (delta_z_rho, delta_z_vp, delta_z_vs) = "
                        + str((delta_z_rho, delta_z_vp, delta_z_vs))
                    )

                if self.cfg.verbose:
                    print(" ... oil: i = " + str(np.mean(i)))
                    print(" ... oil: k = " + str(np.mean(k)))
                    print(" ... oil: _k = " + str(np.mean(_k_rho)))

                mixed_properties = self.calculate_sands(
                    xyz=(i, j, k),
                    shifts=(_k_rho, _k_vp, _k_vs),
                    props=mixed_properties,
                    rpm=rpm,
                    depth=depth,
                    ng=net_to_gross,
                    z=z,
                    fluid="oil",
                    mix=mixing_method,
                )

            # gas sands
            i, j, k = np.where(
                (net_to_gross > 0.0)
                & (oil_closures == 0.0)
                & (gas_closures == 1.0)
                & (integer_faulted_age == z)
            )
            gas_voxel_count = len(k)
            delta_z_rho, delta_z_vp, delta_z_vs = self.get_delta_z_properties(
                z, property_half_range
            )
            delta_z_gas_sands.append((delta_z_rho, delta_z_vp, delta_z_vs))

            if len(k) > 0:
                _k_rho = list(
                    np.array(k + delta_z_layer + delta_z_rho).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vp = list(
                    np.array(k + delta_z_layer + delta_z_vp).clip(
                        0, cube_shape[-1] - 10
                    )
                )
                _k_vs = list(
                    np.array(k + delta_z_layer + delta_z_vs).clip(
                        0, cube_shape[-1] - 10
                    )
                )

                if self.cfg.verbose:
                    print(
                        "\n ... Perform fluid substitution for gas sands. ",
                        "\n ... Number gas voxels in closure = ",
                        mixed_properties.rho[i, j, k].shape,
                    )
                    print(
                        " ... closures_gas min/mean/max =  ",
                        gas_closures.min(),
                        gas_closures.mean(),
                        gas_closures.max(),
                    )
                    print(
                        " ... gas: (delta_z_rho, delta_z_vp, delta_z_vs) = "
                        + str((delta_z_rho, delta_z_vp, delta_z_vs))
                    )

                if self.cfg.verbose:
                    print(" ... gas: i = " + str(np.mean(i)))
                    print(" ... gas: k = " + str(np.mean(k)))
                    print(" ... gas: _k = " + str(np.mean(_k_rho)))

                mixed_properties = self.calculate_sands(
                    xyz=(i, j, k),
                    shifts=(_k_rho, _k_vp, _k_vs),
                    props=mixed_properties,
                    rpm=rpm,
                    depth=depth,
                    ng=net_to_gross,
                    z=z,
                    fluid="gas",
                    mix=mixing_method,
                )

            # layer check
            __i, __j, __k = np.where(integer_faulted_age == z)

            if len(__k) > 0:
                if self.cfg.verbose:
                    print(
                        "\n ... layer number = "
                        + str(z)
                        + "\n ... sum_net (min,mean,max) = "
                        + str(
                            (
                                mixed_properties.sum_net[__i, __j, __k].min(),
                                mixed_properties.sum_net[__i, __j, __k].mean(),
                                mixed_properties.sum_net[__i, __j, __k].max(),
                            )
                        )
                    )
                    print(
                        "\n ... layer number = "
                        + str(z)
                        + "\n ... (shale, brine, oil, gas) voxel_counts = "
                        + str(
                            (
                                shale_voxel_count,
                                brine_voxel_count,
                                oil_voxel_count,
                                gas_voxel_count,
                            )
                        )
                        + "\n ... shale_count = brine+oil+gas? "
                        + str(
                            shale_voxel_count
                            == brine_voxel_count + oil_voxel_count + gas_voxel_count
                        )
                        + "\n*********************"
                    )

        # AVA target control (opt-in): recipe closures get recipe rock properties
        if ava_recipes_on:
            self.apply_ava_recipes(
                rpm, mixed_properties, depth, net_to_gross, mixing_method, age=integer_faulted_age
            )

        # overwrite rho, vp, vs for salt if required
        if self.cfg.include_salt:
            # Salt. Set lith = 2.0
            i, j, k = np.where(lith == 2.0)
            mixed_properties.rho[i, j, k] = 2.17  # divide by 2 since lith = 2.0
            mixed_properties.vp[i, j, k] = 4500.0
            mixed_properties.vs[i, j, k] = 2250.0
            # Include fluidfactor rho, vp, vs inside salt body
            mixed_properties.rho_ff[i, j, k] = mixed_properties.rho[i, j, k]
            mixed_properties.vp_ff[i, j, k] = mixed_properties.vp[i, j, k]
            mixed_properties.vs_ff[i, j, k] = mixed_properties.vs[i, j, k]

        if self.cfg.verbose:
            print("Checking for null values inside build_randomised_properties:\n")
            print(
                f"Rho: {np.min(mixed_properties.rho)}, {np.max(mixed_properties.rho)}"
            )
            print(f"Vp: {np.min(mixed_properties.vp)}, {np.max(mixed_properties.vp)}")
            print(f"Vs: {np.min(mixed_properties.vs)}, {np.max(mixed_properties.vs)}")

        # Fix empty voxels at base of property volumes
        mixed_properties = self.fix_zero_values_at_base(mixed_properties)

        if self.cfg.verbose:
            print(
                "Checking for null values inside build_randomised_properties AFTER fix:\n"
            )
            print(
                f"Rho: {np.min(mixed_properties.rho)}, {np.max(mixed_properties.rho)}"
            )
            print(f"Vp: {np.min(mixed_properties.vp)}, {np.max(mixed_properties.vp)}")
            print(f"Vs: {np.min(mixed_properties.vs)}, {np.max(mixed_properties.vs)}")

        mixed_properties = self.apply_scaling_factors(
            mixed_properties, net_to_gross, lith
        )
        if ava_recipes_on:
            self.certify_ava_recipes(mixed_properties)
        self.rho[:] = mixed_properties.rho
        self.vp[:] = mixed_properties.vp
        self.vs[:] = mixed_properties.vs

        self.rho_ff[:] = mixed_properties.rho_ff
        self.vp_ff[:] = mixed_properties.vp_ff
        self.vs_ff[:] = mixed_properties.vs_ff

        if self.cfg.qc_plots:
            print("\nCreating RPM qc plots")
            from rockphysics.RockPropertyModels import rpm_qc_plots

            rpm_qc_plots(self.cfg, rpm)

        if self.cfg.model_qc_volumes:
            self.write_property_volumes_to_disk()

    def apply_ava_recipes(self, rpm, props, depth, net_to_gross, mixing_method="inv_vel", age=None):
        """Assign an AVA target class and recipe to each oil/gas closure and
        override its rock properties (opt-in ``ava_control.enabled``).

        Draws only from the reserved ``cfg.ava_ss`` stream, so the other
        random streams (and every output of a run without ``ava_control``)
        are unchanged. Stores the target / mechanism / closure-id volumes on
        ``self.ava_targets`` for ``write_ava_label_volumes``.
        """
        from datagenerator.ava import build_ava_semantic_labels
        from datagenerator.ava_recipes import (
            admitted_recipes,
            apply_v0_recipes_to_cube,
            recipe_is_admitted,
        )

        fwd = {
            "zoeppritz_form": getattr(self.cfg, "zoeppritz_form", "exact"),
            "class_scheme": self.cfg.ava_control.get("class_scheme", "textbook"),
        }
        # The library holds recipes for several rock-physics set-ups; keep the
        # ones admitted on this run's RPM (now with its real water depth).
        recipes = admitted_recipes(rpm, **fwd)

        def recipe_check(recipe, depth_m):
            return recipe_is_admitted(recipe, rpm, depths=(depth_m,), **fwd)

        (
            _interface_top,
            target_interface,
            target_body,
            validity_body,
            mechanism_body,
            assignments,
            closure_ids,
        ) = build_ava_semantic_labels(
            self.traps.oil_closures[:],
            self.traps.gas_closures[:],
            ava_control=self.cfg.ava_control,
            rng=default_rng(self.cfg.ava_ss),
            digi=self.cfg.digi,
            recipes=recipes,
            depth_bml=depth,
            recipe_check=recipe_check,
        )
        # *_ff hold the pure shale (sands never write them), so recipe sands
        # are re-mixed with shale, not with the already-mixed sand.
        shale = ElasticProperties3D()
        shale.rho, shale.vp, shale.vs = props.rho_ff, props.vp_ff, props.vs_ff
        counts = apply_v0_recipes_to_cube(
            props, closure_ids, assignments, rpm, depth, net_to_gross, shale,
            mixing_method=mixing_method, age=age,
        )
        from datagenerator.ava import AVA_FLUID_CODES, FIZZ_GAS_MAX_SATURATION

        recipe_fluid = np.zeros(closure_ids.shape, np.uint8)
        fizz = np.zeros(closure_ids.shape, np.uint8)
        for cid, r in assignments.items():
            body = closure_ids == cid
            recipe_fluid[body] = AVA_FLUID_CODES[r.fluid_type]
            if r.fluid_type == "gas" and r.gas_saturation < FIZZ_GAS_MAX_SATURATION:
                fizz[body] = 1
        self.ava_targets = {
            "recipe_fluid": recipe_fluid,
            "fizz_gas": fizz,
            "ava_target_body": target_body,
            "ava_target_interface": target_interface,
            "ava_validity_body": validity_body,
            "ava_mechanism_body": mechanism_body,
            "closure_id": closure_ids,
            "assignments": assignments,
        }
        summary = {
            int(cid): {**vars(r), "voxels": counts.get(int(cid), 0)}
            for cid, r in assignments.items()
        }
        self.cfg.write_to_logfile(
            f"ava_recipes: {summary}",
            mainkey="model_parameters",
            subkey="ava_recipes",
            val=json.dumps(summary),
        )
        return counts

    @staticmethod
    def _observed_targets(targets, measured_final):
        """Certified targets kept where the final measured labels at the
        closure's top interface agree with the target (majority)."""
        certified = targets["ava_target_certified"]
        ids = targets["closure_id"]
        out = np.array(certified, copy=True)
        nt = measured_final.shape[-1]
        for cid in np.unique(ids[certified > 0]):
            body = ids == cid
            top = np.logical_and(body[..., 1:], ~body[..., :-1])[..., :nt]
            target = certified[body].max()
            samples = measured_final[..., : top.shape[-1]][top]
            if samples.size == 0 or np.mean(samples == target) < 0.5:
                out[body] = 0
        return out

    def certify_ava_recipes(self, props):
        """Re-check every recipe closure on the final properties and keep a
        target only where the rendered class matches (``ava_target_certified``)."""
        from datagenerator.ava_recipes import certify_recipe_closures

        t = self.ava_targets
        result = certify_recipe_closures(
            props.rho, props.vp, props.vs, t["closure_id"], t["assignments"],
            zoeppritz_form=getattr(self.cfg, "zoeppritz_form", "exact"),
            class_scheme=self.cfg.ava_control.get("class_scheme", "textbook"),
        )
        bad = [cid for cid, (_, ok) in result.items() if not ok]
        certified = np.array(t["ava_target_body"], copy=True)
        if bad:
            certified[np.isin(t["closure_id"], bad)] = 0
        t["ava_target_certified"] = certified
        t["certification"] = result
        self.cfg.write_to_logfile(
            f"ava_certification: {result}",
            mainkey="model_parameters",
            subkey="ava_certification",
            val=json.dumps({str(k): v for k, v in result.items()}),
        )

    def water_properties(self, lith, properties):
        i, j, k = np.where(lith < 0.0)
        properties.rho[i, j, k] = 1.028
        properties.vp[i, j, k] = 1500.0
        # Water carries no shear waves. legacy_water_shear reproduces the original 1000 m/s.
        properties.vs[i, j, k] = 1000.0 if getattr(self.cfg, "legacy_water_shear", False) else 0.0
        return properties

    def get_delta_z_layer(self, z, half_range, z_cells):
        if z > self.first_random_lyr:
            delta_z_layer = int(self.rng.uniform(-half_range, half_range))
        else:
            delta_z_layer = 0
        if self.cfg.verbose:
            print(f" .... Layer {z}: voxel_count = {len(z_cells)}")
            print(f" .... Layer {z}: delta_z_layer = {delta_z_layer}")
            print(
                f" .... Layer {z}: z-range (m): {np.min(z_cells) * self.cfg.digi}, "
                f"{np.max(z_cells) * self.cfg.digi}"
            )
        return delta_z_layer

    def get_delta_z_properties(self, z, half_range):
        if z > self.first_random_lyr:
            delta_z_rho, delta_z_vp, delta_z_vs = self.random_z_rho_vp_vs(
                dmin=-half_range, dmax=half_range
            )
        else:
            delta_z_rho, delta_z_vp, delta_z_vs = (0, 0, 0)
        return delta_z_rho, delta_z_vp, delta_z_vs

    def calculate_shales(self, xyz, shifts, props, rpm, depth, z):
        # Shales required for all voxels, other than water
        # Calculate the properties, select how to mix with other facies later
        i, j, k = xyz
        k_rho, k_vp, k_vs = shifts

        z_rho = depth[i, j, k_rho]
        z_vp = depth[i, j, k_vp]
        z_vs = depth[i, j, k_vs]
        with _voxel_context(rpm, i, j, k_rho):
            shales = rpm.calc_shale_properties(z_rho, z_vp, z_vs)

        # Do not use net to gross here.
        # Since every voxel will have some shale in, apply the net to gross
        # when combining shales and sands
        # _ng = (1.0 - ng[i, j, k])

        props.rho[i, j, k] = shales.rho  # * _ng
        props.rho_ff[i, j, k] = shales.rho  # * _ng
        props.vp[i, j, k] = shales.vp  # * _ng
        props.vp_ff[i, j, k] = shales.vp  # * _ng
        props.vs[i, j, k] = shales.vs  # * _ng
        props.vs_ff[i, j, k] = shales.vs  # * _ng
        # props.sum_net[i, j, k] = _ng

        if self.cfg.verbose and z > self.first_random_lyr:
            # Calculate non-randomised properties and differences
            _z0 = depth[i, j, k]
            _shales0 = rpm.calc_shale_properties(_z0, _z0, _z0)
            props.rho_not_random[i, j, k] = _shales0.rho  # * _ng
            props.vp_not_random[i, j, k] = _shales0.vp  # * _ng
            props.vs_not_random[i, j, k] = _shales0.vs  # * _ng

            delta_rho = 1.0 - (props.rho[i, j, k] / props.rho_not_random[i, j, k])
            delta_vp = 1.0 - (props.vp[i, j, k] / props.vp_not_random[i, j, k])
            delta_vs = 1.0 - (props.vs[i, j, k] / props.vs_not_random[i, j, k])
            pct_change_rho = delta_rho.mean().round(3)
            pct_change_vp = delta_vp.mean().round(3)
            pct_change_vs = delta_vs.mean().round(3)
            print(
                f" ... shale: randomization percent change (rho,vp,vs) = "
                f"{pct_change_rho}, {pct_change_vp}, {pct_change_vs}"
            )
            print(
                f" ... shale: min/max pre-randomization (rho, vp, vs)  = "
                f"{np.min(props.rho_not_random[i, j, k]):.3f} - "
                f"{np.max(props.rho_not_random[i, j, k]):.3f}, "
                f"{np.min(props.vp_not_random[i, j, k]):.2f} - "
                f"{np.max(props.vp_not_random[i, j, k]):.2f}, "
                f"{np.min(props.vs_not_random[i, j, k]):.2f} - "
                f"{np.max(props.vs_not_random[i, j, k]):.2f}"
            )
            print(
                f" ... shale: min/max post-randomization (rho, vp, vs) = "
                f"{np.min(props.rho[i, j, k]):.3f} - "
                f"{np.max(props.rho[i, j, k]):.3f}, "
                f"{np.min(props.vp[i, j, k]):.2f} - "
                f"{np.max(props.vp[i, j, k]):.2f}, "
                f"{np.min(props.vs[i, j, k]):.2f} - "
                f"{np.max(props.vs[i, j, k]):.2f}"
            )

        return props

    def calculate_sands(
        self, xyz, shifts, props, rpm, depth, ng, z, fluid, mix="inv_vel"
    ):
        # brine sand or mixture of brine sand and shale in same voxel
        # - perform velocity sums in slowness or via backus moduli mixing
        i, j, k = xyz
        k_rho, k_vp, k_vs = shifts

        z_rho = depth[i, j, k_rho]
        z_vp = depth[i, j, k_vp]
        z_vs = depth[i, j, k_vs]
        with _voxel_context(rpm, i, j, k_rho):
            if fluid == "brine":
                sands = rpm.calc_brine_sand_properties(z_rho, z_vp, z_vs)
            elif fluid == "oil":
                sands = rpm.calc_oil_sand_properties(z_rho, z_vp, z_vs)
            elif fluid == "gas":
                sands = rpm.calc_gas_sand_properties(z_rho, z_vp, z_vs)

        shales = RockProperties(
            rho=props.rho[i, j, k], vp=props.vp[i, j, k], vs=props.vs[i, j, k]
        )
        rpmix = EndMemberMixing(shales, sands, ng[i, j, k])

        if mix == "inv_vel":
            rpmix.inverse_velocity_mixing()
        else:
            rpmix.backus_moduli_mixing()

        props.sum_net[i, j, k] += ng[i, j, k]
        props.rho[i, j, k] = rpmix.rho
        props.vp[i, j, k] = rpmix.vp
        props.vs[i, j, k] = rpmix.vs

        if self.cfg.verbose and z > self.first_random_lyr:
            # Calculate non-randomised properties and differences
            _z0 = depth[i, j, k]
            if fluid == "brine":
                _sands0 = rpm.calc_brine_sand_properties(_z0, _z0, _z0)
            elif fluid == "oil":
                _sands0 = rpm.calc_oil_sand_properties(_z0, _z0, _z0)
            elif fluid == "gas":
                _sands0 = rpm.calc_gas_sand_properties(_z0, _z0, _z0)

            rpmix_0 = EndMemberMixing(shales, _sands0, ng[i, j, k])
            if mix == "inv_vel":
                # Apply Inverse Velocity mixing
                rpmix_0.inverse_velocity_mixing()
            else:
                # Apply Backus Moduli mixing
                rpmix_0.backus_moduli_mixing()
            props.rho_not_random[i, j, k] = rpmix_0.rho
            props.vp_not_random[i, j, k] = rpmix_0.vp
            props.vs_not_random[i, j, k] = rpmix_0.vs

            delta_rho = 1.0 - (props.rho[i, j, k] / props.rho_not_random[i, j, k])
            delta_vp = 1.0 - (props.vp[i, j, k] / props.vp_not_random[i, j, k])
            delta_vs = 1.0 - (props.vs[i, j, k] / props.vs_not_random[i, j, k])
            pct_change_rho = delta_rho.mean().round(3)
            pct_change_vp = delta_vp.mean().round(3)
            pct_change_vs = delta_vs.mean().round(3)
            print(
                f" ... {fluid}: randomization percent change (rho,vp,vs) = "
                f"{pct_change_rho}, {pct_change_vp}, {pct_change_vs}"
            )
            print(
                f" ... {fluid}: min/max pre-randomization (rho, vp, vs)  = "
                f"{np.min(props.rho_not_random[i, j, k]):.3f} - "
                f"{np.max(props.rho_not_random[i, j, k]):.3f}, "
                f"{np.min(props.vp_not_random[i, j, k]):.2f} - "
                f"{np.max(props.vp_not_random[i, j, k]):.2f}, "
                f"{np.min(props.vs_not_random[i, j, k]):.2f} - "
                f"{np.max(props.vs_not_random[i, j, k]):.2f}"
            )
            print(
                f" ... {fluid}: min/max post-randomization (rho, vp, vs) = "
                f"{np.min(props.rho[i, j, k]):.3f} - "
                f"{np.max(props.rho[i, j, k]):.3f}, "
                f"{np.min(props.vp[i, j, k]):.2f} - "
                f"{np.max(props.vp[i, j, k]):.2f}, "
                f"{np.min(props.vs[i, j, k]):.2f} - "
                f"{np.max(props.vs[i, j, k]):.2f}"
            )

        return props

    @staticmethod
    def fix_zero_values_at_base(props):
        """Forward-fill zero values at the base of property volumes.

        Replaces each zero voxel with the nearest non-zero value above it
        along the z-axis (last axis).  Leading zeros (before the first
        non-zero per trace) are left untouched.
        """
        for vol in [
            props.rho,
            props.vp,
            props.vs,
            props.rho_ff,
            props.vp_ff,
            props.vs_ff,
        ]:
            nz = vol.shape[-1]
            # For each sample position, record the index of the nearest
            # non-zero value at or above it.  np.maximum.accumulate over
            # the z-axis propagates the latest non-zero index forward.
            pos = np.where(vol != 0.0, np.arange(nz), 0)
            filled_idx = np.maximum.accumulate(pos, axis=-1)
            i_idx = np.arange(vol.shape[0])[:, np.newaxis, np.newaxis]
            j_idx = np.arange(vol.shape[1])[np.newaxis, :, np.newaxis]
            vol[:] = vol[i_idx, j_idx, filled_idx]
        return props

    def apply_scaling_factors(self, props, ng, lith):
        """Apply final random scaling factors to sands and shales"""
        rho_factor_shale = self.cfg.rpm_scaling_factors["shalerho_factor"]
        vp_factor_shale = self.cfg.rpm_scaling_factors["shalevp_factor"]
        vs_factor_shale = self.cfg.rpm_scaling_factors["shalevs_factor"]
        rho_factor_sand = self.cfg.rpm_scaling_factors["sandrho_factor"]
        vp_factor_sand = self.cfg.rpm_scaling_factors["sandvp_factor"]
        vs_factor_sand = self.cfg.rpm_scaling_factors["sandvs_factor"]

        if self.cfg.verbose:
            print(
                f"\n... Additional random scaling factors: "
                f"\n ... Shale Rho {rho_factor_shale:.3f}, Vp {vp_factor_shale:.3f}, Vs {vs_factor_shale:.3f}"
                f"\n ... Sand Rho {rho_factor_sand:.3f}, Vp {vp_factor_sand:.3f}, Vs {vs_factor_sand:.3f}"
            )

        # Apply final scaling factors to shale/sand properties
        props.rho[(ng <= 1.0e-2) & (lith < 2.0)] = (
            props.rho[(ng <= 1.0e-2) & (lith < 2.0)] * rho_factor_shale
        )
        props.vp[(ng <= 1.0e-2) & (lith < 2.0)] = (
            props.vp[(ng <= 1.0e-2) & (lith < 2.0)] * vp_factor_shale
        )
        props.vs[(ng <= 1.0e-2) & (lith < 2.0)] = (
            props.vs[(ng <= 1.0e-2) & (lith < 2.0)] * vs_factor_shale
        )
        props.rho[(ng > 1.0e-2) & (lith < 2.0)] = (
            props.rho[(ng > 1.0e-2) & (lith < 2.0)] * rho_factor_sand
        )
        props.vp[(ng > 1.0e-2) & (lith < 2.0)] = (
            props.vp[(ng > 1.0e-2) & (lith < 2.0)] * vp_factor_sand
        )
        props.vs[(ng > 1.0e-2) & (lith < 2.0)] = (
            props.vs[(ng > 1.0e-2) & (lith < 2.0)] * vs_factor_sand
        )
        # Apply same factors to the fluid-factor property cubes
        props.rho_ff[(ng <= 1.0e-2) & (lith < 2.0)] = (
            props.rho_ff[(ng <= 1.0e-2) & (lith < 2.0)] * rho_factor_shale
        )
        props.vp_ff[(ng <= 1.0e-2) & (lith < 2.0)] = (
            props.vp_ff[(ng <= 1.0e-2) & (lith < 2.0)] * vp_factor_shale
        )
        props.vs_ff[(ng <= 1.0e-2) & (lith < 2.0)] = (
            props.vs_ff[(ng <= 1.0e-2) & (lith < 2.0)] * vs_factor_shale
        )
        props.rho_ff[(ng > 1.0e-2) & (lith < 2.0)] = (
            props.rho_ff[(ng > 1.0e-2) & (lith < 2.0)] * rho_factor_sand
        )
        props.vp_ff[(ng > 1.0e-2) & (lith < 2.0)] = (
            props.vp_ff[(ng > 1.0e-2) & (lith < 2.0)] * vp_factor_sand
        )
        props.vs_ff[(ng > 1.0e-2) & (lith < 2.0)] = (
            props.vs_ff[(ng > 1.0e-2) & (lith < 2.0)] * vs_factor_sand
        )
        return props

    def write_property_volumes_to_disk(self):
        """Write Rho, Vp, Vs volumes to disk."""
        seismic_dir = os.path.join(self.cfg.work_subfolder, "seismic")
        os.makedirs(seismic_dir, exist_ok=True)
        dims = ("inline", "crossline", "time")
        # Write one volume at a time and release the in-memory slice before
        # loading the next — avoids holding rho+vp+vs simultaneously in RAM.
        for _name, _arr in (
            ("rho", self.rho),
            ("vp", self.vp),
            ("vs", self.vs),
        ):
            _data = np.asarray(_arr)  # single materialise per volume
            write_volume_to_zarr(
                _data,
                os.path.join(seismic_dir, f"qc_volume_{_name}_{self.cfg.date_stamp}.zarr"),
                name="data",
                dims=dims,
            )
            del _data  # release before loading next volume

    def _write_gather_blocking(self, data, group_name, attrs=None):
        """Blocking zarr v3 write — called from background thread."""
        import zarr
        path = getattr(self.cfg, 'gather_store_path',
                       os.path.join(self.cfg.work_folder, "gathers.zarr"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        store = zarr.storage.LocalStore(path)
        root = zarr.open_group(store=store, mode="a")
        if group_name in root:
            del root[group_name]
        root.create_array(group_name, data=data, overwrite=True)
        if attrs:
            root[group_name].attrs.update(attrs)

    def write_gather_to_zarr(self, data, group_name, attrs=None):
        """Non-blocking: fire background thread, continue pipeline."""
        import threading
        self._gather_thread = threading.Thread(
            target=self._write_gather_blocking,
            args=(data, group_name, attrs),
            name="gather-zarr-write",
            daemon=True,
        )
        self._gather_thread.start()

    def join_gather_write(self):
        """Wait for the background gather write to complete."""
        t = getattr(self, "_gather_thread", None)
        if t is not None:
            t.join(timeout=300)


def _voxel_context(rpm, i, j, k):
    """``rpm.voxel_context(i, j, k)`` when the RPM has one, else a no-op."""
    import contextlib

    if hasattr(rpm, "voxel_context"):
        return rpm.voxel_context(np.asarray(i), np.asarray(j), np.asarray(k))
    return contextlib.nullcontext()


class ElasticProperties3D:
    """Empty class to hold 3D property cubes Rho, Vp, Vs, Rho_ff, Vp_ff, Vs_ff and sum_net"""

    def __init__(self):
        self.rho = None
        self.vp = None
        self.vs = None
        self.rho_ff = None
        self.vp_ff = None
        self.vs_ff = None
        self.sum_net = None
        self.rho_not_random = None
        self.vp_not_random = None
        self.vs_not_random = None


class RFC:
    """
    Reflection Coefficient object
    Contains methods for calculating the reflection coefficient at an interface
    from input Vp, Vs, Rho and incident angle
    Angle should be given in degrees and is converted to radians internally
    """

    def __init__(
        self, vp_upper, vs_upper, rho_upper, vp_lower, vs_lower, rho_lower, theta
    ):
        self.theta = theta
        self.vp_upper = vp_upper
        self.vs_upper = vs_upper
        self.rho_upper = rho_upper
        self.vp_lower = vp_lower
        self.vs_lower = vs_lower
        self.rho_lower = rho_lower

    def normal_incidence_rfc(self):
        z0 = self.rho_upper * self.vp_upper
        z1 = self.rho_lower * self.vp_lower
        return (z1 - z0) / (z1 + z0)

    def shuey(self):
        """Use 3-term Shuey to calculate RFC."""
        radians = self._degrees_to_radians()  # Angle to radians
        sin_squared = np.sin(radians) ** 2
        tan_squared = np.tan(radians) ** 2

        # Delta Vp, Vs, Rho
        d_vp = self.vp_lower - self.vp_upper
        d_vs = self.vs_lower - self.vs_upper
        d_rho = self.rho_lower - self.rho_upper
        avg_vp = np.mean([self.vp_lower, self.vp_upper])
        avg_vs = np.mean([self.vs_lower, self.vs_upper])
        avg_rho = np.mean([self.rho_lower, self.rho_upper])

        # 3 Term Shuey
        r0 = 0.5 * (d_vp / avg_vp + d_rho / avg_rho)
        g = 0.5 * (d_vp / avg_vp) - 2.0 * avg_vs**2 / avg_vp**2 * (
            d_rho / avg_rho + 2.0 * d_vs / avg_vs
        )
        f = 0.5 * (d_vp / avg_vp)

        return r0 + g * sin_squared + f * (tan_squared - sin_squared)

    def zoeppritz_reflectivity(self):
        """Calculate PP reflectivity using Zoeppritz equation"""
        theta = self._degrees_to_radians(
            dtype="complex"
        )  # Convert angle to radians, as complex value
        p = np.sin(theta) / self.vp_upper  # ray param
        theta2 = np.arcsin(p * self.vp_lower)  # Transmission angle of P-wave
        phi1 = np.arcsin(p * self.vs_upper)  # Reflection angle of converted S-wave
        phi2 = np.arcsin(p * self.vs_lower)  # Transmission angle of converted S-wave

        a = self.rho_lower * (1 - 2 * np.sin(phi2) ** 2.0) - self.rho_upper * (
            1 - 2 * np.sin(phi1) ** 2.0
        )
        b = (
            self.rho_lower * (1 - 2 * np.sin(phi2) ** 2.0)
            + 2 * self.rho_upper * np.sin(phi1) ** 2.0
        )
        c = (
            self.rho_upper * (1 - 2 * np.sin(phi1) ** 2.0)
            + 2 * self.rho_lower * np.sin(phi2) ** 2.0
        )
        d = 2 * (self.rho_lower * self.vs_lower**2 - self.rho_upper * self.vs_upper**2)

        e = (b * np.cos(theta) / self.vp_upper) + (c * np.cos(theta2) / self.vp_lower)
        f = (b * np.cos(phi1) / self.vs_upper) + (c * np.cos(phi2) / self.vs_lower)
        g = a - d * np.cos(theta) / self.vp_upper * np.cos(phi2) / self.vs_lower
        h = a - d * np.cos(theta2) / self.vp_lower * np.cos(phi1) / self.vs_upper

        d = e * f + g * h * p**2

        zoep_pp = (
            f
            * (
                b * (np.cos(theta) / self.vp_upper)
                - c * (np.cos(theta2) / self.vp_lower)
            )
            - h
            * p**2
            * (a + d * (np.cos(theta) / self.vp_upper) * (np.cos(phi2) / self.vs_lower))
        ) * (1 / d)

        return np.squeeze(zoep_pp)

    def _degrees_to_radians(self, dtype="float"):
        """Convert angle in degrees to ange in radians. If dtype != 'float', return a complex dtype array"""
        if dtype == "float":
            return np.radians(self.theta)
        else:
            return np.radians(self.theta).astype(complex)


def fold_postcritical_phase(real, imag, batch=4096):
    """Real reflectivity series whose band-limited response equals the complex one.

    A coefficient ``R = a + ib`` rotates the phase of the reflected wavelet:
    with this kernel's branch choice (evanescent waves decay for the ``e^{+i w t}``
    time convention, NumPy's), positive frequencies are multiplied by ``R``, so
    the reflection is ``a w(t) - b H[w](t)`` with ``H`` the Hilbert transform
    (``imag(scipy.signal.hilbert)``). The transform commutes with any later
    zero-phase filter, so it is applied to the reflectivity: ``a - H[b]``.
    Only traces with a non-zero imaginary part are touched (zero-padded FFT,
    no wrap-around); without post-critical coefficients ``real`` is returned unchanged.
    """
    from scipy.signal import hilbert

    if not np.any(imag):
        return real
    nz = real.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(2 * nz)))
    flat_r = real.reshape(-1, nz)
    flat_i = imag.reshape(-1, nz)
    rows = np.flatnonzero(np.any(flat_i != 0, axis=1))
    for start in range(0, rows.size, batch):
        sel = rows[start:start + batch]
        quad = np.imag(hilbert(flat_i[sel].astype(np.float64), N=nfft, axis=-1))[:, :nz]
        flat_r[sel] = (flat_r[sel] - quad).astype(real.dtype)
    return real


def normalise_stacks(data, legacy=False):
    """Scale all angle stacks to zero mean and unit standard deviation with one shared factor.

    One linear map for every angle keeps amplitude ratios, so intercept and
    gradient survive normalisation. ``legacy=True`` applies the original
    histogram equalisation to a standard normal distribution: one shared but
    nonlinear map that changes amplitude ratios (e.g. 1:2:4 -> 1:1.94:3.38).
    """
    if legacy:
        return normalize_seismic(data)
    data = np.asarray(data, dtype=np.float64)
    centred = data - data.mean()
    std = centred.std()
    return (centred / std if std > 0 else centred).astype(np.float32)


def noise_mask_top(seabed_samples, digi, legacy=False):
    """First sample (per trace) used to measure the reflectivity level that sets the noise.

    The noise of each stack is scaled to ``std(reflectivity below this sample) / snr``.
    The default is the seabed itself, so the measurement covers sub-seabed
    reflectivity only (= the Rust default). ``legacy=True`` reproduces the
    original expression ``seabed / (digi + 15) * digi`` (named
    ``wb_plus_15samples``, but with the depth maps in samples it is about 0.21 x
    the seabed sample at digi = 4). That window includes the seabed reflection
    (|r| ~ 0.4, ~70x typical sub-seabed reflectivity), which inflated the measured
    level, so legacy noise is stronger than the configured S/N (1.2-3.6 dB in the
    models tested; it depends on how strong the sub-seabed reflectivity is).
    """
    seabed_samples = np.asarray(seabed_samples, dtype=float)
    return seabed_samples / (digi + 15) * digi if legacy else seabed_samples


def hilterman_noise_weights(angle_deg, legacy=False):
    """Near / far noise weights ``(cos^2(theta), sin^2(theta))`` for an incidence angle in degrees.

    Each stack's noise is ``noise_0deg * near + noise_45deg * far``, so stacks at
    nearby angles get correlated noise. ``legacy=True`` reproduces the original
    code, which passed the angle in degrees to the radian ``math.cos``/``sin``
    (e.g. cos^2(15 rad) = 0.58 instead of cos^2(15 deg) = 0.93), making the noise of
    nearby stacks almost unrelated. Same as the Rust ``hilterman_noise_weights`` /
    ``legacy_degree_noise_weights``.
    """
    theta = float(angle_deg) if legacy else np.deg2rad(float(angle_deg))
    return float(np.cos(theta) ** 2), float(np.sin(theta) ** 2)


def derive_butterworth_bandpass(lowcut, highcut, digitisation, order=4):
    from scipy.signal import butter

    fs = 1.0 / (digitisation / 1000.0)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="bandpass", output="ba")
    return b, a


def apply_butterworth_bandpass(data, b, a):
    """Apply Butterworth bandpass to data using filtfilt with pad method."""
    from scipy.signal import filtfilt

    y = filtfilt(b, a, data, method="pad")
    return y


def trim_triangular(low, mid, high):
    ###
    ### use trimmed triangular distributions
    ###
    from numpy.random import triangular

    for _ in range(50):
        num = triangular(2 * low - mid, mid, 2 * high - mid)
        if low <= num <= high:
            break
    return num


def apply_wavelet(cube, wavelet):
    """Convolve ``cube`` (il, xl, z) with ``wavelet`` (1D) along the z-axis.

    Uses ``scipy.signal.oaconvolve`` (overlap-add) which is algorithmically
    equivalent but faster than the previous per-trace loop for the long
    z-axis / short wavelet shapes common here.
    """
    from scipy.signal import oaconvolve

    return oaconvolve(cube, wavelet[np.newaxis, np.newaxis, :], mode="same", axes=-1)


def _compute_class_ids(integer_age, net_to_gross, oil, gas):
    """Classify each voxel into fluid class buckets.

    Class codes:
        0 = unprocessed (age==0, oil+gas overlap, or net_to_gross <= 0)
        2 = brine sand (age>0, ng>0, no closure)
        3 = oil sand  (age>0, ng>0, oil-only closure)
        4 = gas sand  (age>0, ng>0, gas-only closure)

    Class 1 is reserved but never emitted.
    """
    valid = integer_age > 0
    is_sand = net_to_gross > 0.0
    brine = valid & is_sand & (oil == 0.0) & (gas == 0.0)
    oil_only = valid & is_sand & (oil == 1.0) & (gas == 0.0)
    gas_only = valid & is_sand & (oil == 0.0) & (gas == 1.0)
    class_id = np.zeros_like(integer_age, dtype=np.int8)
    class_id[brine] = 2
    class_id[oil_only] = 3
    class_id[gas_only] = 4
    return class_id


def _precompute_layer_indices(integer_faulted_age, net_to_gross, class_id, z_max):
    """Precompute per-layer voxel indices for the property builder.

    Returns a dict ``{z: {bucket: (i, j, k), ...}}`` for z in ``range(1, z_max)``.
    Buckets: ``layer``, ``shale``, ``brine``, ``oil``, ``gas``.

    This is a drop-in replacement for the per-layer ``np.where`` loop in
    ``build_property_models_randomised_depth_v3``.
    """
    out = {}
    for z in range(1, z_max):
        layer_mask = integer_faulted_age == z
        out[z] = {
            "layer": np.where(layer_mask),
            "shale": np.where(layer_mask & (net_to_gross >= 0.0)),
            "brine": np.where(layer_mask & (class_id == 2)),
            "oil": np.where(layer_mask & (class_id == 3)),
            "gas": np.where(layer_mask & (class_id == 4)),
        }
    return out
