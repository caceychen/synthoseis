# New baseline (30 Dec 2026): what changed and how it was validated

Default outputs of `main.py` / the dashboard changed on 23–30 Dec 2026. Geology
and labels follow the same random draws, but seismic volumes and the vertical
axis differ from earlier runs. This page lists every change, how to reproduce
the old behaviour, and the validation that the new methods are correct.

**Regenerate training data on this version and do not mix it with data made
before 30 Dec 2026:** the vertical axis (now two-way time) and the seismic
amplitudes differ. To keep producing data that matches an old set, turn on the
`legacy_*` switches below instead.

Validation report with numbers: [validation/report.md](validation/report.md).
Re-run it after any change to the seismic code:

```bash
TMPDIR=/scratch/$USER/tmp python scripts/validate_baseline.py \
    --reference 7b3e098d --out /scratch/$USER/validation
```

## Changes to default outputs

| # | Change | Why | Affects | Old behaviour |
| --- | --- | --- | --- | --- |
| 1 | **Seismic in two-way time** (`datagenerator/depth_to_time.py`) | The model is built in depth (`digi` m per sample) but was filtered and labelled as if each sample were `digi` ms: frequencies, tuning and event times were not physical | every seismic volume and label: all are on a TWT axis with `digi` ms samples | `legacy_depth_as_time` |
| 2 | Exact Zoeppritz (Aki & Richards) | legacy form had a wrong denominator term (23 Dec, [zoeppritz-fix.md](zoeppritz-fix.md)) | seismic | `zoeppritz_form: "legacy"` |
| 3 | Noise angle weights in radians | degrees were passed to `cos`/`sin` | noisy seismic | `legacy_noise_angle_weights` |
| 4 | Noise level measured below the seabed | the old window included the seabed reflection, which inflated the noise (1.2–3.6 dB in the models tested; model dependent) | noisy seismic, gathers | `legacy_noise_seabed` |
| 5 | Seawater `Vs = 0` with liquid–solid Zoeppritz | water has no shear strength; the old 1000 m/s changed the seabed AVO | seabed reflection | `legacy_water_shear` |
| 6 | Post-critical phase kept | the kernel kept only the real part of complex coefficients (salt, hard interfaces at far angles) | those interfaces | `legacy_postcritical_real_part` |
| 7 | Linear normalisation | histogram equalisation is nonlinear and changed amplitude ratios (AVO) | `*_normalized`, augmented, RMO, AVA "final" labels | `legacy_histogram_normalization` |
| 8 | Partial-voxel lithology counted once | the first contribution to a voxel was added twice | `faulted_lithology` at layer boundaries | `legacy_partial_voxel_lithology` |
| 9 | Augmentation seabed in samples | it was divided by `digi` again (23 Dec, other session) | augmented volumes | `legacy_augmentation_seabed` |
| 10 | Stack files hold their labelled angle with QC volumes | channels were taken by position, so "7/15/24°" held 0/7/15° | stacks, full stacks, RMO | none (use an older commit) |
| 11 | Backus mixing uses vertical moduli | was 18 % low; not used by default | only `mixing_method="backus"` | none |
| 12 | Cumsum filter capped below Nyquist | crashed for `digi` ≥ 5 ms | only `digi` ≥ 5 | none |

All `legacy_*` switches are config keys (also in the dashboard, *Extra outputs
and advanced settings*). All of them on, plus `zoeppritz_form: "legacy"`,
reproduces the reference code byte for byte (validation check 1).

## How each method was validated

| Method | Independent check |
| --- | --- |
| Reproducibility | all legacy switches on: 34 of 34 arrays byte-identical to the reference code `7b3e098d` (same seed, QC volumes off, because the reference mislabelled QC-on stacks) |
| Depth-to-time | seabed TWT equals `2 z / 1500 m/s` to 6e-5 samples; labels and properties use the same resampling (their agreement is unchanged: 1.22 % vs 1.22 %); offsets scale with the water velocity (2.16 vs 1.61 × 2000/1500 = 2.14); the stack spectrum peaks inside the band-pass in Hz; the figure shows the expected water thickening, salt shortening and sub-salt pull-up |
| Liquid–solid Zoeppritz | equals `bruges.zoeppritz_rpp` with near-zero upper Vs at 0–60° (including the complex post-critical value), equals the acoustic formula for liquid over liquid, 0 for water over water (`tests/test_postcritical_phase.py`); seabed reflection in a full model equals the impedance formula to 1.4 % |
| Post-critical phase | the folded trace equals frequency-domain synthesis (`R` applied to the positive frequencies of a band-limited spike) for phases 0–270° (`tests/test_postcritical_phase.py`); the sign follows from the kernel's square-root branch, which makes evanescent waves decay for the `e^{+iωt}` convention; the complex coefficient equals bruges |
| Noise level | the measured S/N change equals the change predicted from the reflectivity in the old and new windows (1.20 vs 1.20 dB) |
| Angle labels | each file equals the band-pass of the raw reflectivity at its labelled angle (misfit 5e-8; other angles ≥ 1e-1) |
| Normalisation | angle-to-angle amplitude ratios unchanged to 6e-8 (`tests/test_normalise_stacks.py`) |
| Gathers | the gather trace at each stack angle correlates 1.000000 with that stack |
| Lithology, Backus | `tests/test_layer_fill_vectorisation.py`, `tests/test_backus_mixing.py` (textbook C33/C44 values) |

## Limits you should know

- **Time window vs model depth.** The time cube keeps the depth cube's sample
  count with `digi` ms per sample. Where the average velocity exceeds
  2000 m/s the model ends before the window does: those deepest samples hold
  no geology (zero reflectivity, labels of the deepest cell, noise only).
  `seismic/model_bottom_twt_ms.zarr` gives the base per trace; in the
  validation model it was 2002–2288 ms in a 2440 ms window (up to 18 % empty).
  Crop at `model_bottom_twt_ms.min()` for training, or make the depth model
  deeper.
- **Interface timing.** An interface between two samples is split linearly
  between them (the Rust engine also offers a sinc kernel); labels use the
  nearest cell.
- **Seabed label offset (pre-existing).** In the depth model, the lithology
  label's first sediment cell is about 1–2 cells below where the properties
  change (1.2 % of water-labelled samples have sediment velocities). The
  conversion preserves this; it was not changed.
- **Horizon maps** in `horizons/depth_maps.zarr` stay in depth samples;
  `horizons/twt_maps.zarr` holds the same horizons in TWT samples.
- The dashboard's geometry preview shows the depth model (axis now labelled
  depth); the run converts it to time.
