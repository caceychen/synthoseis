"""Opt-in ``fault_count_from_config`` flag (ADR 0004).

Default (flag absent/false): fault counts, modes and throws must be exactly what
the pre-flag code produced, with identical RNG consumption. Opt-in: every fault
mode draws its count from the inclusive range [min_number_faults,
max_number_faults], validated with clear errors, including max_number_faults <= 5
which used to raise in stair_case mode.
"""
from __future__ import annotations

import functools
import json
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.random import default_rng

from datagenerator.Parameters import Parameters, validate_fault_count_config

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _config(tmp_path, **overrides):
    cfg = {
        "project": "repro_test",
        "project_folder": str(tmp_path / "project"),
        "work_folder": str(tmp_path),
        "cube_shape": [50, 50, 500],
        "incident_angles": [7, 15, 24],
        "digi": 4,
        "infill_factor": 10,
        "initial_layer_stdev": [7.0, 25.0],
        "thickness_min": 2,
        "thickness_max": 12,
        "seabed_min_depth": [20, 50],
        "signal_to_noise_ratio_db": [7.5, 12.5, 17.5],
        "bandwidth_low": [3.0, 6.0],
        "bandwidth_high": [20.0, 35.0],
        "bandwidth_ord": 4,
        "dip_factor_max": 2,
        "min_number_faults": 1,
        "max_number_faults": 6,
        "pad_samples": 10,
        "max_column_height": [150.0, 150.0],
        "closure_types": ["simple"],
        "min_closure_voxels_simple": 500,
        "min_closure_voxels_faulted": 2500,
        "min_closure_voxels_onlap": 500,
        "sand_layer_thickness": 2,
        "sand_layer_fraction": {"min": 0.05, "max": 0.25},
        "extra_qc_plots": False,
        "verbose": False,
        "partial_voxels": True,
        "variable_shale_ng": False,
        "basin_floor_fans": False,
        "include_channels": False,
        "include_salt": False,
        "broadband_qc_volume": False,
        "model_qc_volumes": False,
        "model_store_in_memory": True,
        "cleanup_intermediates": False,
    }
    cfg.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return str(path)


def _real_fault_params(tmp_path, seed, **overrides):
    p = Parameters(_config(tmp_path, **overrides), test_mode=50)
    p.setup_model(seed=seed)
    return p


def _stub(seed, lo, hi, flag=None):
    """Minimal object ``Parameters._fault_settings`` can run on."""
    s = SimpleNamespace(
        rng=default_rng(seed), infill_factor=10, min_number_faults=lo, max_number_faults=hi
    )
    if flag is not None:
        s.fault_count_from_config = flag
    s._draw_fault_count = functools.partial(Parameters._draw_fault_count, s)
    return s


def _stub_seed_for_mode(fmode):
    """First stub seed whose (legacy-order) mode/clustering draws pick ``fmode``."""
    for seed in range(500):
        probe = _stub(seed, 1, 12, True)
        Parameters._fault_settings(probe)
        if probe.fmode == fmode:
            return seed
    raise AssertionError(f"no seed found for {fmode}")


def _legacy_fault_settings(self):
    """Verbatim pre-flag ``Parameters._fault_settings`` (test oracle)."""
    self.low_fault_throw = 5.0 * self.infill_factor
    self.high_fault_throw = 35.0 * self.infill_factor
    self.mode = self.rng.choice([0, 1, 2], 1)[0]
    self.clustering = self.rng.choice([0, 1, 2], 1)[0]
    if self.mode == 0:
        self.number_faults = self.rng.integers(
            self.min_number_faults, self.max_number_faults
        )
        self.fmode = "random"
    elif self.mode == 1:
        if self.clustering == 0:
            self.fmode = "self_branching"
            self.number_faults = self.rng.integers(3, 9)
            self.low_fault_throw = 5.0 * self.infill_factor
            self.high_fault_throw = 15.0 * self.infill_factor
        if self.clustering == 1:
            self.fmode = "stair_case"
            self.number_faults = self.rng.integers(5, self.max_number_faults)
        if self.clustering == 2:
            self.fmode = "relay_ramp"
            self.number_faults = self.rng.integers(3, 9)
            self.low_fault_throw = 5.0 * self.infill_factor
            self.high_fault_throw = 15.0 * self.infill_factor
    elif self.mode == 2:
        self.fmode = "horst_and_graben"
        self.number_faults = self.rng.integers(3, 7)
    self.fault_param = [
        str(self.mode) + str(self.clustering),
        self.number_faults,
        self.low_fault_throw,
        self.high_fault_throw,
    ]


# Captured from the pre-flag code (real Parameters, test_mode=50, seeds 0-11):
# [seed, mode, clustering, fmode, number_faults, low_throw, high_throw]
_GOLDEN = {
    (1, 6): [
        [0, 1, 0, "self_branching", 6, 50.0, 150.0],
        [1, 0, 1, "random", 2, 50.0, 350.0],
        [2, 2, 1, "horst_and_graben", 6, 50.0, 350.0],
        [3, 1, 2, "relay_ramp", 7, 50.0, 150.0],
        [4, 0, 1, "random", 1, 50.0, 350.0],
        [5, 1, 2, "relay_ramp", 7, 50.0, 150.0],
        [6, 1, 2, "relay_ramp", 5, 50.0, 150.0],
        [7, 2, 0, "horst_and_graben", 4, 50.0, 350.0],
        [8, 1, 2, "relay_ramp", 8, 50.0, 150.0],
        [9, 0, 0, "random", 5, 50.0, 350.0],
        [10, 1, 1, "stair_case", 5, 50.0, 350.0],
        [11, 2, 1, "horst_and_graben", 6, 50.0, 350.0],
    ],
    (2, 12): [
        [0, 1, 0, "self_branching", 6, 50.0, 150.0],
        [1, 0, 1, "random", 5, 50.0, 350.0],
        [2, 2, 1, "horst_and_graben", 6, 50.0, 350.0],
        [3, 1, 2, "relay_ramp", 7, 50.0, 150.0],
        [4, 0, 1, "random", 2, 50.0, 350.0],
        [5, 1, 2, "relay_ramp", 7, 50.0, 150.0],
        [6, 1, 2, "relay_ramp", 5, 50.0, 150.0],
        [7, 2, 0, "horst_and_graben", 4, 50.0, 350.0],
        [8, 1, 2, "relay_ramp", 8, 50.0, 150.0],
        [9, 0, 0, "random", 11, 50.0, 350.0],
        [10, 1, 1, "stair_case", 5, 50.0, 350.0],
        [11, 2, 1, "horst_and_graben", 6, 50.0, 350.0],
    ],
}


# --------------------------------------------------------------------------- #
# Default path is unchanged
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("lo,hi", sorted(_GOLDEN))
def test_default_matches_pre_flag_golden_values(tmp_path, lo, hi):
    """Real Parameters.setup_model(seed) reproduces the values captured before the flag."""
    for seed, mode, clustering, fmode, n, low_t, high_t in _GOLDEN[(lo, hi)]:
        p = _real_fault_params(
            tmp_path, seed, min_number_faults=lo, max_number_faults=hi
        )
        assert p.fault_count_from_config is False
        got = [seed, int(p.mode), int(p.clustering), p.fmode, int(p.number_faults),
               float(p.low_fault_throw), float(p.high_fault_throw)]
        assert got == [seed, mode, clustering, fmode, n, low_t, high_t]
        assert p.fault_param[1] == n


@pytest.mark.parametrize("flag", [None, False])
@pytest.mark.parametrize("lo,hi", [(1, 6), (2, 12), (0, 9), (3, 6)])
def test_default_identical_to_legacy_code_and_rng_state(lo, hi, flag):
    """New _fault_settings == verbatim old one for many seeds, incl. RNG state after."""
    for seed in range(120):
        new, old = _stub(seed, lo, hi, flag), _stub(seed, lo, hi, flag)
        # stair_case with max <= 5 raises ValueError in the legacy code; the
        # default path must keep raising it, at the same point.
        try:
            _legacy_fault_settings(old)
        except ValueError as legacy_err:
            with pytest.raises(ValueError) as new_err:
                Parameters._fault_settings(new)
            assert str(new_err.value) == str(legacy_err)
            continue
        Parameters._fault_settings(new)
        assert new.fault_param == old.fault_param
        assert new.fmode == old.fmode
        assert new.number_faults == old.number_faults
        assert new.rng.integers(10**9) == old.rng.integers(10**9)


def test_default_still_raises_for_small_max_in_stair_case_mode():
    """Legacy behaviour is preserved by default (documented bug, opt-in fixes it)."""
    stub = _stub(_stub_seed_for_mode("stair_case"), 1, 5)
    with pytest.raises(ValueError):
        Parameters._fault_settings(stub)


# --------------------------------------------------------------------------- #
# Opt-in behaviour
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("lo,hi", [(1, 1), (1, 2), (2, 3), (1, 5), (3, 5), (4, 4), (2, 12)])
def test_flag_counts_within_config_range_for_all_modes(lo, hi):
    seen_modes = set()
    seen_counts = set()
    for seed in range(300):
        stub = _stub(seed, lo, hi, True)
        try:
            Parameters._fault_settings(stub)
        except ValueError as err:
            # only stair_case / horst_and_graben need >= 2 faults
            assert hi < 2 and stub.fmode in {"stair_case", "horst_and_graben"}
            assert "needs at least 2 faults" in str(err)
            continue
        assert lo <= stub.number_faults <= hi, (seed, stub.fmode, stub.number_faults)
        assert stub.fault_param[1] == stub.number_faults
        seen_modes.add(stub.fmode)
        seen_counts.add(int(stub.number_faults))
    if hi >= 2:
        assert seen_modes == {
            "random", "self_branching", "stair_case", "relay_ramp", "horst_and_graben"
        }
    # both ends of the inclusive range are reachable
    if hi >= 2:
        assert {lo, hi} <= seen_counts


def test_flag_max_number_faults_5_or_less_no_longer_raises():
    """The reported bug: max_number_faults <= 5 raised ValueError (stair_case)."""
    for hi in (2, 3, 4, 5):
        for seed in range(200):
            stub = _stub(seed, 1, hi, True)
            Parameters._fault_settings(stub)
            assert 1 <= stub.number_faults <= hi


def test_flag_fixed_count_when_min_equals_max():
    for seed in range(60):
        stub = _stub(seed, 4, 4, True)
        Parameters._fault_settings(stub)
        assert stub.number_faults == 4


def test_flag_keeps_mode_specific_throw_ranges():
    for seed in range(60):
        stub = _stub(seed, 1, 6, True)
        Parameters._fault_settings(stub)
        if stub.fmode in {"self_branching", "relay_ramp"}:
            assert (stub.low_fault_throw, stub.high_fault_throw) == (50.0, 150.0)
        else:
            assert (stub.low_fault_throw, stub.high_fault_throw) == (50.0, 350.0)


def test_flag_real_parameters_with_small_max(tmp_path):
    for seed in range(12):
        p = _real_fault_params(
            tmp_path, seed, fault_count_from_config=True,
            min_number_faults=2, max_number_faults=4,
        )
        assert p.fault_count_from_config is True
        assert 2 <= p.number_faults <= 4
        assert p.fault_param[1] == p.number_faults


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def test_validate_accepts_good_ranges():
    validate_fault_count_config(1, 2)
    validate_fault_count_config(2, 2)
    validate_fault_count_config(2, 5)
    validate_fault_count_config(np.int64(1), np.int64(3))


@pytest.mark.parametrize(
    "lo,hi,fragment",
    [
        (5, 3, "min_number_faults must be <= max_number_faults"),
        (1, 1, "max_number_faults must be >= 2"),
        (1, 0, "max_number_faults must be >= 2"),
        (np.int64(1), np.int64(1), "max_number_faults must be >= 2"),
        (0, 3, "min_number_faults must be >= 1"),
        (-1, 3, "min_number_faults must be >= 1"),
        (1.5, 3, "min_number_faults must be an integer"),
        (1, "6", "max_number_faults must be an integer"),
        (True, 3, "min_number_faults must be an integer"),
        (None, 3, "min_number_faults must be an integer"),
    ],
)
def test_validate_rejects_bad_ranges_with_clear_message(lo, hi, fragment):
    with pytest.raises(ValueError, match=fragment):
        validate_fault_count_config(lo, hi)


def test_flag_min_greater_than_max_fails_fast_at_config_read(tmp_path):
    p = Parameters(
        _config(tmp_path, fault_count_from_config=True,
                min_number_faults=4, max_number_faults=2),
        test_mode=50,
    )
    with pytest.raises(ValueError, match="min_number_faults must be <= max_number_faults"):
        p.setup_model(seed=0)


def test_validate_max_below_two_message_names_the_modes():
    with pytest.raises(ValueError) as err:
        validate_fault_count_config(1, 1)
    msg = str(err.value)
    assert "fault_count_from_config is true" in msg and "got 1" in msg
    assert "stair_case" in msg and "horst_and_graben" in msg


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_flag_max_below_two_fails_fast_at_config_read_for_every_seed(tmp_path, seed):
    """Rejected up front, not only for seeds that happen to draw stair_case /
    horst_and_graben (the runtime check in _draw_fault_count stays as a
    second line of defence)."""
    p = Parameters(
        _config(tmp_path, fault_count_from_config=True,
                min_number_faults=1, max_number_faults=1),
        test_mode=50,
    )
    with pytest.raises(ValueError, match="max_number_faults must be >= 2"):
        p.setup_model(seed=seed)


def test_default_does_not_validate_ranges(tmp_path):
    """Legacy behaviour: no new validation unless the flag is on."""
    p = Parameters(_config(tmp_path, min_number_faults=4, max_number_faults=2), test_mode=50)
    p.parameters_json = p._read_json()
    p._read_user_params()  # must not raise
    assert p.fault_count_from_config is False


@pytest.mark.parametrize("flag", [None, False])
def test_default_accepts_max_below_two(tmp_path, flag):
    """Flag off/absent: max_number_faults=1 is read without error, as before."""
    overrides = dict(min_number_faults=1, max_number_faults=1)
    if flag is not None:
        overrides["fault_count_from_config"] = flag
    p = Parameters(_config(tmp_path, **overrides), test_mode=50)
    p.parameters_json = p._read_json()
    p._read_user_params()  # must not raise
    assert (p.min_number_faults, p.max_number_faults) == (1, 1)


@pytest.mark.parametrize("bad", ["false", "true", 1, 0, None])
def test_flag_must_be_a_real_boolean(tmp_path, bad):
    p = Parameters(_config(tmp_path, fault_count_from_config=bad), test_mode=50)
    with pytest.raises(ValueError, match="fault_count_from_config must be true or false"):
        p.setup_model(seed=0)


def test_stair_case_or_horst_with_max_one_gives_clear_error():
    """Defence in depth: config validation rejects max_number_faults < 2 with the
    flag on, but _draw_fault_count still refuses if it is ever bypassed."""
    for fmode in ("stair_case", "horst_and_graben"):
        seed = _stub_seed_for_mode(fmode)
        stub = _stub(seed, 1, 1, True)
        with pytest.raises(ValueError, match=f"fault mode '{fmode}' needs at least 2"):
            Parameters._fault_settings(stub)


# --------------------------------------------------------------------------- #
# Config files / API model
# --------------------------------------------------------------------------- #


def test_example_json_documents_flag_as_off():
    import pathlib

    example = json.loads(
        (pathlib.Path(__file__).parent.parent / "config" / "example.json").read_text()
    )
    assert example["fault_count_from_config"] is False


def test_api_model_accepts_and_validates_flag():
    from pydantic import ValidationError

    from api.config import SimulationConfig

    example = json.loads(
        (__import__("pathlib").Path(__file__).parent.parent / "config" / "example.json").read_text()
    )
    base = {k: v for k, v in example.items() if k in SimulationConfig.model_fields}
    assert SimulationConfig(**base).fault_count_from_config is False
    on = SimulationConfig(**{**base, "fault_count_from_config": True, "max_number_faults": 3})
    assert on.to_config_json()["fault_count_from_config"] is True
    with pytest.raises(ValidationError, match="min_number_faults must be >= 1"):
        SimulationConfig(**{**base, "fault_count_from_config": True, "min_number_faults": 0})


def test_api_model_rejects_max_below_two_only_with_flag():
    from pydantic import ValidationError

    from api.config import SimulationConfig

    example = json.loads(
        (__import__("pathlib").Path(__file__).parent.parent / "config" / "example.json").read_text()
    )
    base = {k: v for k, v in example.items() if k in SimulationConfig.model_fields}
    small = {**base, "min_number_faults": 1, "max_number_faults": 1}
    # flag off / absent: unchanged, accepted
    assert SimulationConfig(**small).max_number_faults == 1
    assert SimulationConfig(**{**small, "fault_count_from_config": False}).max_number_faults == 1
    with pytest.raises(ValidationError, match="max_number_faults must be >= 2"):
        SimulationConfig(**{**small, "fault_count_from_config": True})
    ok = SimulationConfig(**{**small, "fault_count_from_config": True, "max_number_faults": 2})
    assert ok.max_number_faults == 2
