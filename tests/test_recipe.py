"""Tests for datagenerator/recipe (schema, loader, resolver, preview, runtime estimate, cli).

Schema/resolver tests are adapted from geocrawler-datagenerator
tests/test_recipe_schema.py and tests/test_recipe_resolver.py (reference RPM
``watm`` -> ``example``), plus tests for the synthoseis-specific behaviour.
"""
import json
import pathlib
from types import SimpleNamespace

import pydantic
import pytest
import yaml

from datagenerator.recipe import Recipe, build_plan, load_recipe, resolve
from datagenerator.recipe.schema import AngleSpec, AVOMix, FluidMix, NoiseSpec
from datagenerator.recipe.runtime_estimate import estimate_runtime

REPO = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "recipes"
EXAMPLE = json.loads((REPO / "config" / "example.json").read_text())


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------

class TestAngleSpec:
    def test_explicit_form(self):
        assert AngleSpec(explicit=[5, 10, 15]).to_list() == [5, 10, 15]

    def test_count_form(self):
        assert AngleSpec(count=3, increment=4, start=5).to_list() == [5, 9, 13]

    def test_default_start(self):
        assert AngleSpec(count=2, increment=5).to_list() == [5, 10]

    def test_missing_both_raises(self):
        with pytest.raises(pydantic.ValidationError, match="explicit"):
            AngleSpec()


class TestNoiseSpec:
    def test_level_or_range_required(self):
        with pytest.raises(pydantic.ValidationError, match="level"):
            NoiseSpec()

    @pytest.mark.parametrize("bad", [7.0, [5.0, 9.0], [9.0, 7.0, 5.0], [5.0, 5.0, 5.0]])
    def test_range_must_be_low_mode_high(self, bad):
        with pytest.raises(pydantic.ValidationError, match="low, mode, high"):
            NoiseSpec(signal_to_noise_ratio_db=bad)

    def test_valid_range(self):
        assert NoiseSpec(signal_to_noise_ratio_db=[5, 5, 9]).signal_to_noise_ratio_db == [5.0, 5.0, 9.0]


class TestFluidAndAVOMix:
    def test_fluid_valid_sum_and_default(self):
        f = FluidMix(brine=0.5, oil=0.3, gas=0.2)
        assert f.brine + f.oil + f.gas == pytest.approx(1.0)
        assert (FluidMix().brine, FluidMix().oil, FluidMix().gas) == (1.0, 0.0, 0.0)

    def test_fluid_invalid_sum_raises(self):
        with pytest.raises(pydantic.ValidationError, match="sum"):
            FluidMix(brine=0.5, oil=0.3, gas=0.3)

    def test_avo(self):
        assert AVOMix(III=0.6, II=0.4).to_dict() == {"II": 0.4, "III": 0.6}
        assert AVOMix().to_dict() == {}
        with pytest.raises(pydantic.ValidationError, match="sum"):
            AVOMix(III=0.6, II=0.6)


class TestRecipe:
    def test_minimal_recipe_defaults(self):
        r = Recipe(reference_rpm="example")
        assert r.seed is None and r.cube_shape is None and r.angle_list() == []
        assert r.noise == "medium" and r.noise_db_range() == [5.0, 7.0, 9.0]
        assert r.preview_mode == "quick" and r.overrides == {}
        assert r.config_path() == "config/example.json"

    def test_unknown_rpm_raises(self):
        with pytest.raises(pydantic.ValidationError, match="Unknown reference_rpm 'watm'. Available: example"):
            Recipe(reference_rpm="watm")

    def test_unknown_key_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="Extra inputs"):
            Recipe(reference_rpm="example", seeds=3)

    @pytest.mark.parametrize("bad", [{"seed": -1}, {"cube_shape": [10, 10]}, {"cube_shape": [10, 0, 10]}])
    def test_bad_seed_or_shape(self, bad):
        with pytest.raises(pydantic.ValidationError):
            Recipe(reference_rpm="example", **bad)

    def test_angle_lists(self):
        assert Recipe(reference_rpm="example", angles=AngleSpec(count=3, increment=9, start=9)).angle_list() == [9, 18, 27]
        assert Recipe(reference_rpm="example", angles=[5, 10, 15]).angle_list() == [5, 10, 15]

    @pytest.mark.parametrize("noise, expected", [
        ("low", [10.0, 15.0, 20.0]), ("high", [2.0, 3.0, 5.0]), (None, [5.0, 7.0, 9.0]),
        ({"level": "low"}, [10.0, 15.0, 20.0]), ({"signal_to_noise_ratio_db": [1, 2, 3]}, [1.0, 2.0, 3.0]),
    ])
    def test_noise_ranges(self, noise, expected):
        assert Recipe(reference_rpm="example", noise=noise).noise_db_range() == expected


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------

def test_loader_round_trip(tmp_path):
    recipe = Recipe(
        reference_rpm="example", seed=3, cube_shape=[64, 64, 600],
        angles=AngleSpec(count=4, increment=5, start=6),
        noise=NoiseSpec(signal_to_noise_ratio_db=[4.0, 6.0, 8.0]),
        fluid_distribution=FluidMix(brine=0.5, oil=0.25, gas=0.25),
        avo_distribution=AVOMix(III=1.0), overrides={"extra_qc_plots": False},
    )
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(recipe.model_dump(exclude_none=True)))
    assert load_recipe(path) == recipe
    assert load_recipe(str(path)) == recipe


def test_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Recipe file not found"):
        load_recipe(tmp_path / "missing.yaml")
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="must be a mapping; got list"):
        load_recipe(tmp_path / "list.yaml")
    with pytest.raises(pydantic.ValidationError, match="sum to 1.0"):
        load_recipe(FIXTURES / "invalid_fluid_sum.yaml")


@pytest.mark.parametrize("name", ["small_example.yaml", "medium_example.yaml", "large_example_46angle.yaml"])
def test_shipped_recipes_load_and_resolve_without_warnings(name):
    plan = resolve(load_recipe(REPO / "recipes" / name))
    assert plan.warnings == [] or plan.warnings == [
        "Override: 'extra_qc_plots' changed from True to False"
    ]
    assert plan.seed == 42


# ---------------------------------------------------------------------------
# resolver
# ---------------------------------------------------------------------------

@pytest.fixture
def mini_plan():
    return resolve(load_recipe(FIXTURES / "mini_example.yaml"))


class TestResolve:
    def test_resolved_config_is_example_plus_recipe(self, mini_plan):
        cfg = mini_plan.config
        changed = {k for k in EXAMPLE if cfg[k] != EXAMPLE[k]}
        assert changed == {"cube_shape", "signal_to_noise_ratio_db", "extra_qc_plots", "include_salt"}
        assert set(cfg) == set(EXAMPLE)
        assert cfg["cube_shape"] == [64, 64, 600]
        assert cfg["incident_angles"] == [7, 15, 24]
        assert cfg["signal_to_noise_ratio_db"] == [6.0, 8.0, 12.0]
        assert "seed" not in cfg  # seed is passed to build_model, not via config
        assert mini_plan.seed == 7 and mini_plan.angle_list == [7, 15, 24]
        assert mini_plan.noise_db_range == [6.0, 8.0, 12.0]

    def test_reference_config_not_mutated(self, mini_plan):
        assert json.loads((REPO / "config" / "example.json").read_text()) == EXAMPLE
        mini_plan.config["cube_shape"][0] = 1
        assert resolve(load_recipe(FIXTURES / "mini_example.yaml")).config["cube_shape"][0] == 64

    def test_defaults_keep_reference_angles_and_apply_medium_noise(self):
        plan = resolve(Recipe(reference_rpm="example"))
        assert plan.config["incident_angles"] == EXAMPLE["incident_angles"]
        assert plan.config["cube_shape"] == EXAMPLE["cube_shape"]
        assert plan.config["signal_to_noise_ratio_db"] == [5.0, 7.0, 9.0]
        assert plan.seed is None and plan.warnings == [] and plan.avo_enabled is False

    def test_override_warnings(self):
        plan = resolve(load_recipe(FIXTURES / "override_collision.yaml"))
        assert plan.config["min_number_faults"] == 999 and plan.config["max_number_faults"] == 1
        assert plan.config["sand_layer_fraction"] == {"min": 0.05, "max": 0.3}  # deep merge
        w = "\n".join(plan.warnings)
        assert "'min_number_faults' changed from 1 to 999" in w
        assert "'sand_layer_fraction.max' changed from 0.25 to 0.3" in w
        assert "'max_numbr_faults' is not a key of the reference config" in w

    def test_unsupported_options_warn_and_are_not_applied(self):
        plan = resolve(load_recipe(FIXTURES / "unsupported_options.yaml"))
        assert plan.avo_enabled is False
        assert "ava_control" not in plan.config and "closure_fluid_weights" not in plan.config
        w = "\n".join(plan.warnings)
        assert "avo_distribution is ignored" in w
        assert "fluid_distribution (brine 0.7, oil 0.3, gas 0) is ignored" in w
        assert "preview_mode 'geometry' is not available" in w
        assert plan.config["signal_to_noise_ratio_db"] == [2.0, 3.0, 5.0]

    def test_override_of_recipe_managed_key_is_reported(self):
        plan = resolve(Recipe(reference_rpm="example", angles=[5, 10, 15],
                              overrides={"incident_angles": [6, 12, 18, 24]}))
        assert plan.config["incident_angles"] == plan.angle_list == [6, 12, 18, 24]
        assert any("Override of 'incident_angles'" in w for w in plan.warnings)

    @pytest.mark.parametrize("recipe, match", [
        (dict(angles=[5, 10]), "at least 3 angles"),
        (dict(overrides={"signal_to_noise_ratio_db": 7}), r"\[low, mode, high\]"),
    ])
    def test_unrunnable_config_raises(self, recipe, match):
        with pytest.raises(ValueError, match=match):
            resolve(Recipe(reference_rpm="example", **recipe))

    def test_missing_reference_config(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Reference config not found"):
            resolve(Recipe(reference_rpm="example"), repo_root=tmp_path)

    def test_plan_text_and_dict(self, mini_plan):
        text = mini_plan.to_text()
        assert "synthoseis recipe: (reference RPM: example)" in text
        assert "Seed         : 7" in text
        assert "3 angles, 7 deg -> 24 deg" in text
        assert "Cube shape   : 64 x 64 x 600" in text
        assert "Noise level  : custom  (S/N 6-12 dB)" in text
        overrides = ["Override: 'extra_qc_plots' changed from True to False",
                     "Override: 'include_salt' changed from True to False"]
        assert mini_plan.to_dict() == {
            "angle_list": [7, 15, 24], "noise_db_range": [6.0, 8.0, 12.0], "avo_enabled": False,
            "reference_rpm": "example", "seed": 7, "warnings": overrides,
        }
        assert all(f"WARNING: {w}" in text for w in overrides)
        assert "random (none given)" in resolve(Recipe(reference_rpm="example")).to_text()


# ---------------------------------------------------------------------------
# runtime estimate / preview
# ---------------------------------------------------------------------------

def _baseline(tmp_path, results, cube_shape=(10, 10, 10)):
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"cube_shape": list(cube_shape), "results": results}))
    return p


def test_estimate_scales_with_angles_and_voxels(tmp_path):
    p = _baseline(tmp_path, {"3": {"wall_time_s": 60.0, "peak_rss_gb": 2.0}, "8": {"wall_time_s": 100.0}})
    assert estimate_runtime(3, baseline_path=p) == {"wall_time_s_est": 60.0, "peak_rss_gb_est": 2.0, "stale_warning": None}
    r = estimate_runtime(6, cube_shape=(20, 10, 10), baseline_path=p)  # nearest key 8, 2x voxels
    assert r["wall_time_s_est"] == pytest.approx(100.0 * 6 / 8 * 2) and r["peak_rss_gb_est"] is None


@pytest.mark.parametrize("content, match", [(None, "not found"), ("{", "Could not read"), ("{}", "No results")])
def test_estimate_unavailable(tmp_path, content, match):
    p = tmp_path / "b.json"
    if content is not None:
        p.write_text(content)
    r = estimate_runtime(3, baseline_path=p)
    assert r["wall_time_s_est"] is None and match in r["stale_warning"]


def test_shipped_baseline_gives_an_estimate():
    r = estimate_runtime(3, cube_shape=(64, 64, 600))
    assert r["stale_warning"] is None and r["wall_time_s_est"] > 0 and r["peak_rss_gb_est"] > 0


def test_build_plan_contains_plan_and_estimate(mini_plan):
    text = build_plan(mini_plan)
    assert text.startswith(mini_plan.to_text())
    assert "Runtime estimate :" in text and "min" in text


def test_build_plan_without_baseline(mini_plan, monkeypatch):
    import datagenerator.recipe.runtime_estimate as rt

    monkeypatch.setattr(rt, "_BASELINE", pathlib.Path("/nonexistent/baseline.json"))
    assert "Runtime estimate : unavailable (Runtime baseline not found" in build_plan(mini_plan)


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

def _args(**kw):
    base = dict(recipe=str(FIXTURES / "mini_example.yaml"), preview_only=False, yes=True,
                seed=None, num_runs=1, run_id=None, test_mode=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_cli_preview_only_prints_plan_and_builds_nothing(capsys):
    from datagenerator.recipe.cli import run

    calls = []
    assert run(_args(preview_only=True, yes=False), lambda *a: calls.append(a)) == 0
    assert calls == []
    assert "synthoseis recipe: (reference RPM: example)" in capsys.readouterr().out


def test_cli_runs_resolved_config_with_recipe_seed():
    from datagenerator.recipe.cli import run

    seen = []

    def fake_run_builds(config_file, num_runs, run_id, test_mode, seed):
        seen.append((json.loads(pathlib.Path(config_file).read_text()), num_runs, run_id, test_mode, seed, config_file))

    assert run(_args(num_runs=2, run_id="abc", test_mode=50), fake_run_builds) == 0
    cfg, num_runs, run_id, test_mode, seed, path = seen[0]
    assert cfg == resolve(load_recipe(FIXTURES / "mini_example.yaml")).config
    assert (num_runs, run_id, test_mode, seed) == (2, "abc", 50, 7)
    assert not pathlib.Path(path).exists()  # temp config cleaned up


def test_cli_seed_argument_overrides_recipe_seed():
    from datagenerator.recipe.cli import run

    seeds = []
    run(_args(seed=99), lambda c, n, r, t, s: seeds.append(s))
    assert seeds == [99]


def test_cli_declined_confirmation_aborts(monkeypatch, capsys):
    from datagenerator.recipe import cli

    monkeypatch.setattr(cli, "confirm", lambda prompt, assume_yes=False: False)
    calls = []
    assert cli.run(_args(yes=False), lambda *a: calls.append(a)) == 1
    assert calls == [] and "Aborted." in capsys.readouterr().out


def test_confirm_rules(monkeypatch):
    from datagenerator.recipe import cli

    class Tty:
        def isatty(self):
            return True

    monkeypatch.delenv(cli.ASSUME_YES_ENV, raising=False)
    assert cli.confirm("go?", assume_yes=True) is True
    monkeypatch.setattr(cli.sys, "stdin", Tty())
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert cli.confirm("go?") is True
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert cli.confirm("go?") is False

    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert cli.confirm("go?") is False
    monkeypatch.setenv(cli.ASSUME_YES_ENV, "1")
    assert cli.confirm("go?") is True

    class NoTty:
        def isatty(self):
            return False

    monkeypatch.delenv(cli.ASSUME_YES_ENV)
    monkeypatch.setattr(cli.sys, "stdin", NoTty())
    assert cli.confirm("go?") is True  # batch jobs proceed (geocrawler behaviour)
