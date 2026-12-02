"""main.py command line: the legacy -t/-c/-n/-r/-s path is unchanged and the
recipe arguments only act when --recipe is given."""
import os
import pathlib
import subprocess
import sys

import pytest

import main

REPO = pathlib.Path(__file__).resolve().parent.parent
MINI = REPO / "tests" / "fixtures" / "recipes" / "mini_example.yaml"

# Golden (layershiftsamples, RPshiftsamples) per seed. Captured by running the
# unmodified legacy ``if __name__ == "__main__"`` loop of main.py at 39afd999
# (fix/small-cube-numpy2-vectorise, before main() / default_rpm_factors()
# existed) with only build_model stubbed out, in a throwaway worktree; the
# current code was then checked to give the same values.
_GOLDEN_SHIFTS = {
    0: (84, 9),
    1: (78, 17),
    5: (95, 14),
    7: (83, 16),
    42: (93, 11),
    2**40: (71, 12),
}
# Key order of the legacy factor dict (also captured from 39afd999).
_FACTOR_KEYS = [
    "layershiftsamples", "RPshiftsamples", "shalerho_factor", "shalevp_factor",
    "shalevs_factor", "sandrho_factor", "sandvp_factor", "sandvs_factor",
    "nearfactor", "midfactor", "farfactor",
]


def _golden_factors(seed):
    layer, rp = _GOLDEN_SHIFTS[seed]
    factors = dict.fromkeys(_FACTOR_KEYS, 1.0)
    factors.update(layershiftsamples=layer, RPshiftsamples=rp)
    return factors


def _expected_calls(config_file, num_runs, run_id, test_mode, seed):
    """build_model calls the legacy loop made (from the golden values)."""
    return [((config_file, run_id, test_mode), {"rpm_factors": _golden_factors(seed), "seed": seed})
            for _ in range(num_runs)]


@pytest.fixture
def recorded(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "build_model", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(main, "setup_logging", lambda: None)
    return calls


@pytest.mark.parametrize("argv, expected", [
    (["-c", "cfg.json", "-s", "5"], ("cfg.json", 1, None, None, 5)),
    (["-c", "cfg.json", "-s", "5", "-n", "3", "-r", "run7", "-t", "50"], ("cfg.json", 3, "run7", 50, 5)),
    (["--config_file", "c.json", "--seed", "0", "--num_runs", "2", "--run_id", "x", "--test_mode", "40"],
     ("c.json", 2, "x", 40, 0)),
])
def test_legacy_path_calls_build_model_exactly_as_before(recorded, argv, expected):
    assert main.main(argv) == 0
    assert recorded == _expected_calls(*expected)
    assert all(list(k["rpm_factors"]) == _FACTOR_KEYS for _, k in recorded)


def test_legacy_path_without_seed_draws_fresh_factors(recorded):
    main.main(["-c", "cfg.json", "-n", "2"])
    assert len(recorded) == 2
    for args, kwargs in recorded:
        assert args == ("cfg.json", None, None) and kwargs["seed"] is None
        f = kwargs["rpm_factors"]
        assert 35 <= f["layershiftsamples"] <= 125 and 5 <= f["RPshiftsamples"] <= 20
        assert list(f) == _FACTOR_KEYS


def test_legacy_path_prints_only_legacy_args(recorded, capsys):
    main.main(["-c", "cfg.json", "-s", "1"])
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "Input arguments used:"
    printed = [line.strip() for line in out.splitlines()[1:6]]
    assert printed == ["* test_mode: None", "* config_file: cfg.json", "* num_runs: 1",
                       "* run_id: None", "* seed: 1"]
    assert "recipe" not in out and "preview_only" not in out


@pytest.mark.parametrize("seed", sorted(_GOLDEN_SHIFTS))
def test_default_rpm_factors_matches_legacy_golden(seed):
    factors = main.default_rpm_factors(seed)
    assert factors == _golden_factors(seed)
    assert list(factors) == _FACTOR_KEYS


@pytest.mark.parametrize("argv, dest, value", [
    # ``--r`` was the unique prefix of ``--run_id`` before ``--recipe`` existed;
    # it is now an explicit alias so it is not ambiguous.
    (["--r", "X"], "run_id", "X"),
    (["--r=X"], "run_id", "X"),
    (["-r", "X"], "run_id", "X"),
    (["--ru", "X"], "run_id", "X"),
    (["--run_id=X"], "run_id", "X"),
    (["--re", "r.yaml"], "recipe", "r.yaml"),
    (["--rec", "r.yaml"], "recipe", "r.yaml"),
    (["--conf", "c.json"], "config_file", "c.json"),
    (["--seed", "3"], "seed", 3),
    (["--se", "3"], "seed", 3),
])
def test_option_prefixes_resolve(argv, dest, value):
    args = main.build_arg_parser().parse_args(argv)
    assert getattr(args, dest) == value
    others = {"run_id": None, "recipe": None, "config_file": None, "seed": None}
    others.pop(dest)
    assert all(getattr(args, k) == v for k, v in others.items())


def test_run_id_alias_does_not_change_dest_or_printout(recorded, capsys):
    main.main(["-c", "cfg.json", "--r", "abc", "-s", "1"])
    assert recorded[0][0] == ("cfg.json", "abc", None)
    out = capsys.readouterr().out
    assert "* run_id: abc" in out and "* r:" not in out


@pytest.mark.parametrize("argv, message", [
    ([], "the following arguments are required: -c/--config_file"),
    (["-s", "3"], "the following arguments are required: -c/--config_file"),
    (["-c", "a.json", "--preview_only"], "--preview_only and --yes need --recipe"),
    (["-c", "a.json", "--yes"], "--preview_only and --yes need --recipe"),
    (["-c", "a.json", "--recipe", "r.yaml"], "--recipe and -c/--config_file cannot be combined"),
    (["-c", "a.json", "-n", "x"], "invalid int value"),
])
def test_argument_errors_exit_2(recorded, capsys, argv, message):
    with pytest.raises(SystemExit) as exc:
        main.main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert recorded == []


def test_recipe_preview_only_builds_nothing(recorded, capsys):
    assert main.main(["--recipe", str(MINI), "--preview_only"]) == 0
    assert recorded == []
    out = capsys.readouterr().out
    assert "* recipe:" in out and "synthoseis recipe: (reference RPM: example)" in out


def test_recipe_run_uses_resolved_config_seed_and_legacy_factors(monkeypatch):
    import json
    from datagenerator.recipe import load_recipe, resolve

    recorded, seen_cfg = [], []

    def capture(*a, **k):
        seen_cfg.append(json.loads(pathlib.Path(a[0]).read_text()))
        recorded.append((a, k))

    monkeypatch.setattr(main, "build_model", capture)
    monkeypatch.setattr(main, "setup_logging", lambda: None)
    assert main.main(["--recipe", str(MINI), "--yes", "-n", "2", "-r", "rid"]) == 0
    assert len(recorded) == 2
    expected = _expected_calls(None, 2, "rid", None, 7)
    for (args, kwargs), (exp_args, exp_kwargs) in zip(recorded, expected):
        assert args[1:] == exp_args[1:] and kwargs == exp_kwargs
    assert seen_cfg[0] == resolve(load_recipe(MINI)).config


def test_recipe_package_not_imported_on_legacy_path():
    code = (
        "import sys, main; main.build_model = lambda *a, **k: None; "
        "main.setup_logging = lambda: None; main.main(['-c', 'x.json']); "
        "print('RECIPE_LOADED', 'datagenerator.recipe' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "RECIPE_LOADED False" in out.stdout


def test_cli_subprocess_missing_config_and_preview():
    env = dict(os.environ)
    out = subprocess.run([sys.executable, "main.py"], cwd=REPO, capture_output=True, text=True, timeout=300, env=env)
    assert out.returncode == 2
    assert "the following arguments are required: -c/--config_file" in out.stderr
    out = subprocess.run([sys.executable, "main.py", "--recipe", "recipes/small_example.yaml", "--preview_only"],
                         cwd=REPO, capture_output=True, text=True, timeout=300, env=env)
    assert out.returncode == 0, out.stderr
    assert "Angle plan   : 3 angles, 9 deg -> 27 deg" in out.stdout
    assert "Cube shape   : 100 x 100 x 600" in out.stdout
