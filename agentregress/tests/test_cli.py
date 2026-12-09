import json

from agentregress.cli import main


def make(tmp_path, name, version, n, seed, regression=None, strength=1.0):
    out = tmp_path / f"{name}.jsonl"
    args = ["sim", "--version", version, "--n", str(n), "--out", str(out),
            "--seed", str(seed), "--fresh"]
    if regression:
        args += ["--regression", regression, "--strength", str(strength)]
    assert main(args) == 0
    return str(out)


def test_exit_code_fail_on_real_regression(tmp_path, capsys):
    base = make(tmp_path, "b", "v1", 20, 0)
    bad = make(tmp_path, "c", "v2", 20, 1, "dropped_verification", 1.0)
    assert main(["compare", base, bad, "--no-aa"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_exit_code_pass_for_identical_agent_with_enough_data(tmp_path):
    base = make(tmp_path, "b", "v1", 60, 0)
    same = make(tmp_path, "c", "v2", 60, 1)
    assert main(["compare", base, same, "--no-aa", "--margin", "0.08"]) == 0


def test_inconclusive_exit_code_and_flag(tmp_path):
    base = make(tmp_path, "b", "v1", 3, 0)
    same = make(tmp_path, "c", "v2", 3, 1)
    assert main(["compare", base, same, "--no-aa"]) == 3
    assert main(["compare", base, same, "--no-aa", "--inconclusive-fails"]) == 1


def test_reports_are_written(tmp_path):
    base = make(tmp_path, "b", "v1", 6, 0)
    cand = make(tmp_path, "c", "v2", 6, 1, "tool_arg_bug", 1.0)
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    main(["compare", base, cand, "--markdown", str(md), "--json", str(js), "--no-aa"])
    assert "Regression check" in md.read_text()
    data = json.loads(js.read_text())
    assert data["verdict"]["verdict"] in {"PASS", "FAIL", "INCONCLUSIVE"}
    assert data["candidate"] == "v2"


def test_missing_file_is_a_usage_error_not_a_traceback(tmp_path, capsys):
    assert main(["compare", str(tmp_path / "nope.jsonl"), str(tmp_path / "x.jsonl")]) == 2
    assert "error" in capsys.readouterr().err


def test_run_with_custom_agent_and_scenarios(tmp_path):
    out = tmp_path / "r.jsonl"
    code = main(["run", "--agent", "agentregress.avionics.sim_agent:_demo_agent",
                 "--scenarios", "agentregress.avionics.scenarios:build_scenarios",
                 "--n", "2", "--out", str(out)])
    assert code == 0 and out.read_text().count("\n") == 32
