import json

import pytest

from agentboard import loader


def row(sid, details=None, error=None, **extra):
    return {"scenario_id": sid, "details": details or {},
            "trace": {"calls": [], "raw_final": "", "error": error}, **extra}


def test_wilson_matches_known_values():
    lo, hi = loader.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)


def test_wilson_edges_stay_inside_unit_interval():
    assert loader.wilson(0, 10)[0] == 0.0
    assert loader.wilson(10, 10)[1] == pytest.approx(1.0)
    assert loader.wilson(0, 0) == (0.0, 1.0)


def test_status_rules():
    assert loader.trial_status(row("a")) == "pass"
    assert loader.trial_status(row("a", {"max_steps:10": "13 > 10"})) == "fail"
    assert loader.trial_status(row("a", {"x": "y"}, error="timeout")) == "error"
    assert loader.trial_status(row("a", {"x": "y"}, passed=True)) == "pass"


def test_load_run_skips_bad_lines(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(row("a")) + "\nnot json\n\n" + json.dumps({"no": "id"}) + "\n")
    rows, skipped = loader.load_run(p)
    assert len(rows) == 1 and skipped == 2


def test_summarise_counts_and_orders_worst_first():
    rows = [row("good"), row("good"), row("bad", {"c1": "m"}), row("bad", {"c1": "m", "c2": "m"}),
            row("bad", error="boom")]
    s = loader.summarise(rows)
    assert (s["trials"], s["pass"], s["fail"], s["error"]) == (5, 2, 2, 1)
    assert [x["scenario_id"] for x in s["scenarios"]] == ["bad", "good"]
    assert s["check_failures"][0] == {"check": "c1", "count": 2}


def test_trial_list_filters():
    rows = [row("a"), row("b", {"c": "m"}), row("b")]
    assert [t["index"] for t in loader.trial_list(rows, scenario="b")] == [1, 2]
    assert [t["index"] for t in loader.trial_list(rows, status="fail")] == [1]


def test_compare_flags_clear_drop_and_leaves_small_samples_unclear():
    a = [row("s") for _ in range(30)]
    b = [row("s", {"c": "m"}) for _ in range(30)]
    assert loader.compare(a, b)["scenarios"][0]["verdict"] == "lower"
    small_a, small_b = [row("s"), row("s")], [row("s", {"c": "m"}), row("s")]
    assert loader.compare(small_a, small_b)["scenarios"][0]["verdict"] == "unclear"


def test_compare_marks_scenarios_present_in_only_one_run():
    out = loader.compare([row("only_a")], [row("only_b")])
    assert {s["verdict"] for s in out["scenarios"]} == {"only_one"}
