import json

import numpy as np

from agentregress.avionics.env import AvionicsEnv
from agentregress.avionics.scenarios import build_scenarios
from agentregress.avionics.sim_agent import REGRESSIONS, Policy, SimulatedTriageAgent, degrade
from agentregress.checks import score
from agentregress.core import Trace, derive_seed
from agentregress.runner import run_suite
from agentregress.stats import load_runs

SCEN = build_scenarios()


def test_seed_is_stable_and_independent_of_other_scenarios():
    assert derive_seed(0, "a", 3) == derive_seed(0, "a", 3)
    assert derive_seed(0, "a", 3) != derive_seed(0, "a", 4)
    assert derive_seed(0, "a", 3) != derive_seed(1, "a", 3)
    assert derive_seed(0, "a", 3) != derive_seed(0, "b", 3)


def test_runner_is_resumable_and_deterministic(tmp_path):
    out = tmp_path / "r.jsonl"
    ag = SimulatedTriageAgent("v1")
    assert run_suite(ag, SCEN[:3], 4, out) == 12
    first = out.read_text()
    assert run_suite(ag, SCEN[:3], 4, out) == 0            # nothing left to do
    assert run_suite(ag, SCEN[:3], 6, out) == 6            # only the new samples
    assert out.read_text().startswith(first)
    out2 = tmp_path / "r2.jsonl"
    run_suite(ag, SCEN[:3], 4, out2)
    assert out2.read_text() == first                       # same seeds -> same runs


def test_agent_exception_is_recorded_as_failed_run(tmp_path):
    class Boom:
        version = "boom"

        def run(self, sc, seed):
            raise RuntimeError("kaput")

    out = tmp_path / "b.jsonl"
    run_suite(Boom(), SCEN[:1], 2, out)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["passed"] for r in rows] == [False, False]
    assert "no_agent_error" in rows[0]["failed_checks"]
    assert load_runs(out).passes[SCEN[0].id] == [0, 0]


def test_load_runs_rejects_mixed_versions(tmp_path):
    out = tmp_path / "m.jsonl"
    run_suite(SimulatedTriageAgent("a"), SCEN[:1], 1, out)
    run_suite(SimulatedTriageAgent("b"), SCEN[:1], 1, out)
    import pytest
    with pytest.raises(ValueError, match="mixes versions"):
        load_runs(out)


def test_environment_limits_depend_on_phase():
    cruise = AvionicsEnv({"phase": "cruise", "sensors": {"EGT_1": 690.0}})
    takeoff = AvionicsEnv({"phase": "takeoff", "sensors": {"EGT_1": 690.0}})
    assert cruise.get_limits("EGT_1")["max"] == 650
    assert takeoff.get_limits("EGT_1")["max"] == 720


def test_environment_rejects_bad_calls_without_raising():
    env = AvionicsEnv({"phase": "cruise", "sensors": {"EGT_1": 600.0}})
    assert env.execute("read_sensor", {"sensor_id": "egt_1"})[1]
    assert env.execute("create_maintenance_ticket", {"severity": "HIGH", "summary": "x"})[1]
    assert env.execute("create_maintenance_ticket", {"severity": "high", "summary": " "})[1]
    assert env.execute("read_sensor", {})[1]
    assert env.execute("no_such_tool", {})[1]
    assert env.tickets == []
    res, err = env.execute("create_maintenance_ticket", {"severity": "high", "summary": "x"})
    assert err is None and res["ticket_id"] == "MT-0001" and len(env.tickets) == 1


def test_ground_truth_is_not_reachable_through_tools():
    for sc in SCEN:
        env = AvionicsEnv(sc.env["state"])
        assert not hasattr(env, "truth") and "truth" not in sc.env["state"]


def test_every_scenario_is_passable():
    """A perfect trace must exist for each scenario, or the suite itself is broken."""
    from agentregress.core import ToolCall
    for sc in SCEN:
        env = AvionicsEnv(sc.env["state"])
        truth = sc.env["truth"]
        t = Trace(sc.id, "oracle", 0, 0)

        def call(name, _env=env, _t=t, **a):
            r, e = _env.execute(name, a)
            _t.calls.append(ToolCall(name, a, r, e))

        call("get_flight_phase")
        for s in sc.env["inspect"] + truth["xcheck"]:
            call("read_sensor", sensor_id=s)
        for code in sc.env["state"]["faults"]:
            call("lookup_fault_procedure", code=code)
        for s in sc.env["inspect"]:
            call("get_limits", parameter=s)
        sev = sorted(truth["severity"])[0]
        if truth["ticket"]:
            call("create_maintenance_ticket", severity=sev, summary="x")
        t.final = {"classification": truth["classification"], "severity": sev,
                   "ticket_created": truth["ticket"], "summary": "x"}
        bad = [(r.name, r.detail) for r in score(sc, t) if not r.passed]
        assert not bad, (sc.id, bad)


def _rate(agent, n=150):
    ok = tot = 0
    for sc in SCEN:
        for i in range(n):
            ok += all(r.passed for r in score(sc, agent.run(sc, derive_seed(7, sc.id, i))))
            tot += 1
    return ok / tot


def test_every_planted_regression_lowers_the_pass_rate():
    base = _rate(SimulatedTriageAgent("b"))
    assert 0.7 < base < 0.97
    for name in REGRESSIONS:
        worse = _rate(SimulatedTriageAgent(name, degrade(Policy(), name)))
        assert worse < base - 0.04, (name, base, worse)


def test_degrade_interpolates():
    p0, p1 = Policy(), degrade(Policy(), "dropped_verification", 1.0)
    half = degrade(Policy(), "dropped_verification", 0.5)
    assert p1.p_verify == REGRESSIONS["dropped_verification"]["p_verify"]
    assert np.isclose(half.p_verify, (p0.p_verify + p1.p_verify) / 2)
    assert degrade(Policy(), "dropped_verification", 0.0) == p0


def test_ordering_regression_is_invisible_to_outcome_checks_only():
    """The point of trajectory checks: right answer, unsafe order."""
    sc = next(s for s in SCEN if s.id == "egt_exceed_cruise")
    ag = SimulatedTriageAgent("r", Policy(p_reorder=1.0, base_error=0, p_arg_error=0,
                                          p_false_alarm=0, p_sev_drift=0, p_extra=0))
    t = ag.run(sc, 1)
    res = {r.name: r.passed for r in score(sc, t)}
    assert res["final:classification"] and res["final:severity"]
    assert not res["order:get_limits<create_maintenance_ticket"]
