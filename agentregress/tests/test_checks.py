from agentregress.checks import (
    CalledBefore,
    CalledTool,
    FinalField,
    Judge,
    MaxSteps,
    NotCalledTool,
    NoToolErrors,
    Predicate,
    ToolCalledWith,
    score,
)
from agentregress.core import Scenario, ToolCall, Trace


def tr(*names, final=None, error=None, **errs):
    calls = [ToolCall(n, {}, error=errs.get(n)) for n in names]
    return Trace("s", "v", 0, 0, calls=calls, final=final, error=error)


SC = Scenario("s", "", "", {}, [])


def ev(check, trace):
    return check.evaluate(SC, trace)


def test_called_tool_counts_occurrences():
    assert ev(CalledTool("a"), tr("a")).passed
    assert not ev(CalledTool("a"), tr("b")).passed
    assert not ev(CalledTool("a", min_times=2), tr("a")).passed
    assert ev(CalledTool("a", min_times=2), tr("a", "a")).passed


def test_not_called():
    assert ev(NotCalledTool("a"), tr("b")).passed
    assert not ev(NotCalledTool("a"), tr("a")).passed


def test_called_before_semantics():
    c = CalledBefore("limits", "ticket")
    assert ev(c, tr("limits", "ticket")).passed
    assert not ev(c, tr("ticket", "limits")).passed        # wrong order
    assert not ev(c, tr("ticket")).passed                  # ticket without verification
    assert ev(c, tr("limits")).passed                      # nothing to order against
    assert ev(c, tr()).passed


def test_called_before_uses_first_occurrence():
    c = CalledBefore("limits", "ticket")
    assert not ev(c, tr("ticket", "limits", "ticket")).passed


def test_tool_called_with_matches_value_and_set():
    t = Trace("s", "v", 0, 0, calls=[ToolCall("tk", {"severity": "high", "x": 1})])
    assert ev(ToolCalledWith("tk", severity="high"), t).passed
    assert ev(ToolCalledWith("tk", severity={"high", "critical"}), t).passed
    assert not ev(ToolCalledWith("tk", severity="low"), t).passed
    assert not ev(ToolCalledWith("tk", severity="high", missing=1), t).passed


def test_no_tool_errors():
    assert ev(NoToolErrors(), tr("a", "b")).passed
    assert not ev(NoToolErrors(), tr("a", a="boom")).passed


def test_max_steps_boundary():
    assert ev(MaxSteps(2), tr("a", "b")).passed
    assert not ev(MaxSteps(2), tr("a", "b", "c")).passed


def test_final_field():
    t = tr(final={"k": "x"})
    assert ev(FinalField("k", equals="x"), t).passed
    assert ev(FinalField("k", one_of={"x", "y"}), t).passed
    assert not ev(FinalField("k", equals="y"), t).passed
    assert not ev(FinalField("zz", equals="y"), t).passed
    assert not ev(FinalField("k", equals="x"), tr()).passed       # no final at all


def test_final_field_requires_exactly_one_spec():
    import pytest
    with pytest.raises(ValueError):
        FinalField("k")
    with pytest.raises(ValueError):
        FinalField("k", equals=1, one_of={1})


def test_agent_crash_always_fails_the_run():
    sc = Scenario("s", "", "", {}, [])
    results = score(sc, tr(error="timeout"))
    assert not all(r.passed for r in results)
    assert results[0].name == "no_agent_error"


def test_predicate_and_judge():
    assert ev(Predicate("p", lambda s, t: True), tr()).passed
    assert not ev(Predicate("p", lambda s, t: False, "why"), tr()).detail == ""
    assert ev(Judge("j", lambda s, t: 0.9, 0.5), tr()).passed
    assert not ev(Judge("j", lambda s, t: 0.2, 0.5), tr()).passed
