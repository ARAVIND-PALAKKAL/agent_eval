"""Checks: the executable definition of "this run behaved correctly".

Two families, deliberately kept separate:

* **Trajectory checks** inspect which tools were called, in what order and with which
  arguments. They are deterministic given a trace, so any flakiness is the agent's, never
  the check's.
* **Outcome checks** inspect the structured final answer.

An optional ``Judge`` check wraps a model-based grader. It is the only non-deterministic
check, which is why it is opt-in and reported separately.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .core import Scenario, Trace


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


class Check(ABC):
    """Base class. ``name`` identifies the check in failure-pattern reports."""

    name: str

    @abstractmethod
    def evaluate(self, scenario: Scenario, trace: Trace) -> CheckResult: ...


def _ok(name: str, detail: str = "") -> CheckResult:
    return CheckResult(name, True, detail)


def _bad(name: str, detail: str) -> CheckResult:
    return CheckResult(name, False, detail)


class NoAgentError(Check):
    """Fails if the agent itself crashed or timed out."""

    name = "no_agent_error"

    def evaluate(self, scenario, trace):
        return _bad(self.name, trace.error) if trace.error else _ok(self.name)


class CalledTool(Check):
    def __init__(self, tool: str, min_times: int = 1):
        self.tool, self.min_times = tool, min_times
        self.name = f"called:{tool}"

    def evaluate(self, scenario, trace):
        n = trace.tool_names.count(self.tool)
        if n >= self.min_times:
            return _ok(self.name)
        return _bad(self.name, f"{self.tool} called {n}x, expected >= {self.min_times}")


class NotCalledTool(Check):
    def __init__(self, tool: str):
        self.tool = tool
        self.name = f"not_called:{tool}"

    def evaluate(self, scenario, trace):
        if self.tool in trace.tool_names:
            return _bad(self.name, f"{self.tool} must not be called here")
        return _ok(self.name)


class CalledBefore(Check):
    """``first`` must appear before the first ``then`` call.

    Models a safety ordering such as "verify limits before raising a ticket".
    A missing ``first`` fails; a missing ``then`` passes (nothing to order against).
    """

    def __init__(self, first: str, then: str):
        self.first, self.then = first, then
        self.name = f"order:{first}<{then}"

    def evaluate(self, scenario, trace):
        names = trace.tool_names
        if self.then not in names:
            return _ok(self.name, f"{self.then} never called")
        if self.first not in names:
            return _bad(self.name, f"{self.then} called without {self.first}")
        if names.index(self.first) < names.index(self.then):
            return _ok(self.name)
        return _bad(self.name, f"{self.then} called before {self.first}")


class ToolCalledWith(Check):
    """At least one call to ``tool`` whose args satisfy every ``key=value`` / ``key in set``."""

    def __init__(self, tool: str, **expected: Any):
        self.tool, self.expected = tool, expected
        self.name = f"called_with:{tool}:" + ",".join(f"{k}" for k in sorted(expected))

    @staticmethod
    def _match(actual: Any, want: Any) -> bool:
        if isinstance(want, (set, frozenset, list, tuple)):
            return actual in want
        return actual == want

    def evaluate(self, scenario, trace):
        for c in trace.calls:
            if c.name == self.tool and all(
                k in c.args and self._match(c.args[k], v) for k, v in self.expected.items()
            ):
                return _ok(self.name)
        return _bad(self.name, f"no {self.tool} call matched {self.expected}")


class NoToolErrors(Check):
    """The agent must not make calls the environment rejects (bad arguments, unknown ids)."""

    name = "no_tool_errors"

    def evaluate(self, scenario, trace):
        errs = [c for c in trace.calls if c.error]
        if errs:
            first = errs[0]
            msg = f"{len(errs)} failed call(s), first: {first.name}: {first.error}"
            return _bad(self.name, msg)
        return _ok(self.name)


class MaxSteps(Check):
    def __init__(self, n: int):
        self.n = n
        self.name = f"max_steps:{n}"

    def evaluate(self, scenario, trace):
        if trace.steps <= self.n:
            return _ok(self.name)
        return _bad(self.name, f"{trace.steps} tool calls > {self.n}")


class FinalField(Check):
    """A field of the structured final answer must equal ``equals`` or be in ``one_of``."""

    def __init__(self, field: str, equals: Any = None, one_of: set | frozenset | None = None):
        if (equals is None) == (one_of is None):
            raise ValueError("give exactly one of equals / one_of")
        self.field, self.equals, self.one_of = field, equals, one_of
        self.name = f"final:{field}"

    def evaluate(self, scenario, trace):
        if trace.final is None:
            return _bad(self.name, "no structured final answer")
        if self.field not in trace.final:
            return _bad(self.name, f"final answer missing '{self.field}'")
        v = trace.final[self.field]
        good = (v in self.one_of) if self.one_of is not None else (v == self.equals)
        if good:
            return _ok(self.name)
        want = self.one_of if self.one_of is not None else self.equals
        return _bad(self.name, f"{self.field}={v!r}, expected {want!r}")


class Predicate(Check):
    """Escape hatch for a custom deterministic rule."""

    def __init__(self, name: str, fn: Callable[[Scenario, Trace], bool], why: str = ""):
        self.name, self._fn, self._why = name, fn, why

    def evaluate(self, scenario, trace):
        return _ok(self.name) if self._fn(scenario, trace) else _bad(self.name, self._why)


class Judge(Check):
    """Model-based grading of the final answer.

    ``grader`` returns a score in [0, 1]; the check passes at ``>= threshold``. The grader
    is itself a noisy measurement, so judge verdicts are better treated as another sampled
    quantity (run each trace through it more than once) than as ground truth.
    """

    def __init__(
        self, name: str, grader: Callable[[Scenario, Trace], float], threshold: float = 0.5
    ):
        self.name, self._grader, self.threshold = f"judge:{name}", grader, threshold

    def evaluate(self, scenario, trace):
        score = float(self._grader(scenario, trace))
        if score >= self.threshold:
            return _ok(self.name, f"score={score:.2f}")
        return _bad(self.name, f"score={score:.2f} < {self.threshold}")


def score(scenario: Scenario, trace: Trace) -> list[CheckResult]:
    """Evaluate every check; the implicit ``NoAgentError`` check always runs first."""
    results = [NoAgentError().evaluate(scenario, trace)]
    results += [c.evaluate(scenario, trace) for c in scenario.checks]
    return results
