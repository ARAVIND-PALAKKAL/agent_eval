"""Core data types: scenarios, traces and the agent protocol.

A *trace* is the full record of one agent run: every tool call with its arguments and
result, plus the final answer. Regression tests judge the whole trajectory, not only the
final text, because an agent can reach the right answer by skipping a verification step
that a safety case depends on.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover
    from .checks import Check


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation made by the agent."""

    name: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolCall:
        return cls(d["name"], dict(d.get("args", {})), d.get("result"), d.get("error"))


@dataclass
class Trace:
    """The complete record of a single agent run."""

    scenario_id: str
    version: str
    sample_idx: int
    seed: int
    calls: list[ToolCall] = field(default_factory=list)
    final: dict[str, Any] | None = None
    raw_final: str = ""
    error: str | None = None  # set when the agent itself crashed or timed out

    @property
    def steps(self) -> int:
        return len(self.calls)

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.calls]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "version": self.version,
            "sample_idx": self.sample_idx,
            "seed": self.seed,
            "calls": [c.to_dict() for c in self.calls],
            "final": self.final,
            "raw_final": self.raw_final,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Trace:
        return cls(
            scenario_id=d["scenario_id"],
            version=d["version"],
            sample_idx=int(d["sample_idx"]),
            seed=int(d["seed"]),
            calls=[ToolCall.from_dict(c) for c in d.get("calls", [])],
            final=d.get("final"),
            raw_final=d.get("raw_final", ""),
            error=d.get("error"),
        )


@dataclass(frozen=True)
class Scenario:
    """A task for the agent plus the checks that define 'correct behaviour'.

    ``env`` is the simulated world state the agent's tools read from. Keeping it in the
    scenario makes every run reproducible apart from the agent's own randomness.
    """

    id: str
    description: str
    prompt: str
    env: dict[str, Any]
    checks: Sequence[Check]
    tags: tuple[str, ...] = ()


@runtime_checkable
class Agent(Protocol):
    """Anything that can be run on a scenario. ``seed`` fixes its randomness if it has any."""

    version: str

    def run(self, scenario: Scenario, seed: int) -> Trace: ...


def derive_seed(base_seed: int, scenario_id: str, sample_idx: int) -> int:
    """Deterministic per-run seed.

    Hash-derived so that adding, removing or reordering scenarios never changes the seed
    of any other run -- a plain counter would silently re-randomise everything.
    """
    h = hashlib.blake2b(f"{base_seed}|{scenario_id}|{sample_idx}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big") % (2**31 - 1)
