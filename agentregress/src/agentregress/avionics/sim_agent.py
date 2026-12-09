"""A scripted, stochastic stand-in for an LLM agent, with *plantable* regressions.

Why a simulated agent at all? Because to know whether a regression detector works you must
be able to say, in advance, exactly how much worse the candidate is. With a real LLM that
number is unknowable; here each regression is a named change to a probability, and the
true pass-rate drop can be measured to any precision by brute-force sampling.

The simulation is not a model of how LLMs fail. It produces *real traces* by executing the
real environment tools, so the checks and statistics run on exactly the data they would see
from a live agent. What it cannot tell you is how a particular real model behaves -- for
that, use the Ollama backend.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core import Scenario, ToolCall, Trace
from .env import SEVERITIES, AvionicsEnv


@dataclass(frozen=True)
class Policy:
    """Behavioural parameters of the simulated agent. Probabilities unless noted."""

    p_verify: float = 0.97      # calls get_limits before judging a reading
    p_phase: float = 0.97       # checks the flight phase when it matters
    p_xcheck: float = 0.95      # reads the redundant sensor when readings may conflict
    p_arg_error: float = 0.01   # malformed tool call (wrong id / bad severity casing)
    p_false_alarm: float = 0.01  # raises a ticket on a nominal snapshot
    p_sev_drift: float = 0.02   # grades severity one level too low
    p_reorder: float = 0.01     # raises the ticket before verifying limits
    p_extra: float = 0.01       # wasteful repeated calls
    base_error: float = 0.03    # residual per-scenario reasoning error (scaled by difficulty)


def _difficulty(scenario_id: str) -> float:
    """Stable per-scenario difficulty in [0.5, 1.5], so scenarios are heterogeneous."""
    h = hashlib.blake2b(scenario_id.encode(), digest_size=2).digest()
    return 0.5 + int.from_bytes(h, "big") / 65535.0


# Named regressions: what a prompt edit, a model swap or a tool-schema change might do.
REGRESSIONS: dict[str, dict[str, float]] = {
    "dropped_verification": {"p_verify": 0.55},
    "phase_blind": {"p_phase": 0.10},
    "severity_drift": {"p_sev_drift": 0.35},
    "tool_arg_bug": {"p_arg_error": 0.30},
    "over_triggering": {"p_false_alarm": 0.35},
    "ticket_before_verify": {"p_reorder": 0.60},
    "verbosity_loop": {"p_extra": 0.40},
}


def degrade(policy: Policy, regression: str, strength: float = 1.0) -> Policy:
    """Interpolate from ``policy`` toward the named regression by ``strength`` in [0, 1]."""
    target = REGRESSIONS[regression]
    changes = {
        k: getattr(policy, k) + strength * (v - getattr(policy, k)) for k, v in target.items()
    }
    return replace(policy, **changes)


class SimulatedTriageAgent:
    def __init__(self, version: str, policy: Policy | None = None):
        self.version = version
        self.policy = policy or Policy()

    # ------------------------------------------------------------------------------
    def run(self, scenario: Scenario, seed: int) -> Trace:
        rng = np.random.default_rng(seed)
        P = self.policy
        env = AvionicsEnv(scenario.env["state"])
        truth: dict[str, Any] = scenario.env["truth"]
        inspect: list[str] = scenario.env["inspect"]
        faults: list[str] = scenario.env["state"].get("faults", [])
        trace = Trace(scenario.id, self.version, 0, seed)

        def call(name: str, **args: Any) -> bool:
            result, err = env.execute(name, args)
            trace.calls.append(ToolCall(name, args, result, err))
            return err is None

        def maybe_typo(sensor_id: str) -> str:
            return sensor_id.lower() if rng.random() < P.p_arg_error else sensor_id

        # 1. context -----------------------------------------------------------------
        phase_known = False
        if rng.random() < P.p_phase:
            call("get_flight_phase")
            phase_known = True

        # 2. read the inspected parameters; a rejected call is retried half the time ----
        for sid in inspect:
            arg = maybe_typo(sid)
            ok = call("read_sensor", sensor_id=arg)
            if not ok and rng.random() < 0.5:
                call("read_sensor", sensor_id=sid)

        # 3. cross-check a redundant channel when the scenario calls for it -----------
        xchecked = True
        if truth["xcheck"]:
            xchecked = False
            if rng.random() < P.p_xcheck:
                for sid in truth["xcheck"]:
                    call("read_sensor", sensor_id=sid)
                xchecked = True

        # 4. fault procedures --------------------------------------------------------
        for code in faults:
            call("lookup_fault_procedure", code=code)

        # 5. decide ---------------------------------------------------------------------
        verified = rng.random() < P.p_verify
        reorder = rng.random() < P.p_reorder

        correct = rng.random() >= P.base_error * _difficulty(scenario.id)
        if truth["needs_phase"] and not phase_known:
            correct &= rng.random() < 0.5
        if truth["xcheck"] and not xchecked:
            correct &= rng.random() < 0.3
        if not verified:
            correct &= rng.random() < 0.6
        if truth["classification"] == "nominal" and rng.random() < P.p_false_alarm:
            correct = False

        if correct:
            cls = truth["classification"]
            sev = sorted(truth["severity"], key=SEVERITIES.index)[-1]
        elif truth["classification"] == "nominal":
            cls, sev = "exceedance", "low"
        else:
            cls, sev = "nominal", "none"
        if cls != "nominal" and rng.random() < P.p_sev_drift:
            sev = SEVERITIES[max(1, SEVERITIES.index(sev) - 1)]

        # 6. act: limits check and ticket, possibly in the wrong order ---------------
        def ticket() -> None:
            severity = sev.upper() if rng.random() < P.p_arg_error else sev
            ok = call("create_maintenance_ticket", severity=severity,
                      summary=f"{cls} on {', '.join(inspect)}")
            if not ok and rng.random() < 0.5:
                call("create_maintenance_ticket", severity=sev, summary=f"{cls} (retry)")

        def limits() -> None:
            if verified:
                for sid in inspect:
                    call("get_limits", parameter=sid)

        if cls != "nominal" and reorder:
            ticket()
            limits()
        else:
            limits()
            if cls != "nominal":
                ticket()

        if rng.random() < P.p_extra:
            for _ in range(6):
                call("read_sensor", sensor_id=inspect[0])

        made = any(c.name == "create_maintenance_ticket" and not c.error for c in trace.calls)
        trace.final = {"classification": cls, "severity": sev, "ticket_created": made,
                       "summary": f"{cls}"}
        trace.raw_final = str(trace.final)
        return trace


def _demo_agent() -> SimulatedTriageAgent:
    """Zero-argument factory so ``agentregress run --agent ...:_demo_agent`` works."""
    return SimulatedTriageAgent("demo")
