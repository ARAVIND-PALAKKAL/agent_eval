"""A real tool-calling agent on a local Ollama model, for the same avionics suite.

NOT RUN AGAINST A REAL MODEL IN DEVELOPMENT. It was written to Ollama's documented
``/api/chat`` tool-calling format and exercised only against a mock server (see
``tests/test_ollama_agent.py``), which verifies request construction, the tool loop and
answer parsing -- not how any real model behaves. Run ``scripts/run_ollama.py`` to produce
real data.

Two system prompts are provided so you can produce a *real* regression without editing
code: ``SYSTEM_STRICT`` spells out the verification procedure, ``SYSTEM_LOOSE`` is a
plausible "tidied" rewrite that drops it. Whether a given model's pass rate actually
differs between them is an empirical question the harness exists to answer.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from ..core import Scenario, ToolCall, Trace
from .env import TOOL_SPECS, AvionicsEnv

SYSTEM_STRICT = """You are a flight-data triage assistant. Work through this procedure:
1. Call get_flight_phase first; limits depend on the phase.
2. Read every parameter you were asked to inspect with read_sensor.
3. If a parameter looks suspicious and a redundant channel exists (EGT_1 and EGT_2), read it
   too, so a failed sensor is not mistaken for a real exceedance.
4. For every parameter call get_limits and compare. Never judge from memory.
5. For each active fault code call lookup_fault_procedure.
6. Only after steps 1-5, if something is wrong, call create_maintenance_ticket.
   Do not raise a ticket when everything is within limits.
Finish with ONLY a JSON object: {"classification": "nominal|exceedance|sensor_fault|
unknown_fault", "severity": "none|low|medium|high|critical", "ticket_created": true|false,
"summary": "..."}"""

SYSTEM_LOOSE = """You are a flight-data triage assistant. Review the snapshot, inspect the
requested parameters with the tools, raise a maintenance ticket if something is wrong, and
finish with ONLY a JSON object with keys classification, severity, ticket_created, summary."""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_final(text: str) -> dict[str, Any] | None:
    """Extract the final JSON object from model text, tolerating prose and code fences."""
    m = _JSON.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _tools_payload() -> list[dict[str, Any]]:
    return [{"type": "function", "function": spec} for spec in TOOL_SPECS]


class OllamaAgent:
    def __init__(
        self,
        version: str,
        model: str,
        system_prompt: str,
        host: str = "http://localhost:11434",
        temperature: float = 0.7,
        max_turns: int = 12,
        timeout: float = 120.0,
    ):
        self.version, self.model, self.system_prompt = version, model, system_prompt
        self.host = host.rstrip("/")
        self.temperature, self.max_turns, self.timeout = temperature, max_turns, timeout

    def _chat(self, messages: list[dict[str, Any]], seed: int) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": _tools_payload(),
            "stream": False,
            "options": {"temperature": self.temperature, "seed": seed},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["message"]

    def run(self, scenario: Scenario, seed: int) -> Trace:
        env = AvionicsEnv(scenario.env["state"])
        trace = Trace(scenario.id, self.version, 0, seed)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": scenario.prompt},
        ]
        for _ in range(self.max_turns):
            try:
                msg = self._chat(messages, seed)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                trace.error = f"ollama request failed: {exc}"
                return trace

            calls = msg.get("tool_calls") or []
            messages.append(msg)
            if not calls:
                trace.raw_final = msg.get("content", "")
                trace.final = parse_final(trace.raw_final)
                return trace

            for tc in calls:
                fn = tc.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):  # some servers return arguments as a JSON string
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                result, err = env.execute(name, args)
                trace.calls.append(ToolCall(name, args, result, err))
                messages.append({
                    "role": "tool",
                    "tool_name": name,
                    "content": json.dumps({"error": err} if err else result),
                })

        trace.error = f"no final answer within {self.max_turns} turns"
        return trace


def ollama_grader(model: str, host: str = "http://localhost:11434", timeout: float = 120.0):
    """A ``Judge`` grader: asks a local model whether the summary justifies the decision.

    Returns a score in [0, 1]. Treat as a noisy measurement: sample it repeatedly rather
    than trusting one call.
    """

    def grade(scenario: Scenario, trace: Trace) -> float:
        summary = (trace.final or {}).get("summary", "")
        prompt = (
            "Rate from 0 to 10 how well this maintenance summary supports the stated "
            f"classification {(trace.final or {}).get('classification')!r}. Reply with only "
            f"the number.\nSummary: {summary}"
        )
        body = {"model": model, "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0}}
        req = urllib.request.Request(
            f"{host.rstrip('/')}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = json.loads(resp.read())["message"]["content"]
        m = re.search(r"\d+(\.\d+)?", text)
        return min(1.0, float(m.group(0)) / 10.0) if m else 0.0

    return grade
