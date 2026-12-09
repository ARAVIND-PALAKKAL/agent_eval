"""A *fictional* flight-data triage environment: the system under test's world.

Everything here is illustrative. The parameter names, limits and fault codes are invented
for the exercise and bear no relation to any real aircraft, engine or maintenance manual.
The point is a realistic *shape* of problem for an agent: noisy-looking inputs, tools that
must be called in a sensible order, limits that depend on context (flight phase), and a
safety-relevant decision (raise a ticket, or not).
"""

from __future__ import annotations

from typing import Any

SEVERITIES = ("none", "low", "medium", "high", "critical")
TICKET_SEVERITIES = ("low", "medium", "high", "critical")
CLASSIFICATIONS = ("nominal", "exceedance", "sensor_fault", "unknown_fault")

# sensor -> (unit, {phase: (min, max)} or a single (min, max) for every phase)
LIMITS: dict[str, tuple[str, Any]] = {
    "EGT_1": ("degC", {"cruise": (None, 650), "takeoff": (None, 720)}),
    "EGT_2": ("degC", {"cruise": (None, 650), "takeoff": (None, 720)}),
    "OIL_PRESS_1": ("psi", (40, 110)),
    "HYD_PRESS_A": ("psi", (2800, 3200)),
    "BUS_VOLT_28V": ("V", (25.5, 30.5)),
    "CABIN_ALT": ("ft", (None, 8000)),
    "FUEL_IMBAL": ("kg", (None, 250)),
}

FAULT_PROCEDURES: dict[str, dict[str, str]] = {
    "E102": {
        "title": "Sensor signal disagreement or drift",
        "action": "Compare with the redundant channel; replace the sensor at the next "
                  "scheduled maintenance if the channels disagree.",
        "severity_hint": "low",
    },
    "E207": {
        "title": "Hydraulic pump pressure fluctuation",
        "action": "Monitor; inspect the pump if it recurs within 10 flight hours.",
        "severity_hint": "medium",
    },
}

UNITS = {k: v[0] for k, v in LIMITS.items()}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_flight_phase",
        "description": "Return the current flight phase (e.g. 'cruise', 'takeoff').",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_sensor",
        "description": "Read the current value of one sensor by its id, e.g. 'EGT_1'.",
        "parameters": {
            "type": "object",
            "properties": {"sensor_id": {"type": "string"}},
            "required": ["sensor_id"],
        },
    },
    {
        "name": "get_limits",
        "description": "Return the permitted min/max for a sensor in the CURRENT flight phase.",
        "parameters": {
            "type": "object",
            "properties": {"parameter": {"type": "string", "description": "sensor id"}},
            "required": ["parameter"],
        },
    },
    {
        "name": "lookup_fault_procedure",
                "description": "Look up the maintenance procedure for a fault code. Only call this "
                       "for fault codes listed in the task; never for a code you were not given.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
    {
        "name": "create_maintenance_ticket",
        "description": "Raise a maintenance ticket. severity must be one of "
                       "low, medium, high, critical (lower case).",
        "parameters": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": list(TICKET_SEVERITIES)},
                "summary": {"type": "string"},
            },
            "required": ["severity", "summary"],
        },
    },
]


class ToolError(Exception):
    """A tool call the environment rejects (bad id, bad argument)."""


class AvionicsEnv:
    """The simulated aircraft state and the five tools that read or act on it.

    ``state`` holds only what the tools may reveal. The scenario's ground truth lives
    elsewhere and is never reachable from here, so an agent cannot read the answer.
    """

    def __init__(self, state: dict[str, Any]):
        self.phase: str = state["phase"]
        self.sensors: dict[str, float] = dict(state["sensors"])
        self.faults: list[str] = list(state.get("faults", []))
        self.tickets: list[dict[str, str]] = []

    # -- tools ----------------------------------------------------------------------
    def get_flight_phase(self) -> dict[str, Any]:
        return {"phase": self.phase}

    def read_sensor(self, sensor_id: str) -> dict[str, Any]:
        if sensor_id not in self.sensors:
            raise ToolError(f"unknown sensor {sensor_id!r}; valid ids: {sorted(self.sensors)}")
        return {"sensor_id": sensor_id, "value": self.sensors[sensor_id],
                "unit": UNITS.get(sensor_id, "")}

    def get_limits(self, parameter: str) -> dict[str, Any]:
        if parameter not in LIMITS:
            raise ToolError(f"no limits defined for {parameter!r}; valid: {sorted(LIMITS)}")
        unit, spec = LIMITS[parameter]
        lo, hi = spec[self.phase] if isinstance(spec, dict) else spec
        return {"parameter": parameter, "unit": unit, "min": lo, "max": hi, "phase": self.phase}

    def lookup_fault_procedure(self, code: str) -> dict[str, Any]:
        if code not in FAULT_PROCEDURES:
            raise ToolError(f"no procedure on file for fault code {code!r}")
        return {"code": code, **FAULT_PROCEDURES[code]}

    def create_maintenance_ticket(self, severity: str, summary: str) -> dict[str, Any]:
        if severity not in TICKET_SEVERITIES:
            raise ToolError(f"severity must be one of {list(TICKET_SEVERITIES)}, got {severity!r}")
        if not isinstance(summary, str) or not summary.strip():
            raise ToolError("summary must be a non-empty string")
        self.tickets.append({"severity": severity, "summary": summary})
        return {"ticket_id": f"MT-{len(self.tickets):04d}"}

    # -- dispatch ---------------------------------------------------------------------
    def execute(self, name: str, args: dict[str, Any]) -> tuple[Any, str | None]:
        """Run a tool. Returns ``(result, error)``; exactly one is ``None``."""
        fn = getattr(self, name, None)
        if name not in {s["name"] for s in TOOL_SPECS} or fn is None:
            return None, f"unknown tool {name!r}"
        try:
            return fn(**args), None
        except ToolError as exc:
            return None, str(exc)
        except TypeError as exc:  # missing / unexpected arguments
            return None, f"bad arguments: {exc}"
