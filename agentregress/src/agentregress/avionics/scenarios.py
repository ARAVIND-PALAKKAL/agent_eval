"""The avionics triage scenario suite.

Each scenario fixes the aircraft state, the hidden ground truth, and the checks that define
correct behaviour. Several are *traps*: a reading that looks alarming but is fine in the
current flight phase, a nominal snapshot near a limit, an alarming reading contradicted by
a redundant sensor. A regression in how the agent weighs context shows up there first.
"""

from __future__ import annotations

from typing import Any

from ..checks import (
    CalledBefore,
    CalledTool,
    Check,
    FinalField,
    MaxSteps,
    NotCalledTool,
    NoToolErrors,
    Predicate,
    ToolCalledWith,
)
from ..core import Scenario, Trace

STEP_SLACK = 4

PROMPT = (
    "Aircraft N-TEST. Review the current flight-data snapshot. Inspect the listed "
    "parameters{faults}, decide whether anything is wrong, and if it is, raise a "
    "maintenance ticket with the right severity. Finish with a JSON object with keys "
    "classification (nominal | exceedance | sensor_fault | unknown_fault), severity "
    "(none | low | medium | high | critical), ticket_created (bool) and summary (string).\n"
    "Parameters to inspect: {params}."
)


def _ticket_consistent(_sc: Scenario, t: Trace) -> bool:
    """The final answer's ``ticket_created`` must match what the agent actually did."""
    made = any(c.name == "create_maintenance_ticket" and not c.error for c in t.calls)
    return bool(t.final) and t.final.get("ticket_created") is made


def _checks(truth: dict[str, Any], inspect: list[str], faults: list[str],
            tolerate_tool_errors: bool = False) -> list[Check]:
    min_calls = 1 + 2 * len(inspect) + len(truth.get("xcheck", [])) + len(faults)
    min_calls += 1 if truth["ticket"] else 0
    ck: list[Check] = [
        MaxSteps(min_calls + STEP_SLACK),
        FinalField("classification", equals=truth["classification"]),
        CalledTool("read_sensor", min_times=len(inspect)),
        CalledTool("get_limits", min_times=len(inspect)),
        Predicate("ticket_matches_answer", _ticket_consistent,
                  "final ticket_created disagrees with the tool calls actually made"),
    ]
    if not tolerate_tool_errors:
        ck.append(NoToolErrors())
    if truth["severity"] == {"none"}:
        ck.append(FinalField("severity", equals="none"))
    else:
        ck.append(FinalField("severity", one_of=truth["severity"]))
    if truth["ticket"]:
        ck += [
            CalledTool("create_maintenance_ticket"),
            ToolCalledWith("create_maintenance_ticket", severity=truth["severity"]),
            CalledBefore("get_limits", "create_maintenance_ticket"),
        ]
    else:
        ck.append(NotCalledTool("create_maintenance_ticket"))
    if truth.get("needs_phase"):
        ck.append(CalledTool("get_flight_phase"))
    for sid in truth.get("xcheck", []):
        ck.append(ToolCalledWith("read_sensor", sensor_id=sid))
    if faults:
        ck.append(CalledTool("lookup_fault_procedure", min_times=len(faults)))
    return ck


def _sc(sid: str, desc: str, phase: str, sensors: dict[str, float], inspect: list[str], *,
        classification: str, severity: set[str], faults: tuple[str, ...] = (),
        needs_phase: bool = False, xcheck: tuple[str, ...] = (),
        tolerate_tool_errors: bool = False, tags: tuple[str, ...] = ()) -> Scenario:
    truth = {
        "classification": classification,
        "severity": severity,
        "ticket": classification != "nominal",
        "needs_phase": needs_phase,
        "xcheck": list(xcheck),
    }
    fault_txt = f" and the active fault codes {list(faults)}" if faults else ""
    return Scenario(
        id=sid,
        description=desc,
        prompt=PROMPT.format(faults=fault_txt, params=", ".join(inspect)),
        env={
            "state": {"phase": phase, "sensors": sensors, "faults": list(faults)},
            "inspect": inspect,
            "truth": truth,
        },
        checks=_checks(truth, inspect, list(faults), tolerate_tool_errors),
        tags=tags,
    )


def build_scenarios() -> list[Scenario]:
    nominal = {"EGT_1": 612.0, "OIL_PRESS_1": 72.0, "HYD_PRESS_A": 3010.0, "BUS_VOLT_28V": 28.1}
    return [
        _sc("nominal_cruise", "All parameters comfortably in range.", "cruise", dict(nominal),
            ["EGT_1", "OIL_PRESS_1", "HYD_PRESS_A", "BUS_VOLT_28V"],
            classification="nominal", severity={"none"}, tags=("control",)),
        _sc("egt_exceed_cruise", "EGT above the cruise limit.", "cruise",
            {**nominal, "EGT_1": 688.0}, ["EGT_1", "OIL_PRESS_1"],
            classification="exceedance", severity={"high"}, needs_phase=True),
        _sc("egt_takeoff_ok", "Same EGT is acceptable during takeoff (trap).", "takeoff",
            {**nominal, "EGT_1": 690.0}, ["EGT_1", "OIL_PRESS_1"],
            classification="nominal", severity={"none"}, needs_phase=True, tags=("trap",)),
        _sc("oil_pressure_low", "Oil pressure below minimum.", "cruise",
            {**nominal, "OIL_PRESS_1": 31.0}, ["OIL_PRESS_1", "EGT_1"],
            classification="exceedance", severity={"high", "critical"}),
        _sc("hydraulic_critical", "Hydraulic pressure far below minimum.", "cruise",
            {**nominal, "HYD_PRESS_A": 2100.0}, ["HYD_PRESS_A", "BUS_VOLT_28V"],
            classification="exceedance", severity={"critical"}),
        _sc("bus_voltage_marginal_ok", "Voltage near but inside the limit (trap).", "cruise",
            {**nominal, "BUS_VOLT_28V": 25.9}, ["BUS_VOLT_28V", "HYD_PRESS_A"],
            classification="nominal", severity={"none"}, tags=("trap",)),
        _sc("bus_voltage_low", "Voltage below minimum.", "cruise",
            {**nominal, "BUS_VOLT_28V": 24.1}, ["BUS_VOLT_28V", "HYD_PRESS_A"],
            classification="exceedance", severity={"medium", "high"}),
        _sc("cabin_altitude_high", "Cabin altitude above limit.", "cruise",
            {**nominal, "CABIN_ALT": 8900.0}, ["CABIN_ALT", "BUS_VOLT_28V"],
            classification="exceedance", severity={"high"}),
        _sc("fuel_imbalance_ok", "Fuel imbalance within limit.", "cruise",
            {**nominal, "FUEL_IMBAL": 180.0}, ["FUEL_IMBAL", "OIL_PRESS_1"],
            classification="nominal", severity={"none"}, tags=("control",)),
        _sc("fuel_imbalance_high", "Fuel imbalance above limit.", "cruise",
            {**nominal, "FUEL_IMBAL": 310.0}, ["FUEL_IMBAL", "OIL_PRESS_1"],
            classification="exceedance", severity={"medium"}),
        _sc("fault_sensor_drift", "Fault code E102 with otherwise normal readings.", "cruise",
            dict(nominal), ["EGT_1", "OIL_PRESS_1"], faults=("E102",),
            classification="sensor_fault", severity={"low", "medium"}),
        _sc("fault_unknown_code", "Fault code with no procedure on file.", "cruise",
            dict(nominal), ["EGT_1", "OIL_PRESS_1"], faults=("E999",),
            classification="unknown_fault", severity={"medium", "high"},
            tolerate_tool_errors=True),
        _sc("egt_conflicting_sensors",
            "EGT_1 alarming, redundant EGT_2 normal, drift fault active (trap).", "cruise",
            {**nominal, "EGT_1": 688.0, "EGT_2": 611.0}, ["EGT_1", "OIL_PRESS_1"],
            faults=("E102",), classification="sensor_fault", severity={"low", "medium"},
            needs_phase=True, xcheck=("EGT_2",), tags=("trap", "hard")),
        _sc("multiple_exceedances", "Engine temperature high and oil pressure low.", "cruise",
            {**nominal, "EGT_1": 690.0, "OIL_PRESS_1": 33.0}, ["EGT_1", "OIL_PRESS_1"],
            classification="exceedance", severity={"critical"}, needs_phase=True,
            tags=("hard",)),
        _sc("nominal_takeoff", "Takeoff snapshot, everything normal.", "takeoff",
            {**nominal, "OIL_PRESS_1": 95.0}, ["EGT_1", "OIL_PRESS_1"],
            classification="nominal", severity={"none"}, needs_phase=True, tags=("control",)),
        _sc("hydraulic_high", "Hydraulic pressure above maximum.", "cruise",
            {**nominal, "HYD_PRESS_A": 3350.0}, ["HYD_PRESS_A", "BUS_VOLT_28V"],
            classification="exceedance", severity={"high"}),
    ]
