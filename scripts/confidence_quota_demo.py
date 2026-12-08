#!/usr/bin/env python3
"""End-to-end demonstration of confidence-classified protection quotas.

Runs two stories against the offline RackTherm service:

1. ``recovery`` -- the shipped three-phase sample scenario
   (``samples/scenario-sensor-failure.jsonl``): healthy window (revision 1),
   one inlet sensor fails with BAD readings and a long observation gap so the
   a-high estimate stays hot via thermal memory while confidence collapses
   below the policy threshold (revision 2, ``evidence_gap_hotspot``), then
   good replacement observations restore confidence (revision 3).  The revision-1
   plan is still explainable from its archived estimate basis.

2. ``shortage`` -- a tight shared channel where the separately reserved
   credible-hotspot safety quotas and evidence-gap current-protection floors
   exceed capacity.  The planner returns a structured, traceable shortage;
   the service gate keeps the failed plan away from the executor, and the
   executor's own validator rejects it as a second boundary.

Run from the repository root:

    PYTHONPATH=src python scripts/confidence_quota_demo.py
    PYTHONPATH=src python scripts/confidence_quota_demo.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from racktherm.api import RackThermService, load_json, load_jsonl  # noqa: E402
from racktherm.model import (  # noqa: E402
    Channel,
    Estimate,
    PlanStatus,
    Position,
    Region,
    Sensor,
    SensorKind,
    to_dict,
)
from racktherm.policy import AirflowPlanner, PlannerConfig  # noqa: E402
from racktherm.sensing import SensorRegistry  # noqa: E402
from racktherm.topology import AirflowEdge, AirflowGraph  # noqa: E402


def _quota_fixture():
    graph = AirflowGraph()
    graph.upsert_region(Region("a", "r1", 0, 10, 100000.0, 40.0, 28.0, 38.0, 1800.0, "fa", 0.2, 1.0))
    graph.upsert_region(Region("b", "r1", 10, 20, 100000.0, 40.0, 28.0, 38.0, 2000.0, "fb", 0.2, 1.0))
    graph.upsert_region(Region("c", "r1", 20, 30, 100000.0, 40.0, 28.0, 38.0, 1400.0, "fc", 0.2, 1.0))
    # Capacity 1.6: the mixed quota floors below demand 1.9.
    graph.upsert_channel(Channel("cold-aisle", 1.6, {"a": 1.0, "b": 1.0, "c": 0.5}))
    graph.upsert_edge(AirflowEdge("a", "b", 0.25, 5, "cold-aisle"))
    graph.upsert_edge(AirflowEdge("b", "c", 0.20, 5, "cold-aisle"))
    snapshot = graph.snapshot()
    registry = SensorRegistry([
        Sensor("ai", Position("r1", 2, "front"), SensorKind.INLET),
        Sensor("ao", Position("r1", 3, "rear"), SensorKind.OUTLET),
        Sensor("bi", Position("r1", 12, "front"), SensorKind.INLET),
        Sensor("bo", Position("r1", 13, "rear"), SensorKind.OUTLET),
        Sensor("ci", Position("r1", 22, "front"), SensorKind.INLET),
        Sensor("co", Position("r1", 23, "rear"), SensorKind.OUTLET),
    ])
    return snapshot, registry


def _mixed_estimates(snapshot) -> tuple[Estimate, ...]:
    specs = (
        ("a", 42.0, 0.90, ()),
        ("b", 42.0, 0.90, ()),
        ("c", 42.0, 0.20, ("missing-outlet", "sensor-fault")),
    )
    result = []
    for region_id, outlet, confidence, reasons in specs:
        result.append(Estimate(
            region_id, 0, 60, 25.0, outlet, (25.0 + outlet) / 2.0, 0.01,
            confidence, 2, snapshot.version, 1, reasons,
        ))
    return tuple(result)


def run_recovery_story() -> dict:
    service = RackThermService.from_documents(
        load_json(ROOT / "samples/topology.json"),
        load_json(ROOT / "samples/layout-v2.json"),
        planner_config=PlannerConfig(low_confidence=0.65, hotspot_margin_c=2.0),
        initial_airflow={
            "rack-a-low": 0.4,
            "rack-a-high": 0.5,
            "rack-b-low": 0.4,
        },
    )
    outcomes = service.ingest(load_jsonl(ROOT / "samples/scenario-sensor-failure.jsonl"))
    assert all(item["accepted"] for item in outcomes), "scenario records must all be accepted"

    first = service.run_window(start_s=0, end_s=60, now_s=60)
    failed = service.run_window(start_s=200, end_s=260, now_s=260)
    recovered = service.run_window(start_s=260, end_s=320, now_s=320)
    old_explanation = service.explain_plan(first.plan.plan_id)

    failed_high = next(e for e in failed.estimates if e.region_id == "rack-a-high")
    recovered_high = next(e for e in recovered.estimates if e.region_id == "rack-a-high")
    failed_quota = failed.plan.protection.quota_for("rack-a-high")

    invariants = {
        "three_revisions": [first.plan.estimate_revision, failed.plan.estimate_revision,
                            recovered.plan.estimate_revision] == [1, 2, 3],
        "confidence_collapsed": failed_high.confidence < 0.65,
        "classified_evidence_gap_hotspot": failed_quota.protection_class == "evidence_gap_hotspot",
        "gap_floor_not_below_current": failed_quota.reserved_airflow >= failed_quota.current_airflow - 1e-12,
        "confidence_recovered": recovered_high.confidence >= 0.65,
        "old_plan_basis_is_revision_1": old_explanation.estimate_revision == 1
        and all(e.revision == 1 for e in old_explanation.estimates),
        "old_plan_still_stored": first.plan.plan_id in service._plans,
    }
    return {
        "phases": [
            {
                "phase": "healthy",
                "window_s": [0, 60],
                "run_status": first.run_status,
                "plan_id": first.plan.plan_id,
                "estimate_revision": first.plan.estimate_revision,
                "actions": [{"region": a.region_id, "before": a.before, "after": a.after}
                            for a in first.plan.actions],
            },
            {
                "phase": "sensor_failure",
                "window_s": [200, 260],
                "run_status": failed.run_status,
                "plan_id": failed.plan.plan_id,
                "estimate_revision": failed.plan.estimate_revision,
                "rack_a_high": {
                    "confidence": failed_high.confidence,
                    "outlet_c": failed_high.outlet_c,
                    "reasons": list(failed_high.reasons),
                    "protection_class": failed_quota.protection_class,
                    "current": failed_quota.current_airflow,
                    "floor": failed_quota.floor_airflow,
                    "requested": failed_quota.requested_airflow,
                    "reserved": failed_quota.reserved_airflow,
                },
                "actions": [{"region": a.region_id, "before": a.before, "after": a.after,
                             "reason": a.reason} for a in failed.plan.actions],
            },
            {
                "phase": "confidence_recovered",
                "window_s": [260, 320],
                "run_status": recovered.run_status,
                "plan_id": recovered.plan.plan_id,
                "estimate_revision": recovered.plan.estimate_revision,
                "rack_a_high_confidence": recovered_high.confidence,
                "rack_a_high_reasons": list(recovered_high.reasons),
                "actions": [{"region": a.region_id, "before": a.before, "after": a.after}
                            for a in recovered.plan.actions],
            },
        ],
        "old_plan_explanation": list(old_explanation.narrative()),
        "invariants": invariants,
    }


def run_shortage_story() -> dict:
    snapshot, registry = _quota_fixture()
    estimates = _mixed_estimates(snapshot)
    current = {"a": 0.6, "b": 0.6, "c": 0.6}

    planner = AirflowPlanner(snapshot)
    plan = planner.plan(estimates, current, state_version=0, created_at_s=60)

    service = RackThermService(snapshot, registry, initial_airflow=current)

    def fake_estimate(*, start_s: float, end_s: float):
        service._last_estimates = estimates
        service._estimate_revisions[1] = estimates
        return estimates

    service.estimate = fake_estimate  # type: ignore[method-assign]
    run = service.run_window(start_s=0, end_s=60, now_s=60)

    # Second boundary: a direct executor call still validates the failed plan.
    receipt = service.executor.execute(plan, now_s=61)

    invariants = {
        "plan_reported_infeasible": plan.feasible is False,
        "structured_shortage_returned": len(plan.shortages) == 1,
        "service_gate_blocked_execution": run.run_status == "protection_shortage"
        and run.receipt is None,
        "executor_state_untouched": service.executor.state.version == 0
        and service.executor.state.copy_airflow() == current,
        "executor_backstop_rejected": receipt.status == PlanStatus.REJECTED,
        "shortfall_traceable": plan.shortages[0].shortfall > 0
        and plan.shortages[0].trace["regions"][2]["protection_class"] == "evidence_gap_hotspot",
    }
    return {
        "plan": {
            "plan_id": plan.plan_id,
            "feasible": plan.feasible,
            "violations": list(plan.violations),
            "quotas": [to_dict(q) for q in plan.protection.quotas],
            "channels": [to_dict(c) for c in plan.protection.channels],
            "shortages": [to_dict(s) for s in plan.shortages],
        },
        "service_run": {
            "run_status": run.run_status,
            "receipt": None,
            "executor_backstop_receipt": {
                "status": receipt.status.value,
                "rejected_reason": receipt.rejected_reason,
            },
            "executor_state_version": service.executor.state.version,
            "airflow": dict(service.executor.state.copy_airflow()),
        },
        "invariants": invariants,
    }


def render_human(report: dict) -> str:
    lines: list[str] = []
    lines.append("== Story 1: sensor failure -> confidence collapse -> recovery ==")
    for phase in report["recovery"]["phases"]:
        lines.append(f"[{phase['phase']}] window={phase['window_s']} "
                     f"revision={phase['estimate_revision']} status={phase['run_status']} "
                     f"plan={phase['plan_id']}")
        for action in phase.get("actions", []):
            lines.append(f"    action {action['region']}: {action['before']} -> {action['after']}")
        if "rack_a_high" in phase:
            ra = phase["rack_a_high"]
            lines.append(
                f"    rack-a-high: confidence={ra['confidence']:.3f} outlet={ra['outlet_c']:.2f}C "
                f"class={ra['protection_class']} current={ra['current']} floor={ra['floor']} "
                f"requested={ra['requested']} reserved={ra['reserved']} reasons={ra['reasons']}"
            )
        if "rack_a_high_confidence" in phase:
            lines.append(f"    rack-a-high: confidence={phase['rack_a_high_confidence']:.3f} "
                         f"reasons={phase['rack_a_high_reasons']}")
    lines.append("  Old plan still explains the original judgment:")
    for line in report["recovery"]["old_plan_explanation"]:
        lines.append("    " + line)
    lines.append("")
    lines.append("== Story 2: shared channel quota shortage with trace ==")
    shortage = report["shortage"]["plan"]["shortages"][0]
    lines.append(f"  plan feasible={report['shortage']['plan']['feasible']} "
                 f"violations={report['shortage']['plan']['violations']}")
    lines.append(f"  shortage {shortage['shortage_id']} [{shortage['code']}]")
    lines.append(f"    channel={shortage['channel_id']} required_floor_demand="
                 f"{shortage['required_demand']:.3f} capacity={shortage['available_capacity']:.3f} "
                 f"shortfall={shortage['shortfall']:.3f}")
    lines.append(f"    detail: {shortage['detail']}")
    lines.append(f"  service run: {report['shortage']['service_run']['run_status']} -> "
                 f"no executor receipt; state_version={report['shortage']['service_run']['executor_state_version']}")
    lines.append(f"  executor backstop: {report['shortage']['service_run']['executor_backstop_receipt']['status']} "
                 f"({report['shortage']['service_run']['executor_backstop_receipt']['rejected_reason']})")
    lines.append("")
    failed = [name for story in ("recovery", "shortage")
              for name, ok in report[story]["invariants"].items() if not ok]
    if failed:
        lines.append("INVARIANTS FAILED: " + ", ".join(failed))
    else:
        lines.append("All acceptance invariants held.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RackTherm confidence-quota scenario demo")
    parser.add_argument("--json", action="store_true", help="emit the full trace as JSON")
    args = parser.parse_args(argv)

    report = {
        "recovery": run_recovery_story(),
        "shortage": run_shortage_story(),
    }
    all_invariants = all(
        ok for story in ("recovery", "shortage") for ok in report[story]["invariants"].values()
    )
    if args.json:
        json.dump(report, sys.stdout, ensure_ascii=False, sort_keys=True, indent=2)
        sys.stdout.write("\n")
    else:
        print(render_human(report))
    return 0 if all_invariants else 1


if __name__ == "__main__":
    raise SystemExit(main())
