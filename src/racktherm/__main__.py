"""JSON command entrypoint for a reproducible complete run."""

from __future__ import annotations

import argparse
import json
import sys

from .api import RackThermService, RampWorkflowResult, load_json, load_jsonl
from .execution import EstimateTemperatureProbe, ThermalGuard, ThermalGuardConfig
from .model import RackThermError, to_dict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="racktherm", description="Offline rack thermal control verifier")
    parser.add_argument("--topology", required=True, help="topology JSON")
    parser.add_argument("--layout", required=True, help="sensor layout JSON")
    parser.add_argument("--observations", required=True, help="observation JSONL")
    parser.add_argument("--start", type=float, required=True, help="window start in seconds")
    parser.add_argument("--end", type=float, required=True, help="window end in seconds")
    parser.add_argument("--now", type=float, help="execution time; defaults to window end")
    parser.add_argument("--fail-after", type=int, help="controlled offline interruption after N actions")
    parser.add_argument(
        "--ramp",
        action="store_true",
        help="plan the full safety destination and execute it as a recoverable multi-step ramp",
    )
    parser.add_argument(
        "--ramp-fail-after",
        type=int,
        help="with --ramp, interrupt after N committed ramp steps (defaults to --fail-after)",
    )
    parser.add_argument(
        "--thermal-margin-c",
        type=float,
        default=0.0,
        help="with --ramp, trip the thermal guard when an estimated outlet exceeds max_outlet minus this margin",
    )
    parser.add_argument(
        "--thermal-max-rise-c",
        type=float,
        help="with --ramp, trip the thermal guard when an outlet rises by more than this many C from ramp start",
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser


def _run_ramp(args: argparse.Namespace, service: RackThermService, now_s: float) -> dict:
    estimates = service.estimate(start_s=args.start, end_s=args.end)
    guard = None
    if args.thermal_margin_c or args.thermal_max_rise_c is not None:
        guard = ThermalGuard(
            service.snapshot,
            ThermalGuardConfig(
                safety_margin_c=args.thermal_margin_c,
                max_rise_c=args.thermal_max_rise_c,
            ),
            probe=EstimateTemperatureProbe(estimates),
        )
    destination = service.plan_destination(now_s=now_s)
    fail_after = args.ramp_fail_after if args.ramp_fail_after is not None else args.fail_after
    ramp = service.start_ramp(
        destination,
        now_s=now_s,
        fail_after=fail_after,
        thermal_guard=guard,
    )
    result = RampWorkflowResult(estimates, destination, ramp)
    return {"ramp": to_dict(result)}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        service = RackThermService.from_documents(load_json(args.topology), load_json(args.layout))
        ingestion = service.ingest(load_jsonl(args.observations))
        now_s = args.now if args.now is not None else args.end
        if args.ramp:
            payload = {"ingestion": ingestion, **_run_ramp(args, service, now_s), "status": service.status()}
        else:
            result = service.run_window(
                start_s=args.start, end_s=args.end, now_s=now_s,
                fail_after=args.fail_after,
            )
            payload = {"ingestion": ingestion, "result": to_dict(result), "status": service.status()}
        json.dump(payload, sys.stdout, ensure_ascii=False, sort_keys=True, indent=args.indent)
        sys.stdout.write("\n")
        return 0
    except (RackThermError, OSError, json.JSONDecodeError) as exc:
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        sys.stderr.write("\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
