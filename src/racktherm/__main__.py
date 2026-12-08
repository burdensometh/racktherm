"""JSON command entrypoint for a reproducible complete run."""

from __future__ import annotations

import argparse
import json
import sys

from .api import RackThermService, WorkflowResult, load_json, load_jsonl
from .model import RackThermError, to_dict
from .policy import RecoveryConfig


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
        "--max-recovery-rounds",
        type=int,
        default=4,
        help="maximum failure-driven targeted replanning rounds after the baseline plan (default: 4)",
    )
    parser.add_argument(
        "--single-pass",
        action="store_true",
        help="run only estimate/plan/execute/verify once without the failure-driven recovery loop",
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        service = RackThermService.from_documents(load_json(args.topology), load_json(args.layout))
        ingestion = service.ingest(load_jsonl(args.observations))
        now_s = args.now if args.now is not None else args.end
        if args.single_pass:
            result = service.run_window(
                start_s=args.start, end_s=args.end, now_s=now_s,
                fail_after=args.fail_after,
            )
            output = {"ingestion": ingestion, "result": result.to_dict(), "status": service.status()}
        else:
            recovery = service.run_recovery(
                start_s=args.start,
                end_s=args.end,
                now_s=now_s,
                fail_after=args.fail_after,
                recovery_config=RecoveryConfig(max_repair_rounds=args.max_recovery_rounds),
            )
            executed = recovery.executed_round
            if (
                executed is None or executed.plan is None
                or executed.receipt is None or executed.report is None
            ):
                raise RackThermError("recovery run produced no executable round")
            workflow = WorkflowResult(
                recovery.estimates, executed.plan, executed.receipt, executed.report
            )
            output = {
                "ingestion": ingestion,
                "result": workflow.to_dict(),
                "recovery": to_dict(recovery),
                "status": service.status(),
            }
        json.dump(output, sys.stdout, ensure_ascii=False, sort_keys=True, indent=args.indent)
        sys.stdout.write("\n")
        return 0
    except (RackThermError, OSError, json.JSONDecodeError) as exc:
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        sys.stderr.write("\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
