"""JSON command entrypoint for a reproducible complete run."""

from __future__ import annotations

import argparse
import json
import sys

from .api import RackThermService, load_json, load_jsonl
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
    parser.add_argument("--late-observations", help="JSONL of observations that arrived after the window closed")
    parser.add_argument(
        "--revision-lateness",
        type=float,
        help="seconds behind the closed watermark still eligible for bounded revision; "
        "required with --late-observations",
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.late_observations and not args.revision_lateness:
            raise RackThermError("--late-observations requires a positive --revision-lateness bound")
        service = RackThermService.from_documents(
            load_json(args.topology),
            load_json(args.layout),
            revision_lateness_s=args.revision_lateness or 0.0,
        )
        ingestion = service.ingest(load_jsonl(args.observations))
        result = service.run_window(
            start_s=args.start, end_s=args.end, now_s=args.now if args.now is not None else args.end,
            fail_after=args.fail_after,
        )
        output = {"ingestion": ingestion, "result": to_dict(result), "status": service.status()}
        if args.late_observations:
            # A bounded late batch reopens only the affected windows; the
            # output records both the journal decisions and the new revisions.
            output["late_revision"] = to_dict(
                service.ingest_late(load_jsonl(args.late_observations))
            )
            output["status"] = service.status()
        json.dump(output, sys.stdout, ensure_ascii=False, sort_keys=True, indent=args.indent)
        sys.stdout.write("\n")
        return 0
    except (RackThermError, OSError, json.JSONDecodeError) as exc:
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        sys.stderr.write("\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
