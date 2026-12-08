"""JSON command entrypoint for a reproducible complete run and recovery."""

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
    parser.add_argument("--observations", help="observation JSONL (required for a full window run)")
    parser.add_argument("--start", type=float, help="window start in seconds")
    parser.add_argument("--end", type=float, help="window end in seconds")
    parser.add_argument("--now", type=float, help="execution time; defaults to window end (or plan created_at for resume)")
    parser.add_argument("--fail-after", type=int, help="controlled offline interruption after N actions")
    parser.add_argument(
        "--state-dir",
        help="durable execution store directory; enables cross-process plan/action/receipt recovery",
    )
    parser.add_argument("--resume", metavar="PLAN_ID", help="reopen --state-dir and resume a partial plan")
    parser.add_argument("--list-plans", action="store_true", help="list published plans and their terminal receipts in --state-dir")
    parser.add_argument("--indent", type=int, default=2)
    return parser


def _emit(payload: object, indent: int) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False, sort_keys=True, indent=indent)
    sys.stdout.write("\n")


def _open_service(args: argparse.Namespace) -> RackThermService:
    if not args.state_dir:
        raise RackThermError("--resume and --list-plans require --state-dir")
    return RackThermService.from_documents(
        load_json(args.topology), load_json(args.layout), state_dir=args.state_dir
    )


def _list_plans(service: RackThermService) -> list[dict]:
    entries = []
    for plan in service.store.plans():
        terminal = service.store.terminal_receipt(plan.plan_id)
        entries.append({
            "plan_id": plan.plan_id,
            "created_at_s": plan.created_at_s,
            "based_on_state_version": plan.based_on_state_version,
            "action_region_ids": [action.region_id for action in plan.actions],
            "committed_action_count": len(service.store.applied_actions(plan.plan_id)),
            "terminal_receipt_id": terminal.receipt_id if terminal else None,
            "terminal_status": terminal.status.value if terminal else None,
            "receipts": [
                {"receipt_id": item.receipt_id, "status": item.status.value}
                for item in service.store.receipts_for(plan.plan_id)
            ],
        })
    return entries


def _run_resume(args: argparse.Namespace) -> int:
    service = _open_service(args)
    plan = service.stored_plan(args.resume)
    if plan is None:
        raise RackThermError(f"unknown plan in state store: {args.resume}")
    now_s = args.now if args.now is not None else plan.created_at_s
    receipt = service.resume(args.resume, now_s=now_s)
    output: dict[str, object] = {"resume": to_dict(receipt), "status": service.status()}
    # Optional re-verification: when observation material and a window are
    # supplied, rebuild estimates in this process and verify the reopened
    # receipt against the restored execution state.
    if args.observations and args.start is not None and args.end is not None:
        service.ingest(load_jsonl(args.observations))
        service.estimate(start_s=args.start, end_s=args.end)
        report = service.verify(plan.plan_id, receipt.receipt_id, now_s=now_s)
        output["verification"] = to_dict(report)
    service.close()
    _emit(output, args.indent)
    return 0


def _run_list(args: argparse.Namespace) -> int:
    service = _open_service(args)
    _emit({"plans": _list_plans(service), "status": service.status()}, args.indent)
    service.close()
    return 0


def _run_window(args: argparse.Namespace) -> int:
    missing = [
        name for name, value in (
            ("--observations", args.observations),
            ("--start", args.start),
            ("--end", args.end),
        ) if value is None
    ]
    if missing:
        raise RackThermError(f"full window run requires: {', '.join(missing)}")
    kwargs: dict[str, object] = {}
    if args.state_dir:
        kwargs["state_dir"] = args.state_dir
    service = RackThermService.from_documents(
        load_json(args.topology), load_json(args.layout), **kwargs
    )
    ingestion = service.ingest(load_jsonl(args.observations))
    result = service.run_window(
        start_s=args.start, end_s=args.end,
        now_s=args.now if args.now is not None else args.end,
        fail_after=args.fail_after,
    )
    output = {"ingestion": ingestion, "result": to_dict(result), "status": service.status()}
    service.close()
    _emit(output, args.indent)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.list_plans:
            return _run_list(args)
        if args.resume:
            return _run_resume(args)
        return _run_window(args)
    except (RackThermError, OSError, json.JSONDecodeError) as exc:
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        sys.stderr.write("\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
