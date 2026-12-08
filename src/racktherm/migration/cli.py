"""Command-line entrypoint for recoverable layout migrations.

The regular ``python -m racktherm`` run command is unchanged.  This module adds
a ``migrate`` subcommand that drives the migration state machine against a
durable on-disk store, so an interrupted migration can be reopened by pointing
at the same store directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from racktherm.api import load_json, load_jsonl, topology_from_document
from racktherm.migration import MigrationStore, MigrationWorkflow
from racktherm.model import Position, RackThermError, to_dict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="racktherm-migrate",
        description="Recoverable layout migration between topology revisions",
    )
    parser.add_argument("--store", required=True, help="directory holding durable migration records")
    parser.add_argument("--old-topology", required=True)
    parser.add_argument("--new-topology", required=True)
    parser.add_argument("--old-layout", required=True)
    parser.add_argument("--new-layout", required=True)
    parser.add_argument("--cutover", type=float, required=True, help="event-time cutover in seconds")
    parser.add_argument("--prepared-at", type=float, required=True, help="preparation wall time in seconds")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="analyse the transition and persist the record")
    sub.add_parser("status", help="show migration state, pending sensors and lineage")

    resolve = sub.add_parser("resolve", help="resolve an ambiguous sensor to a containing region")
    resolve.add_argument("--sensor", required=True)
    resolve.add_argument("--region", required=True)

    relocate = sub.add_parser("relocate", help="record a physical sensor move to a new position")
    relocate.add_argument("--sensor", required=True)
    relocate.add_argument("--rack", required=True)
    relocate.add_argument("--u", type=float, required=True)
    relocate.add_argument("--face", default="front")

    sub.add_parser("complete", help="finish the migration once no sensor is pending")
    sub.add_parser("rollback", help="abandon a prepared migration while retaining its evidence")

    route = sub.add_parser("route", help="route an observation file and show projections/exclusions")
    route.add_argument("--observations", required=True)
    route.add_argument("--start", type=float, required=True)
    route.add_argument("--end", type=float, required=True)
    return parser


def _open_workflow(args: argparse.Namespace) -> MigrationWorkflow:
    return MigrationWorkflow(
        old_topology=topology_from_document(load_json(args.old_topology)),
        new_topology=topology_from_document(load_json(args.new_topology)),
        old_layout=load_json(args.old_layout),
        new_layout=load_json(args.new_layout),
        store=MigrationStore(args.store),
        cutover_time_s=args.cutover,
        prepared_at_s=args.prepared_at,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        workflow = _open_workflow(args)
        if args.command == "prepare":
            payload: dict[str, Any] = workflow.status()
            payload["basis_size"] = len(workflow.migration.basis)
            payload["lineage"] = [to_dict(link) for link in workflow.migration.lineage]
        elif args.command == "status":
            payload = workflow.status()
        elif args.command == "resolve":
            workflow.resolve(args.sensor, args.region)
            payload = workflow.status()
        elif args.command == "relocate":
            workflow.relocate(args.sensor, Position(args.rack, args.u, args.face))
            payload = workflow.status()
        elif args.command == "complete":
            workflow.complete(completed_at_s=args.prepared_at)
            payload = workflow.status()
        elif args.command == "rollback":
            workflow.rollback()
            payload = workflow.status()
        elif args.command == "route":
            workflow.ingest(load_jsonl(args.observations))
            outcome = workflow.route(args.start, args.end)
            payload = {
                "projected": [to_dict(item) for item in outcome.projected],
                "excluded": [
                    {"sensor_id": observation.sensor_id, "reason": reason}
                    for observation, reason in outcome.excluded
                ],
            }
        else:  # pragma: no cover - argparse guarantees a valid subcommand
            raise RackThermError(f"unknown command: {args.command}")
        json.dump(payload, sys.stdout, ensure_ascii=False, sort_keys=True, indent=2)
        sys.stdout.write("\n")
        return 0
    except (RackThermError, OSError, json.JSONDecodeError) as exc:
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        sys.stderr.write("\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
