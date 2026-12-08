"""Plan/execution association store with re-openable identities.

The service historically kept ``plan_id -> Plan`` in an in-memory dict while
the executor kept progress and receipt maps inside ``SimulationState``.  A
process exit destroyed both sides of that association, so a resumed run could
not tell which actions had already taken effect.

``ExecutionStore`` is the single owner of that association boundary.  Every
side effect of a submission is committed here under a stable identity:

* a plan *publication* (``plan-<content-hash>``),
* each committed partial *action* (``action-record-<hash>``), and
* every issued *receipt* — partial, applied, rejected or rolled back
  (``receipt-<content-hash>``).

The default ``ExecutionStore`` is in-memory and preserves the old call
convention exactly.  ``FileExecutionStore`` appends the same events to a
fsync'd JSONL commit log and rebuilds all indexes when reopened, so a new
process can resume a partial submission without re-applying committed actions.

Ownership of one submission
----------------------------
One submission is one ``RackThermService.execute`` / ``resume`` call for a
plan.  The responsibilities are deliberately split:

* ``AirflowPlanner`` owns the plan *content* and its deterministic identity.
* ``RackThermService`` owns the use-case submission (estimate -> publish ->
  execute -> verify) and publishes the plan through the store.
* ``SimulationExecutor`` owns execution semantics (validation, step and
  channel limits) and the mutable simulated airflow state; it commits
  action progress and receipts through the store.
* ``ExecutionStore`` is the only component that owns the commit log and the
  durable association.  Neither the service nor the executor keeps a parallel
  plan/receipt dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from racktherm.model import (
    Action,
    AppliedAction,
    Plan,
    PlanStatus,
    RackThermError,
    Receipt,
    stable_id,
    to_dict,
)

JOURNAL_FILENAME = "execution-events.jsonl"


@dataclass(frozen=True, slots=True)
class ActionCommit:
    """The re-openable identity of one applied plan action."""

    record_id: str
    plan_id: str
    ordinal: int
    applied: AppliedAction

    @property
    def region_id(self) -> str:
        return self.applied.action.region_id


# ---------------------------------------------------------------------------
# JSON codecs for the boundary records
# ---------------------------------------------------------------------------


def action_from_dict(data: Mapping[str, Any]) -> Action:
    return Action(
        region_id=str(data["region_id"]),
        fan_id=str(data["fan_id"]),
        before=float(data["before"]),
        after=float(data["after"]),
        reason=str(data["reason"]),
        channel_id=(str(data["channel_id"]) if data.get("channel_id") is not None else None),
    )


def applied_action_from_dict(data: Mapping[str, Any]) -> AppliedAction:
    return AppliedAction(
        action=action_from_dict(data["action"]),
        applied_at_s=float(data["applied_at_s"]),
        ordinal=int(data["ordinal"]),
    )


def plan_from_dict(data: Mapping[str, Any]) -> Plan:
    return Plan(
        plan_id=str(data["plan_id"]),
        topology_version=int(data["topology_version"]),
        estimate_revision=int(data["estimate_revision"]),
        based_on_state_version=int(data["based_on_state_version"]),
        created_at_s=float(data["created_at_s"]),
        actions=tuple(action_from_dict(item) for item in data.get("actions", ())),
        objective=float(data["objective"]),
        feasible=bool(data["feasible"]),
        violations=tuple(str(item) for item in data.get("violations", ())),
        baseline_airflow={str(k): float(v) for k, v in data.get("baseline_airflow", {}).items()},
    )


def receipt_from_dict(data: Mapping[str, Any]) -> Receipt:
    return Receipt(
        receipt_id=str(data["receipt_id"]),
        plan_id=str(data["plan_id"]),
        status=PlanStatus(str(data["status"])),
        state_version_before=int(data["state_version_before"]),
        state_version_after=int(data["state_version_after"]),
        applied=tuple(applied_action_from_dict(item) for item in data.get("applied", ())),
        rejected_reason=(
            str(data["rejected_reason"]) if data.get("rejected_reason") is not None else None
        ),
        idempotent_replay=bool(data.get("idempotent_replay", False)),
        completed_at_s=float(data.get("completed_at_s", 0.0)),
    )


def action_commit_from_dict(data: Mapping[str, Any]) -> ActionCommit:
    applied = applied_action_from_dict(data["applied"])
    return ActionCommit(
        record_id=str(data["record_id"]),
        plan_id=str(data["plan_id"]),
        ordinal=int(data["ordinal"]),
        applied=applied,
    )


def action_commit_to_dict(record: ActionCommit) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "plan_id": record.plan_id,
        "ordinal": record.ordinal,
        "applied": to_dict(record.applied),
    }


def make_action_record_id(plan_id: str, applied: AppliedAction) -> str:
    """Stable identity for a partial action: same plan/region/position and
    same effect always yield the same record id, so replay cannot duplicate
    the commit."""
    body = {
        "plan": plan_id,
        "region": applied.action.region_id,
        "ordinal": applied.ordinal,
        "before": applied.action.before,
        "after": applied.action.after,
    }
    return stable_id("action-record", body)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class ExecutionStore:
    """In-memory owner of the plan/execution association.

    The public read methods are the only way the service and executor obtain
    previously published plans, committed progress and receipts.  Mutations
    go through the ``commit_*`` methods and are appended to the ordered event
    log; subclasses (``FileExecutionStore``) persist each event before the
    in-memory indexes are reduced.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._events: list[dict[str, Any]] = []
        self._plans: dict[str, Plan] = {}
        self._action_records: dict[str, ActionCommit] = {}
        self._progress: dict[str, list[AppliedAction]] = {}
        self._receipts: dict[str, Receipt] = {}
        self._receipts_by_plan: dict[str, list[Receipt]] = {}
        # The memoized terminal outcome per plan: an APPLIED or REJECTED
        # receipt makes a repeated execute() an idempotent replay.  A
        # ROLLED_BACK receipt clears it so the plan can be submitted again.
        self._terminal: dict[str, Receipt] = {}

    # -- lifecycle / inspection -------------------------------------------

    @property
    def kind(self) -> str:
        return "memory"

    def events(self) -> tuple[dict[str, Any], ...]:
        """The ordered commit log (raw envelopes), used for state rebuild."""
        with self._lock:
            return tuple(self._events)

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    # -- plan publication ---------------------------------------------------

    def publish_plan(self, plan: Plan) -> Plan:
        """Record a published plan under its stable ``plan_id``.

        Publication is idempotent: republishing the identical plan returns
        the stored instance.  Reusing a plan id with different content is a
        conflict, never a last-write-wins overwrite.
        """
        with self._lock:
            existing = self._plans.get(plan.plan_id)
            if existing is not None:
                if existing != plan:
                    raise RackThermError(
                        f"plan identity reused with different content: {plan.plan_id}"
                    )
                return existing
            self._commit("plan.published", {"plan": to_dict(plan)})
            return self._plans[plan.plan_id]

    def get_plan(self, plan_id: str) -> Plan | None:
        with self._lock:
            return self._plans.get(plan_id)

    def plans(self) -> tuple[Plan, ...]:
        with self._lock:
            return tuple(self._plans.values())

    # -- partial action progress -------------------------------------------

    def commit_action(self, plan_id: str, applied: AppliedAction) -> ActionCommit:
        """Commit one applied action as a durable, identity-bearing record."""
        with self._lock:
            record_id = make_action_record_id(plan_id, applied)
            existing = self._action_records.get(record_id)
            if existing is not None:
                return existing
            record = ActionCommit(record_id, plan_id, applied.ordinal, applied)
            self._commit("action.committed", {"record": action_commit_to_dict(record)})
            return record

    def action_records(self, plan_id: str | None = None) -> tuple[ActionCommit, ...]:
        with self._lock:
            records = tuple(self._action_records.values())
        if plan_id is not None:
            records = tuple(item for item in records if item.plan_id == plan_id)
        return tuple(sorted(records, key=lambda item: (item.plan_id, item.ordinal, item.record_id)))

    def applied_actions(self, plan_id: str) -> tuple[AppliedAction, ...]:
        """Committed actions for a plan in ordinal (execution) order."""
        with self._lock:
            return tuple(sorted(self._progress.get(plan_id, ()), key=lambda item: item.ordinal))

    # -- receipts -----------------------------------------------------------

    def commit_receipt(self, receipt: Receipt) -> Receipt:
        """Commit an issued receipt and update the per-plan outcome index."""
        with self._lock:
            existing = self._receipts.get(receipt.receipt_id)
            if existing is not None:
                if existing != receipt:
                    raise RackThermError(
                        f"receipt identity reused with different content: {receipt.receipt_id}"
                    )
                return existing
            self._commit("receipt.issued", {"receipt": to_dict(receipt)})
            return self._receipts[receipt.receipt_id]

    def get_receipt(self, receipt_id: str) -> Receipt | None:
        with self._lock:
            return self._receipts.get(receipt_id)

    def receipts_for(self, plan_id: str) -> tuple[Receipt, ...]:
        with self._lock:
            return tuple(self._receipts_by_plan.get(plan_id, ()))

    def terminal_receipt(self, plan_id: str) -> Receipt | None:
        """The memoized terminal receipt for a plan, if any."""
        with self._lock:
            return self._terminal.get(plan_id)

    # -- execution-state checkpoint ---------------------------------------

    def commit_initial_state(
        self, airflow: Mapping[str, float], topology_version: int
    ) -> bool:
        """Record the starting simulated airflow for this execution lineage.

        The executor commits the validated initial state once, at construction.
        A reopened store already carries the checkpoint, so a new process can
        reconstruct the exact baseline even when its own constructor defaults
        (for example region minima) would differ from the original explicit
        ``initial_airflow``.  Returns True when a checkpoint was written.
        """
        with self._lock:
            if any(event.get("type") == "state.initial" for event in self._events):
                return False
            self._commit("state.initial", {
                "state": {
                    "topology_version": int(topology_version),
                    "airflow": {str(key): float(value) for key, value in airflow.items()},
                },
            })
            return True

    # -- state reconstruction for a reopened executor ----------------------

    def rebuild_state(
        self, initial_airflow: Mapping[str, float]
    ) -> tuple[dict[str, float], int]:
        """Replay the commit log onto the executor's simulated state.

        The seed airflow is the journaled ``state.initial`` checkpoint when
        present (the authoritative baseline of the lineage), otherwise the
        caller-supplied initial airflow.  Forward ``action.committed`` events
        set the region to the action's target and advance the state version
        exactly as the live executor did.  A ``ROLLED_BACK`` receipt replays
        its reverse actions and their version bumps.
        Returns ``(airflow, version)``.
        """
        airflow: dict[str, float] | None = None
        version = 0
        with self._lock:
            events = tuple(self._events)
        for envelope in events:
            kind = envelope.get("type")
            if kind == "state.initial":
                if airflow is None:
                    airflow = {
                        str(key): float(value)
                        for key, value in envelope["state"]["airflow"].items()
                    }
            elif kind == "action.committed":
                record = action_commit_from_dict(envelope["record"])
                airflow = airflow or dict(initial_airflow)
                airflow[record.region_id] = record.applied.action.after
                version += 1
            elif kind == "receipt.issued":
                receipt = receipt_from_dict(envelope["receipt"])
                if receipt.status is PlanStatus.ROLLED_BACK:
                    airflow = airflow or dict(initial_airflow)
                    for reverse in receipt.applied:
                        airflow[reverse.action.region_id] = reverse.action.after
                        version += 1
        if airflow is None:
            airflow = dict(initial_airflow)
        return airflow, version

    # -- commit plumbing ----------------------------------------------------

    def _commit(self, event_type: str, body: Mapping[str, Any]) -> dict[str, Any]:
        envelope: dict[str, Any] = {"seq": len(self._events) + 1, "type": event_type}
        envelope.update(dict(body))
        self._persist(envelope)
        self._events.append(envelope)
        self._reduce(envelope)
        return envelope

    def _persist(self, envelope: Mapping[str, Any]) -> None:
        """Persistence hook; the in-memory store keeps the log only."""

    def _reduce(self, envelope: Mapping[str, Any]) -> None:
        kind = envelope["type"]
        if kind == "state.initial":
            # Checkpoint is consumed by rebuild_state(); no index to update.
            return
        if kind == "plan.published":
            plan = plan_from_dict(envelope["plan"])
            previous = self._plans.get(plan.plan_id)
            if previous is not None and previous != plan:
                raise RackThermError(f"plan identity conflict during replay: {plan.plan_id}")
            self._plans[plan.plan_id] = plan
            return
        if kind == "action.committed":
            record = action_commit_from_dict(envelope["record"])
            self._action_records[record.record_id] = record
            progress = self._progress.setdefault(record.plan_id, [])
            if not any(item.ordinal == record.ordinal and
                       item.action.region_id == record.region_id for item in progress):
                progress.append(record.applied)
                progress.sort(key=lambda item: item.ordinal)
            return
        if kind == "receipt.issued":
            receipt = receipt_from_dict(envelope["receipt"])
            previous = self._receipts.get(receipt.receipt_id)
            if previous is not None and previous != receipt:
                raise RackThermError(f"receipt identity conflict during replay: {receipt.receipt_id}")
            self._receipts[receipt.receipt_id] = receipt
            bucket = self._receipts_by_plan.setdefault(receipt.plan_id, [])
            if receipt.receipt_id not in {item.receipt_id for item in bucket}:
                bucket.append(receipt)
            if receipt.status in {PlanStatus.APPLIED, PlanStatus.REJECTED}:
                self._terminal[receipt.plan_id] = receipt
            elif receipt.status is PlanStatus.ROLLED_BACK:
                # Rollback closes the submission chain and drops live progress;
                # the action events remain in the log for state reconstruction.
                self._terminal.pop(receipt.plan_id, None)
                self._progress[receipt.plan_id] = []
            # PARTIAL receipts are recorded but never memoized as terminal.
            return
        raise RackThermError(f"unknown execution store event type: {kind}")


class FileExecutionStore(ExecutionStore):
    """Fsync'd JSONL-backed store that can be reopened in a new process.

    Each commit is one JSON object per line, appended with a single buffered
    write followed by flush and ``fsync``.  On ``open`` the log is replayed
    through the same reduction used by live commits; a torn final append (the
    hallmark of a process killed mid-write) is truncated, while a corrupt
    line in the body of the log is reported instead of silently skipped.
    """

    def __init__(self, directory: str | Path, *, fsync: bool = True) -> None:
        super().__init__()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.directory / JOURNAL_FILENAME
        self._fsync = bool(fsync)
        self._handle = self.journal_path.open("ab")
        try:
            self._replay_journal()
        except BaseException:
            self._handle.close()
            raise

    @classmethod
    def open(cls, directory: str | Path, *, fsync: bool = True) -> "FileExecutionStore":
        """Open (creating if needed) a store directory and rebuild indexes."""
        return cls(directory, fsync=fsync)

    @property
    def kind(self) -> str:
        return f"file:{self.directory}"

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.flush()
                if self._fsync:
                    os.fsync(self._handle.fileno())
                self._handle.close()

    def __enter__(self) -> "FileExecutionStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _persist(self, envelope: Mapping[str, Any]) -> None:
        line = (
            json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            + "\n"
        ).encode("utf-8")
        self._handle.write(line)
        self._handle.flush()
        if self._fsync:
            os.fsync(self._handle.fileno())

    def _replay_journal(self) -> None:
        if not self.journal_path.exists() or self.journal_path.stat().st_size == 0:
            return
        with self.journal_path.open("rb") as reader:
            offset = 0
            for raw_line in reader:
                line_start = offset
                offset += len(raw_line)
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    envelope = json.loads(stripped.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if not raw_line.endswith(b"\n"):
                        # Torn append at the tail: drop the incomplete record.
                        with self.journal_path.open("r+b") as writer:
                            writer.truncate(line_start)
                        break
                    raise RackThermError(
                        f"corrupt execution journal at byte {line_start}: {exc}"
                    ) from exc
                if not isinstance(envelope, dict) or "type" not in envelope:
                    raise RackThermError(f"invalid execution journal event at byte {line_start}")
                self._events.append(envelope)
                self._reduce(envelope)


# Naming aliases for the same boundary component.  ``ExecutionStore`` is the
# canonical name used by the service and executor; these aliases match the
# append-only journal / repository vocabulary used elsewhere in the package.
PlanStore = ExecutionStore
FilePlanStore = FileExecutionStore
ExecutionJournal = ExecutionStore
FileExecutionJournal = FileExecutionStore
