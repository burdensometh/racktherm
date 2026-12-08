"""Offline plan execution with idempotency and controlled partial failure.

The executor owns the execution state machine: plan validation against the
topology and the current simulated airflow, bounded step application and
PARTIAL/APPLIED/REJECTED decisions.  The durable association between a plan,
its committed partial actions and its receipts is owned by an
:class:`~racktherm.execution.store.ExecutionStore`; the executor never keeps a
parallel plan/receipt dictionary and never writes the journal itself.

``fail_after`` is a documented simulation control: after that many *new*
actions have been committed, execution emits a partial receipt.  It does not
throw away already-applied effects, allowing recovery semantics to be
exercised without controlling physical hardware.  When the store is a
:class:`~racktherm.execution.store.FileExecutionStore`, reopening the executor
rebuilds airflow and version from the commit log and ``resume`` skips every
action whose record is already committed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from threading import RLock
from typing import Mapping

from racktherm.model import (
    Action,
    AppliedAction,
    Plan,
    PlanStatus,
    RackThermError,
    Receipt,
    stable_id,
)
from racktherm.topology.graph import TopologySnapshot

from .store import ExecutionStore


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    max_step: float = 0.2
    allow_partial_resume: bool = True
    # Optional wall-free logical expiry for published plans.  When set, an
    # execute/resume whose ``now_s`` is past ``created_at_s + plan_ttl_s``
    # is rejected as expired (a terminal receipt is still memoized).  ``None``
    # keeps the original state-version staleness rules only.
    plan_ttl_s: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.max_step <= 1:
            raise RackThermError("execution max_step must lie in (0, 1]")
        if self.plan_ttl_s is not None and self.plan_ttl_s < 0:
            raise RackThermError("plan_ttl_s cannot be negative")


@dataclass(slots=True)
class SimulationState:
    """The deterministic simulated equipment state.

    This is the executor's only mutable effect state.  The plan/action/receipt
    association lives in the :class:`ExecutionStore`, so this object is
    reconstructible from the store's commit log after a process restart.
    """

    topology_version: int
    version: int
    airflow: dict[str, float]

    def copy_airflow(self) -> Mapping[str, float]:
        return dict(sorted(self.airflow.items()))


class SimulationExecutor:
    """Execute plan actions against a local state machine only."""

    def __init__(
        self,
        snapshot: TopologySnapshot,
        initial_airflow: Mapping[str, float] | None = None,
        config: ExecutionConfig | None = None,
        *,
        store: ExecutionStore | None = None,
        journal: ExecutionStore | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.config = config or ExecutionConfig()
        initial = dict(initial_airflow or {
            region_id: region.min_airflow for region_id, region in snapshot.regions.items()
        })
        if set(initial) != set(snapshot.regions):
            raise RackThermError("simulation state must cover every topology region")
        for region_id, value in initial.items():
            region = snapshot.regions[region_id]
            if not region.min_airflow <= value <= region.max_airflow:
                raise RackThermError(f"initial airflow outside bounds: {region_id}")
        # The store is the single owner of plan/action/receipt identity.  A
        # fresh in-memory store preserves the historical standalone behavior;
        # a file-backed store replays prior commits into the restored state.
        if store is not None and journal is not None:
            raise RackThermError("pass either store or journal, not both")
        self.store = store if store is not None else (journal if journal is not None else ExecutionStore())
        # Record the lineage's baseline once; on reopen the journaled
        # checkpoint restores the original initial airflow even if the new
        # process constructs the executor with different defaults.
        self.store.commit_initial_state(initial, snapshot.version)
        restored_airflow, restored_version = self.store.rebuild_state(initial)
        self.state = SimulationState(snapshot.version, restored_version, restored_airflow)
        self._lock = RLock()

    def execute(self, plan: Plan, *, now_s: float, fail_after: int | None = None) -> Receipt:
        with self._lock:
            previous_receipt = self.store.terminal_receipt(plan.plan_id)
            if previous_receipt is not None:
                return self._replay_copy(previous_receipt, now_s)
            rejection = self._validate_plan(plan, now_s)
            if rejection:
                receipt = self._receipt(
                    plan, PlanStatus.REJECTED, self.state.version, self.state.version,
                    (), now_s, rejection,
                )
                self.store.commit_receipt(receipt)
                return receipt
            if fail_after is not None and fail_after < 0:
                raise RackThermError("fail_after cannot be negative")
            before_version = self.state.version
            already = self.store.applied_actions(plan.plan_id)
            already_regions = {item.action.region_id for item in already}
            applied = list(already)
            new_count = 0
            for action in plan.actions:
                if action.region_id in already_regions:
                    # Committed in an earlier submission/process: never redo.
                    continue
                if fail_after is not None and new_count >= fail_after:
                    break
                ordinal = len(applied)
                applied_action = AppliedAction(action, now_s, ordinal)
                # Commit the partial action identity before touching the
                # derived airflow state: a crash between the two leaves the
                # effect recoverable from the commit log on reopen.
                self.store.commit_action(plan.plan_id, applied_action)
                self._apply_action(action)
                applied.append(applied_action)
                new_count += 1
            self.state.version += new_count
            complete = len(applied) == len(plan.actions)
            if complete:
                status = PlanStatus.APPLIED
                reason = None
            else:
                status = PlanStatus.PARTIAL
                reason = "controlled interruption after partial application"
            receipt = self._receipt(
                plan, status, before_version, self.state.version, tuple(applied), now_s, reason,
            )
            self.store.commit_receipt(receipt)
            return receipt

    def resume(self, plan: Plan, *, now_s: float) -> Receipt:
        with self._lock:
            if not self.store.applied_actions(plan.plan_id):
                return self.execute(plan, now_s=now_s)
            if not self.config.allow_partial_resume:
                raise RackThermError("partial resume is disabled")
            return self.execute(plan, now_s=now_s, fail_after=None)

    def rollback(self, plan: Plan, receipt: Receipt, *, now_s: float) -> Receipt:
        with self._lock:
            if receipt.plan_id != plan.plan_id:
                raise RackThermError("receipt does not belong to plan")
            if receipt.status not in {PlanStatus.APPLIED, PlanStatus.PARTIAL}:
                raise RackThermError("only applied or partial plans can be rolled back")
            before_version = self.state.version
            reversed_actions: list[AppliedAction] = []
            for ordinal, applied in enumerate(reversed(receipt.applied)):
                action = applied.action
                expected_current = action.after
                current = self.state.airflow[action.region_id]
                if not math.isclose(current, expected_current, abs_tol=1e-12):
                    raise RackThermError(
                        f"cannot rollback {action.region_id}; current state no longer matches applied plan"
                    )
                baseline = plan.baseline_airflow.get(action.region_id, action.before)
                reverse = Action(
                    region_id=action.region_id,
                    fan_id=action.fan_id,
                    before=current,
                    after=baseline,
                    reason=f"rollback of {plan.plan_id}",
                    channel_id=action.channel_id,
                )
                self.state.airflow[action.region_id] = baseline
                reversed_actions.append(AppliedAction(reverse, now_s, ordinal))
            self.state.version += len(reversed_actions)
            rollback_receipt = self._receipt(
                plan, PlanStatus.ROLLED_BACK, before_version, self.state.version,
                tuple(reversed_actions), now_s, None,
            )
            # Committing the rollback receipt clears the plan's terminal
            # outcome and live progress in the store reduction; the reverse
            # effects are also replayed from this event after a restart.
            self.store.commit_receipt(rollback_receipt)
            return rollback_receipt

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _replay_copy(previous: Receipt, now_s: float) -> Receipt:
        return Receipt(
            receipt_id=previous.receipt_id,
            plan_id=previous.plan_id,
            status=previous.status,
            state_version_before=previous.state_version_before,
            state_version_after=previous.state_version_after,
            applied=previous.applied,
            rejected_reason=previous.rejected_reason,
            idempotent_replay=True,
            completed_at_s=now_s,
        )

    def _validate_plan(self, plan: Plan, now_s: float) -> str | None:
        if self.config.plan_ttl_s is not None and (
            now_s > plan.created_at_s + self.config.plan_ttl_s + 1e-12
        ):
            return f"plan expired after {self.config.plan_ttl_s:g}s"
        if not plan.feasible:
            return "infeasible plan cannot execute"
        if plan.topology_version != self.state.topology_version:
            return "plan topology version is stale"
        progress = self.store.applied_actions(plan.plan_id)
        inflight_regions = {item.action.region_id for item in progress}
        if plan.based_on_state_version != self.state.version and not progress:
            return "plan was based on a stale execution state"
        for action in plan.actions:
            region = self.snapshot.regions.get(action.region_id)
            if region is None:
                return f"plan references unknown region: {action.region_id}"
            if action.fan_id != region.fan_id:
                return f"fan identity does not match region: {action.region_id}"
            current = self.state.airflow[action.region_id]
            expected = action.after if action.region_id in inflight_regions else action.before
            if not math.isclose(current, expected, abs_tol=1e-12):
                return f"action baseline differs from execution state: {action.region_id}"
            if abs(action.after - action.before) > self.config.max_step + 1e-12:
                return f"action exceeds maximum step: {action.region_id}"
            if not region.min_airflow <= action.after <= region.max_airflow:
                return f"action outside region airflow bounds: {action.region_id}"
        if not self._channels_with_actions_feasible(plan):
            return "plan exceeds shared channel capacity"
        return None

    def _channels_with_actions_feasible(self, plan: Plan) -> bool:
        candidate = dict(self.state.airflow)
        for action in plan.actions:
            candidate[action.region_id] = action.after
        for channel in self.snapshot.channels.values():
            demand = math.fsum(candidate[region] * weight for region, weight in channel.region_weights.items())
            if demand > channel.capacity + 1e-12:
                return False
        return True

    def _apply_action(self, action: Action) -> None:
        current = self.state.airflow[action.region_id]
        if not math.isclose(current, action.before, abs_tol=1e-12):
            raise RackThermError(f"state changed while applying plan: {action.region_id}")
        self.state.airflow[action.region_id] = action.after

    def _receipt(
        self,
        plan: Plan,
        status: PlanStatus,
        before: int,
        after: int,
        applied: tuple[AppliedAction, ...],
        now_s: float,
        reason: str | None,
    ) -> Receipt:
        body = {
            "plan": plan.plan_id,
            "status": status.value,
            "before": before,
            "after": after,
            "applied": [(item.action.region_id, item.action.after, item.ordinal) for item in applied],
        }
        return Receipt(
            receipt_id=stable_id("receipt", body),
            plan_id=plan.plan_id,
            status=status,
            state_version_before=before,
            state_version_after=after,
            applied=applied,
            rejected_reason=reason,
            completed_at_s=now_s,
        )
