"""Offline plan execution with idempotency and controlled partial failure."""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    max_step: float = 0.2
    allow_partial_resume: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.max_step <= 1:
            raise RackThermError("execution max_step must lie in (0, 1]")


@dataclass(slots=True)
class SimulationState:
    topology_version: int
    version: int
    airflow: dict[str, float]
    applied_plans: dict[str, Receipt] = field(default_factory=dict)
    inflight_plans: dict[str, tuple[AppliedAction, ...]] = field(default_factory=dict)

    def copy_airflow(self) -> Mapping[str, float]:
        return dict(sorted(self.airflow.items()))


class SimulationExecutor:
    """Execute plan actions against a local state machine only.

    ``fail_after`` is a documented simulation control: after that many new
    actions have been applied, execution emits a partial receipt.  It does not
    throw away already-applied effects, allowing recovery semantics to be
    exercised without controlling physical hardware.
    """

    def __init__(
        self,
        snapshot: TopologySnapshot,
        initial_airflow: Mapping[str, float] | None = None,
        config: ExecutionConfig | None = None,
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
        self.state = SimulationState(snapshot.version, 0, initial)
        self._lock = RLock()

    def execute(self, plan: Plan, *, now_s: float, fail_after: int | None = None) -> Receipt:
        with self._lock:
            previous_receipt = self.state.applied_plans.get(plan.plan_id)
            if previous_receipt is not None:
                return Receipt(
                    receipt_id=previous_receipt.receipt_id,
                    plan_id=previous_receipt.plan_id,
                    status=previous_receipt.status,
                    state_version_before=previous_receipt.state_version_before,
                    state_version_after=previous_receipt.state_version_after,
                    applied=previous_receipt.applied,
                    rejected_reason=previous_receipt.rejected_reason,
                    idempotent_replay=True,
                    completed_at_s=now_s,
                )
            rejection = self._validate_plan(plan)
            if rejection:
                receipt = self._receipt(plan, PlanStatus.REJECTED, self.state.version, self.state.version, (), now_s, rejection)
                self.state.applied_plans[plan.plan_id] = receipt
                return receipt
            if fail_after is not None and fail_after < 0:
                raise RackThermError("fail_after cannot be negative")
            before_version = self.state.version
            already = self.state.inflight_plans.get(plan.plan_id, ())
            already_regions = {item.action.region_id for item in already}
            applied = list(already)
            new_count = 0
            for action in plan.actions:
                if action.region_id in already_regions:
                    continue
                if fail_after is not None and new_count >= fail_after:
                    break
                self._apply_action(action, plan)
                applied.append(AppliedAction(action, now_s, len(applied)))
                new_count += 1
            self.state.version += new_count
            complete = len(applied) == len(plan.actions)
            if complete:
                self.state.inflight_plans.pop(plan.plan_id, None)
                status = PlanStatus.APPLIED
            else:
                self.state.inflight_plans[plan.plan_id] = tuple(applied)
                status = PlanStatus.PARTIAL
            receipt = self._receipt(
                plan, status, before_version, self.state.version, tuple(applied), now_s,
                None if complete else "controlled interruption after partial application",
            )
            if complete:
                self.state.applied_plans[plan.plan_id] = receipt
            return receipt

    def resume(self, plan: Plan, *, now_s: float) -> Receipt:
        with self._lock:
            if plan.plan_id not in self.state.inflight_plans:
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
            self.state.inflight_plans.pop(plan.plan_id, None)
            self.state.applied_plans.pop(plan.plan_id, None)
            return self._receipt(
                plan, PlanStatus.ROLLED_BACK, before_version, self.state.version,
                tuple(reversed_actions), now_s, None,
            )

    def execute_rollback(self, plan: Plan, receipt: Receipt, rollback_plan: Plan, *, now_s: float) -> Receipt:
        """Execute a verification rollback plan under the same constraints as any plan.

        The rollback plan is validated against the live state — topology
        version, state version, action baselines, step limit, region bounds
        and shared channel capacity — before anything is applied.  It must
        restore exactly the regions the receipt applied, each to its
        original baseline; regions the receipt never applied are left
        untouched.  A constraint violation produces a rejected receipt and
        no state change.
        """
        with self._lock:
            if receipt.plan_id != plan.plan_id:
                raise RackThermError("receipt does not belong to plan")
            if receipt.status not in {PlanStatus.APPLIED, PlanStatus.PARTIAL}:
                raise RackThermError("only applied or partial plans can be rolled back")
            applied = {item.action.region_id: item.action for item in receipt.applied}
            rollback_actions = {action.region_id: action for action in rollback_plan.actions}
            if set(rollback_actions) != set(applied):
                raise RackThermError("rollback plan must restore exactly the regions the receipt applied")
            for region_id, action in rollback_actions.items():
                baseline = plan.baseline_airflow.get(region_id, applied[region_id].before)
                if not math.isclose(action.after, baseline, abs_tol=1e-12):
                    raise RackThermError(f"rollback does not restore the original baseline: {region_id}")
            previous_receipt = self.state.applied_plans.get(rollback_plan.plan_id)
            if previous_receipt is not None:
                return Receipt(
                    receipt_id=previous_receipt.receipt_id,
                    plan_id=previous_receipt.plan_id,
                    status=previous_receipt.status,
                    state_version_before=previous_receipt.state_version_before,
                    state_version_after=previous_receipt.state_version_after,
                    applied=previous_receipt.applied,
                    rejected_reason=previous_receipt.rejected_reason,
                    idempotent_replay=True,
                    completed_at_s=now_s,
                )
            rejection = self._validate_plan(rollback_plan)
            if rejection:
                rejected = self._receipt(
                    rollback_plan, PlanStatus.REJECTED, self.state.version, self.state.version, (), now_s, rejection,
                )
                self.state.applied_plans[rollback_plan.plan_id] = rejected
                return rejected
            before_version = self.state.version
            reversed_actions: list[AppliedAction] = []
            for action in rollback_plan.actions:
                self._apply_action(action, rollback_plan)
                reversed_actions.append(AppliedAction(action, now_s, len(reversed_actions)))
            self.state.version += len(reversed_actions)
            self.state.inflight_plans.pop(plan.plan_id, None)
            self.state.applied_plans.pop(plan.plan_id, None)
            result = self._receipt(
                rollback_plan, PlanStatus.ROLLED_BACK, before_version, self.state.version,
                tuple(reversed_actions), now_s, None,
            )
            self.state.applied_plans[rollback_plan.plan_id] = result
            return result

    def _validate_plan(self, plan: Plan) -> str | None:
        if not plan.feasible:
            return "infeasible plan cannot execute"
        if plan.topology_version != self.state.topology_version:
            return "plan topology version is stale"
        if plan.based_on_state_version != self.state.version and plan.plan_id not in self.state.inflight_plans:
            return "plan was based on a stale execution state"
        inflight_regions = {
            item.action.region_id for item in self.state.inflight_plans.get(plan.plan_id, ())
        }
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

    def _apply_action(self, action: Action, plan: Plan) -> None:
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
