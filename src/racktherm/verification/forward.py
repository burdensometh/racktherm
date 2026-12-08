"""Independent forward thermal response and constraint verification.

The verifier also closes the rollback loop: it builds rollback plans that
are themselves checked against topology-version and shared-channel
constraints, and once a rollback has been executed it issues a post-rollback
boundary receipt from the same independent model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from racktherm.model import (
    Action,
    BoundaryReceipt,
    ConstraintResult,
    Estimate,
    Plan,
    PlanStatus,
    RackThermError,
    Receipt,
    VerificationReport,
    VerificationStatus,
    stable_id,
)
from racktherm.topology.graph import TopologySnapshot, incoming_edges


@dataclass(frozen=True, slots=True)
class ForwardConfig:
    duration_s: float = 300.0
    step_s: float = 5.0
    ambient_c: float = 22.0
    airflow_cooling_w: float = 500.0
    strict_receipt: bool = True

    def __post_init__(self) -> None:
        if self.duration_s <= 0 or self.step_s <= 0 or self.step_s > self.duration_s:
            raise RackThermError("invalid forward simulation horizon")
        if self.airflow_cooling_w <= 0:
            raise RackThermError("airflow cooling coefficient must be positive")


class ForwardVerifier:
    """Verify executed effects without reusing planner scoring logic.

    The same independent model also produces the evidence for recovery: a
    constraint-checked rollback plan before execution, and a boundary
    receipt over the rolled-back state after execution.
    """

    MODEL_ID = "racktherm-independent-euler-v1"

    def __init__(self, snapshot: TopologySnapshot, config: ForwardConfig | None = None) -> None:
        self.snapshot = snapshot
        self.config = config or ForwardConfig()
        self._incoming = incoming_edges(snapshot)

    def verify(
        self,
        estimates: Iterable[Estimate],
        plan: Plan,
        receipt: Receipt,
        airflow_after: Mapping[str, float],
        *,
        now_s: float,
    ) -> VerificationReport:
        by_region = {item.region_id: item for item in estimates}
        if set(by_region) != set(self.snapshot.regions):
            raise RackThermError("verification requires one estimate per region")
        if receipt.plan_id != plan.plan_id:
            raise RackThermError("receipt and plan identity differ")
        constraints: list[ConstraintResult] = []
        if self.config.strict_receipt:
            expected = {item.region_id for item in plan.actions}
            applied = set(receipt.applied_region_ids)
            receipt_ok = receipt.status == PlanStatus.APPLIED and expected == applied
            constraints.append(ConstraintResult(
                constraint="receipt-completeness",
                passed=receipt_ok,
                region_id=None,
                observed=f"{receipt.status.value}:{','.join(sorted(applied))}",
                limit=f"applied:{','.join(sorted(expected))}",
                detail="verification only attributes effects that appear in the execution receipt",
            ))
        predicted = self._simulate(by_region, airflow_after)
        for region_id, series in predicted.items():
            region = self.snapshot.regions[region_id]
            peak = max(series)
            constraints.append(ConstraintResult(
                constraint="outlet-temperature",
                passed=peak <= region.max_outlet_c + 1e-9,
                region_id=region_id,
                observed=peak,
                limit=region.max_outlet_c,
                detail="maximum independent forward-predicted outlet temperature",
            ))
            final = series[-1]
            constraints.append(ConstraintResult(
                constraint="finite-response",
                passed=math.isfinite(final),
                region_id=region_id,
                observed=final,
                limit="finite",
                detail="forward state must remain numerically finite",
            ))
        constraints.extend(self._verify_channels(airflow_after))
        constraints.extend(self._verify_actions(plan, receipt, airflow_after))
        failures = [item for item in constraints if not item.passed]
        if failures:
            status = VerificationStatus.FAIL
        elif receipt.status != PlanStatus.APPLIED:
            status = VerificationStatus.INDETERMINATE
        else:
            status = VerificationStatus.PASS
        rollback = self.rollback_plan(plan, receipt, airflow_after, now_s=now_s) if failures and receipt.applied else None
        identity_body = {
            "plan": plan.plan_id,
            "receipt": receipt.receipt_id,
            "model": self.MODEL_ID,
            "constraints": [(item.constraint, item.region_id, item.passed, item.observed) for item in constraints],
        }
        return VerificationReport(
            verification_id=stable_id("verification", identity_body),
            plan_id=plan.plan_id,
            receipt_id=receipt.receipt_id,
            status=status,
            constraints=tuple(constraints),
            predicted_temperatures={key: tuple(value) for key, value in predicted.items()},
            independent_model=self.MODEL_ID,
            rollback=rollback,
        )

    def _simulate(
        self,
        estimates: Mapping[str, Estimate],
        airflow: Mapping[str, float],
    ) -> Mapping[str, list[float]]:
        if set(airflow) != set(self.snapshot.regions):
            raise RackThermError("verification airflow must cover every region")
        state = {region_id: estimate.outlet_c for region_id, estimate in estimates.items()}
        histories = {region_id: [temperature] for region_id, temperature in state.items()}
        steps = int(math.ceil(self.config.duration_s / self.config.step_s))
        for _ in range(steps):
            next_state: dict[str, float] = {}
            for region_id in sorted(self.snapshot.regions):
                region = self.snapshot.regions[region_id]
                incoming = self._incoming[region_id]
                incoming_weight = math.fsum(edge.mixing_weight for edge in incoming)
                inlet = (1.0 - incoming_weight) * self.config.ambient_c
                for edge in incoming:
                    inlet += edge.mixing_weight * state[edge.source]
                current = state[region_id]
                passive_loss = region.thermal_loss_w_per_c * (current - inlet)
                active_cooling = self.config.airflow_cooling_w * airflow[region_id]
                net_w = region.device_heat_w - passive_loss - active_cooling
                delta_c = net_w * self.config.step_s / region.heat_capacity_j_per_c
                next_state[region_id] = current + delta_c
            state = next_state
            for region_id, value in state.items():
                histories[region_id].append(value)
        return histories

    def _verify_channels(self, airflow: Mapping[str, float]) -> list[ConstraintResult]:
        result: list[ConstraintResult] = []
        for channel in sorted(self.snapshot.channels.values(), key=lambda item: item.channel_id):
            demand = math.fsum(airflow[region] * weight for region, weight in channel.region_weights.items())
            result.append(ConstraintResult(
                constraint=f"channel-capacity:{channel.channel_id}",
                passed=demand <= channel.capacity + 1e-12,
                region_id=None,
                observed=demand,
                limit=channel.capacity,
                detail="weighted shared-channel airflow demand",
            ))
        return result

    def _verify_actions(
        self,
        plan: Plan,
        receipt: Receipt,
        airflow_after: Mapping[str, float],
    ) -> list[ConstraintResult]:
        applied = {item.action.region_id: item.action for item in receipt.applied}
        result: list[ConstraintResult] = []
        for action in plan.actions:
            observed = airflow_after[action.region_id]
            expected = action.after if action.region_id in applied else action.before
            result.append(ConstraintResult(
                constraint="executed-airflow",
                passed=math.isclose(observed, expected, abs_tol=1e-12),
                region_id=action.region_id,
                observed=observed,
                limit=expected,
                detail="state is compared with receipt-attributed action, not plan intent alone",
            ))
        return result

    def rollback_plan(
        self,
        plan: Plan,
        receipt: Receipt,
        airflow_after: Mapping[str, float],
        *,
        now_s: float,
    ) -> Plan:
        """Build a rollback plan from the actual receipt state.

        Every action the receipt applied is reversed to its original
        baseline; actions the receipt never applied are not touched.  The
        plan is itself assessed against the topology version and the shared
        channel capacities, so an unsafe rollback is marked infeasible
        instead of being silently proposed.
        """
        if receipt.plan_id != plan.plan_id:
            raise RackThermError("receipt and plan identity differ")
        applied = {item.action.region_id: item.action for item in receipt.applied}
        actions: list[Action] = []
        for region_id in sorted(applied):
            action = applied[region_id]
            baseline = plan.baseline_airflow.get(region_id, action.before)
            actions.append(Action(
                region_id=region_id,
                fan_id=action.fan_id,
                before=airflow_after[region_id],
                after=baseline,
                reason=f"verification rollback for {plan.plan_id}",
                channel_id=action.channel_id,
            ))
        violations = self._rollback_violations(plan, actions, airflow_after)
        body = {"failed": plan.plan_id, "receipt": receipt.receipt_id, "actions": [(a.region_id, a.after) for a in actions]}
        return Plan(
            plan_id=stable_id("rollback", body),
            topology_version=plan.topology_version,
            estimate_revision=plan.estimate_revision,
            based_on_state_version=receipt.state_version_after,
            created_at_s=now_s,
            actions=tuple(actions),
            objective=0.0,
            feasible=not violations,
            violations=tuple(violations),
            baseline_airflow=dict(airflow_after),
        )

    def verify_rollback(
        self,
        estimates: Iterable[Estimate],
        plan: Plan,
        receipt: Receipt,
        rollback_plan: Plan,
        rollback_receipt: Receipt,
        airflow_after: Mapping[str, float],
        *,
        now_s: float,
    ) -> BoundaryReceipt:
        """Issue the post-rollback boundary receipt from the actual state.

        The rolled-back state is re-simulated with the independent forward
        model, so the receipt proves (or disproves) that the thermal
        response and the shared channels are safe after recovery, alongside
        the restoration of every applied action's baseline.
        """
        by_region = {item.region_id: item for item in estimates}
        if set(by_region) != set(self.snapshot.regions):
            raise RackThermError("rollback verification requires one estimate per region")
        if set(airflow_after) != set(self.snapshot.regions):
            raise RackThermError("rollback verification airflow must cover every region")
        if receipt.plan_id != plan.plan_id:
            raise RackThermError("receipt and plan identity differ")
        if rollback_receipt.plan_id != rollback_plan.plan_id:
            raise RackThermError("rollback receipt and rollback plan identity differ")
        constraints: list[ConstraintResult] = []
        applied = {item.action.region_id: item.action for item in receipt.applied}
        rolled = {item.action.region_id for item in rollback_receipt.applied}
        receipt_ok = rollback_receipt.status == PlanStatus.ROLLED_BACK and rolled == set(applied)
        constraints.append(ConstraintResult(
            constraint="rollback-receipt-completeness",
            passed=receipt_ok,
            region_id=None,
            observed=f"{rollback_receipt.status.value}:{','.join(sorted(rolled))}",
            limit=f"rolled_back:{','.join(sorted(applied))}",
            detail="rollback must reverse exactly the regions the execution receipt applied",
        ))
        for region_id in sorted(applied):
            baseline = plan.baseline_airflow.get(region_id, applied[region_id].before)
            observed = airflow_after[region_id]
            constraints.append(ConstraintResult(
                constraint="rollback-baseline",
                passed=math.isclose(observed, baseline, abs_tol=1e-12),
                region_id=region_id,
                observed=observed,
                limit=baseline,
                detail="applied action's original baseline must be restored in the rolled-back state",
            ))
        for action in plan.actions:
            if action.region_id in applied:
                continue
            baseline = plan.baseline_airflow.get(action.region_id, action.before)
            observed = airflow_after[action.region_id]
            constraints.append(ConstraintResult(
                constraint="rollback-untouched",
                passed=math.isclose(observed, baseline, abs_tol=1e-12),
                region_id=action.region_id,
                observed=observed,
                limit=baseline,
                detail="region was never applied; the rollback must not alter it",
            ))
        predicted = self._simulate(by_region, airflow_after)
        for region_id, series in predicted.items():
            region = self.snapshot.regions[region_id]
            peak = max(series)
            constraints.append(ConstraintResult(
                constraint="outlet-temperature",
                passed=peak <= region.max_outlet_c + 1e-9,
                region_id=region_id,
                observed=peak,
                limit=region.max_outlet_c,
                detail="maximum independent forward-predicted outlet temperature after rollback",
            ))
            final = series[-1]
            constraints.append(ConstraintResult(
                constraint="finite-response",
                passed=math.isfinite(final),
                region_id=region_id,
                observed=final,
                limit="finite",
                detail="post-rollback forward state must remain numerically finite",
            ))
        constraints.extend(self._verify_channels(airflow_after))
        status = VerificationStatus.PASS if all(item.passed for item in constraints) else VerificationStatus.FAIL
        identity_body = {
            "plan": plan.plan_id,
            "receipt": receipt.receipt_id,
            "rollback_plan": rollback_plan.plan_id,
            "rollback_receipt": rollback_receipt.receipt_id,
            "model": self.MODEL_ID,
            "constraints": [(item.constraint, item.region_id, item.passed, item.observed) for item in constraints],
        }
        return BoundaryReceipt(
            boundary_id=stable_id("boundary", identity_body),
            plan_id=plan.plan_id,
            receipt_id=receipt.receipt_id,
            rollback_plan_id=rollback_plan.plan_id,
            rollback_receipt_id=rollback_receipt.receipt_id,
            status=status,
            constraints=tuple(constraints),
            predicted_temperatures={key: tuple(value) for key, value in predicted.items()},
            airflow=dict(sorted(airflow_after.items())),
            independent_model=self.MODEL_ID,
            created_at_s=now_s,
        )

    def _rollback_violations(
        self,
        plan: Plan,
        actions: Iterable[Action],
        airflow_after: Mapping[str, float],
    ) -> list[str]:
        violations: list[str] = []
        if plan.topology_version != self.snapshot.version:
            violations.append("topology-version-stale")
        candidate = dict(airflow_after)
        for action in actions:
            candidate[action.region_id] = action.after
            region = self.snapshot.regions.get(action.region_id)
            if region is None:
                violations.append(f"unknown-region:{action.region_id}")
            elif not region.min_airflow <= action.after <= region.max_airflow:
                violations.append(f"region-airflow-bounds:{action.region_id}")
        for channel in sorted(self.snapshot.channels.values(), key=lambda item: item.channel_id):
            demand = math.fsum(candidate[region] * weight for region, weight in channel.region_weights.items())
            if demand > channel.capacity + 1e-12:
                violations.append(f"channel-capacity:{channel.channel_id}")
        return sorted(set(violations))
