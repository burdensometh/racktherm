"""Failure-attributed targeted replanning and bounded recovery loop.

The verifier returns one boolean ``ConstraintResult`` per contract, anchored to
a responsible object:

* ``outlet-temperature`` / ``finite-response`` name a **region**; the only
  direct repair lever is that region's fan.
* ``channel-capacity:<id>`` names a **channel**; repair is a demand reduction
  spread over that channel's weighted members.
* ``receipt-completeness`` names the **execution receipt**; the repair is to
  complete the in-flight plan (resume), not to emit new fan actions.
* ``executed-airflow`` names a region whose applied state diverged from the
  receipt attribution.

``attribute_failures`` turns the flat constraint tuple into typed
:class:`FailureAttribution` records.  :class:`TargetedPlanner` then builds a
repair plan whose actions touch only the responsible scope (plus the minimum
channel-mate adjustments needed to keep a shared channel feasible), leaving
every already-safe region at its latest airflow.  :class:`RecoveryLoop` runs
the deterministic closed sequence

    baseline plan -> execute on the latest state -> independent verify
    -> attribute -> targeted repair -> execute from latest state -> verify ...

Every round records its motivation and the reason for its action.  A repair
signature that was already executed, a round with no legal move, or an
infeasible repair scope stops the loop instead of re-issuing the same plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from racktherm.model import (
    Action,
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
from racktherm.topology.graph import TopologySnapshot

if TYPE_CHECKING:  # pragma: no cover - typing only
    from racktherm.execution.simulator import SimulationExecutor
    from racktherm.policy.planner import AirflowPlanner
    from racktherm.verification.forward import ForwardVerifier


# ---------------------------------------------------------------------------
# Failure attribution
# ---------------------------------------------------------------------------


class FailureKind(str, Enum):
    """Responsibility class of a failed verification constraint."""

    TEMPERATURE = "temperature"
    CHANNEL_CAPACITY = "channel-capacity"
    RECEIPT_COMPLETENESS = "receipt-completeness"
    EXECUTED_AIRFLOW = "executed-airflow"
    OTHER = "other"


class RepairStrategy(str, Enum):
    """The repair lever that can act on an attributed failure."""

    RAISE_REGION_AIRFLOW = "raise-region-airflow"
    REDUCE_CHANNEL_DEMAND = "reduce-channel-demand"
    COMPLETE_RECEIPT = "complete-receipt"
    RECONCILE_STATE = "reconcile-state"
    NONE = "none"


# Terminal / round reason codes surfaced in the recovery log.
REASON_BASELINE = "baseline-plan"
REASON_RECEIPT_COMPLETE = "receipt-completion"
REASON_TEMPERATURE = "targeted-temperature-escalation"
REASON_CHANNEL = "targeted-channel-shedding"
REASON_COMBINED = "targeted-combined-repair"
REASON_STATE_CYCLE = "state-cycle-detected"
STOP_PASS = "verification-passed"
STOP_ROUND_LIMIT = "max-repair-rounds-exhausted"
STOP_NO_PROGRESS = "no-legal-targeted-action"
STOP_LOOP = "duplicate-plan-signature"
STOP_INFEASIBLE = "repair-scope-infeasible"

PHASE_BASELINE = "baseline"
PHASE_RECEIPT = "receipt-completion"
PHASE_TARGETED = "targeted-repair"
PHASE_TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class FailureAttribution:
    """A failed constraint bound to the object responsible for repairing it."""

    constraint: str
    kind: FailureKind
    strategy: RepairStrategy
    target_type: str  # "region" | "channel" | "receipt" | "report"
    target_id: str | None
    region_ids: tuple[str, ...]
    observed: float | str
    limit: float | str
    detail: str

    @property
    def is_temperature(self) -> bool:
        return self.kind is FailureKind.TEMPERATURE

    @property
    def is_channel(self) -> bool:
        return self.kind is FailureKind.CHANNEL_CAPACITY

    @property
    def is_receipt(self) -> bool:
        return self.kind is FailureKind.RECEIPT_COMPLETENESS


def attribute_failures(
    report: VerificationReport,
    snapshot: TopologySnapshot,
    *,
    plan: Plan | None = None,
    receipt: Receipt | None = None,
) -> tuple[FailureAttribution, ...]:
    """Attribute every failed constraint in ``report`` to a responsible object.

    The returned tuple is deterministically ordered by the report's constraint
    order; callers deduplicate the region/channel scope.  When ``plan`` and
    ``receipt`` are supplied, a receipt-completeness failure also records the
    exact regions whose actions never reached the receipt.
    """
    attributes: list[FailureAttribution] = []
    for constraint in report.constraints:
        if constraint.passed:
            continue
        attributed = _attribute_one(constraint, report, snapshot, plan, receipt)
        if attributed is not None:
            attributes.append(attributed)
    return tuple(attributes)


# Descriptive alias for callers that prefer the classify vocabulary.
classify_failures = attribute_failures
attribute_constraints = attribute_failures


def _attribute_one(
    constraint: ConstraintResult,
    report: VerificationReport,
    snapshot: TopologySnapshot,
    plan: Plan | None,
    receipt: Receipt | None,
) -> FailureAttribution | None:
    name = constraint.constraint
    if name == "receipt-completeness":
        missing: tuple[str, ...] = ()
        if plan is not None and receipt is not None:
            expected = {action.region_id for action in plan.actions}
            applied = set(receipt.applied_region_ids)
            missing = tuple(sorted(expected - applied))
        return FailureAttribution(
            constraint=name,
            kind=FailureKind.RECEIPT_COMPLETENESS,
            strategy=RepairStrategy.COMPLETE_RECEIPT,
            target_type="receipt",
            target_id=report.receipt_id,
            region_ids=missing,
            observed=constraint.observed,
            limit=constraint.limit,
            detail=constraint.detail,
        )
    if name.startswith("channel-capacity:"):
        channel_id = name.split(":", 1)[1]
        channel = snapshot.channels.get(channel_id)
        members = tuple(sorted(channel.region_weights)) if channel is not None else ()
        return FailureAttribution(
            constraint=name,
            kind=FailureKind.CHANNEL_CAPACITY,
            strategy=RepairStrategy.REDUCE_CHANNEL_DEMAND,
            target_type="channel",
            target_id=channel_id,
            region_ids=members,
            observed=constraint.observed,
            limit=constraint.limit,
            detail=constraint.detail,
        )
    if name == "outlet-temperature" or name == "finite-response":
        region_id = constraint.region_id or ""
        return FailureAttribution(
            constraint=name,
            kind=FailureKind.TEMPERATURE,
            strategy=RepairStrategy.RAISE_REGION_AIRFLOW,
            target_type="region",
            target_id=constraint.region_id,
            region_ids=(region_id,) if region_id else (),
            observed=constraint.observed,
            limit=constraint.limit,
            detail=constraint.detail,
        )
    if name == "executed-airflow":
        region_id = constraint.region_id or ""
        return FailureAttribution(
            constraint=name,
            kind=FailureKind.EXECUTED_AIRFLOW,
            strategy=RepairStrategy.RECONCILE_STATE,
            target_type="region",
            target_id=constraint.region_id,
            region_ids=(region_id,) if region_id else (),
            observed=constraint.observed,
            limit=constraint.limit,
            detail=constraint.detail,
        )
    return FailureAttribution(
        constraint=name,
        kind=FailureKind.OTHER,
        strategy=RepairStrategy.NONE,
        target_type="report",
        target_id=report.verification_id,
        region_ids=(),
        observed=constraint.observed,
        limit=constraint.limit,
        detail=constraint.detail,
    )


# ---------------------------------------------------------------------------
# Signatures used by the anti-loop guard
# ---------------------------------------------------------------------------


def action_signature(plan: Plan | Sequence[Action]) -> tuple[tuple[str, float], ...]:
    """Content signature of a plan's target assignment (region -> after)."""
    actions = plan.actions if isinstance(plan, Plan) else tuple(plan)
    return tuple(sorted((action.region_id, float(action.after)) for action in actions))


def airflow_signature(airflow: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """Content signature of a complete airflow state."""
    return tuple(sorted((str(region_id), float(value)) for region_id, value in airflow.items()))


# ---------------------------------------------------------------------------
# Targeted planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TargetedRepair:
    """The targeted plan plus diagnostics about scope that could not move."""

    plan: Plan
    blocked: tuple[str, ...] = ()
    addressed_constraints: tuple[str, ...] = ()


class TargetedPlanner:
    """Plan one bounded repair step per responsible region.

    Unlike :class:`~racktherm.policy.planner.AirflowPlanner`, this planner does
    not re-derive targets for the whole fleet from the original estimates.  It
    starts from the *latest* execution airflow and moves only regions named by
    failure attributions (plus the minimum set of shared-channel members that
    must shed one discrete level to keep a channel feasible).  Every emitted
    action is one legal level step so the executor's step contract accepts it.
    """

    def __init__(self, planner: "AirflowPlanner") -> None:
        self.planner = planner
        self.snapshot: TopologySnapshot = planner.snapshot
        self.config = planner.config

    def plan_targeted(
        self,
        attributions: Sequence[FailureAttribution],
        estimates: Iterable[Estimate],
        current_airflow: Mapping[str, float],
        *,
        state_version: int,
        created_at_s: float,
        max_step: float | None = None,
    ) -> Plan:
        """Convenience wrapper returning just the :class:`Plan`."""
        return self.plan_repair(
            attributions,
            estimates,
            current_airflow,
            state_version=state_version,
            created_at_s=created_at_s,
            max_step=max_step,
        ).plan

    def plan_repair(
        self,
        attributions: Sequence[FailureAttribution],
        estimates: Iterable[Estimate],
        current_airflow: Mapping[str, float],
        *,
        state_version: int,
        created_at_s: float,
        max_step: float | None = None,
    ) -> TargetedRepair:
        by_region = {item.region_id: item for item in estimates}
        missing = set(self.snapshot.regions) - set(by_region)
        if missing:
            raise RackThermError(f"missing estimates for regions: {sorted(missing)}")
        if any(item.topology_version != self.snapshot.version for item in by_region.values()):
            raise RackThermError("estimate topology does not match planner topology")
        if set(current_airflow) != set(self.snapshot.regions):
            raise RackThermError("current airflow must cover exactly the topology regions")
        step_limit = float(self.config.max_step if max_step is None else max_step)
        if not math.isfinite(step_limit) or step_limit <= 0:
            raise RackThermError("repair step limit must be positive")

        changes: dict[str, float] = {}
        reasons: dict[str, str] = {}
        blocked: list[str] = []
        addressed: set[str] = set()

        temp_attrs = [attr for attr in attributions if attr.kind is FailureKind.TEMPERATURE]
        for attr in attributions:
            addressed.add(attr.constraint)

        # 1) Temperature responsibility: one upward discrete step for the named
        #    region only.  Already-safe regions are never considered.
        for region_id in sorted({attr.target_id for attr in temp_attrs if attr.target_id}):
            region = self.snapshot.regions[region_id]
            current = float(current_airflow[region_id])
            if not region.min_airflow <= current <= region.max_airflow:
                raise RackThermError(f"current airflow outside region bounds: {region_id}")
            target = self._next_level(region_id, current, direction="up", step_limit=step_limit)
            if target is None:
                blocked.append(
                    f"{region_id}: temperature constraint unresolved and no higher legal "
                    f"level within step {step_limit:g} (current={current:g}, max={region.max_airflow:g})"
                )
                continue
            changes[region_id] = target
            source = next((attr for attr in temp_attrs if attr.target_id == region_id), None)
            if source is not None:
                reasons[region_id] = (
                    f"targeted temperature repair for {source.constraint} "
                    f"(observed peak {source.observed}, limit {source.limit}); "
                    f"raise {region_id} {current:g}->{target:g}"
                )
            else:
                reasons[region_id] = f"targeted temperature repair: raise {region_id} {current:g}->{target:g}"

        # 2) Channel responsibility / feasibility: after the targeted raises,
        #    resolve every over-demand channel with one-level sheds on member
        #    regions that are not already committed to a repair move.  The
        #    coolest, highest-confidence members are shed first so thermally
        #    vulnerable regions keep their airflow (same policy as the base
        #    planner's channel pressure resolution).
        candidate = dict(current_airflow)
        for region_id, target in changes.items():
            candidate[region_id] = target
        violations: list[str] = []
        for channel in sorted(self.snapshot.channels.values(), key=lambda item: item.channel_id):
            demand = self._demand(channel, candidate)
            if demand <= channel.capacity + 1e-12:
                continue
            while demand > channel.capacity + 1e-12:
                eligible = [
                    region_id
                    for region_id in channel.region_weights
                    if region_id not in changes
                    and self._next_level(region_id, float(current_airflow[region_id]),
                                         direction="down", step_limit=step_limit) is not None
                ]
                if not eligible:
                    violations.append(f"channel-capacity:{channel.channel_id}")
                    break
                eligible.sort(key=lambda region_id: (
                    by_region[region_id].outlet_c,
                    -by_region[region_id].confidence,
                    region_id,
                ))
                shed_region = eligible[0]
                current = float(current_airflow[shed_region])
                target = self._next_level(shed_region, current, direction="down", step_limit=step_limit)
                assert target is not None  # guarded by the eligibility test
                old_candidate = candidate[shed_region]
                changes[shed_region] = target
                candidate[shed_region] = target
                demand -= (old_candidate - target) * channel.region_weights[shed_region]
                reasons[shed_region] = (
                    f"targeted channel repair for {channel.channel_id} "
                    f"(demand {demand + (old_candidate - target) * channel.region_weights[shed_region]:g} "
                    f"> capacity {channel.capacity:g}); shed {shed_region} {current:g}->{target:g}"
                )
                addressed.add(f"channel-capacity:{channel.channel_id}")

        actions = tuple(
            Action(
                region_id=region_id,
                fan_id=self.snapshot.regions[region_id].fan_id,
                before=float(current_airflow[region_id]),
                after=changes[region_id],
                reason=reasons.get(region_id, "targeted repair"),
                channel_id=self.planner._primary_channel(region_id),
            )
            for region_id in sorted(changes)
            if not math.isclose(float(current_airflow[region_id]), changes[region_id], abs_tol=1e-12)
        )
        targets_full = dict(current_airflow)
        targets_full.update(changes)
        objective = self.planner.score(by_region, targets_full, current_airflow)
        identity_body: dict[str, Any] = {
            "kind": "targeted-plan",
            "topology": self.snapshot.identity,
            "revision": max(item.revision for item in by_region.values()),
            "state_version": state_version,
            "created_at_s": created_at_s,
            "motivations": sorted(attr.constraint for attr in attributions),
            "actions": [(item.region_id, item.before, item.after) for item in actions],
        }
        plan = Plan(
            plan_id=stable_id("targeted-plan", identity_body),
            topology_version=self.snapshot.version,
            estimate_revision=max(item.revision for item in by_region.values()),
            based_on_state_version=state_version,
            created_at_s=created_at_s,
            actions=actions,
            objective=objective,
            feasible=not violations,
            violations=tuple(sorted(set(violations))),
            baseline_airflow=dict(sorted(current_airflow.items())),
        )
        return TargetedRepair(plan=plan, blocked=tuple(blocked), addressed_constraints=tuple(sorted(addressed)))

    def _next_level(
        self,
        region_id: str,
        current: float,
        *,
        direction: str,
        step_limit: float,
    ) -> float | None:
        region = self.snapshot.regions[region_id]
        candidates = [
            level
            for level in self.config.levels
            if region.min_airflow <= level <= region.max_airflow
            and abs(level - current) > 1e-12
            and abs(level - current) <= step_limit + 1e-12
            and (level > current if direction == "up" else level < current)
        ]
        if not candidates:
            return None
        return min(candidates) if direction == "up" else max(candidates)

    @staticmethod
    def _demand(channel: Any, airflow: Mapping[str, float]) -> float:
        return math.fsum(airflow[region] * weight for region, weight in channel.region_weights.items())


# Alternative planner name for callers that think of the targeted repair step
# as the recovery planner.
RecoveryPlanner = TargetedPlanner


# ---------------------------------------------------------------------------
# Recovery log and loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecoveryRound:
    """One recorded recovery step with its causal motivation and outcome."""

    round_index: int
    at_s: float
    phase: str
    reason_code: str
    reason: str
    plan: Plan | None
    receipt: Receipt | None
    report: VerificationReport | None
    motivations: tuple[FailureAttribution, ...]
    signature: tuple[tuple[str, float], ...]

    @property
    def failures(self) -> tuple[ConstraintResult, ...]:
        return self.report.failures if self.report is not None else ()

    @property
    def verification_status(self) -> str | None:
        return self.report.status.value if self.report is not None else None


@dataclass(frozen=True, slots=True)
class RecoveryConfig:
    """Bounds for the failure-driven loop.

    ``max_repair_rounds`` counts repair/consolidation rounds after the initial
    baseline plan.  The loop always terminates on PASS, on a duplicate/no-op
    signature, or when the budget is exhausted.
    """

    max_repair_rounds: int = 4
    now_step_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.max_repair_rounds, int) or self.max_repair_rounds < 0:
            raise RackThermError("max_repair_rounds must be a non-negative integer")
        if not math.isfinite(self.now_step_s) or self.now_step_s <= 0:
            raise RackThermError("recovery time step must be positive and finite")


class RecoveryStatus(str, Enum):
    RECOVERED = "recovered"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    """Complete evidence for one recovery run, including every round reason."""

    recovery_id: str
    status: RecoveryStatus
    stop_reason: str
    config: RecoveryConfig
    estimates: tuple[Estimate, ...]
    rounds: tuple[RecoveryRound, ...]
    diagnostics: tuple[str, ...] = ()

    @property
    def recovered(self) -> bool:
        return self.status is RecoveryStatus.RECOVERED

    @property
    def round_count(self) -> int:
        return len(self.rounds)

    @property
    def last_round(self) -> RecoveryRound | None:
        return self.rounds[-1] if self.rounds else None

    @property
    def executed_round(self) -> RecoveryRound | None:
        """Last round that actually produced an execution receipt."""
        for round_record in reversed(self.rounds):
            if round_record.receipt is not None and round_record.plan is not None:
                return round_record
        return None

    @property
    def final_plan(self) -> Plan | None:
        round_record = self.executed_round
        return round_record.plan if round_record is not None else None

    @property
    def final_receipt(self) -> Receipt | None:
        round_record = self.executed_round
        return round_record.receipt if round_record is not None else None

    @property
    def final_report(self) -> VerificationReport | None:
        round_record = self.executed_round
        return round_record.report if round_record is not None else None

    def round_reasons(self) -> tuple[str, ...]:
        return tuple(f"round {item.round_index} [{item.phase}] {item.reason_code}: {item.reason}"
                     for item in self.rounds)


class RecoveryLoop:
    """Drive plan/execute/verify until the independent report passes or the
    anti-loop / budget guards stop the recovery with a full round log."""

    def __init__(
        self,
        planner: "AirflowPlanner",
        executor: "SimulationExecutor",
        verifier: "ForwardVerifier",
        config: RecoveryConfig | None = None,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self.config = config or RecoveryConfig()
        self.targeter = TargetedPlanner(planner)

    def run(
        self,
        estimates: Sequence[Estimate],
        *,
        now_s: float,
        fail_after: int | None = None,
    ) -> RecoveryResult:
        estimates_tuple = tuple(estimates)
        rounds: list[RecoveryRound] = []
        seen_plan_signatures: set[tuple[tuple[str, float], ...]] = set()
        seen_state_signatures: set[tuple[tuple[str, float], ...]] = set()
        current_at = float(now_s)

        # Round 0: the normal state-bound baseline plan.  Its failure report is
        # what attributes the first targeted repair scope.
        plan = self.planner.plan(
            estimates_tuple,
            self.executor.state.copy_airflow(),
            state_version=self.executor.state.version,
            created_at_s=current_at,
        )
        receipt = self.executor.execute(plan, now_s=current_at, fail_after=fail_after)
        report = self.verifier.verify(
            estimates_tuple, plan, receipt, self.executor.state.copy_airflow(), now_s=current_at
        )
        baseline_signature = action_signature(plan)
        seen_plan_signatures.add(baseline_signature)
        seen_state_signatures.add(airflow_signature(self.executor.state.copy_airflow()))
        rounds.append(RecoveryRound(
            round_index=0,
            at_s=current_at,
            phase=PHASE_BASELINE,
            reason_code=REASON_BASELINE,
            reason="baseline topology- and latest-state-bound plan executed; "
                   f"verification status={report.status.value}",
            plan=plan,
            receipt=receipt,
            report=report,
            motivations=(),
            signature=baseline_signature,
        ))
        if report.status is VerificationStatus.PASS:
            return self._result(RecoveryStatus.RECOVERED, STOP_PASS, rounds, estimates_tuple)

        stop_reason = STOP_ROUND_LIMIT
        diagnostics: list[str] = []
        for round_index in range(1, self.config.max_repair_rounds + 1):
            current_at += self.config.now_step_s
            attributes = attribute_failures(
                report, self.planner.snapshot, plan=plan, receipt=receipt
            )

            # Receipt completeness is repaired by completing the in-flight plan;
            # it must not fan out new region actions.
            if (
                receipt.status is PlanStatus.PARTIAL
                and plan.plan_id in self.executor.state.inflight_plans
            ):
                integrity = tuple(
                    attr for attr in attributes if attr.kind is FailureKind.RECEIPT_COMPLETENESS
                )
                receipt = self.executor.resume(plan, now_s=current_at)
                report = self.verifier.verify(
                    estimates_tuple, plan, receipt,
                    self.executor.state.copy_airflow(), now_s=current_at,
                )
                rounds.append(RecoveryRound(
                    round_index=round_index,
                    at_s=current_at,
                    phase=PHASE_RECEIPT,
                    reason_code=REASON_RECEIPT_COMPLETE,
                    reason=f"resumed partial receipt for plan {plan.plan_id}; "
                           f"receipt status={receipt.status.value}; applied regions="
                           f"{','.join(receipt.applied_region_ids) or 'none'}",
                    plan=plan,
                    receipt=receipt,
                    report=report,
                    motivations=integrity,
                    signature=action_signature(plan),
                ))
                seen_state_signatures.add(airflow_signature(self.executor.state.copy_airflow()))
                if report.status is VerificationStatus.PASS:
                    return self._result(RecoveryStatus.RECOVERED, STOP_PASS, rounds, estimates_tuple)
                # The refreshed report drives the next targeted repair round.
                continue

            repair = self.targeter.plan_repair(
                attributes,
                estimates_tuple,
                self.executor.state.copy_airflow(),
                state_version=self.executor.state.version,
                created_at_s=current_at,
                max_step=getattr(self.executor.config, "max_step", None),
            )
            candidate = repair.plan
            candidate_signature = action_signature(candidate)

            if not candidate.actions:
                stop_reason = STOP_NO_PROGRESS
                diagnostics.extend(repair.blocked)
                rounds.append(RecoveryRound(
                    round_index=round_index,
                    at_s=current_at,
                    phase=PHASE_TERMINAL,
                    reason_code=STOP_NO_PROGRESS,
                    reason="attributed failures have no legal one-step repair: "
                           + ("; ".join(repair.blocked) if repair.blocked else "empty repair scope"),
                    plan=candidate,
                    receipt=None,
                    report=report,
                    motivations=attributes,
                    signature=candidate_signature,
                ))
                break

            if candidate_signature in seen_plan_signatures:
                stop_reason = STOP_LOOP
                rounds.append(RecoveryRound(
                    round_index=round_index,
                    at_s=current_at,
                    phase=PHASE_TERMINAL,
                    reason_code=STOP_LOOP,
                    reason=f"repair signature {list(candidate_signature)} was already executed; "
                           "refusing to re-run the same plan",
                    plan=candidate,
                    receipt=None,
                    report=report,
                    motivations=attributes,
                    signature=candidate_signature,
                ))
                break

            if not candidate.feasible:
                stop_reason = STOP_INFEASIBLE
                rounds.append(RecoveryRound(
                    round_index=round_index,
                    at_s=current_at,
                    phase=PHASE_TERMINAL,
                    reason_code=STOP_INFEASIBLE,
                    reason="targeted repair cannot satisfy every shared channel within one "
                           f"legal step; violations={','.join(candidate.violations)}",
                    plan=candidate,
                    receipt=None,
                    report=report,
                    motivations=attributes,
                    signature=candidate_signature,
                ))
                break

            receipt = self.executor.execute(candidate, now_s=current_at)
            report = self.verifier.verify(
                estimates_tuple, candidate, receipt,
                self.executor.state.copy_airflow(), now_s=current_at,
            )
            seen_plan_signatures.add(candidate_signature)
            state_signature = airflow_signature(self.executor.state.copy_airflow())
            if state_signature in seen_state_signatures:
                stop_reason = STOP_LOOP
                rounds.append(RecoveryRound(
                    round_index=round_index,
                    at_s=current_at,
                    phase=PHASE_TARGETED,
                    reason_code=REASON_STATE_CYCLE,
                    reason="execution returned to a previously observed airflow state; "
                           "stopping to avoid cycling the same adjustment",
                    plan=candidate,
                    receipt=receipt,
                    report=report,
                    motivations=attributes,
                    signature=candidate_signature,
                ))
                break
            seen_state_signatures.add(state_signature)

            reason_code, description = self._describe_repair(attributes, repair, receipt)
            rounds.append(RecoveryRound(
                round_index=round_index,
                at_s=current_at,
                phase=PHASE_TARGETED,
                reason_code=reason_code,
                reason=description,
                plan=candidate,
                receipt=receipt,
                report=report,
                motivations=attributes,
                signature=candidate_signature,
            ))
            if report.status is VerificationStatus.PASS:
                return self._result(RecoveryStatus.RECOVERED, STOP_PASS, rounds, estimates_tuple)

        return self._result(
            RecoveryStatus.UNRESOLVED, stop_reason, rounds, estimates_tuple,
            diagnostics=tuple(diagnostics),
        )

    @staticmethod
    def _describe_repair(
        attributes: Sequence[FailureAttribution],
        repair: TargetedRepair,
        receipt: Receipt,
    ) -> tuple[str, str]:
        kinds = {attr.kind for attr in attributes}
        has_temperature = FailureKind.TEMPERATURE in kinds
        has_channel = FailureKind.CHANNEL_CAPACITY in kinds
        if has_temperature and has_channel:
            code = REASON_COMBINED
        elif has_channel:
            code = REASON_CHANNEL
        else:
            code = REASON_TEMPERATURE
        changes = "; ".join(
            f"{action.region_id}:{action.before:g}->{action.after:g}"
            for action in repair.plan.actions
        )
        status = receipt.status.value
        return code, f"executed targeted repair [{code}] receipt={receipt.receipt_id} status={status}; moves: {changes}"

    def _result(
        self,
        status: RecoveryStatus,
        stop_reason: str,
        rounds: list[RecoveryRound],
        estimates: tuple[Estimate, ...],
        *,
        diagnostics: tuple[str, ...] = (),
    ) -> RecoveryResult:
        body = {
            "status": status.value,
            "stop_reason": stop_reason,
            "rounds": [
                (item.round_index, item.phase, item.reason_code,
                 item.plan.plan_id if item.plan is not None else None,
                 item.receipt.receipt_id if item.receipt is not None else None,
                 item.verification_status)
                for item in rounds
            ],
        }
        return RecoveryResult(
            recovery_id=stable_id("recovery", body),
            status=status,
            stop_reason=stop_reason,
            config=self.config,
            estimates=estimates,
            rounds=tuple(rounds),
            diagnostics=diagnostics,
        )


# Alternative orchestrator name for callers that prefer the orchestration term.
RecoveryOrchestrator = RecoveryLoop
