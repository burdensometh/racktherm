"""User-facing orchestration API for complete offline workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .estimation import Estimator, EstimatorConfig
from .execution import ExecutionConfig, SimulationExecutor
from .model import (
    Channel,
    Estimate,
    Observation,
    Plan,
    RackThermError,
    Receipt,
    Region,
    ShortageReason,
    VerificationReport,
    to_dict,
)
from .policy import AirflowPlanner, PlannerConfig
from .sensing import ObservationJournal, SensorRegistry, decode_layout, decode_observation
from .topology import AirflowEdge, AirflowGraph, ProjectionIndex, TopologySnapshot
from .verification import ForwardConfig, ForwardVerifier


def topology_from_document(document: Mapping[str, Any]) -> TopologySnapshot:
    version_hint = int(document.get("version", 1))
    graph = AirflowGraph()
    for raw in document.get("regions", []):
        graph.upsert_region(Region(
            region_id=str(raw["region_id"]), rack=str(raw["rack"]),
            u_min=float(raw["u_min"]), u_max=float(raw["u_max"]),
            heat_capacity_j_per_c=float(raw["heat_capacity_j_per_c"]),
            thermal_loss_w_per_c=float(raw["thermal_loss_w_per_c"]),
            max_inlet_c=float(raw["max_inlet_c"]), max_outlet_c=float(raw["max_outlet_c"]),
            device_heat_w=float(raw["device_heat_w"]), fan_id=str(raw["fan_id"]),
            min_airflow=float(raw.get("min_airflow", 0.2)), max_airflow=float(raw.get("max_airflow", 1.0)),
        ))
    for raw in document.get("channels", []):
        graph.upsert_channel(Channel(
            channel_id=str(raw["channel_id"]), capacity=float(raw["capacity"]),
            region_weights={str(key): float(value) for key, value in raw["region_weights"].items()},
        ))
    for raw in document.get("edges", []):
        graph.upsert_edge(AirflowEdge(
            source=str(raw["source"]), target=str(raw["target"]),
            mixing_weight=float(raw["mixing_weight"]), delay_s=float(raw.get("delay_s", 0.0)),
            channel_id=str(raw["channel_id"]) if raw.get("channel_id") is not None else None,
        ))
    snapshot = graph.snapshot()
    # External layout revisions are monotonically meaningful.  The graph's
    # internal edit count is replaced by that revision while retaining an
    # identity over the actual content.
    if version_hint != snapshot.version:
        snapshot = TopologySnapshot(version_hint, snapshot.regions, snapshot.edges, snapshot.channels, snapshot.identity)
    return snapshot


@dataclass(slots=True)
class WorkflowResult:
    estimates: tuple[Estimate, ...]
    plan: Plan
    receipt: Receipt
    verification: VerificationReport

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass(slots=True)
class WindowRun:
    """Outcome of one estimate→plan→(execute→verify) window.

    A ``protection_shortage`` run stops at the planner gate: the failed plan
    and its traceable shortage reasons are returned without ever being handed
    to the executor, so ``receipt`` and ``verification`` are ``None``.
    """

    estimates: tuple[Estimate, ...]
    plan: Plan
    run_status: str
    receipt: Receipt | None = None
    verification: VerificationReport | None = None
    shortages: tuple[ShortageReason, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass(slots=True)
class PlanExplanation:
    """Retained evidence that lets an old plan explain its original judgment.

    The basis estimates are the exact revision the plan was built from; later
    observations may have produced newer revisions without rewriting history.
    """

    plan: Plan
    estimates: tuple[Estimate, ...]
    shortages: tuple[ShortageReason, ...] = field(default_factory=tuple)

    @property
    def estimate_revision(self) -> int:
        return self.plan.estimate_revision

    def narrative(self) -> tuple[str, ...]:
        lines: list[str] = [
            f"plan {self.plan.plan_id} was based on estimate revision {self.plan.estimate_revision} "
            f"(topology {self.plan.topology_version}, state version {self.plan.based_on_state_version}) "
            f"at t={self.plan.created_at_s:g}s",
        ]
        for estimate in sorted(self.estimates, key=lambda item: item.region_id):
            quota = self.plan.protection.quota_for(estimate.region_id) if self.plan.protection else None
            if quota is not None:
                lines.append(
                    f"  {estimate.region_id}: class={quota.protection_class} confidence={estimate.confidence:.2f} "
                    f"outlet={estimate.outlet_c:.2f}C current={quota.current_airflow:.2f} "
                    f"floor={quota.floor_airflow:.2f} requested={quota.requested_airflow:.2f} "
                    f"reserved={quota.reserved_airflow:.2f} reasons={','.join(estimate.reasons) or 'none'}"
                )
            else:
                lines.append(
                    f"  {estimate.region_id}: confidence={estimate.confidence:.2f} "
                    f"outlet={estimate.outlet_c:.2f}C reasons={','.join(estimate.reasons) or 'none'}"
                )
        if self.shortages:
            for shortage in self.shortages:
                lines.append(f"  SHORTAGE {shortage.shortage_id}: {shortage.detail}")
        else:
            lines.append("  all protection quotas fit the shared channel capacities; plan is executable")
        return tuple(lines)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


class RackThermService:
    """In-memory product service with explicit state boundaries."""

    def __init__(
        self,
        snapshot: TopologySnapshot,
        registry: SensorRegistry,
        *,
        max_lateness_s: float = 30.0,
        initial_airflow: Mapping[str, float] | None = None,
        estimator_config: EstimatorConfig | None = None,
        planner_config: PlannerConfig | None = None,
        execution_config: ExecutionConfig | None = None,
        forward_config: ForwardConfig | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.registry = registry
        self.journal = ObservationJournal(max_lateness_s=max_lateness_s)
        self.projection = ProjectionIndex(snapshot, registry)
        self.estimator = Estimator(snapshot, estimator_config)
        self.planner = AirflowPlanner(snapshot, planner_config)
        self.executor = SimulationExecutor(snapshot, initial_airflow, execution_config)
        self.verifier = ForwardVerifier(snapshot, forward_config)
        self._last_estimates: tuple[Estimate, ...] = ()
        self._estimate_revisions: dict[int, tuple[Estimate, ...]] = {}
        self._plans: dict[str, Plan] = {}
        self._plan_basis: dict[str, tuple[Estimate, ...]] = {}
        self._receipts: dict[str, Receipt] = {}

    @classmethod
    def from_documents(
        cls,
        topology: Mapping[str, Any],
        layout: Mapping[str, Any],
        **kwargs: Any,
    ) -> "RackThermService":
        _, sensors = decode_layout(layout)
        return cls(topology_from_document(topology), SensorRegistry(sensors), **kwargs)

    def ingest(self, values: Iterable[Mapping[str, Any] | Observation]) -> tuple[dict[str, Any], ...]:
        results = []
        for value in values:
            observation = value if isinstance(value, Observation) else decode_observation(value)
            # Resolve sensor and calibration metadata before an observation is
            # accepted into the durable logical journal.
            self.registry.get(observation.sensor_id)
            outcome = self.journal.append(observation)
            results.append(to_dict(outcome))
        return tuple(results)

    def estimate(self, *, start_s: float, end_s: float) -> tuple[Estimate, ...]:
        observations = self.journal.between(start_s, end_s)
        projected = self.projection.project(observations)
        estimates = self.estimator.estimate_window(projected, start_s=start_s, end_s=end_s)
        self._last_estimates = estimates
        revision = max(item.revision for item in estimates)
        # Keep every closed revision so an older plan can still be explained
        # against the exact judgment it was made from after confidence recovers.
        self._estimate_revisions[revision] = estimates
        return estimates

    def estimates_for_revision(self, revision: int) -> tuple[Estimate, ...]:
        try:
            return self._estimate_revisions[revision]
        except KeyError as exc:
            raise RackThermError(f"no archived estimates for revision {revision}") from exc

    def create_plan(self, *, now_s: float) -> Plan:
        if not self._last_estimates:
            raise RackThermError("estimate a window before creating a plan")
        plan = self.planner.plan(
            self._last_estimates,
            self.executor.state.copy_airflow(),
            state_version=self.executor.state.version,
            created_at_s=now_s,
        )
        self._plans[plan.plan_id] = plan
        # Pin the exact estimate snapshot the plan was judged against.
        self._plan_basis[plan.plan_id] = self._last_estimates
        return plan

    def explain_plan(self, plan_id: str) -> PlanExplanation:
        """Return the retained basis and quota trace for any stored plan."""
        try:
            plan = self._plans[plan_id]
        except KeyError as exc:
            raise RackThermError(f"unknown plan: {plan_id}") from exc
        basis = self._plan_basis.get(plan_id)
        if basis is None:
            basis = self._estimate_revisions.get(plan.estimate_revision, self._last_estimates)
        if not basis:
            raise RackThermError(f"plan {plan_id} has no retained estimate basis")
        shortages = plan.protection.shortages if plan.protection is not None else ()
        return PlanExplanation(plan=plan, estimates=basis, shortages=tuple(shortages))

    def execute(self, plan_id: str, *, now_s: float, fail_after: int | None = None) -> Receipt:
        try:
            plan = self._plans[plan_id]
        except KeyError as exc:
            raise RackThermError(f"unknown plan: {plan_id}") from exc
        receipt = self.executor.execute(plan, now_s=now_s, fail_after=fail_after)
        self._receipts[receipt.receipt_id] = receipt
        feedback = {item.action.region_id: item.action.delta for item in receipt.applied}
        if feedback:
            self.estimator.apply_execution_feedback(receipt.receipt_id, feedback)
        return receipt

    def resume(self, plan_id: str, *, now_s: float) -> Receipt:
        try:
            plan = self._plans[plan_id]
        except KeyError as exc:
            raise RackThermError(f"unknown plan: {plan_id}") from exc
        receipt = self.executor.resume(plan, now_s=now_s)
        self._receipts[receipt.receipt_id] = receipt
        return receipt

    def verify(self, plan_id: str, receipt_id: str, *, now_s: float) -> VerificationReport:
        try:
            plan = self._plans[plan_id]
            receipt = self._receipts[receipt_id]
        except KeyError as exc:
            raise RackThermError(f"unknown plan or receipt: {exc.args[0]}") from exc
        basis = self._plan_basis.get(plan_id) or self._estimate_revisions.get(plan.estimate_revision)
        if basis is None:
            basis = self._last_estimates
        if not basis:
            raise RackThermError("verification requires the plan's estimate window")
        return self.verifier.verify(
            basis, plan, receipt, self.executor.state.copy_airflow(), now_s=now_s
        )

    def run_window(
        self,
        *,
        start_s: float,
        end_s: float,
        now_s: float,
        fail_after: int | None = None,
    ) -> WindowRun:
        estimates = self.estimate(start_s=start_s, end_s=end_s)
        plan = self.create_plan(now_s=now_s)
        shortages = plan.protection.shortages if plan.protection is not None else ()
        # Hard gate: a plan that cannot honor the class-separated protection
        # quotas returns its traceable shortage and is never handed to the
        # executor.  The executor's own feasibility validation remains as a
        # second boundary for direct callers.
        if shortages or not plan.feasible:
            return WindowRun(
                estimates=estimates,
                plan=plan,
                run_status="protection_shortage",
                receipt=None,
                verification=None,
                shortages=tuple(shortages),
            )
        receipt = self.execute(plan.plan_id, now_s=now_s, fail_after=fail_after)
        verification = self.verify(plan.plan_id, receipt.receipt_id, now_s=now_s)
        return WindowRun(
            estimates=estimates,
            plan=plan,
            run_status="executed",
            receipt=receipt,
            verification=verification,
            shortages=(),
        )

    def status(self) -> dict[str, Any]:
        return {
            "topology_version": self.snapshot.version,
            "topology_identity": self.snapshot.identity,
            "registry_version": self.registry.version,
            "registry_identity": self.registry.identity,
            "journal_size": len(self.journal),
            "watermark": self.journal.watermark,
            "estimate_revision": self.estimator.revision,
            "execution_state_version": self.executor.state.version,
            "airflow": self.executor.state.copy_airflow(),
        }


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: str | Path) -> tuple[Any, ...]:
    values = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RackThermError(f"invalid JSONL at line {line_number}: {exc.msg}") from exc
    return tuple(values)
