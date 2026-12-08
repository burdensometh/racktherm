"""User-facing orchestration API for complete offline workflows."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .estimation import Estimator, EstimatorConfig
from .execution import ExecutionConfig, RampExecutor, SimulationExecutor
from .model import (
    Channel,
    Estimate,
    Observation,
    Plan,
    RackThermError,
    RampPlan,
    RampReceipt,
    Receipt,
    Region,
    VerificationReport,
    to_dict,
)
from .policy import AirflowPlanner, PlannerConfig, RampConfig, RampPlanner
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
class RampWorkflowResult:
    """Outcome of an estimate -> full destination -> recoverable ramp run."""

    estimates: tuple[Estimate, ...]
    destination_plan: Plan
    ramp: RampReceipt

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
        ramp_max_step = (
            execution_config.max_step
            if execution_config is not None
            else ExecutionConfig().max_step
        )
        # The ramp manager shares the service's single execution state machine
        # so ordinary plans and ramp steps observe the same airflow/version.
        self.ramp_executor = RampExecutor(
            snapshot,
            config=RampConfig(max_step=ramp_max_step),
            executor=self.executor,
        )
        # Let SimulationExecutor's own ramp facade delegate to this same
        # manager so service-level and executor-level ramp calls share runs.
        self.executor._racktherm_ramp_manager = self.ramp_executor
        self.verifier = ForwardVerifier(snapshot, forward_config)
        self._last_estimates: tuple[Estimate, ...] = ()
        self._plans: dict[str, Plan] = {}
        self._ramps: dict[str, RampPlan] = {}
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
        self._last_estimates = self.estimator.estimate_window(projected, start_s=start_s, end_s=end_s)
        return self._last_estimates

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
        return plan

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

    # ------------------------------------------------------------- ramp API
    def plan_destination(self, *, now_s: float) -> Plan:
        """Plan the full safety endpoint (may exceed one step rate limit)."""
        if not self._last_estimates:
            raise RackThermError("estimate a window before creating a plan")
        plan = self.planner.plan_destination(
            self._last_estimates,
            self.executor.state.copy_airflow(),
            state_version=self.executor.state.version,
            created_at_s=now_s,
        )
        self._plans[plan.plan_id] = plan
        return plan

    def build_ramp(self, plan: str | Plan) -> RampPlan:
        """Decompose a stored plan id or a plan object into a ramp schedule."""
        target = self._resolve_plan(plan)
        ramp = RampPlanner(
            self.snapshot, RampConfig(max_step=self.executor.config.max_step)
        ).decompose(target)
        self._ramps[ramp.ramp_id] = ramp
        return ramp

    def start_ramp(
        self,
        plan: str | Plan | RampPlan,
        *,
        now_s: float,
        fail_after: int | None = None,
        fail_after_steps: int | None = None,
        thermal_guard=None,
        temperature_probe=None,
        temperature_readings=None,
    ) -> RampReceipt:
        """Start a recoverable ramp for a destination plan.

        Pass ``fail_after`` (or ``fail_after_steps``) to commit only that many
        ramp steps before returning a ``partial`` receipt; continue with
        :meth:`resume_ramp`.  A thermal guard/probe/readings input stops the
        ramp on temperature deterioration and attaches a rollback plan.
        """
        if isinstance(plan, RampPlan):
            ramp_plan = plan
            self._ramps[ramp_plan.ramp_id] = ramp_plan
        else:
            ramp_plan = self.build_ramp(plan)
        receipt = self.ramp_executor.start(
            ramp_plan,
            now_s=now_s,
            fail_after=fail_after,
            fail_after_steps=fail_after_steps,
            thermal_guard=thermal_guard,
            temperature_probe=temperature_probe,
            temperature_readings=temperature_readings,
        )
        self._record_ramp_receipts(receipt)
        return receipt

    run_ramp = start_ramp
    execute_ramp = start_ramp

    def resume_ramp(
        self,
        ramp_id: str | RampReceipt,
        *,
        now_s: float,
        fail_after: int | None = None,
        fail_after_steps: int | None = None,
        thermal_guard=None,
        temperature_probe=None,
        temperature_readings=None,
    ) -> RampReceipt:
        """Resume a ramp from its last committed step (idempotent replay)."""
        key = ramp_id.ramp_id if isinstance(ramp_id, RampReceipt) else ramp_id
        receipt = self.ramp_executor.resume(
            key,
            now_s=now_s,
            fail_after=fail_after,
            fail_after_steps=fail_after_steps,
            thermal_guard=thermal_guard,
            temperature_probe=temperature_probe,
            temperature_readings=temperature_readings,
        )
        self._record_ramp_receipts(receipt)
        return receipt

    continue_ramp = resume_ramp

    def rollback_ramp(self, ramp_id: str | RampReceipt, *, now_s: float) -> RampReceipt:
        """Reverse all committed ramp steps and mark the ramp rolled back."""
        key = ramp_id.ramp_id if isinstance(ramp_id, RampReceipt) else ramp_id
        receipt = self.ramp_executor.rollback(key, now_s=now_s)
        self._record_ramp_receipts(receipt)
        return receipt

    def run_ramp_window(
        self,
        *,
        start_s: float,
        end_s: float,
        now_s: float,
        fail_after: int | None = None,
        fail_after_steps: int | None = None,
        thermal_guard=None,
        temperature_probe=None,
        temperature_readings=None,
    ) -> RampWorkflowResult:
        """Estimate a window, plan the full destination and run its ramp."""
        estimates = self.estimate(start_s=start_s, end_s=end_s)
        destination = self.plan_destination(now_s=now_s)
        ramp = self.start_ramp(
            destination,
            now_s=now_s,
            fail_after=fail_after,
            fail_after_steps=fail_after_steps,
            thermal_guard=thermal_guard,
            temperature_probe=temperature_probe,
            temperature_readings=temperature_readings,
        )
        return RampWorkflowResult(estimates, destination, ramp)

    def _resolve_plan(self, plan: str | Plan) -> Plan:
        if isinstance(plan, Plan):
            return plan
        try:
            return self._plans[str(plan)]
        except KeyError as exc:
            raise RackThermError(f"unknown plan: {plan}") from exc

    def _record_ramp_receipts(self, ramp_receipt: RampReceipt) -> None:
        for receipt in ramp_receipt.receipts:
            self._receipts[receipt.receipt_id] = receipt
            feedback = {item.action.region_id: item.action.delta for item in receipt.applied}
            if feedback:
                # The estimator dedupes feedback by receipt identity.
                self.estimator.apply_execution_feedback(receipt.receipt_id, feedback)
        if ramp_receipt.rollback_receipt is not None:
            self._receipts[ramp_receipt.rollback_receipt.receipt_id] = ramp_receipt.rollback_receipt

    def verify(self, plan_id: str, receipt_id: str, *, now_s: float) -> VerificationReport:
        try:
            plan = self._plans[plan_id]
            receipt = self._receipts[receipt_id]
        except KeyError as exc:
            raise RackThermError(f"unknown plan or receipt: {exc.args[0]}") from exc
        if not self._last_estimates:
            raise RackThermError("verification requires the plan's estimate window")
        return self.verifier.verify(
            self._last_estimates, plan, receipt, self.executor.state.copy_airflow(), now_s=now_s
        )

    def run_window(
        self,
        *,
        start_s: float,
        end_s: float,
        now_s: float,
        fail_after: int | None = None,
    ) -> WorkflowResult:
        estimates = self.estimate(start_s=start_s, end_s=end_s)
        plan = self.create_plan(now_s=now_s)
        receipt = self.execute(plan.plan_id, now_s=now_s, fail_after=fail_after)
        verification = self.verify(plan.plan_id, receipt.receipt_id, now_s=now_s)
        return WorkflowResult(estimates, plan, receipt, verification)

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
