"""User-facing orchestration API for complete offline workflows."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .estimation import Estimator, EstimatorConfig
from .execution import ExecutionConfig, SimulationExecutor
from .model import Channel, Estimate, Observation, Plan, RackThermError, Receipt, Region, VerificationReport, to_dict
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
class LateRevisionResult:
    """Outcome of a bounded late-revision batch.

    ``outcomes`` mirrors ingestion decisions.  ``windows`` lists the reopened
    window boundaries, ``estimates`` holds the replayed estimates for the newest
    window, and ``revision`` is the estimator's monotonic revision after replay.
    """

    outcomes: tuple[dict[str, Any], ...]
    windows: tuple[tuple[float, float], ...]
    estimates: tuple[Estimate, ...]
    revision: int
    revised: bool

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
        revision_lateness_s: float = 0.0,
        initial_airflow: Mapping[str, float] | None = None,
        estimator_config: EstimatorConfig | None = None,
        planner_config: PlannerConfig | None = None,
        execution_config: ExecutionConfig | None = None,
        forward_config: ForwardConfig | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.registry = registry
        self.journal = ObservationJournal(
            max_lateness_s=max_lateness_s, revision_lateness_s=revision_lateness_s
        )
        self.projection = ProjectionIndex(snapshot, registry)
        self.estimator = Estimator(snapshot, estimator_config)
        self.planner = AirflowPlanner(snapshot, planner_config)
        self.executor = SimulationExecutor(snapshot, initial_airflow, execution_config)
        self.verifier = ForwardVerifier(snapshot, forward_config)
        self._last_estimates: tuple[Estimate, ...] = ()
        self._plans: dict[str, Plan] = {}
        self._receipts: dict[str, Receipt] = {}
        self._late_revisions: list[dict[str, Any]] = []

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

    def ingest_late(
        self,
        values: Iterable[Mapping[str, Any] | Observation],
        *,
        late_revision_s: float | None = None,
    ) -> "LateRevisionResult":
        """Accept bounded late observations and reopen only affected windows.

        The journal retains the bounded acceptance rule; this method then maps
        every accepted late observation to the estimated windows whose event
        range contains it.  Only those windows and the contiguous chain after
        them are replayed.  If nothing was computed yet, the observations are
        simply available to the next normal estimation.
        """
        accepted: list[Observation] = []
        outcomes: list[dict[str, Any]] = []
        for value in values:
            observation = value if isinstance(value, Observation) else decode_observation(value)
            self.registry.get(observation.sensor_id)
            outcome = self.journal.append_late(observation, late_revision_s=late_revision_s)
            outcomes.append(to_dict(outcome))
            # The revision trigger is "this reading belongs to an already
            # computed window", not merely the journal's late flag: an
            # observation just inside the watermark can still land in a window
            # that was estimated before it arrived.
            if outcome.accepted and self._window_for(observation.event_time_s) is not None:
                accepted.append(observation)
        # The journal's pending batch is only a convenience queue; the service
        # consumes accepted observations here, so keep it from growing.
        self.journal.drain_late()
        if not accepted:
            return LateRevisionResult(tuple(outcomes), (), (), self.estimator.revision, False)
        record = self._reopen_windows(accepted)
        self._late_revisions.append(record)
        self._last_estimates = self.estimator.latest_estimates()
        return LateRevisionResult(
            tuple(outcomes),
            tuple(record["windows"]),
            self._last_estimates,
            self.estimator.revision,
            bool(record["windows"]),
        )

    def _window_for(self, event_time_s: float) -> tuple[float, float] | None:
        for start_s, end_s, _ in self.estimator.windows:
            if start_s <= event_time_s < end_s:
                return (start_s, end_s)
        return None

    def _reopen_windows(self, observations: Iterable[Observation]) -> dict[str, Any]:
        replaced: set[tuple[float, float]] = set()
        for observation in observations:
            boundary = self._window_for(observation.event_time_s)
            if boundary is not None:
                replaced.add(boundary)
        if not replaced:
            return {
                "windows": (),
                "revision_before": self.estimator.revision,
                "revision_after": self.estimator.revision,
                "observations": (),
            }
        revision_before = self.estimator.revision
        windows_before = {boundary[:2]: boundary[2] for boundary in self.estimator.windows}
        replacements = {}
        for start_s, end_s in replaced:
            observations_in_window = self.journal.between(start_s, end_s)
            replacements[(start_s, end_s)] = self.projection.project(observations_in_window)
        self.estimator.revise_windows(replacements)
        reopened = tuple(
            (start_s, end_s)
            for start_s, end_s, revision in self.estimator.windows
            if windows_before.get((start_s, end_s)) != revision
        )
        self._last_estimates = self.estimator.latest_estimates()
        return {
            "windows": reopened,
            "revision_before": revision_before,
            "revision_after": self.estimator.revision,
            "observations": tuple(item.identity for item in observations),
        }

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
            "revision_watermark": self.journal.revision_watermark,
            "late_accepted": self.journal.late_accepted_total,
            "late_revisions": len(self._late_revisions),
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
