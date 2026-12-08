"""Recoverable multi-step ramp execution with between-step safety rechecks.

A :class:`~racktherm.model.RampPlan` is an ordered schedule of single
rate-limited transitions.  :class:`RampExecutor` commits those steps one at a
time through :class:`~racktherm.execution.simulator.SimulationExecutor`:

* every step is bounded by ``RampConfig.max_step`` at decomposition and again
  at commit time;
* before each commit the live topology version, region/fan identity, state
  baseline and every shared-channel capacity are re-checked against the
  *current* topology snapshot (not the one used at planning time);
* an optional :class:`ThermalGuard` evaluates current outlet temperatures
  before and after each commit; deterioration halts the ramp and attaches a
  rollback plan covering every committed step;
* a controlled interruption (``fail_after`` / ``fail_after_steps``) leaves a
  resumable :class:`RampRun`; :meth:`RampExecutor.resume` continues at the
  first uncommitted ordinal, and repeated resume/replay returns the same
  receipt identity without re-applying completed steps;
* :meth:`RampExecutor.rollback` reverses committed step receipts in reverse
  order through the underlying executor, restoring the ramp baseline.

The module is offline and deterministic; ``fail_after`` is a simulation
control exactly like the one on ``SimulationExecutor``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from threading import RLock
from typing import Any, Callable, Iterable, Mapping, Sequence

from racktherm.model import (
    Action,
    AppliedAction,
    AppliedRampStep,
    Estimate,
    Plan,
    PlanStatus,
    RackThermError,
    RampReceipt,
    RampPlan,
    RampStatus,
    RampStep,
    Receipt,
    stable_id,
)
from racktherm.policy.ramp import RampConfig, RampPlanner
from racktherm.topology.graph import TopologySnapshot

from .simulator import ExecutionConfig, SimulationExecutor


#: probe(region_id, check_index, now_s, current_airflow) -> outlet temperature C.
#: ``check_index`` is the number of ramp steps already committed (0 = baseline).
TemperatureProbe = Callable[[str, int, float, Mapping[str, float]], float]


@dataclass(frozen=True, slots=True)
class ThermalGuardConfig:
    """Thresholds for the between-step temperature guard.

    A region trips the guard when its probed outlet exceeds
    ``max_outlet_c - safety_margin_c`` (hard protected limit) or rises by
    more than ``max_rise_c`` above the temperature captured at ramp start.
    ``regions`` restricts monitoring; empty means every topology region.
    """

    safety_margin_c: float = 0.0
    max_rise_c: float | None = None
    tolerance_c: float = 1e-9
    regions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.safety_margin_c) or self.safety_margin_c < 0:
            raise RackThermError("thermal safety margin must be finite and non-negative")
        if self.max_rise_c is not None:
            if not math.isfinite(self.max_rise_c) or self.max_rise_c <= 0:
                raise RackThermError("max_rise_c must be finite and positive when set")
        if not math.isfinite(self.tolerance_c) or self.tolerance_c <= 0:
            raise RackThermError("thermal tolerance must be positive")
        if any(not region_id for region_id in self.regions):
            raise RackThermError("thermal guard region ids must be non-empty")


@dataclass(frozen=True, slots=True)
class ThermalVerdict:
    ok: bool
    reason: str | None
    region_id: str | None
    observed_c: float
    limit_c: float | None
    detail: str


class ThermalGuard:
    """Temperature deterioration guard driven by a pluggable probe."""

    def __init__(
        self,
        snapshot: TopologySnapshot,
        config: ThermalGuardConfig | None = None,
        *,
        probe: TemperatureProbe | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.config = config or ThermalGuardConfig()
        self.probe = probe
        self._baseline: dict[str, float] = {}

    def with_probe(self, probe: TemperatureProbe) -> "ThermalGuard":
        return ThermalGuard(self.snapshot, self.config, probe=probe)

    def monitored_regions(self) -> tuple[str, ...]:
        if self.config.regions:
            unknown = [rid for rid in self.config.regions if rid not in self.snapshot.regions]
            if unknown:
                raise RackThermError(f"thermal guard references unknown regions: {unknown}")
            return tuple(self.config.regions)
        return tuple(sorted(self.snapshot.regions))

    def capture_baseline(self, *, now_s: float, airflow: Mapping[str, float]) -> Mapping[str, float]:
        if self.probe is None:
            raise RackThermError("thermal guard requires a temperature probe")
        self._baseline = {
            region_id: float(self.probe(region_id, 0, now_s, dict(airflow)))
            for region_id in self.monitored_regions()
        }
        return dict(self._baseline)

    def check(
        self,
        *,
        check_index: int,
        now_s: float,
        airflow: Mapping[str, float],
    ) -> ThermalVerdict:
        if self.probe is None:
            return ThermalVerdict(True, None, None, 0.0, None, "no temperature probe; guard skipped")
        current = dict(airflow)
        for region_id in self.monitored_regions():
            region = self.snapshot.regions[region_id]
            temperature = float(self.probe(region_id, check_index, now_s, current))
            if not math.isfinite(temperature):
                raise RackThermError(f"temperature probe returned non-finite value for {region_id}")
            hard_limit = region.max_outlet_c - self.config.safety_margin_c
            if temperature > hard_limit + self.config.tolerance_c:
                return ThermalVerdict(
                    False,
                    "outlet-limit",
                    region_id,
                    temperature,
                    hard_limit,
                    f"outlet {temperature:.3f}C exceeds protected limit {hard_limit:.3f}C for region {region_id}",
                )
            if self.config.max_rise_c is not None:
                baseline = self._baseline.get(region_id)
                if baseline is None:
                    baseline = float(self.probe(region_id, 0, now_s, current))
                    self._baseline[region_id] = baseline
                rise = temperature - baseline
                rise_limit = baseline + self.config.max_rise_c
                if rise > self.config.max_rise_c + self.config.tolerance_c:
                    return ThermalVerdict(
                        False,
                        "temperature-rise",
                        region_id,
                        temperature,
                        rise_limit,
                        f"outlet of {region_id} rose {rise:.3f}C from baseline {baseline:.3f}C "
                        f"(maximum allowed rise {self.config.max_rise_c:.3f}C)",
                    )
        return ThermalVerdict(True, None, None, 0.0, None, "thermal guard passed")


class FixedTemperatureProbe:
    """Return a constant outlet temperature per region."""

    def __init__(self, temperatures: Mapping[str, float]) -> None:
        self.temperatures = {str(key): float(value) for key, value in temperatures.items()}

    def __call__(self, region_id: str, check_index: int, now_s: float, airflow: Mapping[str, float]) -> float:
        try:
            return self.temperatures[region_id]
        except KeyError as exc:
            raise RackThermError(f"fixed temperature probe has no reading for region {region_id}") from exc


class SequenceTemperatureProbe:
    """Return per-check-index readings.

    The primary form maps each region to a sequence indexed by the committed
    step count (the last sample is held for later indices).  Use
    :meth:`from_checks` for a sequence of ``{region_id: temperature}`` maps,
    e.g. one injected observation batch per ramp check.
    """

    def __init__(self, series: Mapping[str, Sequence[float]]) -> None:
        self.series = {
            str(region_id): tuple(float(value) for value in values)
            for region_id, values in series.items()
        }
        if any(not values for values in self.series.values()):
            raise RackThermError("temperature series must not be empty")

    @classmethod
    def from_checks(cls, checks: Sequence[Mapping[str, float]]) -> "SequenceTemperatureProbe":
        if not checks:
            raise RackThermError("at least one temperature check is required")
        region_ids = sorted({region_id for check in checks for region_id in check})
        if not region_ids:
            raise RackThermError("temperature checks contain no regions")
        series: dict[str, list[float]] = {}
        for region_id in region_ids:
            fallback = float(checks[0][region_id]) if region_id in checks[0] else 0.0
            series[region_id] = [
                float(check[region_id]) if region_id in check else fallback for check in checks
            ]
        return cls(series)

    def __call__(self, region_id: str, check_index: int, now_s: float, airflow: Mapping[str, float]) -> float:
        values = self.series.get(region_id)
        if values is None:
            raise RackThermError(f"sequence temperature probe has no series for region {region_id}")
        index = min(max(int(check_index), 0), len(values) - 1)
        return values[index]


class EstimateTemperatureProbe:
    """Use the outlet temperatures of a window's :class:`Estimate` values."""

    def __init__(self, estimates: Iterable[Estimate]) -> None:
        self.outlets = {item.region_id: float(item.outlet_c) for item in estimates}

    def __call__(self, region_id: str, check_index: int, now_s: float, airflow: Mapping[str, float]) -> float:
        try:
            return self.outlets[region_id]
        except KeyError as exc:
            raise RackThermError(f"estimate probe has no outlet for region {region_id}") from exc


def coerce_temperature_probe(readings: Any) -> TemperatureProbe:
    """Build a probe from a callable, fixed mapping, series mapping or checks.

    Accepted shapes:

    * a callable with the ``(region_id, check_index, now_s, airflow)`` signature;
    * ``{region_id: temperature_c}`` (constant readings);
    * ``{region_id: [t0, t1, ...]}`` (per-check series);
    * ``[{"region": t, ...}, ...]`` (one mapping per check index).
    """
    if callable(readings):
        return readings
    if isinstance(readings, Mapping):
        values = list(readings.values())
        if values and all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in values
        ):
            return FixedTemperatureProbe(readings)
        return SequenceTemperatureProbe(readings)  # type: ignore[arg-type]
    if isinstance(readings, Sequence) and not isinstance(readings, (str, bytes)):
        if all(isinstance(item, Mapping) for item in readings):
            return SequenceTemperatureProbe.from_checks(readings)  # type: ignore[arg-type]
    raise RackThermError(
        "temperature_readings must be a probe callable, a {region: temperature} mapping, "
        "a {region: [t...]} series mapping, or a sequence of per-check mappings"
    )


def coerce_temperature_guard(snapshot: TopologySnapshot, readings: Any) -> ThermalGuard:
    """Build a guard from flexible readings, scoping it to covered regions."""
    if callable(readings):
        return ThermalGuard(snapshot, probe=readings)
    if isinstance(readings, Mapping):
        regions = tuple(str(key) for key in readings.keys())
        probe = coerce_temperature_probe(readings)
    elif isinstance(readings, Sequence) and not isinstance(readings, (str, bytes)):
        if not all(isinstance(item, Mapping) for item in readings):
            raise RackThermError("temperature_readings sequence must contain per-check mappings")
        regions = tuple(sorted({str(key) for check in readings for key in check}))
        probe = SequenceTemperatureProbe.from_checks(readings)  # type: ignore[arg-type]
    else:
        raise RackThermError("unsupported temperature_readings shape")
    unknown = [region_id for region_id in regions if region_id not in snapshot.regions]
    if unknown:
        raise RackThermError(f"temperature readings reference unknown regions: {unknown}")
    return ThermalGuard(
        snapshot,
        ThermalGuardConfig(regions=regions),
        probe=probe,
    )


@dataclass(slots=True)
class RampRun:
    """Mutable recovery state for one ramp identity."""

    ramp_plan: RampPlan
    status: RampStatus = RampStatus.PENDING
    applied: list[AppliedRampStep] = field(default_factory=list)
    step_plans: dict[int, Plan] = field(default_factory=dict)
    step_receipts: dict[int, Receipt] = field(default_factory=dict)
    state_version_before: int = 0
    stop_reason: str | None = None
    rollback_plan: Plan | None = None
    rollback_receipt: Receipt | None = None
    receipt: RampReceipt | None = None
    guard: ThermalGuard | None = None


# Backwards/naming-compatible aliases for callers that prefer "result" wording.
RampResult = RampReceipt


class RampExecutor:
    """Execute and recover :class:`RampPlan` schedules against one state machine.

    The executor owns a :class:`SimulationExecutor` unless one is supplied
    (for example the service's shared executor).  All public methods are
    thread-safe via a re-entrant lock, matching ``SimulationExecutor``.
    """

    def __init__(
        self,
        snapshot_or_executor: TopologySnapshot | SimulationExecutor,
        initial_airflow: Mapping[str, float] | None = None,
        config: RampConfig | ExecutionConfig | None = None,
        *,
        executor: SimulationExecutor | None = None,
        thermal_guard: ThermalGuard | None = None,
    ) -> None:
        # Accept the familiar ``RampExecutor(snapshot, initial, config)`` form
        # as well as ``RampExecutor(simulation_executor)`` /
        # ``RampExecutor(..., executor=existing)``.
        if isinstance(snapshot_or_executor, SimulationExecutor):
            executor = snapshot_or_executor
            snapshot = executor.snapshot
        else:
            snapshot = snapshot_or_executor
        self.snapshot = snapshot
        if config is None:
            ramp_config = RampConfig()
        elif isinstance(config, ExecutionConfig):
            ramp_config = RampConfig.from_execution_config(config)
        elif isinstance(config, RampConfig):
            ramp_config = config
        else:
            raise RackThermError("ramp config must be a RampConfig or ExecutionConfig")

        if executor is not None:
            self.executor = executor
            # Never segment finer than the state machine's own rate limit.
            effective = min(ramp_config.max_step, executor.config.max_step)
            if not math.isclose(effective, ramp_config.max_step, abs_tol=1e-12):
                ramp_config = replace(ramp_config, max_step=effective)
        else:
            self.executor = SimulationExecutor(
                snapshot,
                initial_airflow,
                ExecutionConfig(max_step=ramp_config.max_step),
            )
        self.config = ramp_config
        self.planner = RampPlanner(snapshot, ramp_config)
        self.default_guard = thermal_guard
        self._runs: dict[str, RampRun] = {}
        self._target_index: dict[str, str] = {}
        self._lock = RLock()

    # ------------------------------------------------------------------ setup
    def plan(self, target: Plan) -> RampPlan:
        """Decompose a destination plan using this executor's rate config."""
        return self.planner.decompose(target)

    def get_run(self, ramp_id: str) -> RampRun | None:
        return self._runs.get(ramp_id)

    def update_topology(self, snapshot: TopologySnapshot) -> None:
        """Point the ramp at a new live topology for between-step rechecks.

        A version change halts the active ramp at the next step; a same-version
        snapshot with changed channel contracts is re-validated directly.
        """
        self.snapshot = snapshot
        self.executor.snapshot = snapshot

    # ------------------------------------------------------------- entrypoints
    def start(
        self,
        ramp_or_plan: RampPlan | Plan,
        *,
        now_s: float,
        fail_after: int | None = None,
        fail_after_steps: int | None = None,
        thermal_guard: ThermalGuard | None = None,
        temperature_probe: TemperatureProbe | None = None,
        temperature_readings: Any = None,
    ) -> RampReceipt:
        """Start a ramp (or replay an existing one).

        ``fail_after`` / ``fail_after_steps`` bound the number of committed
        ramp steps in this call (a ramp step is one rate-limited region
        transition, matching the action-count semantics of
        ``SimulationExecutor.execute(fail_after=...)``).  Temperature guarding
        is supplied via ``thermal_guard``, ``temperature_probe`` or the
        flexible ``temperature_readings`` shape.
        """
        with self._lock:
            ramp_plan = self._as_ramp_plan(ramp_or_plan)
            existing = self._runs.get(ramp_plan.ramp_id)
            if existing is not None:
                return self._replay(existing, now_s)

            guard = self._resolve_guard(thermal_guard, temperature_probe, temperature_readings)
            run = RampRun(
                ramp_plan=ramp_plan,
                status=RampStatus.RUNNING,
                state_version_before=self.executor.state.version,
                guard=guard,
            )
            self._runs[ramp_plan.ramp_id] = run
            self._target_index[ramp_plan.target_plan_id] = ramp_plan.ramp_id
            if guard is not None:
                guard.capture_baseline(now_s=now_s, airflow=self.executor.state.copy_airflow())

            limit = self._step_limit(fail_after, fail_after_steps)
            return self._advance(run, now_s=now_s, limit=limit)

    # Common alternative names for the start entrypoint.
    execute = start
    run = start

    def resume(
        self,
        ramp_or_id: RampPlan | Plan | RampReceipt | str,
        *,
        now_s: float,
        fail_after: int | None = None,
        fail_after_steps: int | None = None,
        thermal_guard: ThermalGuard | None = None,
        temperature_probe: TemperatureProbe | None = None,
        temperature_readings: Any = None,
    ) -> RampReceipt:
        """Continue an interrupted ramp from its last committed step.

        Terminal runs (completed/stopped/rolled-back/rejected) return the same
        receipt identity with ``idempotent_replay=True``.  A unknown key that
        is a fresh plan starts a new ramp, mirroring ``SimulationExecutor``.
        """
        with self._lock:
            run = self._resolve_run(ramp_or_id)
            if run is None:
                if isinstance(ramp_or_id, (RampPlan, Plan)):
                    return self.start(
                        ramp_or_id,
                        now_s=now_s,
                        fail_after=fail_after,
                        fail_after_steps=fail_after_steps,
                        thermal_guard=thermal_guard,
                        temperature_probe=temperature_probe,
                        temperature_readings=temperature_readings,
                    )
                raise RackThermError(f"unknown ramp: {ramp_or_id!r}")
            if run.status.terminal:
                return self._replay(run, now_s)
            if thermal_guard is not None or temperature_probe is not None or temperature_readings is not None:
                run.guard = self._resolve_guard(
                    thermal_guard, temperature_probe, temperature_readings
                )
                run.guard.capture_baseline(now_s=now_s, airflow=self.executor.state.copy_airflow())
            limit = self._step_limit(fail_after, fail_after_steps)
            return self._advance(run, now_s=now_s, limit=limit)

    continue_ramp = resume

    def rollback(
        self,
        ramp_or_id: RampPlan | Plan | RampReceipt | str,
        *,
        now_s: float,
    ) -> RampReceipt:
        """Reverse all committed ramp steps in reverse commit order."""
        with self._lock:
            run = self._resolve_run(ramp_or_id)
            if run is None:
                raise RackThermError(f"unknown ramp: {ramp_or_id!r}")
            if run.status == RampStatus.ROLLED_BACK:
                return self._replay(run, now_s)

            reversed_applied: list[AppliedAction] = []
            for commit in reversed(run.applied):
                step_plan = run.step_plans[commit.ordinal]
                inner_receipt = run.step_receipts[commit.ordinal]
                rollback_receipt = self.executor.rollback(step_plan, inner_receipt, now_s=now_s)
                for ordinal, applied in enumerate(rollback_receipt.applied):
                    reversed_applied.append(
                        AppliedAction(
                            action=applied.action,
                            applied_at_s=applied.applied_at_s,
                            ordinal=ordinal,
                        )
                    )
            aggregate = self._aggregate_rollback_receipt(run, tuple(reversed_applied), now_s)
            run.rollback_receipt = aggregate
            run.status = RampStatus.ROLLED_BACK
            if run.stop_reason is None:
                run.stop_reason = "ramp rolled back by caller"
            return self._build_receipt(run, now_s, RampStatus.ROLLED_BACK)

    rollback_ramp = rollback

    # --------------------------------------------------------------- the loop
    def _advance(self, run: RampRun, *, now_s: float, limit: int | None) -> RampReceipt:
        ramp_plan = run.ramp_plan
        committed_in_call = 0
        while len(run.applied) < ramp_plan.total_steps:
            step: RampStep = ramp_plan.steps[len(run.applied)]
            current_airflow = dict(self.executor.state.airflow)
            action = step.action

            # 1) Re-check topology identity between steps.
            if self.snapshot.version != ramp_plan.topology_version:
                return self._halt(
                    run,
                    now_s,
                    "topology-changed: "
                    f"ramp pinned topology version {ramp_plan.topology_version}, "
                    f"live topology version {self.snapshot.version}",
                )
            contract_error = self._topology_contract_error(current_airflow)
            if contract_error is not None:
                return self._halt(run, now_s, contract_error)

            # 2) Re-check region/fan identity, state baseline, rate and bounds
            #    against the LIVE topology and current state.
            region = self.snapshot.regions.get(action.region_id)
            if region is None:
                return self._halt(run, now_s, f"topology no longer contains region: {action.region_id}")
            if action.fan_id != region.fan_id:
                return self._halt(
                    run, now_s,
                    f"fan identity changed for region {action.region_id}: "
                    f"step={action.fan_id} topology={region.fan_id}",
                )
            current_value = current_airflow.get(action.region_id)
            if current_value is None or not math.isclose(current_value, action.before, abs_tol=1e-12):
                return self._halt(
                    run, now_s,
                    f"ramp state drift for region {action.region_id}: "
                    f"current={current_value} expected waypoint={action.before}",
                )
            if abs(action.after - action.before) > ramp_plan.max_step + 1e-12:
                return self._halt(
                    run, now_s,
                    f"ramp step exceeds rate limit for region {action.region_id}",
                )
            if not region.min_airflow <= action.after <= region.max_airflow:
                return self._halt(
                    run, now_s,
                    f"ramp step outside region bounds for {action.region_id}: {action.after}",
                )

            # 3) Re-check shared-channel capacity for the post-step candidate
            #    using the live channel contracts.
            candidate = dict(current_airflow)
            candidate[action.region_id] = action.after
            violated_channel = self._channel_violation(candidate)
            if violated_channel is not None:
                return self._halt(
                    run,
                    now_s,
                    f"channel-capacity:{violated_channel}: candidate step {step.ordinal} "
                    f"for region {action.region_id} exceeds live shared-channel capacity",
                )

            # 4) Thermal guard on the current (pre-step) temperatures.
            if run.guard is not None:
                verdict = run.guard.check(
                    check_index=len(run.applied), now_s=now_s, airflow=current_airflow
                )
                if not verdict.ok:
                    return self._thermal_halt(run, now_s, verdict)

            # 5) Controlled interruption boundary: the limit counts steps
            #    committed by THIS call, so a resume starts at the next ordinal.
            if limit is not None and committed_in_call >= limit:
                run.status = RampStatus.PARTIAL
                run.stop_reason = (
                    f"controlled interruption after {len(run.applied)} committed ramp steps"
                )
                return self._build_receipt(run, now_s, RampStatus.PARTIAL)

            # 6) Commit the step through the execution state machine.
            step_time = now_s + step.ordinal * self.config.step_interval_s
            step_plan = self._build_step_plan(ramp_plan, step, current_airflow, step_time)
            inner_receipt = self.executor.execute(step_plan, now_s=step_time)
            if inner_receipt.status != PlanStatus.APPLIED:
                return self._halt(
                    run,
                    now_s,
                    f"step {step.ordinal} rejected by executor: {inner_receipt.rejected_reason}",
                )

            commit = AppliedRampStep(
                ordinal=step.ordinal,
                step=step,
                receipt_id=inner_receipt.receipt_id,
                applied_at_s=inner_receipt.completed_at_s,
            )
            run.applied.append(commit)
            run.step_plans[step.ordinal] = step_plan
            run.step_receipts[step.ordinal] = inner_receipt
            committed_in_call += 1

            # 7) Thermal guard on the post-step temperatures.
            if run.guard is not None:
                verdict = run.guard.check(
                    check_index=len(run.applied),
                    now_s=now_s,
                    airflow=dict(self.executor.state.airflow),
                )
                if not verdict.ok:
                    return self._thermal_halt(run, now_s, verdict)

        run.status = RampStatus.COMPLETED
        run.stop_reason = None
        return self._build_receipt(run, now_s, RampStatus.COMPLETED)

    # ------------------------------------------------------------------ halts
    def _thermal_halt(self, run: RampRun, now_s: float, verdict: ThermalVerdict) -> RampReceipt:
        reason = f"temperature-deterioration:{verdict.reason}:{verdict.detail}"
        return self._halt(run, now_s, reason)

    def _halt(self, run: RampRun, now_s: float, reason: str) -> RampReceipt:
        run.status = RampStatus.STOPPED
        run.stop_reason = reason
        if run.applied and run.rollback_plan is None:
            run.rollback_plan = self._build_rollback_plan(run, now_s)
        return self._build_receipt(run, now_s, RampStatus.STOPPED)

    def _build_rollback_plan(self, run: RampRun, now_s: float) -> Plan:
        current_airflow = dict(self.executor.state.airflow)
        baseline = dict(run.ramp_plan.baseline_airflow)
        actions: list[Action] = []
        for region_id in sorted({commit.step.action.region_id for commit in run.applied}):
            first_commit = next(
                commit for commit in run.applied if commit.step.action.region_id == region_id
            )
            baseline_value = baseline.get(region_id, first_commit.step.action.before)
            region = self.snapshot.regions.get(region_id)
            fan_id = region.fan_id if region is not None else first_commit.step.action.fan_id
            actions.append(
                Action(
                    region_id=region_id,
                    fan_id=fan_id,
                    before=current_airflow[region_id],
                    after=baseline_value,
                    reason=f"ramp rollback for {run.ramp_plan.ramp_id}: {run.stop_reason or 'safety halt'}",
                    channel_id=first_commit.step.action.channel_id,
                )
            )
        body = {
            "ramp": run.ramp_plan.ramp_id,
            "target": run.ramp_plan.target_plan_id,
            "stop_reason": run.stop_reason,
            "committed_receipts": [commit.receipt_id for commit in run.applied],
            "actions": [(action.region_id, action.before, action.after) for action in actions],
        }
        return Plan(
            plan_id=stable_id("ramp-rollback", body),
            topology_version=run.ramp_plan.topology_version,
            estimate_revision=run.ramp_plan.estimate_revision,
            based_on_state_version=self.executor.state.version,
            created_at_s=now_s,
            actions=tuple(actions),
            objective=0.0,
            feasible=True,
            baseline_airflow=dict(current_airflow),
        )

    def _aggregate_rollback_receipt(
        self,
        run: RampRun,
        reversed_applied: tuple[AppliedAction, ...],
        now_s: float,
    ) -> Receipt:
        reordinaled = tuple(
            AppliedAction(action=item.action, applied_at_s=item.applied_at_s, ordinal=ordinal)
            for ordinal, item in enumerate(reversed_applied)
        )
        body = {
            "ramp": run.ramp_plan.ramp_id,
            "plan": run.rollback_plan.plan_id if run.rollback_plan is not None else run.ramp_plan.target_plan_id,
            "actions": [(item.action.region_id, item.action.after, item.ordinal) for item in reordinaled],
        }
        return Receipt(
            receipt_id=stable_id("ramp-rollback-receipt", body),
            plan_id=run.rollback_plan.plan_id if run.rollback_plan is not None else run.ramp_plan.target_plan_id,
            status=PlanStatus.ROLLED_BACK,
            state_version_before=run.state_version_before,
            state_version_after=self.executor.state.version,
            applied=reordinaled,
            completed_at_s=now_s,
        )

    # ----------------------------------------------------------------- helpers
    def _build_step_plan(
        self,
        ramp_plan: RampPlan,
        step: RampStep,
        current_airflow: Mapping[str, float],
        now_s: float,
    ) -> Plan:
        body = {
            "ramp": ramp_plan.ramp_id,
            "ordinal": step.ordinal,
            "round": step.round_index,
            "region": step.action.region_id,
            "before": step.action.before,
            "after": step.action.after,
        }
        return Plan(
            plan_id=stable_id("ramp-step", body),
            topology_version=ramp_plan.topology_version,
            estimate_revision=ramp_plan.estimate_revision,
            based_on_state_version=self.executor.state.version,
            created_at_s=now_s,
            actions=(step.action,),
            objective=0.0,
            feasible=True,
            baseline_airflow=dict(current_airflow),
        )

    def _topology_contract_error(self, current_airflow: Mapping[str, float]) -> str | None:
        """Validate the live topology/state contract used by the next step."""
        for region_id in self.snapshot.regions:
            if region_id not in current_airflow:
                return f"execution state missing airflow for topology region: {region_id}"
        for channel in self.snapshot.channels.values():
            unknown = [region_id for region_id in channel.region_weights if region_id not in self.snapshot.regions]
            if unknown:
                return f"channel {channel.channel_id} references unknown regions: {sorted(unknown)}"
        for edge in self.snapshot.edges:
            if edge.source not in self.snapshot.regions or edge.target not in self.snapshot.regions:
                return f"edge {edge.source}->{edge.target} references unknown regions"
        return None

    def _channel_violation(self, candidate: Mapping[str, float]) -> str | None:
        for channel in self.snapshot.channels.values():
            demand = math.fsum(
                candidate[region_id] * weight
                for region_id, weight in channel.region_weights.items()
                if region_id in candidate
            )
            if demand > channel.capacity + 1e-12:
                return channel.channel_id
        return None

    def _resolve_guard(
        self,
        guard: ThermalGuard | None,
        probe: TemperatureProbe | None,
        readings: Any = None,
    ) -> ThermalGuard | None:
        if guard is not None:
            return guard
        if probe is not None:
            return ThermalGuard(self.snapshot, probe=probe)
        if readings is not None:
            return coerce_temperature_guard(self.snapshot, readings)
        return self.default_guard

    @staticmethod
    def _step_limit(fail_after: int | None, fail_after_steps: int | None) -> int | None:
        limit = fail_after_steps if fail_after_steps is not None else fail_after
        if limit is None:
            return None
        if not isinstance(limit, int) or limit < 0:
            raise RackThermError("ramp fail_after must be a non-negative integer")
        return limit

    def _as_ramp_plan(self, value: RampPlan | Plan) -> RampPlan:
        if isinstance(value, RampPlan):
            return value
        if isinstance(value, Plan):
            return self.planner.decompose(value)
        raise RackThermError("ramp input must be a RampPlan or destination Plan")

    def _resolve_run(self, key: RampPlan | Plan | RampReceipt | str) -> RampRun | None:
        if isinstance(key, RampReceipt):
            return self._runs.get(key.ramp_id)
        if isinstance(key, RampPlan):
            return self._runs.get(key.ramp_id)
        if isinstance(key, Plan):
            ramp_plan = self.planner.decompose(key)
            run = self._runs.get(ramp_plan.ramp_id)
            if run is not None:
                return run
            ramp_id = self._target_index.get(key.plan_id)
            return self._runs.get(ramp_id) if ramp_id is not None else None
        if isinstance(key, str):
            return self._runs.get(key) or self._runs.get(self._target_index.get(key, ""))
        raise RackThermError(f"cannot resolve ramp run from {type(key).__name__}")

    def _build_receipt(self, run: RampRun, now_s: float, status: RampStatus) -> RampReceipt:
        body = {
            "ramp": run.ramp_plan.ramp_id,
            "target": run.ramp_plan.target_plan_id,
            "status": status.value,
            "applied": [
                [commit.ordinal, commit.step.action.region_id,
                 commit.step.action.before, commit.step.action.after, commit.receipt_id]
                for commit in run.applied
            ],
            "reason": run.stop_reason,
        }
        receipt = RampReceipt(
            receipt_id=stable_id("ramp-receipt", body),
            ramp_id=run.ramp_plan.ramp_id,
            target_plan_id=run.ramp_plan.target_plan_id,
            status=status,
            state_version_before=run.state_version_before,
            state_version_after=self.executor.state.version,
            applied=tuple(run.applied),
            total_steps=run.ramp_plan.total_steps,
            stop_reason=run.stop_reason,
            idempotent_replay=False,
            completed_at_s=now_s,
            rollback=run.rollback_plan,
            rollback_receipt=run.rollback_receipt,
            receipts=tuple(run.step_receipts[ordinal] for ordinal in sorted(run.step_receipts)),
        )
        run.receipt = receipt
        return receipt

    def _replay(self, run: RampRun, now_s: float) -> RampReceipt:
        canonical = run.receipt
        if canonical is None:  # pragma: no cover - defensive; a run always has a receipt
            return self._build_receipt(run, now_s, run.status)
        return replace(canonical, idempotent_replay=True, completed_at_s=now_s)


def execute_ramp(
    snapshot: TopologySnapshot | SimulationExecutor,
    target_plan: Plan,
    initial_airflow: Mapping[str, float] | None = None,
    *,
    now_s: float,
    fail_after: int | None = None,
    config: RampConfig | ExecutionConfig | None = None,
    thermal_guard: ThermalGuard | None = None,
    temperature_probe: TemperatureProbe | None = None,
    temperature_readings: Any = None,
) -> RampReceipt:
    """Functional one-shot convenience: build a RampExecutor and run a ramp."""
    executor = RampExecutor(
        snapshot,
        initial_airflow,
        config,
        thermal_guard=thermal_guard,
    )
    return executor.start(
        target_plan,
        now_s=now_s,
        fail_after=fail_after,
        temperature_probe=temperature_probe,
        temperature_readings=temperature_readings,
    )


# Additional descriptive aliases for callers using controller/manager wording.
MultiStepRampExecutor = RampExecutor
RampController = RampExecutor
RampManager = RampExecutor

__all__ = [
    "TemperatureProbe",
    "coerce_temperature_probe",
    "ThermalGuardConfig",
    "ThermalVerdict",
    "ThermalGuard",
    "FixedTemperatureProbe",
    "SequenceTemperatureProbe",
    "EstimateTemperatureProbe",
    "RampRun",
    "RampResult",
    "RampExecutor",
    "MultiStepRampExecutor",
    "RampController",
    "RampManager",
    "execute_ramp",
]
