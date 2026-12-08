"""Windowed thermal state estimator with event-time semantics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from racktherm.model import (
    Estimate,
    Quality,
    RackThermError,
    RecirculationTrace,
    SensorKind,
    mean,
)
from racktherm.topology.graph import TopologySnapshot, incoming_edges
from racktherm.topology.recirculation import (
    RecirculationContract,
    RecirculationKind,
    analyze_recirculation,
)
from racktherm.topology.projection import ProjectedValue
from .recirculation import DelayedRecirculationSolver, RecirculationResolution


@dataclass(frozen=True, slots=True)
class EstimatorConfig:
    ambient_c: float = 22.0
    default_delta_c: float = 5.0
    smoothing: float = 0.55
    propagation: float = 0.35
    missing_confidence_penalty: float = 0.25
    suspect_confidence_penalty: float = 0.15
    stale_after_s: float = 120.0
    # Delay-broken directed recirculation (see estimation.recirculation).
    recirc_max_iterations: int = 1000
    recirc_tolerance_c: float = 1e-6
    recirc_hop_decay: float = 0.85
    recirc_max_temperature_c: float = 10000.0

    def __post_init__(self) -> None:
        if not -40 <= self.ambient_c <= 80:
            raise RackThermError("ambient temperature outside supported range")
        if not 0 < self.smoothing <= 1 or not 0 <= self.propagation <= 1:
            raise RackThermError("invalid estimator blend coefficient")
        if self.default_delta_c < 0 or self.stale_after_s <= 0:
            raise RackThermError("invalid estimator defaults")
        if self.recirc_max_iterations < 1:
            raise RackThermError("recirc_max_iterations must be positive")
        if not math.isfinite(self.recirc_tolerance_c) or self.recirc_tolerance_c <= 0:
            raise RackThermError("recirc_tolerance_c must be positive")
        if not 0.0 < self.recirc_hop_decay <= 1.0:
            raise RackThermError("recirc_hop_decay must lie in (0, 1]")
        if not math.isfinite(self.recirc_max_temperature_c) or self.recirc_max_temperature_c <= 0:
            raise RackThermError("recirc_max_temperature_c must be positive")


@dataclass(slots=True)
class _RegionMemory:
    inlet_c: float
    outlet_c: float
    thermal_mass_c: float
    last_time_s: float
    revision: int


class Estimator:
    """Stateful event-window estimator.

    It separates direct observations from topology propagation.  A missing
    inlet can be inferred from upstream outlets, but confidence records that
    the result is not directly observed.  Windows cannot move backwards;
    revision of a closed window is intentionally a future task slot.

    Directed cycles are supported only when every algebraic (zero-delay) loop
    is absent: cycles containing a positive-delay edge advance from historical
    state via :class:`DelayedRecirculationSolver`.  Pure zero-delay cycles are
    rejected as algebraic loops.
    """

    def __init__(self, snapshot: TopologySnapshot, config: EstimatorConfig | None = None) -> None:
        self.snapshot = snapshot
        self.config = config or EstimatorConfig()
        self._memory: dict[str, _RegionMemory] = {}
        self._last_window_end = float("-inf")
        self._revision = 0
        self._feedback_receipts: set[str] = set()
        self.contract: RecirculationContract = analyze_recirculation(snapshot)
        self._last_recirculation: RecirculationResolution | None = None

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def last_recirculation(self) -> RecirculationResolution | None:
        """Evidence from the most recent delay-broken cyclic window, if any."""
        return self._last_recirculation

    def estimate_window(
        self,
        projected: Iterable[ProjectedValue],
        *,
        start_s: float,
        end_s: float,
    ) -> tuple[Estimate, ...]:
        if start_s >= end_s:
            raise RackThermError("estimate window must have positive duration")
        if start_s < self._last_window_end:
            raise RackThermError("estimate windows cannot overlap or move backwards")
        values = tuple(item for item in projected if start_s <= item.event_time_s < end_s)
        if any(item.topology_version != self.snapshot.version for item in values):
            raise RackThermError("projected observation uses a different topology version")
        grouped: dict[tuple[str, SensorKind], list[ProjectedValue]] = {}
        for item in values:
            grouped.setdefault((item.region_id, item.kind), []).append(item)
        self._last_recirculation = None

        if self.contract.kind == RecirculationKind.ALGEBRAIC:
            # Explicit rejection: zero-delay algebraic loops have no history to
            # advance from and must not be resolved by iteration order.
            self.contract.require_delay_resolvable()

        if self.contract.kind == RecirculationKind.DELAYED:
            return self._estimate_recirculating_window(grouped, start_s, end_s)

        incoming = incoming_edges(self.snapshot)
        computed: dict[str, Estimate] = {}
        remaining = set(self.snapshot.regions)
        # Resolve acyclic upstream dependencies without importing graph's
        # mutable authoring object.
        while remaining:
            progressed = False
            for region_id in sorted(remaining):
                if any(edge.source in remaining for edge in incoming[region_id]):
                    continue
                computed[region_id] = self._estimate_region(
                    region_id, grouped, computed, incoming[region_id], start_s, end_s
                )
                remaining.remove(region_id)
                progressed = True
                break
            if not progressed:
                raise RackThermError("cannot estimate a cyclic airflow topology")
        self._commit_window(end_s, computed)
        return tuple(computed[key] for key in sorted(computed))

    def _commit_window(self, end_s: float, computed: Mapping[str, Estimate]) -> None:
        self._revision += 1
        self._last_window_end = end_s
        for item in computed.values():
            self._memory[item.region_id] = _RegionMemory(
                item.inlet_c, item.outlet_c, item.thermal_mass_c, end_s, item.revision
            )

    def _estimate_recirculating_window(
        self,
        grouped: Mapping[tuple[str, SensorKind], list[ProjectedValue]],
        start_s: float,
        end_s: float,
    ) -> tuple[Estimate, ...]:
        """Resolve a delay-broken cycle from history, then assemble estimates."""
        solver = DelayedRecirculationSolver(
            self.contract,
            self.snapshot,
            max_iterations=self.config.recirc_max_iterations,
            tolerance_c=self.config.recirc_tolerance_c,
            hop_decay=self.config.recirc_hop_decay,
            max_temperature_c=self.config.recirc_max_temperature_c,
        )
        direct_inlet: dict[str, float | None] = {}
        direct_outlet: dict[str, float | None] = {}
        inlet_suspect: dict[str, bool] = {}
        outlet_suspect: dict[str, bool] = {}
        inlet_counts: dict[str, int] = {}
        outlet_counts: dict[str, int] = {}
        for region_id in sorted(self.snapshot.regions):
            inlet_values = grouped.get((region_id, SensorKind.INLET), [])
            outlet_values = grouped.get((region_id, SensorKind.OUTLET), [])
            inlet_counts[region_id] = len(inlet_values)
            outlet_counts[region_id] = len(outlet_values)
            direct_inlet[region_id] = (
                self._weighted_time_mean(inlet_values, end_s) if inlet_values else None
            )
            direct_outlet[region_id] = (
                self._weighted_time_mean(outlet_values, end_s) if outlet_values else None
            )
            inlet_suspect[region_id] = any(
                item.quality == Quality.SUSPECT for item in inlet_values
            )
            outlet_suspect[region_id] = any(
                item.quality == Quality.SUSPECT for item in outlet_values
            )

        # Historical taps: the closed-window memory is the authoritative past;
        # cold starts seed from a direct outlet mean when available, otherwise
        # the ambient-plus-default-rise prior used by the acyclic path.
        history_outlet: dict[str, float] = {}
        outlet_delta: dict[str, float] = {}
        for region_id in self.snapshot.regions:
            region = self.snapshot.regions[region_id]
            previous = self._memory.get(region_id)
            if previous is not None:
                history_outlet[region_id] = previous.outlet_c
                prior_delta = max(0.0, previous.outlet_c - previous.inlet_c)
            else:
                history_outlet[region_id] = (
                    direct_outlet[region_id]
                    if direct_outlet[region_id] is not None
                    else self.config.ambient_c + self.config.default_delta_c
                )
                prior_delta = self.config.default_delta_c
            predicted_delta = region.device_heat_w / max(
                region.heat_capacity_j_per_c / 30.0, 1.0
            )
            outlet_delta[region_id] = (
                0.6 * prior_delta + 0.4 * predicted_delta
            )

        resolution = solver.solve(
            window_start_s=start_s,
            window_end_s=end_s,
            ambient_c=self.config.ambient_c,
            direct_inlet_c=direct_inlet,
            direct_outlet_c=direct_outlet,
            outlet_delta_c=outlet_delta,
            history_outlet_c=history_outlet,
        )
        # Convergence is a hard product boundary: a long window whose cyclic
        # inference cannot settle fails explicitly rather than returning a
        # silent arbitrary iterate.
        resolution.require_converged()
        self._last_recirculation = resolution

        duration = end_s - start_s
        computed: dict[str, Estimate] = {}
        for region_id in sorted(self.snapshot.regions):
            inlet = resolution.inlet_c[region_id]
            outlet = resolution.outlet_c[region_id]
            has_inlet = inlet_counts[region_id] > 0
            has_outlet = outlet_counts[region_id] > 0
            reasons: list[str] = []
            confidence = 1.0
            if has_inlet:
                if inlet_suspect[region_id]:
                    confidence -= self.config.suspect_confidence_penalty
                    reasons.append("suspect-inlet")
            else:
                confidence -= self.config.missing_confidence_penalty
                reasons.append("inlet-inferred")
            if has_outlet:
                if outlet_suspect[region_id]:
                    confidence -= self.config.suspect_confidence_penalty
                    reasons.append("suspect-outlet")
            else:
                confidence -= self.config.missing_confidence_penalty
                reasons.append("outlet-inferred")

            observed_mass = (inlet + outlet) / 2.0
            previous = self._memory.get(region_id)
            if previous is None:
                thermal_mass = observed_mass
                slope = 0.0
                reasons.append("cold-start")
                confidence -= 0.1
            else:
                alpha = self.config.smoothing
                thermal_mass = alpha * observed_mass + (1.0 - alpha) * previous.thermal_mass_c
                slope = (thermal_mass - previous.thermal_mass_c) / duration
                age = start_s - previous.last_time_s
                if age > self.config.stale_after_s:
                    confidence -= min(0.4, age / (10 * self.config.stale_after_s))
                    reasons.append("stale-prior")
            count = inlet_counts[region_id] + outlet_counts[region_id]
            if count == 0:
                confidence -= 0.1
                reasons.append("no-direct-observation")

            trace_info = resolution.traces[region_id]
            recirc_trace: RecirculationTrace | None = None
            if trace_info.cyclic_depth > 0 and not has_inlet:
                confidence *= trace_info.confidence_factor
                reasons.append("recirculation-inferred")
                if trace_info.confidence_factor < 1.0:
                    reasons.append("cyclic-confidence-decay")
                recirc_trace = RecirculationTrace(
                    contract_kind=self.contract.kind.value,
                    cyclic_depth=trace_info.cyclic_depth,
                    cycle_count=trace_info.cycle_count,
                    recirculation_share=trace_info.recirculation_share,
                    history_share=trace_info.history_share,
                    confidence_factor=trace_info.confidence_factor,
                    converged=resolution.converged,
                    iterations=resolution.iterations,
                    residual_c=resolution.residual_c,
                    cycle_gain=resolution.cycle_gain,
                    contract_signature=resolution.contract_signature,
                )
            elif trace_info.cyclic_depth > 0:
                # The loop is structurally present but this region's inlet is
                # directly measured, so cyclic inference adds no uncertainty.
                recirc_trace = RecirculationTrace(
                    contract_kind=self.contract.kind.value,
                    cyclic_depth=trace_info.cyclic_depth,
                    cycle_count=trace_info.cycle_count,
                    recirculation_share=trace_info.recirculation_share,
                    history_share=trace_info.history_share,
                    confidence_factor=1.0,
                    converged=resolution.converged,
                    iterations=resolution.iterations,
                    residual_c=resolution.residual_c,
                    cycle_gain=resolution.cycle_gain,
                    contract_signature=resolution.contract_signature,
                )

            computed[region_id] = Estimate(
                region_id=region_id,
                window_start_s=start_s,
                window_end_s=end_s,
                inlet_c=inlet,
                outlet_c=outlet,
                thermal_mass_c=thermal_mass,
                slope_c_per_s=slope,
                confidence=max(0.0, min(1.0, confidence)),
                observation_count=count,
                topology_version=self.snapshot.version,
                revision=self._revision + 1,
                reasons=tuple(reasons),
                recirculation=recirc_trace,
            )
        self._commit_window(end_s, computed)
        return tuple(computed[key] for key in sorted(computed))

    def _estimate_region(
        self,
        region_id: str,
        grouped: Mapping[tuple[str, SensorKind], list[ProjectedValue]],
        computed: Mapping[str, Estimate],
        incoming: Iterable,
        start_s: float,
        end_s: float,
    ) -> Estimate:
        region = self.snapshot.regions[region_id]
        direct_inlet = grouped.get((region_id, SensorKind.INLET), [])
        direct_outlet = grouped.get((region_id, SensorKind.OUTLET), [])
        reasons: list[str] = []
        confidence = 1.0
        if direct_inlet:
            inlet = self._weighted_time_mean(direct_inlet, end_s)
            if any(item.quality == Quality.SUSPECT for item in direct_inlet):
                confidence -= self.config.suspect_confidence_penalty
                reasons.append("suspect-inlet")
        else:
            inlet = self._infer_inlet(region_id, tuple(incoming), computed)
            confidence -= self.config.missing_confidence_penalty
            reasons.append("inlet-inferred")
        if direct_outlet:
            outlet = self._weighted_time_mean(direct_outlet, end_s)
            if any(item.quality == Quality.SUSPECT for item in direct_outlet):
                confidence -= self.config.suspect_confidence_penalty
                reasons.append("suspect-outlet")
        else:
            prior_delta = self.config.default_delta_c
            if region_id in self._memory:
                prior = self._memory[region_id]
                prior_delta = max(0.0, prior.outlet_c - prior.inlet_c)
            predicted_delta = region.device_heat_w / max(region.heat_capacity_j_per_c / 30.0, 1.0)
            outlet = inlet + 0.6 * prior_delta + 0.4 * predicted_delta
            confidence -= self.config.missing_confidence_penalty
            reasons.append("outlet-inferred")
        duration = end_s - start_s
        previous = self._memory.get(region_id)
        observed_mass = (inlet + outlet) / 2.0
        if previous is None:
            thermal_mass = observed_mass
            slope = 0.0
            reasons.append("cold-start")
            confidence -= 0.1
        else:
            alpha = self.config.smoothing
            thermal_mass = alpha * observed_mass + (1.0 - alpha) * previous.thermal_mass_c
            slope = (thermal_mass - previous.thermal_mass_c) / duration
            age = start_s - previous.last_time_s
            if age > self.config.stale_after_s:
                confidence -= min(0.4, age / (10 * self.config.stale_after_s))
                reasons.append("stale-prior")
        count = len(direct_inlet) + len(direct_outlet)
        if count == 0:
            confidence -= 0.1
            reasons.append("no-direct-observation")
        return Estimate(
            region_id=region_id,
            window_start_s=start_s,
            window_end_s=end_s,
            inlet_c=inlet,
            outlet_c=outlet,
            thermal_mass_c=thermal_mass,
            slope_c_per_s=slope,
            confidence=max(0.0, min(1.0, confidence)),
            observation_count=count,
            topology_version=self.snapshot.version,
            revision=self._revision + 1,
            reasons=tuple(reasons),
        )

    def _weighted_time_mean(self, values: Iterable[ProjectedValue], end_s: float) -> float:
        weighted: list[float] = []
        weights: list[float] = []
        for item in values:
            age = max(0.0, end_s - item.event_time_s)
            weight = math.exp(-age / max(self.config.stale_after_s, 1e-9))
            if item.quality == Quality.SUSPECT:
                weight *= 0.5
            weighted.append(item.temperature_c * weight)
            weights.append(weight)
        return math.fsum(weighted) / math.fsum(weights)

    def _infer_inlet(self, region_id: str, incoming: tuple, computed: Mapping[str, Estimate]) -> float:
        if not incoming:
            return self.config.ambient_c
        total_weight = math.fsum(edge.mixing_weight for edge in incoming)
        ambient_weight = max(0.0, 1.0 - total_weight)
        result = ambient_weight * self.config.ambient_c
        for edge in incoming:
            upstream = computed[edge.source]
            result += edge.mixing_weight * upstream.outlet_c
        return result

    def apply_execution_feedback(self, receipt_id: str, airflow_delta: Mapping[str, float]) -> bool:
        """Apply one receipt's coarse feedback at most once.

        This feedback only nudges the prior mass for the next estimation
        window; the next direct observation remains authoritative.
        """
        if receipt_id in self._feedback_receipts:
            return False
        for region_id, delta in airflow_delta.items():
            if region_id not in self.snapshot.regions:
                raise RackThermError(f"feedback references unknown region: {region_id}")
            if region_id in self._memory:
                prior = self._memory[region_id]
                cooling = max(-0.5, min(0.5, delta)) * 1.5
                self._memory[region_id] = _RegionMemory(
                    prior.inlet_c,
                    prior.outlet_c - cooling,
                    prior.thermal_mass_c - cooling * 0.5,
                    prior.last_time_s,
                    prior.revision,
                )
        self._feedback_receipts.add(receipt_id)
        return True

    def memory(self) -> Mapping[str, tuple[float, float, float, float, int]]:
        return {
            key: (value.inlet_c, value.outlet_c, value.thermal_mass_c, value.last_time_s, value.revision)
            for key, value in sorted(self._memory.items())
        }
