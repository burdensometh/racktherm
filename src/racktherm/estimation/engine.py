"""Windowed thermal state estimator with event-time semantics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from racktherm.model import Estimate, Quality, RackThermError, SensorKind, mean
from racktherm.topology.graph import TopologySnapshot, incoming_edges
from racktherm.topology.projection import ProjectedValue


@dataclass(frozen=True, slots=True)
class EstimatorConfig:
    ambient_c: float = 22.0
    default_delta_c: float = 5.0
    smoothing: float = 0.55
    propagation: float = 0.35
    missing_confidence_penalty: float = 0.25
    suspect_confidence_penalty: float = 0.15
    stale_after_s: float = 120.0

    def __post_init__(self) -> None:
        if not -40 <= self.ambient_c <= 80:
            raise RackThermError("ambient temperature outside supported range")
        if not 0 < self.smoothing <= 1 or not 0 <= self.propagation <= 1:
            raise RackThermError("invalid estimator blend coefficient")
        if self.default_delta_c < 0 or self.stale_after_s <= 0:
            raise RackThermError("invalid estimator defaults")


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
    """

    def __init__(self, snapshot: TopologySnapshot, config: EstimatorConfig | None = None) -> None:
        self.snapshot = snapshot
        self.config = config or EstimatorConfig()
        self._memory: dict[str, _RegionMemory] = {}
        self._last_window_end = float("-inf")
        self._revision = 0
        self._feedback_receipts: set[str] = set()

    def adopt_topology(self, snapshot: TopologySnapshot) -> None:
        """Rebind to a newer snapshot while keeping region memory.

        Region memory is keyed by region identity, so it survives a location
        rename or a fan replacement unchanged; only a changed region set would
        orphan it, which is rejected.
        """
        if set(snapshot.regions) != set(self.snapshot.regions):
            raise RackThermError("estimator adoption requires an identical region set")
        self.snapshot = snapshot

    @property
    def revision(self) -> int:
        return self._revision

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
        self._revision += 1
        self._last_window_end = end_s
        for item in computed.values():
            self._memory[item.region_id] = _RegionMemory(
                item.inlet_c, item.outlet_c, item.thermal_mass_c, end_s, item.revision
            )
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
