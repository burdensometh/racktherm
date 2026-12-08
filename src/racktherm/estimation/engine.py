"""Windowed thermal state estimator with event-time semantics.

The estimator keeps a small ledger of every computed window together with the
memory state that preceded it and every execution-feedback event.  That ledger
makes a bounded late revision possible: when observations arrive behind the
journal watermark, the affected window and the windows that depend on it are
replayed in order from the recorded prefix state.  Windows before the affected
one are never recomputed, every recomputed window receives a strictly larger
revision, and a receipt's feedback is consumed exactly once whether the window
is computed forward or replayed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from racktherm.model import Estimate, Quality, RackThermError, SensorKind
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


@dataclass(slots=True)
class _WindowRecord:
    start_s: float
    end_s: float
    values: tuple[ProjectedValue, ...]
    revision: int
    estimates: tuple[Estimate, ...]
    prior_memory: dict[str, _RegionMemory]


_LATE_REVISION_REASON = "late-revision"


def _copy_memory(memory: Mapping[str, _RegionMemory]) -> dict[str, _RegionMemory]:
    return {
        region_id: _RegionMemory(
            item.inlet_c, item.outlet_c, item.thermal_mass_c, item.last_time_s, item.revision
        )
        for region_id, item in memory.items()
    }


class Estimator:
    """Stateful event-window estimator with bounded late revision.

    Windows cannot move backwards during normal estimation, but a window that
    has already been computed can be reopened when bounded late observations
    land inside it.  Only the affected window and the chain that depends on it
    are replayed; earlier windows keep their original estimates and revisions.
    """

    def __init__(self, snapshot: TopologySnapshot, config: EstimatorConfig | None = None) -> None:
        self.snapshot = snapshot
        self.config = config or EstimatorConfig()
        self._memory: dict[str, _RegionMemory] = {}
        self._windows: list[_WindowRecord] = []
        self._last_window_end = float("-inf")
        self._revision = 0
        self._feedback_receipts: set[str] = set()
        # Feedback events keyed by the number of windows already computed when
        # the receipt was applied; boundary 0 means before the first window.
        self._feedback_after: dict[int, list[tuple[str, dict[str, float]]]] = {}
        self._incoming = incoming_edges(snapshot)

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def windows(self) -> tuple[tuple[float, float, int], ...]:
        return tuple((item.start_s, item.end_s, item.revision) for item in self._windows)

    def latest_estimates(self) -> tuple[Estimate, ...]:
        if not self._windows:
            return ()
        return tuple(self._windows[-1].estimates)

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
        values = self._window_values(projected, start_s, end_s)
        prior_memory = _copy_memory(self._memory)
        estimates = self._compute_window(values, start_s, end_s, self._memory, revision=self._revision + 1)
        self._revision += 1
        self._commit_memory(estimates, end_s)
        self._windows.append(_WindowRecord(start_s, end_s, values, self._revision, estimates, prior_memory))
        self._last_window_end = end_s
        return estimates

    def revise_windows(
        self,
        replacements: Mapping[tuple[float, float], Iterable[ProjectedValue]],
    ) -> tuple[Estimate, ...]:
        """Reopen the given windows and every window that depends on them.

        ``replacements`` is keyed by the exact ``(start_s, end_s)`` boundary of
        an already computed window.  The value is the full projection for that
        window (normally the same journal range re-projected after late
        observations were accepted).  Windows strictly before the earliest
        replacement are untouched.  Each replayed window receives a new,
        strictly increasing revision so the estimate version never moves
        backwards while the time boundaries stay contiguous.
        """
        if not replacements:
            return ()
        known = {(item.start_s, item.end_s) for item in self._windows}
        for start_s, end_s in replacements:
            if (start_s, end_s) not in known:
                raise RackThermError(f"late revision references unknown window: {start_s}-{end_s}")
        first = None
        for index, record in enumerate(self._windows):
            if (record.start_s, record.end_s) in replacements:
                first = index
                break
        if first is None:
            raise RackThermError("late revision does not match any estimated window")

        memory = _copy_memory(self._windows[first].prior_memory)
        revised_records: list[_WindowRecord] = []
        flattened: list[Estimate] = []
        for index in range(first, len(self._windows)):
            if index > first:
                self._apply_feedback_events(memory, self._feedback_after.get(index, ()))
            record = self._windows[index]
            values = self._window_values(
                replacements.get((record.start_s, record.end_s), record.values),
                record.start_s,
                record.end_s,
            )
            prior_memory = _copy_memory(memory)
            new_revision = self._revision + 1
            estimates = self._compute_window(
                values, record.start_s, record.end_s, memory,
                revision=new_revision, late_revision=True,
            )
            self._revision = new_revision
            self._commit_memory(estimates, record.end_s, memory=memory)
            revised_records.append(_WindowRecord(
                record.start_s, record.end_s, values, new_revision, estimates, prior_memory
            ))
            flattened.extend(estimates)
        # A receipt may have been applied after the last window; it belongs to
        # the not-yet-computed next window and must survive replay untouched.
        self._apply_feedback_events(memory, self._feedback_after.get(len(self._windows), ()))
        self._memory = memory
        self._windows[first:] = revised_records
        return tuple(flattened)

    def _window_values(
        self,
        projected: Iterable[ProjectedValue],
        start_s: float,
        end_s: float,
    ) -> tuple[ProjectedValue, ...]:
        values = tuple(item for item in projected if start_s <= item.event_time_s < end_s)
        if any(item.topology_version != self.snapshot.version for item in values):
            raise RackThermError("projected observation uses a different topology version")
        return values

    def _compute_window(
        self,
        values: tuple[ProjectedValue, ...],
        start_s: float,
        end_s: float,
        memory: Mapping[str, _RegionMemory],
        *,
        revision: int,
        late_revision: bool = False,
    ) -> tuple[Estimate, ...]:
        grouped: dict[tuple[str, SensorKind], list[ProjectedValue]] = {}
        for item in values:
            grouped.setdefault((item.region_id, item.kind), []).append(item)
        computed: dict[str, Estimate] = {}
        remaining = set(self.snapshot.regions)
        # Resolve acyclic upstream dependencies without importing graph's
        # mutable authoring object.
        while remaining:
            progressed = False
            for region_id in sorted(remaining):
                if any(edge.source in remaining for edge in self._incoming[region_id]):
                    continue
                computed[region_id] = self._estimate_region(
                    region_id, grouped, computed, self._incoming[region_id],
                    start_s, end_s, memory, revision, late_revision,
                )
                remaining.remove(region_id)
                progressed = True
                break
            if not progressed:
                raise RackThermError("cannot estimate a cyclic airflow topology")
        return tuple(computed[key] for key in sorted(computed))

    def _commit_memory(
        self,
        estimates: Iterable[Estimate],
        end_s: float,
        *,
        memory: dict[str, _RegionMemory] | None = None,
    ) -> None:
        target = self._memory if memory is None else memory
        for item in estimates:
            target[item.region_id] = _RegionMemory(
                item.inlet_c, item.outlet_c, item.thermal_mass_c, end_s, item.revision
            )

    def _estimate_region(
        self,
        region_id: str,
        grouped: Mapping[tuple[str, SensorKind], list[ProjectedValue]],
        computed: Mapping[str, Estimate],
        incoming: Iterable,
        start_s: float,
        end_s: float,
        memory: Mapping[str, _RegionMemory],
        revision: int,
        late_revision: bool,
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
            if region_id in memory:
                prior = memory[region_id]
                prior_delta = max(0.0, prior.outlet_c - prior.inlet_c)
            predicted_delta = region.device_heat_w / max(region.heat_capacity_j_per_c / 30.0, 1.0)
            outlet = inlet + 0.6 * prior_delta + 0.4 * predicted_delta
            confidence -= self.config.missing_confidence_penalty
            reasons.append("outlet-inferred")
        duration = end_s - start_s
        previous = memory.get(region_id)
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
        if late_revision:
            reasons.append(_LATE_REVISION_REASON)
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
            revision=revision,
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
        window; the next direct observation remains authoritative.  The
        applied event is recorded in the replay ledger so a later late
        revision reproduces the same memory without applying it a second time.
        """
        if receipt_id in self._feedback_receipts:
            return False
        for region_id, delta in airflow_delta.items():
            if region_id not in self.snapshot.regions:
                raise RackThermError(f"feedback references unknown region: {region_id}")
        self._nudge_memory(self._memory, airflow_delta)
        self._feedback_after.setdefault(len(self._windows), []).append(
            (receipt_id, {region_id: float(delta) for region_id, delta in airflow_delta.items()})
        )
        self._feedback_receipts.add(receipt_id)
        return True

    def _apply_feedback_events(
        self,
        memory: dict[str, _RegionMemory],
        events: Iterable[tuple[str, Mapping[str, float]]],
    ) -> None:
        for _, airflow_delta in events:
            self._nudge_memory(memory, airflow_delta)

    def _nudge_memory(
        self,
        memory: dict[str, _RegionMemory],
        airflow_delta: Mapping[str, float],
    ) -> None:
        for region_id, delta in airflow_delta.items():
            if region_id in memory:
                prior = memory[region_id]
                cooling = max(-0.5, min(0.5, delta)) * 1.5
                memory[region_id] = _RegionMemory(
                    prior.inlet_c,
                    prior.outlet_c - cooling,
                    prior.thermal_mass_c - cooling * 0.5,
                    prior.last_time_s,
                    prior.revision,
                )

    def memory(self) -> Mapping[str, tuple[float, float, float, float, int]]:
        return {
            key: (value.inlet_c, value.outlet_c, value.thermal_mass_c, value.last_time_s, value.revision)
            for key, value in sorted(self._memory.items())
        }
