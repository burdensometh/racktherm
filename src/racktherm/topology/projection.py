"""Projection of physical sensor positions into thermal regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from racktherm.model import Observation, Projection, Quality, RackThermError, Sensor, SensorKind, mean
from racktherm.sensing.registry import SensorRegistry
from .graph import TopologySnapshot


@dataclass(frozen=True, slots=True)
class ProjectedValue:
    region_id: str
    kind: SensorKind
    temperature_c: float
    event_time_s: float
    source_sensor_ids: tuple[str, ...]
    quality: Quality
    topology_version: int
    registry_version: int
    # Evidence of how each contributing observation was interpreted: one
    # ``(calibration revision, applied offset)`` pair per distinct revision, so
    # a window mixing historical replay with live readings stays auditable.
    calibration_applied: tuple[tuple[int, float], ...] = ()


class ProjectionIndex:
    """Projection cache bound to topology and sensor registry identities."""

    def __init__(self, snapshot: TopologySnapshot, registry: SensorRegistry) -> None:
        self.snapshot = snapshot
        self.registry = registry
        self.registry_version = registry.version
        self._projections = self._build()

    def _build(self) -> Mapping[str, Projection]:
        result: dict[str, Projection] = {}
        for sensor in self.registry.all(enabled_only=True):
            matches = [region for region in self.snapshot.regions.values() if region.contains(sensor.position)]
            if len(matches) != 1:
                raise RackThermError(
                    f"sensor {sensor.sensor_id} projects to {len(matches)} regions; exactly one is required"
                )
            region = matches[0]
            result[sensor.sensor_id] = Projection(
                sensor_id=sensor.sensor_id,
                region_id=region.region_id,
                kind=sensor.kind,
                weight=1.0,
                topology_version=self.snapshot.version,
                calibration_version=sensor.calibration_version,
            )
        return result

    def _assert_fresh(self) -> None:
        if self.registry.version != self.registry_version:
            raise RackThermError("projection index is stale after sensor registry change")

    def get(self, sensor_id: str) -> Projection:
        self._assert_fresh()
        try:
            return self._projections[sensor_id]
        except KeyError as exc:
            raise RackThermError(f"sensor is not projected: {sensor_id}") from exc

    def all(self) -> tuple[Projection, ...]:
        self._assert_fresh()
        return tuple(self._projections[key] for key in sorted(self._projections))

    def project(self, observations: Iterable[Observation]) -> tuple[ProjectedValue, ...]:
        self._assert_fresh()
        grouped: dict[tuple[str, SensorKind, float], list[tuple[Observation, float]]] = {}
        evidence: dict[tuple[str, SensorKind, float], dict[int, float]] = {}
        for observation in observations:
            projection = self.get(observation.sensor_id)
            calibrated = self.registry.calibrate(observation)
            if calibrated.quality == Quality.BAD:
                continue
            key = (projection.region_id, projection.kind, calibrated.event_time_s)
            grouped.setdefault(key, []).append((calibrated, projection.weight))
            # Record the offset that belonged to the observation's own
            # revision at the time it was recorded.  ``calibrate`` is
            # idempotent, so an already-calibrated replay value still reports
            # its single historical offset rather than a second application.
            offset = self.registry.offset_for_revision(
                calibrated.sensor_id, calibrated.calibration_version
            )
            evidence.setdefault(key, {}).setdefault(calibrated.calibration_version, offset)
        result: list[ProjectedValue] = []
        for (region_id, kind, event_time), values in grouped.items():
            temperatures = [observation.temperature_c for observation, _ in values]
            quality = Quality.SUSPECT if any(item.quality == Quality.SUSPECT for item, _ in values) else Quality.GOOD
            result.append(ProjectedValue(
                region_id=region_id,
                kind=kind,
                temperature_c=mean(temperatures),
                event_time_s=event_time,
                source_sensor_ids=tuple(sorted(item.sensor_id for item, _ in values)),
                quality=quality,
                topology_version=self.snapshot.version,
                registry_version=self.registry_version,
                calibration_applied=tuple(
                    (version, evidence[(region_id, kind, event_time)][version])
                    for version in sorted(evidence[(region_id, kind, event_time)])
                ),
            ))
        return tuple(sorted(result, key=lambda item: (item.event_time_s, item.region_id, item.kind.value)))
