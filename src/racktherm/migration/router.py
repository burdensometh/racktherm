"""Read-time projection routing across a layout migration.

The router owns the only temporal rule in the migration:

* observations with an event time strictly before the cutover use the frozen
  old projection basis, so historical measurement points keep their historical
  region ownership;
* observations at or after the cutover use the new projection;
* a sensor whose migration is still ``pending`` is never projected: its
  observations are returned as :class:`ProjectionOutcome` exclusions with the
  reason instead of being silently attached to a guessed region;
* a ``completed`` migration behaves like a normal new-topology service for new
  observations while still serving pre-cutover history from the frozen basis.

The router deliberately does *not* build a
:class:`~racktherm.topology.projection.ProjectionIndex` over the new layout:
that index requires every sensor to land in exactly one region, which is
precisely the condition a migration is allowed to leave unresolved.  New-topology
candidates are matched directly against region geometry instead.

Calibration is always applied through the registry matching the observation's
side of the cutover, mirroring
:class:`~racktherm.topology.projection.ProjectionIndex`; the projection basis
only decides region ownership.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from racktherm.model import (
    Observation,
    Projection,
    Quality,
    RackThermError,
    SensorKind,
    mean,
)
from racktherm.sensing.registry import SensorRegistry
from racktherm.topology.graph import TopologySnapshot

from .migration import (
    LayoutMigration,
    MigrationStatus,
    ProjectionBasis,
    SensorMigrationStatus,
)
from racktherm.topology.projection import ProjectedValue


class ProjectionExclusionReason:
    PENDING = "migration-pending"
    RETIRED = "sensor-retired"
    UNKNOWN = "unknown-sensor"
    DISABLED = "sensor-disabled"
    ROLLED_BACK = "migration-rolled-back"


@dataclass(frozen=True, slots=True)
class ProjectionOutcome:
    """Result of routing one observation batch through the migration."""

    projected: tuple[ProjectedValue, ...]
    excluded: tuple[tuple[Observation, str], ...]

    @property
    def excluded_sensor_ids(self) -> tuple[str, ...]:
        return tuple(sorted({observation.sensor_id for observation, _ in self.excluded}))


class ProjectionRouter:
    """Dual-basis projection for one migration record."""

    def __init__(
        self,
        migration: LayoutMigration,
        *,
        old_topology: TopologySnapshot,
        new_topology: TopologySnapshot,
        old_registry: SensorRegistry,
        new_registry: SensorRegistry,
    ) -> None:
        self.migration = migration
        self.old_topology = old_topology
        self.new_topology = new_topology
        self.old_registry = old_registry
        self.new_registry = new_registry
        self._old_basis: Mapping[str, ProjectionBasis] = {
            item.sensor_id: item for item in migration.basis
        }
        self._decisions: Mapping[str, object] = {
            item.sensor_id: item for item in migration.sensors
        }

    @property
    def cutover_time_s(self) -> float:
        return self.migration.cutover_time_s

    def uses_old_basis(self, event_time_s: float) -> bool:
        return event_time_s < self.migration.cutover_time_s

    def _old_projection(self, basis: ProjectionBasis) -> Projection:
        return Projection(
            sensor_id=basis.sensor_id,
            region_id=basis.region_id,
            kind=basis.kind,
            weight=basis.weight,
            topology_version=basis.topology_version,
            calibration_version=basis.calibration_version,
        )

    def _new_projection(self, observation: Observation) -> tuple[Projection | None, str | None]:
        sensor = self.new_registry.get(observation.sensor_id)
        if not sensor.enabled:
            return None, ProjectionExclusionReason.DISABLED
        decision = self._decisions.get(observation.sensor_id)
        if decision is not None:
            if decision.status == SensorMigrationStatus.PENDING:
                return None, ProjectionExclusionReason.PENDING
            if decision.status == SensorMigrationStatus.RETIRED:
                return None, ProjectionExclusionReason.RETIRED
            if decision.status == SensorMigrationStatus.RESOLVED:
                # A human decision (ambiguity resolution or recorded physical
                # relocation) is authoritative.  Re-running geometry here would
                # re-derive the very ambiguity a reviewer just settled, so the
                # recorded new region is used directly rather than re-guessed.
                region_id = decision.new_region_id
                self.new_topology.region(region_id)
                return Projection(
                    sensor_id=sensor.sensor_id,
                    region_id=region_id,
                    kind=sensor.kind,
                    weight=1.0,
                    topology_version=self.new_topology.version,
                    calibration_version=sensor.calibration_version,
                ), None
        # New-layout-only sensors with no migration record are matched purely
        # by geometry, exactly as a normal single-topology projection would.
        candidates = [
            region for region in self.new_topology.regions.values()
            if region.contains(sensor.position)
        ]
        if len(candidates) != 1:
            return None, ProjectionExclusionReason.PENDING
        region = candidates[0]
        return Projection(
            sensor_id=sensor.sensor_id,
            region_id=region.region_id,
            kind=sensor.kind,
            weight=1.0,
            topology_version=self.new_topology.version,
            calibration_version=sensor.calibration_version,
        ), None

    def route_one(self, observation: Observation) -> tuple[Observation, Projection] | tuple[Observation, None, str]:
        """Resolve one observation to a projection, or report why it cannot be."""
        if self.uses_old_basis(observation.event_time_s):
            # Historical replay: the frozen basis is authoritative, including
            # for sensors the new layout retired.  Calibration still goes
            # through the old registry that the basis was built against.
            basis = self._old_basis.get(observation.sensor_id)
            if basis is None:
                return observation, None, ProjectionExclusionReason.UNKNOWN
            return observation, self._old_projection(basis)

        # Post-cutover observations follow the new topology.
        if self.migration.status == MigrationStatus.ROLLED_BACK:
            return observation, None, ProjectionExclusionReason.ROLLED_BACK
        if observation.sensor_id not in self._decisions and observation.sensor_id not in {
            sensor.sensor_id for sensor in self.new_registry.all()
        }:
            if observation.sensor_id in self._old_basis:
                return observation, None, ProjectionExclusionReason.RETIRED
            return observation, None, ProjectionExclusionReason.UNKNOWN
        try:
            projection, reason = self._new_projection(observation)
        except RackThermError:
            if observation.sensor_id in self._old_basis:
                return observation, None, ProjectionExclusionReason.RETIRED
            return observation, None, ProjectionExclusionReason.UNKNOWN
        if projection is None:
            return observation, None, reason
        return observation, projection

    def project(self, observations: Iterable[Observation]) -> ProjectionOutcome:
        grouped: dict[tuple[str, SensorKind, float], list[tuple[Observation, float, int]]] = {}
        excluded: list[tuple[Observation, str]] = []
        for observation in observations:
            routed = self.route_one(observation)
            if len(routed) == 3:
                obs, _, reason = routed
                excluded.append((obs, reason))
                continue
            obs, projection = routed
            registry = self.old_registry if self.uses_old_basis(obs.event_time_s) else self.new_registry
            calibrated = registry.calibrate(obs)
            if calibrated.quality == Quality.BAD:
                continue
            key = (projection.region_id, projection.kind, calibrated.event_time_s)
            grouped.setdefault(key, []).append(
                (calibrated, projection.weight, projection.topology_version)
            )

        projected: list[ProjectedValue] = []
        for (region_id, kind, event_time), values in grouped.items():
            temperatures = [observation.temperature_c for observation, _, _ in values]
            quality = Quality.SUSPECT if any(item.quality == Quality.SUSPECT for item, _, _ in values) else Quality.GOOD
            topology_versions = {version for _, _, version in values}
            if len(topology_versions) != 1:
                raise RackThermError(
                    f"group for {region_id}/{kind.value}@{event_time} mixes topology versions"
                )
            registry = self.old_registry if self.uses_old_basis(event_time) else self.new_registry
            projected.append(ProjectedValue(
                region_id=region_id,
                kind=kind,
                temperature_c=mean(temperatures),
                event_time_s=event_time,
                source_sensor_ids=tuple(sorted(item.sensor_id for item, _, _ in values)),
                quality=quality,
                topology_version=next(iter(topology_versions)),
                registry_version=registry.version,
            ))
        return ProjectionOutcome(
            projected=tuple(sorted(
                projected,
                key=lambda item: (item.event_time_s, item.region_id, item.kind.value),
            )),
            excluded=tuple(excluded),
        )
