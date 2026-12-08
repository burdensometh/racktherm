"""Migration records, deterministic matching, and the migration state machine.

The design intentionally separates pure analysis (:func:`prepare_migration`)
from durable storage (:class:`~racktherm.migration.store.MigrationStore`) and
from read-time routing (:class:`~racktherm.migration.router.ProjectionRouter`).
Nothing in here reinterprets a historical measurement: the old basis is
captured as evidence and the new region identity is only attached where the
geometry proves a single unambiguous container.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Iterable, Mapping

from racktherm.model import (
    Position,
    Projection,
    RackThermError,
    Region,
    Sensor,
    SensorKind,
    stable_id,
)
from racktherm.sensing.registry import SensorRegistry
from racktherm.topology.graph import TopologySnapshot
from racktherm.topology.projection import ProjectionIndex


class MigrationStatus(str, Enum):
    """Lifecycle of a single layout migration record."""

    PREPARED = "prepared"
    COMPLETED = "completed"
    ROLLED_BACK = "rolled_back"


class SensorMigrationStatus(str, Enum):
    """Per-sensor outcome.  ``pending`` means no region was guessed."""

    RESOLVED = "resolved"
    PENDING = "pending"
    RETIRED = "retired"


@dataclass(frozen=True, slots=True)
class ProjectionBasis:
    """Frozen evidence of how one sensor was projected under the old topology.

    The position is duplicated from the registry so the record stays
    self-describing even if a future layout drops the sensor.
    """

    sensor_id: str
    region_id: str
    kind: SensorKind
    position: Position
    weight: float
    topology_version: int
    calibration_version: int

    @classmethod
    def from_projection(cls, projection: Projection, sensor: Sensor) -> "ProjectionBasis":
        return cls(
            sensor_id=projection.sensor_id,
            region_id=projection.region_id,
            kind=projection.kind,
            position=sensor.position,
            weight=projection.weight,
            topology_version=projection.topology_version,
            calibration_version=projection.calibration_version,
        )


@dataclass(frozen=True, slots=True)
class LineageLink:
    """Deterministic geometric lineage between an old region and new regions.

    Overlap is the intersection length of the two rack-unit intervals (zero for
    different racks).  It is evidence for reviewers, never an automatic
    re-attribution for a sensor: sensors are matched by their own position.
    """

    old_region_id: str
    new_region_id: str
    overlap_u: float
    old_interval: tuple[float, float]
    new_interval: tuple[float, float]


@dataclass(frozen=True, slots=True)
class SensorMigration:
    """Decision for one historical sensor under the new topology."""

    sensor_id: str
    status: SensorMigrationStatus
    old_region_id: str
    candidate_region_ids: tuple[str, ...]
    new_region_id: str | None
    reason: str

    @property
    def is_pending(self) -> bool:
        return self.status == SensorMigrationStatus.PENDING


@dataclass(frozen=True, slots=True)
class LayoutMigration:
    """Durable, serializable record of one topology/layout transition.

    The ``migration_id`` is derived from the two topology identities and the old
    registry identity, so preparing the same transition is byte-stable and a
    different transition produces a different record.
    """

    migration_id: str
    status: MigrationStatus
    old_topology_version: int
    new_topology_version: int
    old_topology_identity: str
    new_topology_identity: str
    old_registry_identity: str
    new_registry_identity: str
    cutover_time_s: float
    prepared_at_s: float
    completed_at_s: float | None
    basis: tuple[ProjectionBasis, ...]
    sensors: tuple[SensorMigration, ...]
    lineage: tuple[LineageLink, ...]
    new_sensor_ids: tuple[str, ...]
    retired_sensor_ids: tuple[str, ...]

    @property
    def pending(self) -> tuple[SensorMigration, ...]:
        return tuple(item for item in self.sensors if item.is_pending)

    @property
    def is_complete(self) -> bool:
        return self.status == MigrationStatus.COMPLETED

    def sensor(self, sensor_id: str) -> SensorMigration:
        for item in self.sensors:
            if item.sensor_id == sensor_id:
                return item
        raise RackThermError(f"sensor is not part of migration: {sensor_id}")

    def basis_for(self, sensor_id: str) -> ProjectionBasis:
        for item in self.basis:
            if item.sensor_id == sensor_id:
                return item
        raise RackThermError(f"no frozen projection basis for sensor: {sensor_id}")

    def to_dict(self) -> dict[str, Any]:
        return to_migration_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LayoutMigration":
        return migration_from_dict(data)


def _candidate_regions(position: Position, regions: Iterable[Region]) -> tuple[Region, ...]:
    return tuple(sorted(
        (region for region in regions if region.contains(position)),
        key=lambda region: region.region_id,
    ))


def _lineage(old: TopologySnapshot, new: TopologySnapshot) -> tuple[LineageLink, ...]:
    links: list[LineageLink] = []
    for old_region in sorted(old.regions.values(), key=lambda region: region.region_id):
        for new_region in sorted(new.regions.values(), key=lambda region: region.region_id):
            if old_region.rack != new_region.rack:
                continue
            overlap = max(
                0.0,
                min(old_region.u_max, new_region.u_max) - max(old_region.u_min, new_region.u_min),
            )
            if overlap > 0.0:
                links.append(LineageLink(
                    old_region_id=old_region.region_id,
                    new_region_id=new_region.region_id,
                    overlap_u=overlap,
                    old_interval=(old_region.u_min, old_region.u_max),
                    new_interval=(new_region.u_min, new_region.u_max),
                ))
    return tuple(sorted(links, key=lambda link: (link.old_region_id, link.new_region_id)))


def prepare_migration(
    *,
    old_topology: TopologySnapshot,
    new_topology: TopologySnapshot,
    old_registry: SensorRegistry,
    new_registry: SensorRegistry,
    cutover_time_s: float,
    prepared_at_s: float,
) -> LayoutMigration:
    """Analyse a transition without mutating any projection or observation.

    Each enabled old-registry sensor is matched against the new region
    geometry.  Exactly one containing region resolves the sensor; zero or
    several leave it ``pending`` with an explicit reason instead of guessing.
    Sensors present only in the new layout are recorded separately and never
    receive a fabricated historical basis.
    """
    if cutover_time_s != cutover_time_s:  # NaN guard without importing math
        raise RackThermError("cutover_time_s must be finite")
    if old_topology.identity == new_topology.identity:
        raise RackThermError("new topology is identical to the old topology; nothing to migrate")
    if old_topology.version == new_topology.version and old_topology.identity != new_topology.identity:
        raise RackThermError("distinct topologies must not share a version number")

    # Building the old index validates the old layout the same way the serving
    # path did, and gives us the frozen basis through the production projection
    # code rather than a parallel re-implementation.
    old_index = ProjectionIndex(old_topology, old_registry)
    basis: list[ProjectionBasis] = []
    for projection in old_index.all():
        basis.append(ProjectionBasis.from_projection(
            projection, old_registry.get(projection.sensor_id)
        ))

    old_ids = {sensor.sensor_id for sensor in old_registry.all(enabled_only=True)}
    new_ids = {sensor.sensor_id for sensor in new_registry.all(enabled_only=True)}
    new_only = tuple(sorted(new_ids - old_ids))

    decisions: list[SensorMigration] = []
    for item in sorted(basis, key=lambda value: value.sensor_id):
        candidates = _candidate_regions(item.position, new_topology.regions.values())
        if not candidates:
            decisions.append(SensorMigration(
                sensor_id=item.sensor_id,
                status=SensorMigrationStatus.PENDING,
                old_region_id=item.region_id,
                candidate_region_ids=(),
                new_region_id=None,
                reason="position is contained by no region in the new topology",
            ))
        elif len(candidates) > 1:
            decisions.append(SensorMigration(
                sensor_id=item.sensor_id,
                status=SensorMigrationStatus.PENDING,
                old_region_id=item.region_id,
                candidate_region_ids=tuple(region.region_id for region in candidates),
                new_region_id=None,
                reason="position is contained by multiple new regions; ownership is ambiguous",
            ))
        else:
            decisions.append(SensorMigration(
                sensor_id=item.sensor_id,
                status=SensorMigrationStatus.RESOLVED,
                old_region_id=item.region_id,
                candidate_region_ids=(candidates[0].region_id,),
                new_region_id=candidates[0].region_id,
                reason="single containing new region",
            ))

    # Sensors that existed before but are disabled/absent from the new layout
    # keep their frozen basis and are explicitly marked retired.
    new_all_ids = {sensor.sensor_id for sensor in new_registry.all()}
    retired = tuple(sorted(
        item.sensor_id for item in basis if item.sensor_id not in new_all_ids
    ))
    for sensor_id in retired:
        decisions = [item for item in decisions if item.sensor_id != sensor_id]
        old_region = next(item.region_id for item in basis if item.sensor_id == sensor_id)
        decisions.append(SensorMigration(
            sensor_id=sensor_id,
            status=SensorMigrationStatus.RETIRED,
            old_region_id=old_region,
            candidate_region_ids=(),
            new_region_id=None,
            reason="sensor is absent from the new layout",
        ))
    decisions.sort(key=lambda item: item.sensor_id)

    lineage = _lineage(old_topology, new_topology)
    migration_id = stable_id("migration", {
        "old_topology": old_topology.identity,
        "new_topology": new_topology.identity,
        "old_registry": old_registry.identity,
    })
    return LayoutMigration(
        migration_id=migration_id,
        status=MigrationStatus.PREPARED,
        old_topology_version=old_topology.version,
        new_topology_version=new_topology.version,
        old_topology_identity=old_topology.identity,
        new_topology_identity=new_topology.identity,
        old_registry_identity=old_registry.identity,
        new_registry_identity=new_registry.identity,
        cutover_time_s=float(cutover_time_s),
        prepared_at_s=float(prepared_at_s),
        completed_at_s=None,
        basis=tuple(sorted(basis, key=lambda item: item.sensor_id)),
        sensors=tuple(decisions),
        lineage=lineage,
        new_sensor_ids=new_only,
        retired_sensor_ids=retired,
    )


class MigrationManager:
    """Apply state transitions to migration records with guard rails."""

    def resolve_pending(
        self,
        migration: LayoutMigration,
        sensor_id: str,
        new_region_id: str,
        *,
        new_topology: TopologySnapshot,
    ) -> LayoutMigration:
        """Record a human decision for one pending sensor.

        The chosen region must exist and must geometrically contain the
        sensor's frozen position; the manager never records an impossible
        attribution.  Resolving an already-resolved sensor to the same region
        is idempotent.  Use :meth:`relocate_pending_sensor` when the physical
        device itself moved and the frozen position has no new containing
        region.
        """
        self._require_status(migration, MigrationStatus.PREPARED)
        decision = migration.sensor(sensor_id)
        if decision.status == SensorMigrationStatus.RETIRED:
            raise RackThermError(f"retired sensor cannot be reassigned: {sensor_id}")
        region = new_topology.region(new_region_id)
        basis = migration.basis_for(sensor_id)
        if not region.contains(basis.position):
            raise RackThermError(
                f"region {new_region_id} does not contain sensor {sensor_id} at its frozen position; "
                "a stationary override outside geometry is refused. "
                "If the device physically moved, record a relocation instead"
            )
        if decision.status == SensorMigrationStatus.RESOLVED:
            if decision.new_region_id == new_region_id:
                return migration
            raise RackThermError(f"sensor {sensor_id} is already resolved to {decision.new_region_id}")

        updated = SensorMigration(
            sensor_id=sensor_id,
            status=SensorMigrationStatus.RESOLVED,
            old_region_id=decision.old_region_id,
            candidate_region_ids=tuple(sorted(set(decision.candidate_region_ids) | {new_region_id})),
            new_region_id=new_region_id,
            reason="manual resolution of ambiguous containing regions",
        )
        return self._replace_sensor(migration, updated)

    def relocate_pending_sensor(
        self,
        migration: LayoutMigration,
        sensor_id: str,
        new_position: Position,
        *,
        new_topology: TopologySnapshot,
    ) -> LayoutMigration:
        """Record that a device physically moved to a new rack unit.

        Unlike :meth:`resolve_pending`, this is the honest path for a sensor
        whose frozen position is contained by no new region.  The new position
        must land in exactly one new region; the original position and region
        stay frozen in the basis so the historical record is never rewritten.
        """
        self._require_status(migration, MigrationStatus.PREPARED)
        decision = migration.sensor(sensor_id)
        if decision.status == SensorMigrationStatus.RETIRED:
            raise RackThermError(f"retired sensor cannot be relocated: {sensor_id}")
        basis = migration.basis_for(sensor_id)
        if basis.position == new_position:
            raise RackThermError(
                f"sensor {sensor_id} did not move; use ambiguity resolution instead"
            )
        candidates = tuple(sorted(
            (region.region_id for region in new_topology.regions.values() if region.contains(new_position)),
        ))
        if len(candidates) != 1:
            raise RackThermError(
                f"new position for {sensor_id} must land in exactly one new region, found: {list(candidates)}"
            )
        new_region_id = candidates[0]
        updated = SensorMigration(
            sensor_id=sensor_id,
            status=SensorMigrationStatus.RESOLVED,
            old_region_id=decision.old_region_id,
            candidate_region_ids=tuple(sorted(set(decision.candidate_region_ids) | {new_region_id})),
            new_region_id=new_region_id,
            reason=(
                "physical relocation recorded: "
                f"{basis.position.rack}@u{basis.position.u} -> {new_position.rack}@u{new_position.u}"
            ),
        )
        return self._replace_sensor(migration, updated)


    def complete(
        self,
        migration: LayoutMigration,
        *,
        completed_at_s: float,
    ) -> LayoutMigration:
        """Move the record to completed once no sensor is pending."""
        self._require_status(migration, MigrationStatus.PREPARED)
        pending = migration.pending
        if pending:
            raise RackThermError(
                "migration has unresolved sensors: " + ", ".join(item.sensor_id for item in pending)
            )
        if completed_at_s < migration.prepared_at_s:
            raise RackThermError("completion cannot predate preparation")
        return self._with_status(migration, MigrationStatus.COMPLETED, completed_at_s=completed_at_s)

    def rollback(self, migration: LayoutMigration) -> LayoutMigration:
        """Mark a prepared migration abandoned without deleting the evidence."""
        if migration.status == MigrationStatus.ROLLED_BACK:
            return migration
        self._require_status(migration, MigrationStatus.PREPARED)
        return self._with_status(migration, MigrationStatus.ROLLED_BACK, completed_at_s=None)

    def _require_status(self, migration: LayoutMigration, status: MigrationStatus) -> None:
        if migration.status != status:
            raise RackThermError(
                f"migration {migration.migration_id} is {migration.status.value}, expected {status.value}"
            )

    def _replace_sensor(self, migration: LayoutMigration, updated: SensorMigration) -> LayoutMigration:
        sensors = tuple(sorted(
            (updated if item.sensor_id == updated.sensor_id else item for item in migration.sensors),
            key=lambda item: item.sensor_id,
        ))
        return self._clone(migration, sensors=sensors)

    def _with_status(
        self,
        migration: LayoutMigration,
        status: MigrationStatus,
        *,
        completed_at_s: float | None,
    ) -> LayoutMigration:
        return self._clone(migration, status=status, completed_at_s=completed_at_s)

    def _clone(self, migration: LayoutMigration, **changes: Any) -> LayoutMigration:
        return replace(migration, **changes)


# --------------------------------------------------------------------------- #
# Serialization
# --------------------------------------------------------------------------- #

def _position_to_dict(position: Position) -> dict[str, Any]:
    return {"rack": position.rack, "u": position.u, "face": position.face, "x": position.x, "y": position.y}


def _position_from_dict(data: Mapping[str, Any]) -> Position:
    return Position(
        rack=str(data["rack"]),
        u=float(data["u"]),
        face=str(data["face"]),
        x=float(data.get("x", 0.0)),
        y=float(data.get("y", 0.0)),
    )


def to_migration_dict(migration: LayoutMigration) -> dict[str, Any]:
    """Byte-stable, JSON-compatible representation of a migration record."""
    return {
        "migration_id": migration.migration_id,
        "status": migration.status.value,
        "old_topology_version": migration.old_topology_version,
        "new_topology_version": migration.new_topology_version,
        "old_topology_identity": migration.old_topology_identity,
        "new_topology_identity": migration.new_topology_identity,
        "old_registry_identity": migration.old_registry_identity,
        "new_registry_identity": migration.new_registry_identity,
        "cutover_time_s": migration.cutover_time_s,
        "prepared_at_s": migration.prepared_at_s,
        "completed_at_s": migration.completed_at_s,
        "basis": [
            {
                "sensor_id": item.sensor_id,
                "region_id": item.region_id,
                "kind": item.kind.value,
                "position": _position_to_dict(item.position),
                "weight": item.weight,
                "topology_version": item.topology_version,
                "calibration_version": item.calibration_version,
            }
            for item in migration.basis
        ],
        "sensors": [
            {
                "sensor_id": item.sensor_id,
                "status": item.status.value,
                "old_region_id": item.old_region_id,
                "candidate_region_ids": list(item.candidate_region_ids),
                "new_region_id": item.new_region_id,
                "reason": item.reason,
            }
            for item in migration.sensors
        ],
        "lineage": [
            {
                "old_region_id": item.old_region_id,
                "new_region_id": item.new_region_id,
                "overlap_u": item.overlap_u,
                "old_interval": list(item.old_interval),
                "new_interval": list(item.new_interval),
            }
            for item in migration.lineage
        ],
        "new_sensor_ids": list(migration.new_sensor_ids),
        "retired_sensor_ids": list(migration.retired_sensor_ids),
    }


def migration_from_dict(data: Mapping[str, Any]) -> LayoutMigration:
    basis = tuple(
        ProjectionBasis(
            sensor_id=str(item["sensor_id"]),
            region_id=str(item["region_id"]),
            kind=SensorKind(str(item["kind"])),
            position=_position_from_dict(item["position"]),
            weight=float(item["weight"]),
            topology_version=int(item["topology_version"]),
            calibration_version=int(item["calibration_version"]),
        )
        for item in data["basis"]
    )
    sensors = tuple(
        SensorMigration(
            sensor_id=str(item["sensor_id"]),
            status=SensorMigrationStatus(str(item["status"])),
            old_region_id=str(item["old_region_id"]),
            candidate_region_ids=tuple(str(value) for value in item["candidate_region_ids"]),
            new_region_id=str(item["new_region_id"]) if item.get("new_region_id") is not None else None,
            reason=str(item["reason"]),
        )
        for item in data["sensors"]
    )
    lineage = tuple(
        LineageLink(
            old_region_id=str(item["old_region_id"]),
            new_region_id=str(item["new_region_id"]),
            overlap_u=float(item["overlap_u"]),
            old_interval=(float(item["old_interval"][0]), float(item["old_interval"][1])),
            new_interval=(float(item["new_interval"][0]), float(item["new_interval"][1])),
        )
        for item in data["lineage"]
    )
    return LayoutMigration(
        migration_id=str(data["migration_id"]),
        status=MigrationStatus(str(data["status"])),
        old_topology_version=int(data["old_topology_version"]),
        new_topology_version=int(data["new_topology_version"]),
        old_topology_identity=str(data["old_topology_identity"]),
        new_topology_identity=str(data["new_topology_identity"]),
        old_registry_identity=str(data["old_registry_identity"]),
        new_registry_identity=str(data["new_registry_identity"]),
        cutover_time_s=float(data["cutover_time_s"]),
        prepared_at_s=float(data["prepared_at_s"]),
        completed_at_s=float(data["completed_at_s"]) if data.get("completed_at_s") is not None else None,
        basis=basis,
        sensors=sensors,
        lineage=lineage,
        new_sensor_ids=tuple(str(value) for value in data["new_sensor_ids"]),
        retired_sensor_ids=tuple(str(value) for value in data["retired_sensor_ids"]),
    )


def assert_record_identities(
    migration: LayoutMigration,
    *,
    old_topology: TopologySnapshot,
    new_topology: TopologySnapshot,
    old_registry: SensorRegistry,
    new_registry: SensorRegistry,
) -> None:
    """Fail loudly if a reopened record does not match the supplied inputs."""
    expected = {
        "old_topology": (migration.old_topology_identity, old_topology.identity),
        "new_topology": (migration.new_topology_identity, new_topology.identity),
        "old_registry": (migration.old_registry_identity, old_registry.identity),
        "new_registry": (migration.new_registry_identity, new_registry.identity),
    }
    mismatched = [name for name, (record, actual) in expected.items() if record != actual]
    if mismatched:
        raise RackThermError(
            "migration record does not match supplied inputs: " + ", ".join(sorted(mismatched))
        )
