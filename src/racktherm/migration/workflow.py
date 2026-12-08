"""Service-level workflow for running a recoverable layout migration.

This class deliberately does not replace :class:`~racktherm.api.RackThermService`.
A normal service stays bound to one topology.  A migration is a distinct,
explicitly opened workflow that holds *both* the old and new topologies and
routes observations between them according to the frozen record:

* before cutover the old projection basis serves every observation, so
  historical points never change region ownership;
* pending sensors are reported, not guessed;
* after completion, new observations are served by the new topology while
  pre-cutover history remains replayable through the old basis.

The estimator is topology-bound and rejects a window that mixes topology
versions, so a window straddling the cutover is refused with an explicit
instruction to split it instead of silently blending two region schemes.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from racktherm.model import (
    Estimate,
    Observation,
    Position,
    RackThermError,
    to_dict,
)
from racktherm.sensing.codec import decode_layout, decode_observation
from racktherm.sensing.registry import ObservationJournal, SensorRegistry
from racktherm.topology.graph import TopologySnapshot
from racktherm.topology.projection import ProjectedValue

from .migration import (
    LayoutMigration,
    MigrationManager,
    MigrationStatus,
    assert_record_identities,
    prepare_migration,
)
from .router import ProjectionOutcome, ProjectionRouter
from .store import MigrationStore


class MigrationWorkflow:
    """Holds both topologies and the durable record for one transition."""

    def __init__(
        self,
        *,
        old_topology: TopologySnapshot,
        new_topology: TopologySnapshot,
        old_layout: Mapping[str, Any],
        new_layout: Mapping[str, Any],
        store: MigrationStore,
        cutover_time_s: float,
        prepared_at_s: float,
        max_lateness_s: float = 30.0,
    ) -> None:
        self.old_topology = old_topology
        self.new_topology = new_topology
        _, old_sensors = decode_layout(old_layout)
        _, new_sensors = decode_layout(new_layout)
        self.old_registry = SensorRegistry(old_sensors)
        self.new_registry = SensorRegistry(new_sensors)
        self.store = store
        self.manager = MigrationManager()
        self.journal = ObservationJournal(max_lateness_s=max_lateness_s)

        existing = store.find(
            old_topology_identity=old_topology.identity,
            new_topology_identity=new_topology.identity,
        )
        if existing is not None:
            # Reopening an identical transition must not perform a second
            # migration; the stored record is the single source of truth.  The
            # full identity check also guards against a registry/layout that
            # drifted while the topology identities happened to match.
            assert_record_identities(
                existing,
                old_topology=old_topology,
                new_topology=new_topology,
                old_registry=self.old_registry,
                new_registry=self.new_registry,
            )
            if existing.cutover_time_s != float(cutover_time_s):
                raise RackThermError(
                    f"stored migration {existing.migration_id} uses cutover "
                    f"{existing.cutover_time_s}, not {cutover_time_s}"
                )
            self.migration = existing
        else:
            self.migration = prepare_migration(
                old_topology=old_topology,
                new_topology=new_topology,
                old_registry=self.old_registry,
                new_registry=self.new_registry,
                cutover_time_s=cutover_time_s,
                prepared_at_s=prepared_at_s,
            )
            self.store.save(self.migration)
        self._router = self._build_router(self.migration)

    # ------------------------------------------------------------------ setup
    def _build_router(self, migration: LayoutMigration) -> ProjectionRouter:
        return ProjectionRouter(
            migration,
            old_topology=self.old_topology,
            new_topology=self.new_topology,
            old_registry=self.old_registry,
            new_registry=self.new_registry,
        )

    def _persist(self, migration: LayoutMigration) -> None:
        # Status/sensor decisions change an existing file; rewrite atomically by
        # removing the old file first within the store's own save contract.
        self.store.replace(migration)
        self.migration = migration
        self._router = self._build_router(migration)

    # ------------------------------------------------------------- inspection
    @property
    def pending_sensor_ids(self) -> tuple[str, ...]:
        return tuple(item.sensor_id for item in self.migration.pending)

    def status(self) -> dict[str, Any]:
        return {
            "migration_id": self.migration.migration_id,
            "status": self.migration.status.value,
            "old_topology_version": self.migration.old_topology_version,
            "new_topology_version": self.migration.new_topology_version,
            "cutover_time_s": self.migration.cutover_time_s,
            "pending": [to_dict(item) for item in self.migration.sensors if item.is_pending],
            "resolved": [
                {"sensor_id": item.sensor_id, "new_region_id": item.new_region_id}
                for item in self.migration.sensors
                if item.status.value == "resolved"
            ],
            "retired_sensor_ids": list(self.migration.retired_sensor_ids),
            "new_sensor_ids": list(self.migration.new_sensor_ids),
        }

    # -------------------------------------------------------------- decisions
    def resolve(self, sensor_id: str, new_region_id: str) -> LayoutMigration:
        updated = self.manager.resolve_pending(
            self.migration, sensor_id, new_region_id, new_topology=self.new_topology
        )
        if updated is not self.migration:
            self._persist(updated)
        return self.migration

    def relocate(self, sensor_id: str, new_position: Position) -> LayoutMigration:
        updated = self.manager.relocate_pending_sensor(
            self.migration, sensor_id, new_position, new_topology=self.new_topology
        )
        if updated is not self.migration:
            self._persist(updated)
        return self.migration

    def complete(self, *, completed_at_s: float) -> LayoutMigration:
        updated = self.manager.complete(self.migration, completed_at_s=completed_at_s)
        self._persist(updated)
        return self.migration

    def rollback(self) -> LayoutMigration:
        updated = self.manager.rollback(self.migration)
        if updated is not self.migration:
            self._persist(updated)
        return self.migration

    # ------------------------------------------------------------- ingestion
    def ingest(self, values: Iterable[Mapping[str, Any] | Observation]) -> tuple[dict[str, Any], ...]:
        results = []
        for value in values:
            observation = value if isinstance(value, Observation) else decode_observation(value)
            # The observation must be known to at least one side of the
            # migration before it can enter the durable journal.
            known = self._known_sensor(observation.sensor_id)
            if not known:
                results.append({
                    "accepted": False,
                    "duplicate": False,
                    "conflict": False,
                    "reason": f"sensor unknown to both layouts: {observation.sensor_id}",
                })
                continue
            outcome = self.journal.append(observation)
            results.append(to_dict(outcome))
        return tuple(results)

    def _known_sensor(self, sensor_id: str) -> bool:
        try:
            self.old_registry.get(sensor_id)
            return True
        except RackThermError:
            pass
        try:
            self.new_registry.get(sensor_id)
            return True
        except RackThermError:
            return False

    # ------------------------------------------------------------- projection
    def route(self, start_s: float, end_s: float) -> ProjectionOutcome:
        observations = self.journal.between(start_s, end_s)
        return self._router.project(observations)

    def projected_window(self, start_s: float, end_s: float) -> tuple[ProjectedValue, ...]:
        outcome = self.route(start_s, end_s)
        if outcome.excluded:
            details = ", ".join(f"{observation.sensor_id}:{reason}" for observation, reason in outcome.excluded)
            raise RackThermError(
                "window contains observations that cannot be projected under the migration ("
                + details + "); resolve pending sensors or narrow the window"
            )
        return outcome.projected

    def estimate_window(
        self,
        estimator_factory,
        start_s: float,
        end_s: float,
    ) -> tuple[Estimate, ...]:
        """Project and estimate a single-topology window.

        ``estimator_factory`` receives the snapshot selected for the window so
        callers keep control of estimator configuration.  A window straddling
        the cutover would mix region schemes and is refused before any
        per-sensor exclusion is reported.
        """
        # A window mixes schemes only when the cutover falls strictly inside
        # it.  [start, cutover) is entirely old-side and [cutover, end) is
        # entirely new-side because routing is keyed on event time < cutover.
        straddles = start_s < self.migration.cutover_time_s < end_s
        if straddles:
            raise RackThermError(
                f"window [{start_s}, {end_s}) straddles the cutover at "
                f"{self.migration.cutover_time_s}; split it into old- and new-topology windows"
            )
        projected = self.projected_window(start_s, end_s)
        if not projected:
            raise RackThermError("window contains no projectable observations")
        versions = {item.topology_version for item in projected}
        if len(versions) != 1:
            raise RackThermError(
                f"window [{start_s}, {end_s}) mixes topology versions {sorted(versions)}"
            )
        snapshot = self.old_topology if self.uses_old_topology(versions.pop()) else self.new_topology
        estimator = estimator_factory(snapshot)
        return estimator.estimate_window(projected, start_s=start_s, end_s=end_s)

    def uses_old_topology(self, topology_version: int) -> bool:
        if topology_version == self.old_topology.version:
            return True
        if topology_version == self.new_topology.version:
            return False
        raise RackThermError(f"projected version {topology_version} matches neither migration topology")

    def is_completed(self) -> bool:
        return self.migration.status == MigrationStatus.COMPLETED
