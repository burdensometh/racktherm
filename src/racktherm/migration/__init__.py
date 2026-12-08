"""Recoverable layout migration between topology revisions.

A topology revision can split or move thermal regions.  Re-projecting the
historical sensor inventory directly would silently change which region a past
measurement point belongs to.  This package makes that transition explicit and
recoverable:

* the old projection basis (the exact region each sensor belonged to under the
  old topology, together with both topology and registry identities) is frozen
  into a durable migration record;
* every sensor is matched against the *new* region geometry without guessing;
  a sensor with zero or several candidate regions stays ``pending`` and is
  never projected;
* until a documented cutover time, observations keep using the frozen old
  projection; observations at or after the cutover use the new projection;
* preparing the same pair of layouts twice returns the same migration record
  without performing a second migration;
* a persisted record can be reopened and replayed after an interrupted run.
"""

from .migration import (
    LayoutMigration,
    LineageLink,
    MigrationManager,
    MigrationStatus,
    ProjectionBasis,
    SensorMigration,
    SensorMigrationStatus,
    prepare_migration,
)
from .router import ProjectionOutcome, ProjectionRouter
from .store import MigrationStore
from .workflow import MigrationWorkflow

__all__ = [
    "LayoutMigration",
    "LineageLink",
    "MigrationManager",
    "MigrationStatus",
    "ProjectionBasis",
    "SensorMigration",
    "SensorMigrationStatus",
    "prepare_migration",
    "ProjectionOutcome",
    "ProjectionRouter",
    "MigrationStore",
    "MigrationWorkflow",
]
