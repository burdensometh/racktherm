"""Durable storage for migration records.

A store is a directory containing one JSON file per migration plus an index of
record ids.  Writes are atomic (temp file + ``os.replace``) so an interrupted
process never leaves a half-written record, and loading is read-only, allowing
a fresh process to reopen and continue a migration after a crash.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from typing import Iterable

from racktherm.model import RackThermError, canonical_json

from .migration import LayoutMigration, MigrationStatus, migration_from_dict, to_migration_dict


class MigrationStore:
    """File-backed, idempotent repository of :class:`LayoutMigration`."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = RLock()
        self._index_path = self.directory / "index.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self._index_path.exists():
            self._write_index(())

    # ------------------------------------------------------------------ paths
    def _path(self, migration_id: str) -> Path:
        if not migration_id or any(character in migration_id for character in (os.sep, "/", "\\")):
            raise RackThermError("invalid migration id")
        return self.directory / f"{migration_id}.json"

    def _write_index(self, ids: Iterable[str]) -> None:
        payload = canonical_json({"migrations": tuple(sorted(ids))})
        temp = self._index_path.with_suffix(".json.tmp")
        temp.write_text(payload, encoding="utf-8")
        os.replace(temp, self._index_path)

    def _read_index(self) -> tuple[str, ...]:
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RackThermError(f"migration index is unreadable: {exc}") from exc
        return tuple(str(value) for value in data.get("migrations", ()))

    # ------------------------------------------------------------------ write
    def save(self, migration: LayoutMigration) -> bool:
        """Persist a record.

        Saving the same ``migration_id`` with identical content is a harmless
        replay and returns ``False``; a different payload under the same id is
        refused because migration ids are content-derived and a clash signals
        that two different transitions were pointed at the same store slot.
        """
        with self._lock:
            path = self._path(migration.migration_id)
            payload = canonical_json(to_migration_dict(migration))
            if path.exists():
                current = path.read_text(encoding="utf-8")
                if current == payload:
                    return False
                raise RackThermError(
                    f"migration id {migration.migration_id} already exists with different content"
                )
            temp = path.with_suffix(".json.tmp")
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, path)
            ids = self._read_index()
            if migration.migration_id not in ids:
                self._write_index((*ids, migration.migration_id))
            return True

    def replace(self, migration: LayoutMigration) -> bool:
        """Atomically update an existing record (status or sensor decisions).

        Only a record that already exists under the same id may be replaced.
        The migration id is content-derived from the topology and registry
        identities, which do not change during a state transition, so a
        replacement keeps the same id while persisting the new lifecycle state.
        """
        with self._lock:
            path = self._path(migration.migration_id)
            if not path.exists():
                raise RackThermError(
                    f"cannot replace unknown migration: {migration.migration_id}"
                )
            payload = canonical_json(to_migration_dict(migration))
            temp = path.with_suffix(".json.tmp")
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, path)
            return True

    # ------------------------------------------------------------------- read
    def load(self, migration_id: str) -> LayoutMigration:
        with self._lock:
            path = self._path(migration_id)
            if not path.exists():
                raise RackThermError(f"unknown migration: {migration_id}")
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise RackThermError(f"migration record is unreadable: {migration_id}") from exc
            return migration_from_dict(data)

    def all(self) -> tuple[LayoutMigration, ...]:
        with self._lock:
            return tuple(self.load(migration_id) for migration_id in self._read_index())

    def find(
        self,
        *,
        old_topology_identity: str,
        new_topology_identity: str,
    ) -> LayoutMigration | None:
        """Return the existing record for a transition, making re-runs no-ops."""
        for migration in self.all():
            if (
                migration.old_topology_identity == old_topology_identity
                and migration.new_topology_identity == new_topology_identity
            ):
                return migration
        return None

    def latest(self) -> LayoutMigration | None:
        records = self.all()
        if not records:
            return None
        return sorted(records, key=lambda item: (item.prepared_at_s, item.migration_id))[-1]

    def active(self) -> tuple[LayoutMigration, ...]:
        return tuple(item for item in self.all() if item.status != MigrationStatus.ROLLED_BACK)
