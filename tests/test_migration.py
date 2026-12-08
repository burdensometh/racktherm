"""Tests for recoverable layout migration between topology revisions.

The suite maps directly onto the migration contract:

1. old projection evidence is frozen and historical points keep their region;
2. new region identities are captured, including geometric lineage;
3. ambiguous points stay pending and are never guessed or silently dropped;
4. the old projection stays readable while a migration is in progress;
5. after completion, new observations use the new projection;
6. preparing the same transition twice never performs a second migration.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from racktherm.api import load_json, load_jsonl, topology_from_document
from racktherm.estimation import Estimator
from racktherm.migration import (
    LayoutMigration,
    MigrationManager,
    MigrationStatus,
    MigrationStore,
    MigrationWorkflow,
    SensorMigrationStatus,
    prepare_migration,
)
from racktherm.migration.router import ProjectionExclusionReason
from racktherm.model import Position, RackThermError
from racktherm.sensing import SensorRegistry, decode_layout
from racktherm.topology import AirflowGraph, ProjectionIndex
from racktherm.model import Channel, Region, Sensor, SensorKind


ROOT = Path(__file__).resolve().parents[1]
MIG = ROOT / "samples" / "migration"
CUTOVER = 100.0


def _region(region_id: str, rack: str, u0: float, u1: float, fan: str) -> Region:
    return Region(region_id, rack, u0, u1, 100000.0, 40.0, 28.0, 38.0, 1500.0, fan, 0.2, 1.0)


def _workflow(store_dir: str, *, cutover: float = CUTOVER) -> MigrationWorkflow:
    return MigrationWorkflow(
        old_topology=topology_from_document(load_json(MIG / "topology-v7-old.json")),
        new_topology=topology_from_document(load_json(MIG / "topology-v8-new.json")),
        old_layout=load_json(MIG / "layout-old.json"),
        new_layout=load_json(MIG / "layout-new.json"),
        store=MigrationStore(store_dir),
        cutover_time_s=cutover,
        prepared_at_s=90.0,
    )


class PreparationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workflow = _workflow(self._tmp.name)
        self.migration = self.workflow.migration

    def test_frozen_basis_records_old_projection_evidence(self):
        basis = {item.sensor_id: item for item in self.migration.basis}
        split = basis["a-split-in"]
        self.assertEqual(split.region_id, "rack-a-low")
        self.assertEqual(split.topology_version, 7)
        self.assertEqual(split.position.u, 10)
        # Every enabled old-layout sensor has a frozen basis.
        _, old_sensors = decode_layout(load_json(MIG / "layout-old.json"))
        self.assertEqual(
            {item.sensor_id for item in old_sensors},
            {item.sensor_id for item in self.migration.basis},
        )

    def test_unambiguous_sensor_tracks_new_region_identity(self):
        moved = self.migration.sensor("a-low-in")
        self.assertEqual(moved.status, SensorMigrationStatus.RESOLVED)
        self.assertEqual(moved.old_region_id, "rack-a-low")
        self.assertEqual(moved.new_region_id, "rack-a-bottom")

    def test_multi_region_containment_is_pending_not_guessed(self):
        split = self.migration.sensor("a-split-in")
        self.assertEqual(split.status, SensorMigrationStatus.PENDING)
        self.assertEqual(
            set(split.candidate_region_ids), {"rack-a-bottom", "rack-a-mid"}
        )
        self.assertIsNone(split.new_region_id)

    def test_uncontained_position_is_pending_not_guessed(self):
        gap = self.migration.sensor("b-low-in")
        self.assertEqual(gap.status, SensorMigrationStatus.PENDING)
        self.assertEqual(gap.candidate_region_ids, ())
        self.assertIsNone(gap.new_region_id)

    def test_new_only_sensor_has_no_fabricated_historical_basis(self):
        self.assertIn("a-mid-in", self.migration.new_sensor_ids)
        self.assertNotIn("a-mid-in", {item.sensor_id for item in self.migration.basis})

    def test_lineage_captures_region_split_and_move(self):
        pairs = {(link.old_region_id, link.new_region_id) for link in self.migration.lineage}
        # The old low region splits into bottom and mid.
        self.assertIn(("rack-a-low", "rack-a-bottom"), pairs)
        self.assertIn(("rack-a-low", "rack-a-mid"), pairs)
        self.assertIn(("rack-b-low", "rack-b-low"), pairs)

    def test_identical_topology_is_rejected(self):
        topo = topology_from_document(load_json(MIG / "topology-v7-old.json"))
        _, sensors = decode_layout(load_json(MIG / "layout-old.json"))
        registry = SensorRegistry(sensors)
        with self.assertRaises(RackThermError):
            prepare_migration(
                old_topology=topo, new_topology=topo,
                old_registry=registry, new_registry=registry,
                cutover_time_s=100, prepared_at_s=90,
            )


class RoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workflow = _workflow(self._tmp.name)
        self.outcomes = self.workflow.ingest(load_jsonl(MIG / "readings-migration.jsonl"))
        self.assertTrue(all(item["accepted"] for item in self.outcomes))

    def test_old_projection_remains_readable_during_migration(self):
        outcome = self.workflow.route(0, CUTOVER)
        self.assertEqual(outcome.excluded, ())
        regions = {item.region_id for item in outcome.projected}
        self.assertEqual(regions, {"rack-a-low", "rack-a-high", "rack-b-low"})
        self.assertTrue(all(item.topology_version == 7 for item in outcome.projected))

    def test_historical_point_keeps_its_original_region(self):
        outcome = self.workflow.route(0, CUTOVER)
        split = [
            item for item in outcome.projected
            if "a-split-in" in item.source_sensor_ids
        ][0]
        self.assertEqual(split.region_id, "rack-a-low")
        self.assertEqual(split.topology_version, 7)

    def test_pending_sensors_excluded_after_cutover_with_reason(self):
        outcome = self.workflow.route(CUTOVER, 200)
        excluded = {obs.sensor_id: reason for obs, reason in outcome.excluded}
        self.assertEqual(excluded.get("a-split-in"), ProjectionExclusionReason.PENDING)
        self.assertEqual(excluded.get("b-low-in"), ProjectionExclusionReason.PENDING)
        self.assertEqual(excluded.get("b-low-out"), ProjectionExclusionReason.PENDING)
        # Resolved sensors still project onto the new topology in the same batch.
        self.assertTrue(all(item.topology_version == 8 for item in outcome.projected))

    def test_window_straddling_cutover_is_refused(self):
        with self.assertRaisesRegex(RackThermError, "straddles the cutover"):
            self.workflow.estimate_window(lambda snap: Estimator(snap), 0, 200)

    def test_boundary_window_is_not_straddling(self):
        # [0, cutover) is entirely old-side and must estimate cleanly.
        estimates = self.workflow.estimate_window(lambda snap: Estimator(snap), 0, CUTOVER)
        self.assertTrue(all(item.topology_version == 7 for item in estimates))


class ResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workflow = _workflow(self._tmp.name)
        self.manager = MigrationManager()

    def test_ambiguity_resolution_requires_containing_region(self):
        with self.assertRaisesRegex(RackThermError, "does not contain"):
            self.workflow.resolve("a-split-in", "rack-a-high")

    def test_ambiguity_resolution_is_geometrically_bounded(self):
        self.workflow.resolve("a-split-in", "rack-a-mid")
        decision = self.workflow.migration.sensor("a-split-in")
        self.assertEqual(decision.status, SensorMigrationStatus.RESOLVED)
        self.assertEqual(decision.new_region_id, "rack-a-mid")

    def test_resolve_is_idempotent_for_same_region(self):
        self.workflow.resolve("a-split-in", "rack-a-mid")
        first = self.workflow.migration
        self.workflow.resolve("a-split-in", "rack-a-mid")
        self.assertEqual(self.workflow.migration, first)

    def test_relocation_requires_unique_new_region(self):
        # Moving onto the still-overlapping boundary (u=10) is refused.
        with self.assertRaisesRegex(RackThermError, "exactly one new region"):
            self.workflow.relocate("b-low-in", Position("rack-a", 10, "front"))

    def test_relocation_records_physical_move_and_keeps_frozen_basis(self):
        self.workflow.relocate("b-low-in", Position("rack-b", 14, "front"))
        decision = self.workflow.migration.sensor("b-low-in")
        self.assertEqual(decision.status, SensorMigrationStatus.RESOLVED)
        self.assertEqual(decision.new_region_id, "rack-b-low")
        basis = self.workflow.migration.basis_for("b-low-in")
        self.assertEqual(basis.position.u, 8)  # original position preserved
        self.assertIn("physical relocation", decision.reason)

    def test_completion_blocked_while_pending(self):
        with self.assertRaisesRegex(RackThermError, "unresolved sensors"):
            self.workflow.complete(completed_at_s=95)


class CompletionAndIdempotencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workflow = _workflow(self._tmp.name)
        self.workflow.ingest(load_jsonl(MIG / "readings-migration.jsonl"))
        self.workflow.resolve("a-split-in", "rack-a-mid")
        self.workflow.relocate("b-low-in", Position("rack-b", 14, "front"))
        self.workflow.relocate("b-low-out", Position("rack-b", 15, "rear"))
        self.workflow.complete(completed_at_s=95)

    def test_completed_migration_routes_new_observations_to_new_topology(self):
        outcome = self.workflow.route(CUTOVER, 200)
        self.assertEqual(outcome.excluded, ())
        self.assertTrue(all(item.topology_version == 8 for item in outcome.projected))
        regions = {item.region_id for item in outcome.projected}
        self.assertIn("rack-a-mid", regions)
        self.assertIn("rack-b-low", regions)

    def test_old_history_still_readable_after_completion(self):
        outcome = self.workflow.route(0, CUTOVER)
        self.assertTrue(all(item.topology_version == 7 for item in outcome.projected))
        split = [
            item for item in outcome.projected
            if "a-split-in" in item.source_sensor_ids
        ][0]
        self.assertEqual(split.region_id, "rack-a-low")

    def test_reopen_does_not_create_second_migration(self):
        original_id = self.workflow.migration.migration_id
        reopened = _workflow(self._tmp.name)
        self.assertEqual(reopened.migration.migration_id, original_id)
        self.assertEqual(reopened.migration.status, MigrationStatus.COMPLETED)
        self.assertEqual(reopened.pending_sensor_ids, ())
        # The store still holds exactly one record.
        self.assertEqual(len(MigrationStore(self._tmp.name).all()), 1)

    def test_repeated_preparation_is_byte_stable(self):
        store = MigrationStore(self._tmp.name)
        before = store.load(self.workflow.migration.migration_id)
        reopened = _workflow(self._tmp.name)
        self.assertEqual(reopened.migration.to_dict(), before.to_dict())

    def test_completed_record_is_durable_json(self):
        path = Path(self._tmp.name) / f"{self.workflow.migration.migration_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["completed_at_s"], 95)
        roundtrip = LayoutMigration.from_dict(data)
        self.assertEqual(roundtrip, self.workflow.migration)

    def test_reopen_rejects_drifted_registry(self):
        # The same topology identities but a changed sensor layout must not be
        # silently accepted as the stored migration.
        drifted_layout = dict(load_json(MIG / "layout-new.json"))
        drifted_layout["sensors"] = [
            dict(item, calibration_offset_c=9.9) for item in drifted_layout["sensors"]
        ]
        with self.assertRaisesRegex(RackThermError, "does not match supplied inputs"):
            MigrationWorkflow(
                old_topology=topology_from_document(load_json(MIG / "topology-v7-old.json")),
                new_topology=topology_from_document(load_json(MIG / "topology-v8-new.json")),
                old_layout=load_json(MIG / "layout-old.json"),
                new_layout=drifted_layout,
                store=MigrationStore(self._tmp.name),
                cutover_time_s=CUTOVER,
                prepared_at_s=90.0,
            )

    def test_reopen_rejects_changed_cutover(self):
        with self.assertRaisesRegex(RackThermError, "uses cutover"):
            _workflow(self._tmp.name, cutover=125.0)


class RollbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workflow = _workflow(self._tmp.name)
        self.workflow.ingest(load_jsonl(MIG / "readings-migration.jsonl"))

    def test_rollback_keeps_evidence_but_blocks_new_projection(self):
        self.workflow.rollback()
        self.assertEqual(self.workflow.migration.status, MigrationStatus.ROLLED_BACK)
        # Old history remains fully readable.
        old = self.workflow.route(0, CUTOVER)
        self.assertTrue(all(item.topology_version == 7 for item in old.projected))
        # Post-cutover observations are refused rather than mis-attributed.
        post = self.workflow.route(CUTOVER, 200)
        self.assertTrue(
            all(reason == ProjectionExclusionReason.ROLLED_BACK for _, reason in post.excluded)
        )

    def test_rollback_is_idempotent(self):
        self.workflow.rollback()
        first = self.workflow.migration
        self.workflow.rollback()
        self.assertEqual(self.workflow.migration, first)


class StoreTests(unittest.TestCase):
    def test_atomic_save_and_index_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MigrationStore(directory)
            workflow = _workflow(directory)
            record = workflow.migration
            # Re-saving identical content is a no-op.
            self.assertFalse(store.save(record))
            reloaded = store.load(record.migration_id)
            self.assertEqual(reloaded, record)
            self.assertEqual(store.find(
                old_topology_identity=record.old_topology_identity,
                new_topology_identity=record.new_topology_identity,
            ).migration_id, record.migration_id)

    def test_same_id_different_content_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MigrationStore(directory)
            workflow = _workflow(directory)
            record = workflow.migration
            store.save(record)
            tampered = MigrationManager().rollback(record)
            # rollback legitimately uses replace(); a raw save of changed
            # content under the same id must still be refused.
            with self.assertRaises(RackThermError):
                store.save(tampered)


class PlainProjectionIndexUnaffectedTests(unittest.TestCase):
    """The strict single-region index used by normal services is unchanged."""

    def test_strict_index_still_rejects_ambiguous_geometry(self):
        graph = AirflowGraph([
            _region("lo", "r1", 0, 11, "flo"),
            _region("hi", "r1", 10, 20, "fhi"),
        ])
        graph.upsert_channel(Channel("ch", 1.0, {"lo": 1.0, "hi": 1.0}))
        snapshot = graph.snapshot()
        registry = SensorRegistry([
            Sensor("boundary", Position("r1", 10, "front"), SensorKind.INLET),
        ])
        with self.assertRaises(RackThermError):
            ProjectionIndex(snapshot, registry)


class CliTests(unittest.TestCase):
    """The CLI drives the same durable state machine across process-like calls."""

    def _argv(self, store_dir: str) -> list[str]:
        return [
            "--store", store_dir,
            "--old-topology", str(MIG / "topology-v7-old.json"),
            "--new-topology", str(MIG / "topology-v8-new.json"),
            "--old-layout", str(MIG / "layout-old.json"),
            "--new-layout", str(MIG / "layout-new.json"),
            "--cutover", "100",
            "--prepared-at", "90",
        ]

    def test_full_cli_lifecycle_and_reopen(self):
        import io
        import contextlib
        from racktherm.migration.cli import main as cli_main

        with tempfile.TemporaryDirectory() as store_dir:
            base = self._argv(store_dir)

            def run(*extra: str) -> dict:
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    code = cli_main([*base, *extra])
                self.assertEqual(code, 0, buffer.getvalue())
                return json.loads(buffer.getvalue())

            first = run("prepare")
            self.assertEqual(first["status"], "prepared")
            self.assertEqual(len(first["pending"]), 3)
            # A second prepare reopens rather than creating another record.
            second = run("prepare")
            self.assertEqual(second["migration_id"], first["migration_id"])
            self.assertEqual(len(MigrationStore(store_dir).all()), 1)

            run("resolve", "--sensor", "a-split-in", "--region", "rack-a-mid")
            run("relocate", "--sensor", "b-low-in", "--rack", "rack-b", "--u", "14", "--face", "front")
            run("relocate", "--sensor", "b-low-out", "--rack", "rack-b", "--u", "15", "--face", "rear")
            completed = run("complete")
            self.assertEqual(completed["status"], "completed")

            old = run(
                "route", "--observations", str(MIG / "readings-migration.jsonl"),
                "--start", "0", "--end", "100",
            )
            self.assertEqual({item["topology_version"] for item in old["projected"]}, {7})
            self.assertEqual(old["excluded"], [])

            new = run(
                "route", "--observations", str(MIG / "readings-migration.jsonl"),
                "--start", "100", "--end", "200",
            )
            self.assertEqual({item["topology_version"] for item in new["projected"]}, {8})
            self.assertEqual(new["excluded"], [])

    def test_cli_reports_error_when_completing_with_pending(self):
        import io
        import contextlib
        from racktherm.migration.cli import main as cli_main

        with tempfile.TemporaryDirectory() as store_dir:
            base = self._argv(store_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                cli_main([*base, "prepare"])
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = cli_main([*base, "complete"])
            self.assertEqual(code, 2)
            self.assertIn("unresolved sensors", err.getvalue())


if __name__ == "__main__":
    unittest.main()
