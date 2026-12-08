from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from racktherm.api import RackThermService, load_json, load_jsonl, topology_from_document
from racktherm.estimation import Estimator, EstimatorConfig
from racktherm.execution import SimulationExecutor
from racktherm.model import (
    Action, CalibrationRevision, Channel, Estimate, Observation, Plan, PlanStatus,
    Position, Quality, RackThermError, Region, Sensor, SensorKind, VerificationStatus,
)
from racktherm.policy import AirflowPlanner, PlannerConfig, exhaustive_plan
from racktherm.sensing import ObservationJournal, SensorRegistry, decode_layout, decode_observation, encode_observation
from racktherm.topology import AirflowEdge, AirflowGraph, ProjectionIndex
from racktherm.verification import ForwardConfig, ForwardVerifier


ROOT = Path(__file__).resolve().parents[1]


def region(region_id: str, u0: float, u1: float, fan: str, heat: float = 1200.0) -> Region:
    return Region(region_id, "r1", u0, u1, 100000.0, 40.0, 28.0, 38.0, heat, fan, 0.2, 1.0)


def graph_fixture():
    graph = AirflowGraph()
    graph.upsert_region(region("a", 0, 10, "fa", 1800))
    graph.upsert_region(region("b", 10, 20, "fb", 2000))
    graph.upsert_region(region("c", 20, 30, "fc", 1400))
    graph.upsert_channel(Channel("shared", 1.6, {"a": 1.0, "b": 1.0, "c": 0.5}))
    graph.upsert_edge(AirflowEdge("a", "b", 0.25, 5, "shared"))
    graph.upsert_edge(AirflowEdge("b", "c", 0.20, 5, "shared"))
    return graph, graph.snapshot()


def registry_fixture():
    return SensorRegistry([
        Sensor("ai", Position("r1", 2, "front"), SensorKind.INLET),
        Sensor("ao", Position("r1", 3, "rear"), SensorKind.OUTLET),
        Sensor("bi", Position("r1", 12, "front"), SensorKind.INLET),
        Sensor("bo", Position("r1", 13, "rear"), SensorKind.OUTLET),
        Sensor("ci", Position("r1", 22, "front"), SensorKind.INLET),
        Sensor("co", Position("r1", 23, "rear"), SensorKind.OUTLET),
    ])


def estimate_fixture(snapshot, *, outlet=(36.0, 40.0, 34.0), confidence=0.9, revision=1):
    result = []
    for index, region_id in enumerate(("a", "b", "c")):
        result.append(Estimate(region_id, 0, 60, 25, outlet[index], (25 + outlet[index]) / 2, 0.01, confidence, 2, snapshot.version, revision))
    return tuple(result)


class CodecTests(unittest.TestCase):
    def test_v1_observation_converts_units_and_retains_version(self):
        value = decode_observation({
            "version": 1, "sensor_id": "s", "sequence": 2, "timestamp_ms": 1250,
            "temperature_milli_c": 24500, "collector": "old", "calibration_revision": 3,
        })
        self.assertEqual(value.event_time_s, 1.25)
        self.assertEqual(value.temperature_c, 24.5)
        self.assertEqual(value.source_version, 1)
        self.assertEqual(value.calibration_version, 3)

    def test_v1_roundtrip(self):
        original = Observation("s", 4, 2.5, 2.8, 25.125, Quality.SUSPECT, 1, 2, "legacy")
        self.assertEqual(decode_observation(encode_observation(original, version=1)), original)

    def test_v2_wire_format_omits_internal_calibration_marker(self):
        original = Observation("s", 4, 2.5, 2.8, 25.125, Quality.SUSPECT, 2, 3, "default", calibration_applied=True)
        encoded = encode_observation(original, version=2)
        self.assertNotIn("calibration_applied", encoded)
        decoded = decode_observation(encoded)
        self.assertFalse(decoded.calibration_applied)
        self.assertEqual(decoded.calibration_version, 3)

    def test_layout_calibration_history_decodes(self):
        _, sensors = decode_layout(load_json(ROOT / "samples/layout-v2.json"))
        history = {item.sensor_id: item.revisions for item in sensors}
        self.assertEqual(
            [(r.version, r.offset_c) for r in history["a-high-in"]],
            [(1, 0.2), (2, 0.05), (3, -0.1)],
        )

    def test_old_and_new_layout_have_same_current_sensor_semantics(self):
        _, old = decode_layout(load_json(ROOT / "samples/layout-v1.json"))
        _, new = decode_layout(load_json(ROOT / "samples/layout-v2.json"))
        # The frozen v1 material has no history field; its current revision,
        # offset, position and kind must still decode identically to v2.
        self.assertEqual(len(old), len(new))
        for legacy, current in zip(old, new):
            self.assertEqual(legacy.sensor_id, current.sensor_id)
            self.assertEqual(legacy.position, current.position)
            self.assertEqual(legacy.kind, current.kind)
            self.assertEqual(legacy.enabled, current.enabled)
            self.assertEqual(legacy.calibration_version, current.calibration_version)
            self.assertEqual(legacy.calibration_offset_c, current.calibration_offset_c)
        # v2 additionally retains the revisions the v1-era sensors were
        # recorded under, so historical observations stay interpretable.
        histories = {sensor.sensor_id: sensor.revisions for sensor in new}
        self.assertEqual(
            [item.version for item in histories["a-low-in"]], [1, 2],
        )
        self.assertEqual(histories["a-low-in"][0].offset_c, 0.25)

    def test_unknown_version_rejected(self):
        with self.assertRaises(RackThermError):
            decode_observation({"version": 9})


class SensingTests(unittest.TestCase):
    def test_identical_replay_is_idempotent(self):
        journal = ObservationJournal()
        item = Observation("s", 1, 10, 11, 25)
        self.assertTrue(journal.append(item).accepted)
        replay = journal.append(item)
        self.assertTrue(replay.duplicate)
        self.assertEqual(len(journal), 1)

    def test_identity_content_conflict_not_last_write_wins(self):
        journal = ObservationJournal()
        journal.append(Observation("s", 1, 10, 11, 25))
        result = journal.append(Observation("s", 1, 10, 11, 30))
        self.assertTrue(result.conflict)
        self.assertEqual(journal.by_sensor("s")[0].temperature_c, 25)

    def test_late_observation_rejected_after_watermark(self):
        journal = ObservationJournal(max_lateness_s=5)
        journal.append(Observation("s", 1, 20, 20, 25))
        result = journal.append(Observation("s", 2, 10, 30, 26))
        self.assertFalse(result.accepted)
        self.assertIn("watermark", result.reason)

    def _registry_with_history(self):
        # Current revision 2 with offset +1.0; historical revision 1 had +1.5.
        sensor = Sensor(
            "s", Position("r1", 1, "front"), SensorKind.INLET,
            calibration_offset_c=1.0, calibration_version=2,
            calibration_history=(
                CalibrationRevision(1, 1.5), CalibrationRevision(2, 1.0),
            ),
        )
        return SensorRegistry([sensor])

    def test_historical_observation_uses_its_own_revision_offset(self):
        registry = self._registry_with_history()
        current = registry.calibrate(Observation("s", 1, 1, 1, 20, calibration_version=2))
        historical = registry.calibrate(Observation("s", 2, 2, 2, 20, calibration_version=1))
        self.assertEqual(current.temperature_c, 21.0)
        self.assertTrue(current.calibration_applied)
        # The old revision is explained by its recorded +1.5 offset, not zero.
        self.assertEqual(historical.temperature_c, 21.5)
        self.assertTrue(historical.calibration_applied)
        self.assertEqual(registry.offset_for_revision("s", 1), 1.5)
        self.assertEqual(registry.offset_for_revision("s", 2), 1.0)

    def test_unknown_old_revision_blocks_calibration(self):
        registry = self._registry_with_history()
        # Revision 0 predates every retained entry: it must not be treated as
        # a zero offset; verification has to stop on the missing evidence.
        with self.assertRaisesRegex(RackThermError, "unknown calibration revision"):
            registry.calibrate(Observation("s", 3, 3, 3, 20, calibration_version=0))

    def test_unknown_future_revision_blocks_calibration(self):
        registry = self._registry_with_history()
        with self.assertRaisesRegex(RackThermError, "unknown calibration revision"):
            registry.calibrate(Observation("s", 4, 4, 4, 20, calibration_version=9))

    def test_calibration_is_idempotent_for_mixed_replay(self):
        registry = self._registry_with_history()
        historical = registry.calibrate(Observation("s", 2, 2, 2, 20, calibration_version=1))
        # Re-feeding an already-calibrated value (e.g. replayed after live
        # reads) must not add the offset a second time.
        again = registry.calibrate(historical)
        self.assertEqual(again, historical)
        self.assertEqual(again.temperature_c, 21.5)

    def test_registry_upsert_preserves_and_extends_calibration_history(self):
        registry = self._registry_with_history()
        registry.upsert(Sensor(
            "s", Position("r1", 1, "front"), SensorKind.INLET,
            calibration_offset_c=0.5, calibration_version=3,
        ))
        revisions = registry.calibration_revisions("s")
        self.assertEqual(
            [(item.version, item.offset_c) for item in revisions],
            [(1, 1.5), (2, 1.0), (3, 0.5)],
        )
        # A replay recorded under revision 1 is still explained correctly
        # after the current calibration has moved on to revision 3.
        replayed = registry.calibrate(Observation("s", 5, 5, 5, 20, calibration_version=1))
        self.assertEqual(replayed.temperature_c, 21.5)
        live = registry.calibrate(Observation("s", 6, 6, 6, 20, calibration_version=3))
        self.assertEqual(live.temperature_c, 20.5)

    def test_registered_revision_offset_is_immutable(self):
        registry = self._registry_with_history()
        # Re-registering an existing revision with a different offset would
        # rewrite history and change every replay; it is rejected outright.
        with self.assertRaisesRegex(RackThermError, "immutable"):
            registry.upsert(Sensor(
                "s", Position("r1", 1, "front"), SensorKind.INLET,
                calibration_offset_c=9.9, calibration_version=2,
            ))

    def test_sensor_without_history_exposes_single_current_revision(self):
        # Legacy construction (v1 layout) still yields a resolvable history.
        registry = SensorRegistry([Sensor("s", Position("r1", 1, "front"), SensorKind.INLET, 1.0, 2)])
        self.assertEqual(
            [(item.version, item.offset_c) for item in registry.calibration_revisions("s")],
            [(2, 1.0)],
        )
        with self.assertRaises(RackThermError):
            registry.offset_for_revision("s", 1)

    def test_sensor_history_must_agree_with_current_offset(self):
        with self.assertRaises(RackThermError):
            Sensor(
                "s", Position("r1", 1, "front"), SensorKind.INLET,
                calibration_offset_c=1.0, calibration_version=2,
                calibration_history=(CalibrationRevision(1, 1.5), CalibrationRevision(2, 2.0)),
            )


class TopologyTests(unittest.TestCase):
    def test_incoming_weights_cannot_exceed_one(self):
        graph = AirflowGraph([region("a", 0, 10, "fa"), region("b", 10, 20, "fb"), region("c", 20, 30, "fc")])
        graph.upsert_edge(AirflowEdge("a", "c", 0.7, 1))
        graph.upsert_edge(AirflowEdge("b", "c", 0.5, 1))
        with self.assertRaises(RackThermError):
            graph.snapshot()

    def test_projection_requires_one_region(self):
        _, snapshot = graph_fixture()
        registry = SensorRegistry([Sensor("x", Position("other", 1, "front"), SensorKind.INLET)])
        with self.assertRaises(RackThermError):
            ProjectionIndex(snapshot, registry)

    def test_projection_cache_detects_registry_change(self):
        _, snapshot = graph_fixture()
        registry = registry_fixture()
        index = ProjectionIndex(snapshot, registry)
        registry.upsert(Sensor("ai", Position("r1", 2, "front"), SensorKind.INLET, 0.2, 2))
        with self.assertRaisesRegex(RackThermError, "stale"):
            index.all()

    def test_cycle_rejected_by_order(self):
        graph, _ = graph_fixture()
        graph.upsert_edge(AirflowEdge("c", "a", 0.1, 1, "shared"))
        with self.assertRaisesRegex(RackThermError, "cycle"):
            graph.topological_order()

    def test_projection_records_per_revision_calibration_evidence(self):
        _, snapshot = graph_fixture()
        registry = SensorRegistry([
            Sensor(
                "ai", Position("r1", 2, "front"), SensorKind.INLET,
                calibration_offset_c=1.0, calibration_version=2,
                calibration_history=(CalibrationRevision(1, 1.5), CalibrationRevision(2, 1.0)),
            ),
            Sensor("ao", Position("r1", 3, "rear"), SensorKind.OUTLET),
            Sensor("bi", Position("r1", 12, "front"), SensorKind.INLET),
            Sensor("bo", Position("r1", 13, "rear"), SensorKind.OUTLET),
            Sensor("ci", Position("r1", 22, "front"), SensorKind.INLET),
            Sensor("co", Position("r1", 23, "rear"), SensorKind.OUTLET),
        ])
        index = ProjectionIndex(snapshot, registry)
        # Same sensor, same window: one replayed old-revision reading and one
        # live current-revision reading share a projection bucket.
        projected = index.project((
            Observation("ai", 1, 10, 58, 20.0, calibration_version=1),
            Observation("ai", 2, 10, 11, 20.0, calibration_version=2),
        ))
        self.assertEqual(len(projected), 1)
        value = projected[0]
        self.assertEqual(value.calibration_applied, ((1, 1.5), (2, 1.0)))
        # 21.5 = 20 + historical offset; 21.0 = 20 + current offset.
        self.assertAlmostEqual(value.temperature_c, 21.25)

    def test_projection_blocks_unknown_calibration_revision(self):
        _, snapshot = graph_fixture()
        registry = registry_fixture()
        index = ProjectionIndex(snapshot, registry)
        with self.assertRaisesRegex(RackThermError, "unknown calibration revision"):
            index.project((Observation("ai", 1, 10, 10, 25, calibration_version=7),))


class EstimationTests(unittest.TestCase):
    def _projected(self):
        _, snapshot = graph_fixture()
        registry = registry_fixture()
        index = ProjectionIndex(snapshot, registry)
        observations = []
        for idx, sensor_id in enumerate(("ai", "ao", "bi", "bo", "ci", "co")):
            observations.append(Observation(sensor_id, 1, 10, 10, 25 + idx * 2))
        return snapshot, index.project(observations)

    def test_direct_observations_form_estimates(self):
        snapshot, projected = self._projected()
        values = Estimator(snapshot).estimate_window(projected, start_s=0, end_s=60)
        self.assertEqual(len(values), 3)
        self.assertEqual(values[0].observation_count, 2)
        self.assertGreater(values[0].confidence, 0.8)

    def test_missing_inlet_is_inferred_from_upstream(self):
        snapshot, projected = self._projected()
        projected = tuple(item for item in projected if not (item.region_id == "b" and item.kind == SensorKind.INLET))
        value = {item.region_id: item for item in Estimator(snapshot).estimate_window(projected, start_s=0, end_s=60)}["b"]
        self.assertIn("inlet-inferred", value.reasons)
        self.assertGreater(value.inlet_c, 22)

    def test_windows_cannot_overlap(self):
        snapshot, projected = self._projected()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected, start_s=0, end_s=60)
        with self.assertRaises(RackThermError):
            estimator.estimate_window((), start_s=50, end_s=100)

    def test_feedback_is_idempotent(self):
        snapshot, projected = self._projected()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected, start_s=0, end_s=60)
        self.assertTrue(estimator.apply_execution_feedback("r1", {"a": 0.2}))
        before = estimator.memory()
        self.assertFalse(estimator.apply_execution_feedback("r1", {"a": 0.2}))
        self.assertEqual(before, estimator.memory())


class PolicyTests(unittest.TestCase):
    def test_hot_region_increases(self):
        _, snapshot = graph_fixture()
        plan = AirflowPlanner(snapshot).plan(estimate_fixture(snapshot), {"a": 0.4, "b": 0.4, "c": 0.4}, state_version=0, created_at_s=60)
        after = {item.region_id: item.after for item in plan.actions}
        self.assertGreater(after["b"], 0.4)

    def test_shared_channel_never_exceeded(self):
        _, snapshot = graph_fixture()
        plan = AirflowPlanner(snapshot).plan(estimate_fixture(snapshot, outlet=(40, 40, 40)), {"a": 0.4, "b": 0.4, "c": 0.4}, state_version=0, created_at_s=60)
        candidate = {"a": 0.4, "b": 0.4, "c": 0.4}
        candidate.update({item.region_id: item.after for item in plan.actions})
        demand = candidate["a"] + candidate["b"] + 0.5 * candidate["c"]
        self.assertLessEqual(demand, 1.6 + 1e-12)

    def test_low_confidence_never_reduces(self):
        _, snapshot = graph_fixture()
        plan = AirflowPlanner(snapshot).plan(estimate_fixture(snapshot, outlet=(25, 25, 25), confidence=0.2), {"a": 0.6, "b": 0.6, "c": 0.6}, state_version=0, created_at_s=60)
        self.assertTrue(all(item.after >= item.before for item in plan.actions))

    def test_exhaustive_oracle_respects_capacity_and_is_deterministic(self):
        _, snapshot = graph_fixture()
        values = estimate_fixture(snapshot)
        first = exhaustive_plan(snapshot, values, {"a": 0.4, "b": 0.4, "c": 0.4})
        second = exhaustive_plan(snapshot, values, {"a": 0.4, "b": 0.4, "c": 0.4})
        self.assertEqual(first, second)
        self.assertLessEqual(first[0]["a"] + first[0]["b"] + 0.5 * first[0]["c"], 1.6 + 1e-12)


class ExecutionTests(unittest.TestCase):
    def _plan(self, snapshot, executor):
        return AirflowPlanner(snapshot).plan(
            estimate_fixture(snapshot, outlet=(40, 40, 40)), executor.state.copy_airflow(),
            state_version=executor.state.version, created_at_s=60,
        )

    def test_stale_state_plan_rejected(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        plan = self._plan(snapshot, executor)
        executor.state.version += 1
        receipt = executor.execute(plan, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.REJECTED)

    def test_replay_returns_same_receipt_identity(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        plan = self._plan(snapshot, executor)
        first = executor.execute(plan, now_s=61)
        replay = executor.execute(plan, now_s=70)
        self.assertEqual(first.receipt_id, replay.receipt_id)
        self.assertTrue(replay.idempotent_replay)

    def test_partial_then_resume_applies_each_region_once(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        plan = self._plan(snapshot, executor)
        partial = executor.execute(plan, now_s=61, fail_after=1)
        self.assertEqual(partial.status, PlanStatus.PARTIAL)
        final = executor.resume(plan, now_s=62)
        self.assertEqual(final.status, PlanStatus.APPLIED)
        self.assertEqual(len(final.applied_region_ids), len(set(final.applied_region_ids)))

    def test_rollback_restores_baseline(self):
        _, snapshot = graph_fixture()
        initial = {"a": 0.4, "b": 0.4, "c": 0.4}
        executor = SimulationExecutor(snapshot, initial)
        plan = self._plan(snapshot, executor)
        receipt = executor.execute(plan, now_s=61)
        executor.rollback(plan, receipt, now_s=62)
        self.assertEqual(executor.state.copy_airflow(), initial)


class VerificationTests(unittest.TestCase):
    def test_partial_receipt_cannot_pass_as_complete(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        estimates = estimate_fixture(snapshot, outlet=(40, 40, 40))
        plan = AirflowPlanner(snapshot).plan(estimates, executor.state.copy_airflow(), state_version=0, created_at_s=60)
        receipt = executor.execute(plan, now_s=61, fail_after=1)
        report = ForwardVerifier(snapshot).verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        self.assertEqual(report.status, VerificationStatus.FAIL)
        self.assertTrue(any(item.constraint == "receipt-completeness" and not item.passed for item in report.constraints))

    def test_verification_generates_rollback_on_failure(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        estimates = estimate_fixture(snapshot, outlet=(60, 60, 60))
        plan = AirflowPlanner(snapshot).plan(estimates, executor.state.copy_airflow(), state_version=0, created_at_s=60)
        receipt = executor.execute(plan, now_s=61)
        report = ForwardVerifier(snapshot, ForwardConfig(duration_s=60)).verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        self.assertEqual(report.status, VerificationStatus.FAIL)
        self.assertIsNotNone(report.rollback)

    def test_channel_check_is_independent_of_plan_score(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot)
        plan = Plan("manual", snapshot.version, 1, 0, 1, (), 0, True, baseline_airflow={"a": 1, "b": 1, "c": 1})
        from racktherm.model import Receipt
        receipt = Receipt("r", "manual", PlanStatus.APPLIED, 0, 0, (), completed_at_s=2)
        report = ForwardVerifier(snapshot).verify(estimates, plan, receipt, {"a": 1, "b": 1, "c": 1}, now_s=3)
        self.assertTrue(any(item.constraint.startswith("channel-capacity") and not item.passed for item in report.constraints))


class EndToEndTests(unittest.TestCase):
    def test_sample_workflow_is_json_serializable(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"), load_json(ROOT / "samples/layout-v2.json")
        )
        outcomes = service.ingest(load_jsonl(ROOT / "samples/readings-v2.jsonl"))
        self.assertTrue(all(item["accepted"] for item in outcomes))
        result = service.run_window(start_s=0, end_s=60, now_s=60)
        json.dumps(result.to_dict())
        self.assertEqual(len(result.estimates), 3)

    def test_v1_samples_use_same_product_entrypoint(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"), load_json(ROOT / "samples/layout-v1.json")
        )
        service.ingest(load_jsonl(ROOT / "samples/readings-v1.jsonl"))
        values = service.estimate(start_s=0, end_s=60)
        self.assertEqual({item.region_id for item in values}, {"rack-a-low", "rack-a-high", "rack-b-low"})

    def test_mixed_historical_and_live_window_keeps_revision_offsets(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"), load_json(ROOT / "samples/layout-v2.json")
        )
        service.ingest(load_jsonl(ROOT / "samples/readings-v2.jsonl"))
        values = service.estimate(start_s=0, end_s=60)
        # The window projects successfully even though it mixes revision-1
        # replay rows with current revision-2/3 live rows.
        self.assertTrue(all(item.observation_count >= 1 for item in values))
        projected = service.projection.project(service.journal.between(0, 60))
        used = {revision for item in projected for revision, _ in item.calibration_applied}
        # Both the replayed old revision and the current live revisions were
        # resolved through the retained calibration history.
        self.assertIn(1, used)
        self.assertTrue(used & {2, 3})
        historical = service.registry.offset_for_revision("a-low-in", 1)
        current = service.registry.offset_for_revision("a-low-in", 2)
        self.assertNotEqual(historical, current)

    def test_unknown_revision_blocks_verification_pipeline(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"), load_json(ROOT / "samples/layout-v2.json")
        )
        # Ingestion itself is permissive: the raw evidence is retained and
        # stays readable even when its calibration cannot yet be resolved.
        outcomes = service.ingest([{
            "version": 2, "sensor_id": "a-low-in", "sequence": 99,
            "event_time_s": 12, "received_time_s": 13, "temperature_c": 24.0,
            "quality": "good", "calibration_version": 42, "source_id": "collector-a",
        }])
        self.assertTrue(all(item["accepted"] for item in outcomes))
        with self.assertRaisesRegex(RackThermError, "unknown calibration revision"):
            service.estimate(start_s=0, end_s=60)


if __name__ == "__main__":
    unittest.main()
