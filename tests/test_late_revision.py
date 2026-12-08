"""Bounded late-revision semantics.

These tests exercise the three invariants behind late revision:

* the journal accepts only observations inside a declared bounded window
  behind the closed watermark;
* an estimator replay touches the affected window and the chain after it,
  leaving earlier windows untouched and every revision strictly increasing;
* one execution receipt's feedback is consumed exactly once even when the
  window it followed is replayed.
"""

from __future__ import annotations

from pathlib import Path
import unittest

from racktherm.api import RackThermService, load_json
from racktherm.estimation import Estimator
from racktherm.model import Channel, Observation, Quality, RackThermError, Region, Sensor, SensorKind, Position
from racktherm.sensing import ObservationJournal, SensorRegistry
from racktherm.topology import AirflowEdge, AirflowGraph, ProjectedValue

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
    return graph.snapshot()


def registry_fixture():
    return SensorRegistry([
        Sensor("ai", Position("r1", 2, "front"), SensorKind.INLET),
        Sensor("ao", Position("r1", 3, "rear"), SensorKind.OUTLET),
        Sensor("bi", Position("r1", 12, "front"), SensorKind.INLET),
        Sensor("bo", Position("r1", 13, "rear"), SensorKind.OUTLET),
        Sensor("ci", Position("r1", 22, "front"), SensorKind.INLET),
        Sensor("co", Position("r1", 23, "rear"), SensorKind.OUTLET),
    ])


def projected(snapshot, event_time_s: float, *, offset: float = 0.0):
    values = []
    for index, (sensor_id, kind) in enumerate((
        ("ai", SensorKind.INLET), ("ao", SensorKind.OUTLET),
        ("bi", SensorKind.INLET), ("bo", SensorKind.OUTLET),
        ("ci", SensorKind.INLET), ("co", SensorKind.OUTLET),
    )):
        values.append(ProjectedValue(
            region_id=("a", "a", "b", "b", "c", "c")[index],
            kind=kind,
            temperature_c=25 + index * 2 + offset,
            event_time_s=event_time_s,
            source_sensor_ids=(sensor_id,),
            quality=Quality.GOOD,
            topology_version=snapshot.version,
            registry_version=1,
        ))
    return tuple(values)


def physical_memory(estimator):
    """Memory without the per-region revision, which must change on revision."""
    return {
        key: (value[0], value[1], value[2], value[3])
        for key, value in estimator.memory().items()
    }


class JournalLateBoundTests(unittest.TestCase):
    def test_late_observation_inside_bound_is_accepted_and_marked(self):
        journal = ObservationJournal(max_lateness_s=5, revision_lateness_s=10)
        journal.append(Observation("s", 1, 20, 20, 25))
        self.assertEqual(journal.watermark, 15)
        self.assertEqual(journal.revision_watermark, 5)
        outcome = journal.append_late(Observation("s", 2, 8, 30, 26))
        self.assertTrue(outcome.accepted)
        self.assertTrue(outcome.late)
        self.assertEqual(len(journal), 2)

    def test_late_observation_beyond_bound_is_discarded(self):
        journal = ObservationJournal(max_lateness_s=5, revision_lateness_s=10)
        journal.append(Observation("s", 1, 20, 20, 25))
        outcome = journal.append_late(Observation("s", 2, 2, 30, 26))
        self.assertFalse(outcome.accepted)
        self.assertEqual(len(journal), 1)

    def test_regular_ingestion_still_rejects_late(self):
        journal = ObservationJournal(max_lateness_s=5, revision_lateness_s=10)
        journal.append(Observation("s", 1, 20, 20, 25))
        self.assertFalse(journal.append(Observation("s", 2, 8, 30, 26)).accepted)

    def test_identity_conflict_wins_over_late_path(self):
        journal = ObservationJournal(max_lateness_s=5, revision_lateness_s=10)
        journal.append(Observation("s", 1, 20, 20, 25))
        outcome = journal.append_late(Observation("s", 1, 20, 20, 30))
        self.assertTrue(outcome.conflict)
        self.assertEqual(len(journal), 1)

    def test_late_watermark_never_moves_backwards(self):
        journal = ObservationJournal(max_lateness_s=5, revision_lateness_s=10)
        journal.append(Observation("s", 1, 20, 20, 25))
        journal.append_late(Observation("s", 2, 8, 30, 26))
        self.assertEqual(journal.watermark, 15)
        self.assertEqual(journal.revision_watermark, 5)


class EstimatorRevisionTests(unittest.TestCase):
    def test_only_affected_window_and_chain_are_revised(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        estimator.estimate_window(projected(snapshot, 70), start_s=60, end_s=120)
        estimator.estimate_window(projected(snapshot, 130), start_s=120, end_s=180)
        before = estimator.windows
        self.assertEqual(before, ((0, 60, 1), (60, 120, 2), (120, 180, 3)))

        estimator.revise_windows({(0, 60): projected(snapshot, 10, offset=3.0)})
        after = estimator.windows
        self.assertEqual(tuple(item[:2] for item in after), ((0, 60), (60, 120), (120, 180)))
        # The first affected window and every contiguous window after it are
        # replayed; all get a strictly larger revision.
        self.assertEqual([item[2] for item in after], [4, 5, 6])

    def test_windows_after_the_revision_are_not_reopened(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        estimator.estimate_window(projected(snapshot, 70), start_s=60, end_s=120)
        before = estimator.windows
        estimator.revise_windows({(60, 120): projected(snapshot, 70, offset=4.0)})
        after = estimator.windows
        self.assertEqual(after[0], before[0])
        self.assertGreater(after[1][2], before[1][2])

    def test_revisions_are_strictly_increasing_across_batches(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        versions = [estimator.revision]
        for offset in (1.0, 2.0):
            estimator.revise_windows({(0, 60): projected(snapshot, 10, offset=offset)})
            versions.append(estimator.revision)
        self.assertEqual(versions, sorted(versions))
        self.assertEqual(len(set(versions)), len(versions))
        self.assertEqual(estimator.windows[0][2], versions[-1])

    def test_unknown_window_is_rejected(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        with self.assertRaises(RackThermError):
            estimator.revise_windows({(30, 90): ()})

    def test_replay_matches_a_clean_recompute(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        estimator.estimate_window(projected(snapshot, 70), start_s=60, end_s=120)
        estimator.revise_windows({(0, 60): projected(snapshot, 10, offset=3.0)})

        clean = Estimator(snapshot)
        clean.estimate_window(projected(snapshot, 10, offset=3.0), start_s=0, end_s=60)
        clean.estimate_window(projected(snapshot, 70), start_s=60, end_s=120)
        self.assertEqual(physical_memory(estimator), physical_memory(clean))
        self.assertEqual(
            [(e.region_id, e.outlet_c, e.thermal_mass_c) for e in estimator.latest_estimates()],
            [(e.region_id, e.outlet_c, e.thermal_mass_c) for e in clean.latest_estimates()],
        )

    def test_receipt_feedback_is_not_duplicated_by_replay(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        self.assertTrue(estimator.apply_execution_feedback("r1", {"a": 0.2}))
        estimator.revise_windows({(0, 60): projected(snapshot, 10, offset=3.0)})

        clean = Estimator(snapshot)
        clean.estimate_window(projected(snapshot, 10, offset=3.0), start_s=0, end_s=60)
        clean.apply_execution_feedback("r1", {"a": 0.2})
        self.assertEqual(physical_memory(estimator), physical_memory(clean))
        self.assertFalse(clean.apply_execution_feedback("r1", {"a": 0.2}))
        self.assertFalse(estimator.apply_execution_feedback("r1", {"a": 0.2}))

    def test_feedback_between_windows_is_replayed_at_the_same_boundary(self):
        snapshot = graph_fixture()
        estimator = Estimator(snapshot)
        estimator.estimate_window(projected(snapshot, 10), start_s=0, end_s=60)
        estimator.apply_execution_feedback("r1", {"a": 0.2})
        estimator.estimate_window(projected(snapshot, 70), start_s=60, end_s=120)
        estimator.revise_windows({(0, 60): projected(snapshot, 10, offset=3.0)})

        clean = Estimator(snapshot)
        clean.estimate_window(projected(snapshot, 10, offset=3.0), start_s=0, end_s=60)
        clean.apply_execution_feedback("r1", {"a": 0.2})
        clean.estimate_window(projected(snapshot, 70), start_s=60, end_s=120)
        self.assertEqual(physical_memory(estimator), physical_memory(clean))
        self.assertEqual(
            [(e.region_id, e.outlet_c, e.thermal_mass_c) for e in estimator.latest_estimates()],
            [(e.region_id, e.outlet_c, e.thermal_mass_c) for e in clean.latest_estimates()],
        )


class ServiceLateRevisionTests(unittest.TestCase):
    def _service(self):
        return RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"),
            load_json(ROOT / "samples/layout-v2.json"),
            revision_lateness_s=60.0,
        )

    def _readings(self):
        # Two readings per sensor at t=10 and t=50, enough to close the 0-60
        # window with watermark 50-30=20.  Calibration versions match the
        # layout so projection can apply the historical offsets.
        calibration = {
            "a-low-in": 2, "a-low-out": 1, "a-high-in": 3,
            "a-high-out": 1, "b-low-in": 1, "b-low-out": 2,
        }
        rows = []
        for sequence, (event, base) in enumerate(((10, 24.0), (50, 25.0)), start=1):
            for sensor_id, kind_offset in (
                ("a-low-in", 0.0), ("a-low-out", 10.0),
                ("a-high-in", 3.0), ("a-high-out", 15.0),
                ("b-low-in", 0.5), ("b-low-out", 9.0),
            ):
                rows.append({
                    "version": 2, "sensor_id": sensor_id, "sequence": sequence,
                    "event_time_s": event, "received_time_s": event + 1,
                    "temperature_c": base + kind_offset, "quality": "good",
                    "calibration_version": calibration[sensor_id], "source_id": "collector",
                })
        return rows

    def test_late_batch_reopens_only_affected_window_and_keeps_contiguity(self):
        service = self._service()
        service.ingest(self._readings())
        service.estimate(start_s=0, end_s=60)
        service.estimate(start_s=60, end_s=120)
        before = service.estimator.windows
        late = {
            "version": 2, "sensor_id": "b-low-out", "sequence": 3,
            "event_time_s": 40, "received_time_s": 90,
            "temperature_c": 41.0, "quality": "good",
            "calibration_version": 2, "source_id": "collector-b",
        }
        result = service.ingest_late([late])
        self.assertTrue(result.revised)
        self.assertTrue(all(item["accepted"] for item in result.outcomes))
        # The affected batch window (0-60) and the chain that follows it are
        # replayed so later revisions stay continuous; earlier windows
        # (there are none here) would be left untouched.
        self.assertEqual(result.windows, ((0, 60), (60, 120)))
        after = service.estimator.windows
        self.assertEqual(tuple(item[:2] for item in after), ((0, 60), (60, 120)))
        self.assertGreater(after[0][2], before[0][2])
        self.assertGreater(after[1][2], before[1][2])
        self.assertGreater(after[1][2], after[0][2])
        self.assertEqual(result.revision, after[1][2])

    def test_late_batch_outside_bound_is_rejected(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"),
            load_json(ROOT / "samples/layout-v2.json"),
            revision_lateness_s=5.0,
        )
        service.ingest(self._readings())
        service.estimate(start_s=0, end_s=60)
        late = {
            "version": 2, "sensor_id": "b-low-out", "sequence": 3,
            "event_time_s": 1, "received_time_s": 90,
            "temperature_c": 41.0, "quality": "good",
            "calibration_version": 2, "source_id": "collector-b",
        }
        result = service.ingest_late([late])
        self.assertFalse(result.revised)
        self.assertFalse(result.outcomes[0]["accepted"])

    def test_repeat_late_batches_produce_increasing_revisions(self):
        service = self._service()
        service.ingest(self._readings())
        service.estimate(start_s=0, end_s=60)
        revisions = [service.estimator.revision]
        for sequence, temperature in ((3, 41.0), (4, 42.0)):
            service.ingest_late([{
                "version": 2, "sensor_id": "b-low-out", "sequence": sequence,
                "event_time_s": 40 + sequence, "received_time_s": 90,
                "temperature_c": temperature, "quality": "good",
                "calibration_version": 2, "source_id": "collector-b",
            }])
            revisions.append(service.estimator.revision)
        self.assertEqual(revisions, sorted(revisions))
        self.assertTrue(all(revisions[i] > revisions[i - 1] for i in range(1, len(revisions))))

    def test_revision_does_not_change_execution_state(self):
        service = self._service()
        service.ingest(self._readings())
        result = service.run_window(start_s=0, end_s=60, now_s=60)
        airflow_after = service.executor.state.copy_airflow()
        service.ingest_late([{
            "version": 2, "sensor_id": "b-low-out", "sequence": 3,
            "event_time_s": 40, "received_time_s": 90,
            "temperature_c": 41.0, "quality": "good",
            "calibration_version": 2, "source_id": "collector-b",
        }])
        self.assertEqual(service.executor.state.copy_airflow(), airflow_after)
        self.assertEqual(service.executor.state.version, result.receipt.state_version_after)

    def test_executed_receipt_feedback_is_applied_once_through_revision(self):
        service = self._service()
        service.ingest(self._readings())
        service.estimate(start_s=0, end_s=60)
        plan = service.create_plan(now_s=60)
        receipt = service.execute(plan.plan_id, now_s=61)
        before = dict(service.estimator.memory())
        late = {
            "version": 2, "sensor_id": "b-low-out", "sequence": 3,
            "event_time_s": 40, "received_time_s": 90,
            "temperature_c": 41.0, "quality": "good",
            "calibration_version": 2, "source_id": "collector-b",
        }
        service.ingest_late([late])
        # Replaying the window must not apply the receipt's feedback a second
        # time on top of the state produced by the original execution.
        clean = self._service()
        clean.ingest(self._readings())
        clean.estimate(start_s=0, end_s=60)
        clean.create_plan(now_s=60)
        clean.execute(plan.plan_id, now_s=61)
        clean.ingest_late([late])
        self.assertEqual(dict(service.estimator.memory()), dict(clean.estimator.memory()))
        self.assertNotEqual(before, dict(service.estimator.memory()))
        self.assertIsNotNone(receipt.receipt_id)

    def test_new_window_after_revision_continues_contiguously(self):
        service = self._service()
        service.ingest(self._readings())
        service.estimate(start_s=0, end_s=60)
        service.ingest_late([{
            "version": 2, "sensor_id": "b-low-out", "sequence": 3,
            "event_time_s": 40, "received_time_s": 90,
            "temperature_c": 41.0, "quality": "good",
            "calibration_version": 2, "source_id": "collector-b",
        }])
        service.estimate(start_s=60, end_s=120)
        windows = service.estimator.windows
        self.assertEqual(tuple(item[:2] for item in windows), ((0, 60), (60, 120)))
        self.assertGreater(windows[1][2], windows[0][2])


if __name__ == "__main__":
    unittest.main()
