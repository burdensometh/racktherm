from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from racktherm.api import RackThermService, load_json, load_jsonl, topology_from_document
from racktherm.estimation import Estimator, EstimatorConfig
from racktherm.execution import SimulationExecutor
from racktherm.model import (
    Action, Channel, Estimate, FanDeployment, Observation, Plan, PlanStatus, Position, Quality,
    RackThermError, Region, Sensor, SensorKind, VerificationStatus,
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

    def test_old_and_new_layout_have_same_sensor_semantics(self):
        _, old = decode_layout(load_json(ROOT / "samples/layout-v1.json"))
        _, new = decode_layout(load_json(ROOT / "samples/layout-v2.json"))
        self.assertEqual(old, new)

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

    def test_calibration_only_applies_to_matching_revision(self):
        registry = SensorRegistry([Sensor("s", Position("r1", 1, "front"), SensorKind.INLET, 1.0, 2)])
        current = registry.calibrate(Observation("s", 1, 1, 1, 20, calibration_version=2))
        historical = registry.calibrate(Observation("s", 2, 2, 2, 20, calibration_version=1))
        self.assertEqual(current.temperature_c, 21)
        self.assertEqual(historical.temperature_c, 20)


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


class DeploymentTests(unittest.TestCase):
    """Target pinning across renames and device replacements."""

    def _executor_and_plan(self, snapshot, outlet=(40.0, 40.0, 40.0)):
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        plan = AirflowPlanner(snapshot).plan(
            estimate_fixture(snapshot, outlet=outlet), executor.state.copy_airflow(),
            state_version=executor.state.version, created_at_s=60,
        )
        return executor, plan

    def test_action_pins_target_device_and_generation(self):
        _, snapshot = graph_fixture()
        _, plan = self._executor_and_plan(snapshot)
        self.assertTrue(plan.actions)
        for action in plan.actions:
            self.assertEqual(action.target, FanDeployment(action.fan_id, 1))
            self.assertEqual(action.target, snapshot.deployments[action.region_id])

    def test_location_rename_still_locates_same_target(self):
        graph, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        graph.upsert_region(replace(snapshot.regions["a"], rack="rack-a-east"))
        renamed = graph.snapshot()
        self.assertEqual(renamed.version, snapshot.version + 1)
        self.assertEqual(renamed.deployments, snapshot.deployments)
        executor.update_topology(renamed)
        receipt = executor.execute(plan, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)
        expected = dict(plan.baseline_airflow)
        expected.update({action.region_id: action.after for action in plan.actions})
        self.assertEqual(executor.state.copy_airflow(), expected)

    def test_replacement_rejects_unexecuted_actions(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        executor.update_topology(snapshot.with_fan_replacement("b", "fb-2"))
        receipt = executor.execute(plan, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.REJECTED)
        self.assertIn("target", receipt.rejected_reason)
        self.assertEqual(receipt.applied, ())
        self.assertEqual(executor.state.copy_airflow(), {"a": 0.4, "b": 0.4, "c": 0.4})

    def test_partial_receipt_attributes_applied_actions_to_original_device(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        partial = executor.execute(plan, now_s=61, fail_after=1)
        self.assertEqual(partial.status, PlanStatus.PARTIAL)
        applied_region = partial.applied_region_ids[0]
        pending = [action.region_id for action in plan.actions if action.region_id != applied_region]
        executor.update_topology(snapshot.with_fan_replacement(pending[0], "fx-2"))
        receipt = executor.resume(plan, now_s=62)
        self.assertEqual(receipt.status, PlanStatus.REJECTED)
        # The interruption record keeps the already-applied action pinned to
        # the device it ran on; the pending action is never executed.
        self.assertEqual(receipt.applied_region_ids, (applied_region,))
        self.assertEqual(receipt.applied[0].action.target, FanDeployment(f"f{applied_region}", 1))
        self.assertEqual(executor.state.airflow[applied_region], 0.6)
        self.assertEqual(executor.state.airflow[pending[0]], 0.4)

    def test_replacement_of_already_applied_region_rejects_resume(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        partial = executor.execute(plan, now_s=61, fail_after=1)
        applied_region = partial.applied_region_ids[0]
        executor.update_topology(snapshot.with_fan_replacement(applied_region, "fx-2"))
        receipt = executor.resume(plan, now_s=62)
        self.assertEqual(receipt.status, PlanStatus.REJECTED)
        self.assertEqual(receipt.applied_region_ids, (applied_region,))
        self.assertEqual(receipt.applied[0].action.target, FanDeployment(f"f{applied_region}", 1))

    def test_rollback_cannot_move_to_replacement_device(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        receipt = executor.execute(plan, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)
        executor.update_topology(snapshot.with_fan_replacement("b", "fb-2"))
        # The receipt still attributes the effects to the original device.
        self.assertEqual(
            {item.action.target for item in receipt.applied},
            {FanDeployment("fa", 1), FanDeployment("fb", 1), FanDeployment("fc", 1)},
        )
        with self.assertRaises(RackThermError):
            executor.rollback(plan, receipt, now_s=62)
        self.assertEqual(executor.state.airflow["b"], 0.6)

    def test_rollback_pins_executed_target(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        receipt = executor.execute(plan, now_s=61)
        rolled_back = executor.rollback(plan, receipt, now_s=62)
        self.assertEqual(rolled_back.status, PlanStatus.ROLLED_BACK)
        for item in rolled_back.applied:
            self.assertEqual(item.action.target, FanDeployment(item.action.fan_id, 1))
        self.assertEqual(executor.state.copy_airflow(), {"a": 0.4, "b": 0.4, "c": 0.4})

    def test_verification_refuses_replaced_target(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        estimates = estimate_fixture(snapshot, outlet=(40, 40, 40))
        receipt = executor.execute(plan, now_s=61)
        verifier = ForwardVerifier(snapshot)
        verifier.verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        verifier.adopt_topology(snapshot.with_fan_replacement("b", "fb-2"))
        with self.assertRaisesRegex(RackThermError, "replaced device"):
            verifier.verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=63)

    def test_verification_rollback_plan_keeps_original_target(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        estimates = estimate_fixture(snapshot, outlet=(60, 60, 60))
        plan = AirflowPlanner(snapshot).plan(estimates, executor.state.copy_airflow(), state_version=0, created_at_s=60)
        receipt = executor.execute(plan, now_s=61)
        report = ForwardVerifier(snapshot, ForwardConfig(duration_s=60)).verify(
            estimates, plan, receipt, executor.state.copy_airflow(), now_s=62
        )
        self.assertEqual(report.status, VerificationStatus.FAIL)
        self.assertIsNotNone(report.rollback)
        for action in report.rollback.actions:
            self.assertEqual(action.target, FanDeployment(action.fan_id, 1))
        executor.update_topology(snapshot.with_fan_replacement("a", "fa-2"))
        rejected = executor.execute(report.rollback, now_s=63)
        self.assertEqual(rejected.status, PlanStatus.REJECTED)

    def test_replanned_after_replacement_pins_new_generation(self):
        _, snapshot = graph_fixture()
        executor, plan = self._executor_and_plan(snapshot)
        replaced = snapshot.with_fan_replacement("b", "fb-2")
        executor.update_topology(replaced)
        self.assertEqual(executor.execute(plan, now_s=61).status, PlanStatus.REJECTED)
        replanned = AirflowPlanner(replaced).plan(
            estimate_fixture(replaced, outlet=(40, 40, 40)), executor.state.copy_airflow(),
            state_version=executor.state.version, created_at_s=62,
        )
        targets = {action.region_id: action.target for action in replanned.actions}
        self.assertEqual(targets["b"], FanDeployment("fb-2", 2))
        self.assertEqual(targets["c"], FanDeployment("fc", 1))
        receipt = executor.execute(replanned, now_s=63)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)

    def test_deployment_regression_rejected(self):
        _, snapshot = graph_fixture()
        executor, _ = self._executor_and_plan(snapshot)
        foreign = AirflowGraph([
            region("a", 0, 10, "fa", 1800), region("b", 10, 20, "fb-x", 2000),
            region("c", 20, 30, "fc", 1400),
        ]).snapshot()
        with self.assertRaisesRegex(RackThermError, "regressed"):
            executor.update_topology(foreign)
        grown = snapshot.with_region(region("d", 30, 40, "fd"))
        with self.assertRaisesRegex(RackThermError, "region set"):
            executor.update_topology(grown)

    def test_upsert_fan_change_requires_replace_fan(self):
        graph, snapshot = graph_fixture()
        with self.assertRaisesRegex(RackThermError, "replace_fan"):
            graph.upsert_region(replace(snapshot.regions["b"], fan_id="fb-x"))
        deployment = graph.replace_fan("b", "fb-2")
        self.assertEqual(deployment, FanDeployment("fb-2", 2))
        updated = graph.snapshot()
        self.assertEqual(updated.regions["b"].fan_id, "fb-2")
        self.assertEqual(updated.regions["b"].device_heat_w, snapshot.regions["b"].device_heat_w)
        self.assertEqual(updated.deployments["b"], FanDeployment("fb-2", 2))
        self.assertEqual(updated.deployments["a"], FanDeployment("fa", 1))


class ServiceDeploymentTests(unittest.TestCase):
    """End-to-end rename and replacement flows through the service."""

    def _service(self):
        _, snapshot = graph_fixture()
        service = RackThermService(snapshot, registry_fixture())
        observations = []
        for event_time, sequence in ((10, 1), (70, 2)):
            for sensor_id, temperature in (
                ("ai", 25), ("ao", 40), ("bi", 25), ("bo", 40), ("ci", 25), ("co", 40),
            ):
                observations.append(Observation(sensor_id, sequence, event_time, event_time, temperature))
        service.ingest(observations)
        return service

    def test_service_rename_keeps_plan_executable(self):
        service = self._service()
        service.estimate(start_s=0, end_s=60)
        plan = service.create_plan(now_s=60)
        self.assertTrue(plan.actions)
        renamed = service.snapshot
        for region_id in ("a", "b", "c"):
            renamed = renamed.with_region(replace(renamed.regions[region_id], rack="r1-east"))
        for sensor in service.registry.all():
            service.registry.upsert(replace(sensor, position=replace(sensor.position, rack="r1-east")))
        service.update_topology(renamed)
        receipt = service.execute(plan.plan_id, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)
        self.assertEqual(service.executor.state.copy_airflow(), {"a": 0.4, "b": 0.4, "c": 0.4})

    def test_service_replace_fan_rejects_then_replans(self):
        service = self._service()
        service.estimate(start_s=0, end_s=60)
        plan = service.create_plan(now_s=60)
        service.replace_fan("b", "fb-2")
        self.assertEqual(service.status()["deployments"]["b"], {"device_id": "fb-2", "generation": 2})
        rejected = service.execute(plan.plan_id, now_s=61)
        self.assertEqual(rejected.status, PlanStatus.REJECTED)
        service.estimate(start_s=60, end_s=120)
        replanned = service.create_plan(now_s=70)
        targets = {action.region_id: action.target for action in replanned.actions}
        self.assertEqual(targets["b"], FanDeployment("fb-2", 2))
        receipt = service.execute(replanned.plan_id, now_s=71)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)


if __name__ == "__main__":
    unittest.main()
