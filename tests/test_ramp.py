"""Tests for the recoverable multi-step ramp feature (RT-19).

Covers rate-limited decomposition, between-step topology/channel rechecks,
interruption/resume from the last committed step, idempotent repeated
resume, thermal deterioration stop with rollback generation and execution,
the executor/service facades, and JSON serializability.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from racktherm.api import RackThermService, load_json, load_jsonl
from racktherm.execution import (
    RampExecutor,
    RampStatus,
    SequenceTemperatureProbe,
    SimulationExecutor,
    ThermalGuard,
    ThermalGuardConfig,
)
from racktherm.model import (
    Action,
    Channel,
    Plan,
    PlanStatus,
    RackThermError,
    to_dict,
)
from racktherm.policy import AirflowPlanner, RampConfig, RampPlanner
from racktherm.sensing import SensorRegistry
from racktherm.topology import AirflowEdge, AirflowGraph, TopologySnapshot


ROOT = Path(__file__).resolve().parents[1]
INITIAL = {"a": 0.2, "b": 0.2, "c": 0.2}


def region(region_id: str, u0: float, u1: float, fan: str, heat: float = 1200.0):
    from racktherm.model import Region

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


def estimate_fixture(snapshot, *, outlet=(36.0, 40.0, 34.0), confidence=0.9):
    from racktherm.model import Estimate

    return tuple(
        Estimate(
                region_id, 0, 60, 25, outlet[index], (25 + outlet[index]) / 2,
                0.01, confidence, 2, snapshot.version, 1,
        )
        for index, region_id in enumerate(("a", "b", "c"))
    )


def target_plan(snapshot, actions, *, baseline=None, plan_id="target-ramp"):
    return Plan(
        plan_id,
        snapshot.version,
        1,
        0,
        60.0,
        tuple(actions),
        0.0,
        True,
        (),
        dict(INITIAL if baseline is None else baseline),
    )


def b_big_target(snapshot, *, after=1.0, before=0.2, plan_id="target-big"):
    return target_plan(
        snapshot,
        [Action("b", "fb", before, after, "hot region needs more cooling", channel_id="shared")],
        plan_id=plan_id,
    )


class DecompositionTests(unittest.TestCase):
    def test_large_move_is_split_into_rate_limited_steps(self):
        _, snapshot = graph_fixture()
        ramp = RampPlanner(snapshot, RampConfig(max_step=0.2)).decompose(b_big_target(snapshot))
        self.assertEqual(ramp.total_steps, 4)
        self.assertEqual(
            [(step.action.before, step.action.after) for step in ramp.steps],
            [(0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)],
        )
        for step in ramp.steps:
            self.assertLessEqual(abs(step.action.after - step.action.before), 0.2 + 1e-12)
            self.assertEqual(step.action.region_id, "b")
        # Rounds group the synchronized layers.
        self.assertEqual([len(round_) for round_ in ramp.rounds], [1, 1, 1, 1])

    def test_exact_multiple_and_partial_segments(self):
        _, snapshot = graph_fixture()
        planner = RampPlanner(snapshot, RampConfig(max_step=0.2))
        rp = planner.decompose(b_big_target(snapshot, after=0.8, before=0.4, plan_id="t2"))
        self.assertEqual([s.action.after for s in rp.steps], [0.6, 0.8])
        rp3 = planner.decompose(b_big_target(snapshot, after=0.7, before=0.2, plan_id="t3"))
        self.assertEqual(rp3.total_steps, 3)
        self.assertTrue(all(abs(s.action.after - s.action.before) <= 0.2 + 1e-12 for s in rp3.steps))
        self.assertAlmostEqual(rp3.steps[-1].action.after, 0.7)

    def test_decomposition_is_deterministic_and_identity_stable(self):
        _, snapshot = graph_fixture()
        target = b_big_target(snapshot)
        first = RampPlanner(snapshot).decompose(target)
        second = RampPlanner(snapshot).decompose(target)
        self.assertEqual(first.ramp_id, second.ramp_id)
        self.assertEqual(first, second)

    def test_single_step_target_is_one_step(self):
        _, snapshot = graph_fixture()
        target = target_plan(
            snapshot,
            [Action("b", "fb", 0.4, 0.6, "one level", channel_id="shared")],
            baseline={"a": 0.4, "b": 0.4, "c": 0.4},
        )
        rp = RampPlanner(snapshot).decompose(target)
        self.assertEqual(rp.total_steps, 1)
        self.assertEqual(rp.steps[0].action.after, 0.6)

    def test_zero_delta_target_has_no_steps(self):
        _, snapshot = graph_fixture()
        target = target_plan(snapshot, [], baseline=dict(INITIAL))
        rp = RampPlanner(snapshot).decompose(target)
        self.assertEqual(rp.total_steps, 0)

    def test_config_rejects_bad_rate(self):
        with self.assertRaises(RackThermError):
            RampConfig(max_step=0.0)
        with self.assertRaises(RackThermError):
            RampConfig(max_step=1.5)


class RampExecutionTests(unittest.TestCase):
    def test_ramp_reaches_far_target_while_direct_execute_rejects(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, outlet=(36.0, 40.0, 34.0))
        destination = AirflowPlanner(snapshot).plan_destination(
            estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            state_version=0, created_at_s=60,
        )
        b_action = next(a for a in destination.actions if a.region_id == "b")
        self.assertGreater(abs(b_action.after - b_action.before), 0.2)

        # The legacy executor rejects the over-limit destination outright.
        legacy = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        rejected = legacy.execute(destination, now_s=61)
        self.assertEqual(rejected.status, PlanStatus.REJECTED)
        self.assertIn("maximum step", rejected.rejected_reason)

        # The ramp walks the hotspot to the endpoint safely.
        ramp = RampExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4}, RampConfig(max_step=0.2))
        receipt = ramp.start(destination, now_s=61)
        self.assertEqual(receipt.status, RampStatus.COMPLETED)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)  # string-enum vocabulary
        self.assertAlmostEqual(ramp.executor.state.copy_airflow()["b"], b_action.after)
        self.assertEqual(receipt.committed_steps, len(ramp.plan(destination).steps))
        # Every committed step was rate-limited.
        for commit in receipt.applied:
            self.assertLessEqual(
                abs(commit.step.action.after - commit.step.action.before), 0.2 + 1e-12
            )

    def test_partial_then_resume_continues_from_last_committed_step(self):
        _, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL), RampConfig(max_step=0.2))
        target = b_big_target(snapshot)

        partial = ramp.start(target, now_s=61, fail_after=1)
        self.assertEqual(partial.status, RampStatus.PARTIAL)
        self.assertEqual(partial.committed_steps, 1)
        self.assertEqual(partial.applied_region_ids, ("b",))
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.4)
        first_receipt_id = partial.receipt_id
        version_after_partial = ramp.executor.state.version

        # Re-invoking start on the same ramp is an idempotent replay.
        replay_start = ramp.start(target, now_s=61)
        self.assertTrue(replay_start.idempotent_replay)
        self.assertEqual(replay_start.receipt_id, first_receipt_id)
        self.assertEqual(ramp.executor.state.version, version_after_partial)

        final = ramp.resume(partial.ramp_id, now_s=62)
        self.assertEqual(final.status, RampStatus.COMPLETED)
        self.assertEqual(final.committed_steps, 4)
        self.assertEqual(
            [commit.step.action.after for commit in final.applied],
            [0.4, 0.6, 0.8, 1.0],
        )
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 1.0)
        self.assertEqual(len({commit.receipt_id for commit in final.applied}), 4)
        # State version advanced once per committed step action.
        self.assertEqual(ramp.executor.state.version, 4)

        # Repeated resume does not redo completed steps.
        version_before_replay = ramp.executor.state.version
        replay = ramp.resume(partial.ramp_id, now_s=63)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.receipt_id, final.receipt_id)
        self.assertEqual(ramp.executor.state.version, version_before_replay)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 1.0)

    def test_resume_with_plan_object_and_unknown_key(self):
        _, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL))
        target = b_big_target(snapshot)
        partial = ramp.start(target, now_s=61, fail_after=2)
        self.assertEqual(partial.committed_steps, 2)
        # Resume accepts the original destination Plan.
        final = ramp.resume(target, now_s=62)
        self.assertEqual(final.status, RampStatus.COMPLETED)
        self.assertEqual(final.committed_steps, 4)
        with self.assertRaises(RackThermError):
            ramp.resume("does-not-exist", now_s=62)

    def test_fail_after_zero_pauses_before_any_commit(self):
        _, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL))
        partial = ramp.start(b_big_target(snapshot), now_s=61, fail_after=0)
        self.assertEqual(partial.status, RampStatus.PARTIAL)
        self.assertEqual(partial.committed_steps, 0)
        self.assertEqual(ramp.executor.state.version, 0)
        final = ramp.resume(partial.ramp_id, now_s=62)
        self.assertEqual(final.status, RampStatus.COMPLETED)
        self.assertEqual(ramp.executor.state.version, 4)

    def test_topology_version_change_stops_between_steps(self):
        graph, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL), RampConfig(max_step=0.2))
        partial = ramp.start(b_big_target(snapshot), now_s=61, fail_after=2)
        self.assertEqual(partial.status, RampStatus.PARTIAL)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.6)

        # A topology revision (changed channel contract) appears mid-ramp.
        graph.upsert_channel(Channel("shared", 1.2, {"a": 1.0, "b": 1.0, "c": 0.5}))
        new_snapshot = graph.snapshot()
        self.assertNotEqual(new_snapshot.version, snapshot.version)
        ramp.update_topology(new_snapshot)

        stopped = ramp.resume(partial.ramp_id, now_s=62)
        self.assertEqual(stopped.status, RampStatus.STOPPED)
        self.assertIn("topology-changed", stopped.stop_reason)
        self.assertEqual(stopped.committed_steps, 2)  # offending step not committed
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.6)

        # The halted run is terminal; further resume is an idempotent replay.
        replay = ramp.resume(partial.ramp_id, now_s=63)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.status, RampStatus.STOPPED)
        self.assertEqual(ramp.executor.state.version, partial.state_version_after)

    def test_live_channel_capacity_recheck_blocks_oversize_step(self):
        _, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL), RampConfig(max_step=0.2))
        partial = ramp.start(b_big_target(snapshot), now_s=61, fail_after=1)
        self.assertEqual(partial.committed_steps, 1)  # b -> 0.4, demand 0.7

        # Same topology version, but the live channel capacity shrinks so the
        # next waypoint (b -> 0.6, demand 0.9) is illegal.
        tight_channels = dict(snapshot.channels)
        tight_channels["shared"] = Channel("shared", 0.85, {"a": 1.0, "b": 1.0, "c": 0.5})
        tight = TopologySnapshot(
            snapshot.version, snapshot.regions, snapshot.edges, tight_channels,
            snapshot.identity + "-tight-capacity",
        )
        ramp.update_topology(tight)

        stopped = ramp.resume(partial.ramp_id, now_s=62)
        self.assertEqual(stopped.status, RampStatus.STOPPED)
        self.assertIn("channel-capacity:shared", stopped.stop_reason)
        self.assertEqual(stopped.committed_steps, 1)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.4)
        # A rollback artifact covering the one committed step is generated.
        self.assertIsNotNone(stopped.rollback)
        rb_action = next(a for a in stopped.rollback.actions if a.region_id == "b")
        self.assertAlmostEqual(rb_action.before, 0.4)
        self.assertAlmostEqual(rb_action.after, 0.2)

    def test_channel_recheck_on_fresh_tight_topology_blocks_later_step(self):
        # Same schedule as the big b ramp, but the channel contract itself is
        # tight from the start: candidates 0.4 (demand 0.7) and 0.6 (0.9) are
        # legal, the 0.8 waypoint (demand 1.1) is not.
        _, snapshot = graph_fixture()
        tight_channels = dict(snapshot.channels)
        tight_channels["shared"] = Channel("shared", 1.0, {"a": 1.0, "b": 1.0, "c": 0.5})
        tight = TopologySnapshot(
            snapshot.version, snapshot.regions, snapshot.edges, tight_channels, "tight-from-start"
        )
        ramp = RampExecutor(tight, dict(INITIAL), RampConfig(max_step=0.2))
        result = ramp.start(b_big_target(tight), now_s=61)
        self.assertEqual(result.status, RampStatus.STOPPED)
        self.assertTrue(result.stop_reason.startswith("channel-capacity:shared"))
        self.assertEqual(result.committed_steps, 2)  # b -> 0.4, b -> 0.6
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.6)
        # The rejected candidate (b -> 0.8) was never applied and the live
        # post-commit demand stays within capacity.
        airflow = ramp.executor.state.copy_airflow()
        demand = airflow["a"] + airflow["b"] + 0.5 * airflow["c"]
        self.assertLessEqual(demand, 1.0 + 1e-12)
        self.assertIsNotNone(result.rollback)

    def test_multiregion_round_candidate_is_rechecked_per_step(self):
        # Two regions move in opposite directions across rounds; each flat
        # step's post-commit candidate is checked against the live channel.
        _, snapshot = graph_fixture()
        channels = dict(snapshot.channels)
        channels["shared"] = Channel("shared", 1.25, {"a": 1.0, "b": 1.0, "c": 0.5})
        tight = TopologySnapshot(
            snapshot.version, snapshot.regions, snapshot.edges, channels, "cross-tight"
        )
        initial = {"a": 1.0, "b": 0.2, "c": 0.2}
        target = target_plan(
            tight,
            [
                Action("a", "fa", 1.0, 0.2, "shed a", channel_id="shared"),
                Action("b", "fb", 0.2, 1.0, "heat b", channel_id="shared"),
            ],
            baseline=dict(initial),
            plan_id="cross-ramp",
        )
        ramp = RampExecutor(tight, dict(initial), RampConfig(max_step=0.2))
        result = ramp.start(target, now_s=61)
        self.assertEqual(result.status, RampStatus.STOPPED)
        self.assertTrue(result.stop_reason.startswith("channel-capacity:shared"))
        self.assertLess(result.committed_steps, result.total_steps)
        airflow = ramp.executor.state.copy_airflow()
        demand = airflow["a"] + airflow["b"] + 0.5 * airflow["c"]
        self.assertLessEqual(demand, 1.25 + 1e-12)


class ThermalGuardTests(unittest.TestCase):
    def _hot_ramp(self, snapshot, **guard_kwargs):
        probe = SequenceTemperatureProbe({"b": [35.0, 36.0, 39.0, 41.0, 42.0]})
        guard = ThermalGuard(
            snapshot,
            ThermalGuardConfig(regions=("b",), **guard_kwargs),
            probe=probe,
        )
        ramp = RampExecutor(snapshot, dict(INITIAL), RampConfig(max_step=0.2), thermal_guard=guard)
        return ramp, b_big_target(snapshot)

    def test_temperature_deterioration_stops_and_generates_rollback(self):
        _, snapshot = graph_fixture()
        ramp, target = self._hot_ramp(snapshot)
        receipt = ramp.start(target, now_s=61)

        self.assertEqual(receipt.status, RampStatus.STOPPED)
        self.assertIn("temperature-deterioration", receipt.stop_reason)
        self.assertIn("region b", receipt.stop_reason)
        # Steps 0 (b->0.4, post-check 36) and 1 (b->0.6, post-check 39 > 38).
        self.assertEqual(receipt.committed_steps, 2)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.6)
        # Rollback plan artifact covers committed effects back to baseline.
        self.assertIsNotNone(receipt.rollback)
        self.assertEqual(receipt.rollback.plan_id, receipt.rollback.plan_id)
        rb = {action.region_id: action for action in receipt.rollback.actions}
        self.assertAlmostEqual(rb["b"].before, 0.6)
        self.assertAlmostEqual(rb["b"].after, 0.2)
        self.assertTrue(receipt.rollback.feasible)

        # Executing the generated recovery reverses committed steps in order.
        rolled = ramp.rollback(receipt.ramp_id, now_s=62)
        self.assertEqual(rolled.status, RampStatus.ROLLED_BACK)
        self.assertEqual(rolled.plan_status, PlanStatus.ROLLED_BACK)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.2)
        self.assertAlmostEqual(ramp.executor.state.airflow["a"], 0.2)
        self.assertAlmostEqual(ramp.executor.state.airflow["c"], 0.2)
        self.assertEqual(rolled.applied_region_ids, ("b",))
        self.assertIsNotNone(rolled.rollback_receipt)

        # Repeated rollback is idempotent and does not reverse twice.
        replay = ramp.rollback(receipt.ramp_id, now_s=63)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.receipt_id, rolled.receipt_id)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.2)

    def test_thermal_probe_survives_interruption_and_trips_on_resume(self):
        _, snapshot = graph_fixture()

        def probe(region_id, check_index, now_s, airflow):
            if region_id != "b":
                return 30.0
            return 45.0 if check_index >= 2 else 30.0

        ramp = RampExecutor(snapshot, dict(INITIAL), RampConfig(max_step=0.2))
        partial = ramp.start(b_big_target(snapshot), now_s=61, fail_after=1, temperature_probe=probe)
        self.assertEqual(partial.status, RampStatus.PARTIAL)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 0.4)

        stopped = ramp.resume(partial.ramp_id, now_s=62)
        self.assertEqual(stopped.status, RampStatus.STOPPED)
        self.assertIn("temperature-deterioration", stopped.stop_reason)
        # Step 1 committed (b->0.6) then the post-step check at index 2 trips.
        self.assertEqual(stopped.committed_steps, 2)
        self.assertIsNotNone(stopped.rollback)

    def test_rise_based_guard_trips_even_below_hard_limit(self):
        _, snapshot = graph_fixture()
        # Baseline 30C; series rises 3.5C but stays under max_outlet 38.
        probe = SequenceTemperatureProbe({"b": [30.0, 31.0, 33.5, 34.0, 34.5]})
        guard = ThermalGuard(
            snapshot, ThermalGuardConfig(regions=("b",), max_rise_c=2.0), probe=probe
        )
        ramp = RampExecutor(snapshot, dict(INITIAL), thermal_guard=guard)
        receipt = ramp.start(b_big_target(snapshot), now_s=61)
        self.assertEqual(receipt.status, RampStatus.STOPPED)
        self.assertIn("temperature-rise", receipt.stop_reason)
        self.assertEqual(receipt.committed_steps, 2)

    def test_healthy_temperatures_complete_ramp_with_guard(self):
        _, snapshot = graph_fixture()
        probe = SequenceTemperatureProbe({"b": [28.0, 29.0, 30.0, 31.0, 32.0]})
        guard = ThermalGuard(snapshot, ThermalGuardConfig(regions=("b",)), probe=probe)
        ramp = RampExecutor(snapshot, dict(INITIAL), thermal_guard=guard)
        receipt = ramp.start(b_big_target(snapshot), now_s=61)
        self.assertEqual(receipt.status, RampStatus.COMPLETED)
        self.assertIsNone(receipt.rollback)
        self.assertAlmostEqual(ramp.executor.state.airflow["b"], 1.0)

    def test_temperature_readings_series_mapping_stops_ramp(self):
        _, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL))
        # Flexible {region: [per-check readings]} input, hard limit 38C.
        receipt = ramp.start(
            b_big_target(snapshot),
            now_s=61,
            temperature_readings={"b": [35.0, 36.0, 39.0, 40.0, 41.0]},
        )
        self.assertEqual(receipt.status, RampStatus.STOPPED)
        self.assertIn("temperature-deterioration", receipt.stop_reason)
        self.assertEqual(receipt.completed_steps, 2)

    def test_temperature_readings_check_maps(self):
        _, snapshot = graph_fixture()
        ramp = RampExecutor(snapshot, dict(INITIAL))
        checks = [{"b": 30.0}, {"b": 31.0}, {"b": 39.0}]
        receipt = ramp.start(b_big_target(snapshot), now_s=61, temperature_readings=checks)
        self.assertEqual(receipt.status, RampStatus.STOPPED)
        self.assertEqual(receipt.committed_steps, 2)


class ExecutorFacadeTests(unittest.TestCase):
    def test_simulation_executor_ramp_facade_shares_state(self):
        _, snapshot = graph_fixture()
        executor = SimulationExecutor(snapshot, dict(INITIAL))
        target = b_big_target(snapshot)

        partial = executor.execute_ramp(target, now_s=61, fail_after=2)
        self.assertEqual(partial.status, RampStatus.PARTIAL)
        self.assertEqual(partial.committed_steps, 2)
        # The facade ramp manager wraps the same executor state.
        self.assertIs(executor.get_ramp(partial.ramp_id).ramp_plan.target_plan_id, target.plan_id)

        final = executor.resume_ramp(target, now_s=62)
        self.assertEqual(final.status, RampStatus.COMPLETED)
        self.assertAlmostEqual(executor.state.copy_airflow()["b"], 1.0)

        rolled = executor.rollback_ramp(partial.ramp_id, now_s=63)
        self.assertEqual(rolled.status, RampStatus.ROLLED_BACK)
        self.assertAlmostEqual(executor.state.copy_airflow()["b"], 0.2)

    def test_functional_execute_ramp_helper(self):
        from racktherm.execution import execute_ramp

        _, snapshot = graph_fixture()
        receipt = execute_ramp(
            snapshot, b_big_target(snapshot), dict(INITIAL), now_s=61
        )
        self.assertEqual(receipt.status, RampStatus.COMPLETED)
        self.assertEqual(receipt.committed_steps, 4)


class ServiceRampTests(unittest.TestCase):
    def _service(self, snapshot):
        return RackThermService(snapshot, SensorRegistry(), initial_airflow=dict(INITIAL))

    def test_service_start_resume_rollback_and_serialization(self):
        _, snapshot = graph_fixture()
        service = self._service(snapshot)
        target = b_big_target(snapshot, plan_id="service-target")
        service._plans[target.plan_id] = target

        partial = service.start_ramp("service-target", now_s=60, fail_after=2)
        self.assertEqual(partial.status, RampStatus.PARTIAL)
        self.assertEqual(partial.committed_steps, 2)
        json.dumps(to_dict(partial))  # boundary object is JSON-serializable

        final = service.resume_ramp(partial.ramp_id, now_s=61)
        self.assertEqual(final.status, RampStatus.COMPLETED)
        json.dumps(to_dict(final))
        self.assertAlmostEqual(service.executor.state.copy_airflow()["b"], 1.0)
        # Step receipts were registered with the service receipt store.
        self.assertTrue(all(r.receipt_id in service._receipts for r in final.receipts))

        rolled = service.rollback_ramp(partial.ramp_id, now_s=62)
        self.assertEqual(rolled.status, RampStatus.ROLLED_BACK)
        self.assertAlmostEqual(service.executor.state.copy_airflow()["b"], 0.2)
        json.dumps(to_dict(rolled))

    def test_service_ramp_with_thermal_probe_generates_rollback(self):
        _, snapshot = graph_fixture()
        service = self._service(snapshot)
        target = b_big_target(snapshot, plan_id="service-hot")
        service._plans[target.plan_id] = target
        probe = SequenceTemperatureProbe({"b": [35.0, 36.0, 40.0, 41.0, 42.0]})
        guard = ThermalGuard(snapshot, ThermalGuardConfig(regions=("b",)), probe=probe)
        receipt = service.start_ramp(target, now_s=60, thermal_guard=guard)
        self.assertEqual(receipt.status, RampStatus.STOPPED)
        self.assertIsNotNone(receipt.rollback)
        rolled = service.rollback_ramp(receipt.ramp_id, now_s=61)
        self.assertEqual(rolled.status, RampStatus.ROLLED_BACK)
        self.assertAlmostEqual(service.executor.state.copy_airflow()["b"], 0.2)

    def test_service_and_executor_facade_share_ramp_registry(self):
        _, snapshot = graph_fixture()
        service = self._service(snapshot)
        target = b_big_target(snapshot, plan_id="shared-registry")
        # The executor facade must delegate to the service's ramp manager.
        self.assertIs(service.executor._ramp_manager(), service.ramp_executor)
        partial = service.start_ramp(target, now_s=60, fail_after=2)
        # Resume through the executor facade with the original plan object.
        final = service.executor.resume_ramp(target, now_s=61)
        self.assertEqual(final.status, RampStatus.COMPLETED)
        self.assertEqual(final.ramp_id, partial.ramp_id)
        self.assertAlmostEqual(service.executor.state.copy_airflow()["b"], 1.0)

    def test_sample_workflow_ramp_window_is_json_serializable(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"),
            load_json(ROOT / "samples/layout-v2.json"),
        )
        outcomes = service.ingest(load_jsonl(ROOT / "samples/readings-v2.jsonl"))
        self.assertTrue(all(item["accepted"] for item in outcomes))
        result = service.run_ramp_window(start_s=0, end_s=60, now_s=60)
        payload = json.dumps(to_dict(result))
        self.assertIn("ramp-receipt", payload)
        self.assertEqual(len(result.estimates), 3)
        # The sample's conservative targets stay at the 0.2 minimum, so the
        # full ramp is a completed zero-step schedule.
        self.assertEqual(result.ramp.status, RampStatus.COMPLETED)


class CompatibilityAliasTests(unittest.TestCase):
    def test_executor_accepts_wrapped_simulation_executor_positionally(self):
        _, snapshot = graph_fixture()
        inner = SimulationExecutor(snapshot, dict(INITIAL))
        ramp = RampExecutor(inner, RampConfig(max_step=0.2))
        self.assertIs(ramp.executor, inner)
        receipt = ramp.run(b_big_target(snapshot), now_s=61)
        self.assertEqual(receipt.status, RampStatus.COMPLETED)
        self.assertAlmostEqual(inner.state.airflow["b"], 1.0)

    def test_planner_plan_alias_and_receipt_property_aliases(self):
        _, snapshot = graph_fixture()
        planner = RampPlanner(snapshot)
        target = b_big_target(snapshot)
        self.assertEqual(planner.plan(target).ramp_id, planner.decompose(target).ramp_id)
        ramp = RampExecutor(snapshot, dict(INITIAL))
        receipt = ramp.start(target, now_s=61, fail_after=2)
        self.assertEqual(receipt.completed_steps, receipt.committed_steps)
        self.assertIs(receipt.applied_steps, receipt.applied)
        self.assertEqual(receipt.remaining_steps, 2)
        self.assertTrue(receipt.status.resumable)


if __name__ == "__main__":
    unittest.main()
