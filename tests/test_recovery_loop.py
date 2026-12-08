"""Tests for failure-attributed targeted replanning and the recovery loop.

These tests exercise the requirement that verification failures drive a
responsible, scoped recovery: temperature failures route to the named region,
channel-capacity failures route to the shared channel's members, and
receipt-completeness failures are repaired by resuming the in-flight receipt.
Repair rounds touch only the responsible scope, build from the latest execution
state, record a reason per round, and never repeat an executed plan.
"""

from __future__ import annotations

import io
import json
import contextlib
import unittest
from pathlib import Path

from racktherm.__main__ import main as cli_main
from racktherm.api import RackThermService, load_json, load_jsonl
from racktherm.execution import SimulationExecutor
from racktherm.model import (
    Action,
    Channel,
    Estimate,
    Observation,
    Plan,
    PlanStatus,
    Quality,
    Receipt,
    Region,
    Sensor,
    SensorKind,
    Position,
    to_dict,
)
from racktherm.policy import (
    AirflowPlanner,
    FailureAttribution,
    FailureKind,
    RecoveryConfig,
    RecoveryLoop,
    RecoveryStatus,
    RepairStrategy,
    TargetedPlanner,
    TargetedRepair,
    attribute_failures,
)
from racktherm.sensing import SensorRegistry
from racktherm.topology import AirflowEdge, AirflowGraph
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


def registry_fixture() -> SensorRegistry:
    return SensorRegistry([
        Sensor("ai", Position("r1", 2, "front"), SensorKind.INLET),
        Sensor("ao", Position("r1", 3, "rear"), SensorKind.OUTLET),
        Sensor("bi", Position("r1", 12, "front"), SensorKind.INLET),
        Sensor("bo", Position("r1", 13, "rear"), SensorKind.OUTLET),
        Sensor("ci", Position("r1", 22, "front"), SensorKind.INLET),
        Sensor("co", Position("r1", 23, "rear"), SensorKind.OUTLET),
    ])


def estimate_fixture(snapshot, outlets=(30.0, 37.5, 32.0), *, confidence=0.9):
    return tuple(
        Estimate(
            region_id, 0, 60, 25.0, outlet, (25.0 + outlet) / 2.0,
            0.0, confidence, 2, snapshot.version, 1,
        )
        for region_id, outlet in zip(("a", "b", "c"), outlets)
    )


CONVERGING_FWD = ForwardConfig(duration_s=120.0, step_s=5.0, airflow_cooling_w=1500.0)
PERSISTENT_FWD = ForwardConfig(duration_s=60.0, step_s=5.0)
DEFAULT_FWD = ForwardConfig()


def build_loop(snapshot, estimates, current, fwd_config, recovery_config, *, fail_after=None):
    executor = SimulationExecutor(snapshot, dict(current))
    planner = AirflowPlanner(snapshot)
    verifier = ForwardVerifier(snapshot, fwd_config)
    loop = RecoveryLoop(planner, executor, verifier, recovery_config)
    result = loop.run(estimates, now_s=60, fail_after=fail_after)
    return loop, executor, planner, verifier, result


class AttributionTests(unittest.TestCase):
    def test_temperature_failure_is_attributed_to_named_region(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 37.6, 32.0))
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        planner = AirflowPlanner(snapshot)
        verifier = ForwardVerifier(snapshot, PERSISTENT_FWD)
        plan = planner.plan(estimates, executor.state.copy_airflow(),
                            state_version=executor.state.version, created_at_s=60)
        receipt = executor.execute(plan, now_s=61)
        report = verifier.verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        self.assertTrue(any(c.constraint == "outlet-temperature" and not c.passed
                            and c.region_id == "b" for c in report.constraints))
        attributes = attribute_failures(report, snapshot, plan=plan, receipt=receipt)
        temp = [a for a in attributes if a.kind.value == "temperature"]
        self.assertEqual(len(temp), 1)
        self.assertEqual(temp[0].target_type, "region")
        self.assertEqual(temp[0].target_id, "b")
        self.assertEqual(temp[0].region_ids, ("b",))
        self.assertEqual(temp[0].strategy.value, "raise-region-airflow")

    def test_channel_failure_is_attributed_to_channel_and_members(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (25.0, 25.0, 25.0))
        airflow = {"a": 1.0, "b": 1.0, "c": 1.0}
        plan = Plan("manual-cap", snapshot.version, 1, 0, 1.0, (), 0.0, True,
                    baseline_airflow=dict(airflow))
        receipt = Receipt("r-cap", "manual-cap", PlanStatus.APPLIED, 0, 0, (), completed_at_s=2.0)
        report = ForwardVerifier(snapshot, DEFAULT_FWD).verify(
            estimates, plan, receipt, airflow, now_s=3
        )
        attributes = attribute_failures(report, snapshot, plan=plan, receipt=receipt)
        channels = [a for a in attributes if a.kind.value == "channel-capacity"]
        self.assertEqual(len(channels), 1)
        attr = channels[0]
        self.assertEqual(attr.target_type, "channel")
        self.assertEqual(attr.target_id, "shared")
        self.assertEqual(attr.region_ids, ("a", "b", "c"))
        self.assertEqual(attr.strategy.value, "reduce-channel-demand")
        self.assertGreater(float(attr.observed), float(attr.limit))

    def test_receipt_failure_is_attributed_to_receipt_with_missing_regions(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 30.0, 30.0))
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        planner = AirflowPlanner(snapshot)
        verifier = ForwardVerifier(snapshot, DEFAULT_FWD)
        plan = planner.plan(estimates, executor.state.copy_airflow(),
                            state_version=executor.state.version, created_at_s=60)
        self.assertEqual({a.region_id for a in plan.actions}, {"a", "b", "c"})
        receipt = executor.execute(plan, now_s=61, fail_after=1)
        self.assertEqual(receipt.status, PlanStatus.PARTIAL)
        report = verifier.verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        attributes = attribute_failures(report, snapshot, plan=plan, receipt=receipt)
        integrity = [a for a in attributes if a.kind.value == "receipt-completeness"]
        self.assertEqual(len(integrity), 1)
        attr = integrity[0]
        self.assertEqual(attr.target_type, "receipt")
        self.assertEqual(attr.target_id, receipt.receipt_id)
        # Only region a was applied by the controlled interruption.
        self.assertEqual(attr.region_ids, ("b", "c"))
        self.assertEqual(attr.strategy.value, "complete-receipt")

    def test_passing_report_has_no_attributions(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 30.0, 30.0))
        executor = SimulationExecutor(snapshot, {"a": 0.2, "b": 0.2, "c": 0.2})
        planner = AirflowPlanner(snapshot)
        verifier = ForwardVerifier(snapshot, DEFAULT_FWD)
        plan = planner.plan(estimates, executor.state.copy_airflow(),
                            state_version=0, created_at_s=60)
        receipt = executor.execute(plan, now_s=61)
        report = verifier.verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        self.assertEqual(report.status.value, "pass")
        self.assertEqual(attribute_failures(report, snapshot), ())


class TargetedPlannerTests(unittest.TestCase):
    def _failed_b_report(self, snapshot, outlets=(30.0, 37.6, 32.0), fwd=PERSISTENT_FWD):
        estimates = estimate_fixture(snapshot, outlets)
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        planner = AirflowPlanner(snapshot)
        verifier = ForwardVerifier(snapshot, fwd)
        plan = planner.plan(estimates, executor.state.copy_airflow(),
                            state_version=executor.state.version, created_at_s=60)
        receipt = executor.execute(plan, now_s=61)
        report = verifier.verify(estimates, plan, receipt, executor.state.copy_airflow(), now_s=62)
        attrs = attribute_failures(report, snapshot, plan=plan, receipt=receipt)
        return estimates, executor, planner, attrs, report

    def test_temperature_repair_touches_only_responsible_region_and_latest_state(self):
        _, snapshot = graph_fixture()
        estimates, executor, planner, attrs, _ = self._failed_b_report(snapshot)
        self.assertEqual(executor.state.copy_airflow(), {"a": 0.2, "b": 0.6, "c": 0.2})
        repair = TargetedPlanner(planner).plan_repair(
            attrs, estimates, executor.state.copy_airflow(),
            state_version=executor.state.version, created_at_s=63, max_step=0.2,
        )
        self.assertTrue(repair.plan.feasible)
        self.assertEqual([a.region_id for a in repair.plan.actions], ["b"])
        action = repair.plan.actions[0]
        self.assertEqual((action.before, action.after), (0.6, 0.8))
        # The repair plan is explicitly bound to the post-execution state version.
        self.assertEqual(repair.plan.based_on_state_version, executor.state.version)
        self.assertEqual(dict(repair.plan.baseline_airflow), dict(executor.state.copy_airflow()))
        # Every action stays inside the executor's per-action step contract.
        self.assertLessEqual(abs(action.after - action.before), 0.2 + 1e-12)
        # The executor accepts and applies the targeted plan.
        receipt = executor.execute(repair.plan, now_s=64)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)
        self.assertEqual(executor.state.copy_airflow()["b"], 0.8)
        self.assertEqual(executor.state.copy_airflow()["a"], 0.2)
        self.assertEqual(executor.state.copy_airflow()["c"], 0.2)

    def test_channel_repair_sheds_only_channel_members_and_restores_capacity(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (25.0, 25.0, 25.0))
        current = {"a": 1.0, "b": 0.8, "c": 0.2}  # demand 1.9 > capacity 1.6
        plan = Plan("manual-cap", snapshot.version, 1, 0, 1.0, (), 0.0, True,
                    baseline_airflow=dict(current))
        receipt = Receipt("r-cap", "manual-cap", PlanStatus.APPLIED, 0, 0, (), completed_at_s=2.0)
        report = ForwardVerifier(snapshot, DEFAULT_FWD).verify(
            estimates, plan, receipt, current, now_s=3
        )
        attrs = attribute_failures(report, snapshot)
        repair = TargetedPlanner(AirflowPlanner(snapshot)).plan_repair(
            attrs, estimates, current, state_version=0, created_at_s=4, max_step=0.2
        )
        self.assertTrue(repair.plan.feasible, repair.plan.violations)
        touched = {a.region_id for a in repair.plan.actions}
        self.assertTrue(touched <= {"a", "b", "c"})
        candidate = dict(current)
        for action in repair.plan.actions:
            self.assertLessEqual(abs(action.after - action.before), 0.2 + 1e-12)
            candidate[action.region_id] = action.after
        demand = sum(candidate[r] * w for r, w in snapshot.channels["shared"].region_weights.items())
        self.assertLessEqual(demand, snapshot.channels["shared"].capacity + 1e-12)
        # The repair is executable and independently verifies clean.
        executor = SimulationExecutor(snapshot, dict(current))
        applied = executor.execute(repair.plan, now_s=5)
        self.assertEqual(applied.status, PlanStatus.APPLIED)
        re_report = ForwardVerifier(snapshot, DEFAULT_FWD).verify(
            estimates, repair.plan, applied, executor.state.copy_airflow(), now_s=6
        )
        self.assertEqual(re_report.status.value, "pass")

    def test_gross_channel_overcap_is_reported_infeasible_rather_than_illegal(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (25.0, 25.0, 25.0))
        current = {"a": 1.0, "b": 1.0, "c": 1.0}  # demand 2.5
        plan = Plan("manual-cap", snapshot.version, 1, 0, 1.0, (), 0.0, True,
                    baseline_airflow=dict(current))
        receipt = Receipt("r-cap", "manual-cap", PlanStatus.APPLIED, 0, 0, (), completed_at_s=2.0)
        report = ForwardVerifier(snapshot, DEFAULT_FWD).verify(
            estimates, plan, receipt, current, now_s=3
        )
        attrs = attribute_failures(report, snapshot)
        repair = TargetedPlanner(AirflowPlanner(snapshot)).plan_repair(
            attrs, estimates, current, state_version=0, created_at_s=4, max_step=0.2
        )
        # One legal step per member cannot close the gap; the plan is flagged
        # infeasible so the loop stops instead of emitting a rejected plan.
        self.assertFalse(repair.plan.feasible)
        self.assertIn("channel-capacity:shared", repair.plan.violations)
        for action in repair.plan.actions:
            self.assertLessEqual(abs(action.after - action.before), 0.2 + 1e-12)

    def test_empty_attribution_scope_emits_no_actions(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot)
        repair = TargetedPlanner(AirflowPlanner(snapshot)).plan_repair(
            (), estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            state_version=0, created_at_s=60,
        )
        self.assertEqual(repair.plan.actions, ())
        self.assertTrue(repair.plan.feasible)

    def test_region_at_airflow_bound_records_blocked_diagnostic(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 40.0, 32.0))
        attrs = (
            FailureAttribution(
                constraint="outlet-temperature",
                kind=FailureKind.TEMPERATURE,
                strategy=RepairStrategy.RAISE_REGION_AIRFLOW,
                target_type="region", target_id="b", region_ids=("b",),
                observed=40.0, limit=38.0, detail="test",
            ),
        )
        repair = TargetedPlanner(AirflowPlanner(snapshot)).plan_repair(
            attrs, estimates, {"a": 0.4, "b": 1.0, "c": 0.4},
            state_version=0, created_at_s=60,
        )
        self.assertEqual(repair.plan.actions, ())
        self.assertTrue(any("b" in item and "no higher legal" in item for item in repair.blocked))


class RecoveryLoopTests(unittest.TestCase):
    def test_converging_loop_recovers_with_b_only_repair_and_round_log(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 37.5, 32.0))
        _, executor, _, _, result = build_loop(
            snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            CONVERGING_FWD, RecoveryConfig(max_repair_rounds=4),
        )
        self.assertEqual(result.status, RecoveryStatus.RECOVERED)
        self.assertEqual(result.stop_reason, "verification-passed")
        self.assertEqual(result.round_count, 2)
        baseline, repair_round = result.rounds
        self.assertEqual(baseline.phase, "baseline")
        self.assertEqual(baseline.verification_status, "fail")
        self.assertEqual(repair_round.phase, "targeted-repair")
        self.assertEqual(repair_round.verification_status, "pass")
        # The targeted replan adjusts exactly the failing responsibility.
        self.assertEqual([a.region_id for a in repair_round.plan.actions], ["b"])
        self.assertEqual(repair_round.plan.actions[0].after, 0.8)
        # Safe regions retain the state reached after the baseline execution.
        self.assertEqual(executor.state.copy_airflow(), {"a": 0.2, "b": 0.8, "c": 0.2})
        # Every round carries a non-empty reason and a recorded signature.
        for round_record in result.rounds:
            self.assertTrue(round_record.reason)
            self.assertIsNotNone(round_record.report)
        executed_sigs = [r.signature for r in result.rounds if r.receipt is not None]
        self.assertEqual(len(executed_sigs), len(set(executed_sigs)))
        # The final report is the passing one and the result is JSON serializable.
        self.assertEqual(result.final_report.status.value, "pass")
        json.dumps(to_dict(result))

    def test_persistent_failures_record_each_round_and_never_repeat_plan(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 37.6, 32.0))
        _, _, _, _, result = build_loop(
            snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            PERSISTENT_FWD, RecoveryConfig(max_repair_rounds=2),
        )
        self.assertEqual(result.status, RecoveryStatus.UNRESOLVED)
        self.assertEqual(result.stop_reason, "max-repair-rounds-exhausted")
        self.assertEqual(result.round_count, 3)  # baseline + two repair rounds
        repair_rounds = [r for r in result.rounds if r.phase == "targeted-repair"]
        self.assertEqual(len(repair_rounds), 2)
        for round_record in repair_rounds:
            self.assertEqual(round_record.verification_status, "fail")
            self.assertTrue(round_record.failures)
            self.assertTrue(round_record.reason_code)
            self.assertTrue(round_record.reason)
        # Escalation is monotonic and each executed signature is distinct.
        after_b = [r.plan.actions[0].after for r in repair_rounds]
        self.assertEqual(after_b, [0.8, 1.0])
        signatures = [r.signature for r in result.rounds if r.receipt is not None]
        self.assertEqual(len(signatures), len(set(signatures)))
        # The log renders one reason line per round.
        self.assertEqual(len(result.round_reasons()), result.round_count)
        json.dumps(to_dict(result))

    def test_at_bound_failure_stops_with_no_progress_reason(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 40.0, 32.0))
        _, executor, _, _, result = build_loop(
            snapshot, estimates, {"a": 0.4, "b": 0.9, "c": 0.4},
            ForwardConfig(duration_s=30.0, step_s=5.0),
            RecoveryConfig(max_repair_rounds=5),
        )
        self.assertEqual(result.status, RecoveryStatus.UNRESOLVED)
        self.assertEqual(result.stop_reason, "no-legal-targeted-action")
        terminal = result.last_round
        self.assertEqual(terminal.phase, "terminal")
        self.assertIsNone(terminal.receipt)
        self.assertIn("b", terminal.reason)
        # No extra execution happened after the baseline.
        self.assertEqual(executor.state.version, len(result.rounds[0].receipt.applied))

    def test_partial_receipt_is_completed_by_resume_round(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 30.0, 30.0))
        loop, executor, _, _, result = build_loop(
            snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            DEFAULT_FWD, RecoveryConfig(max_repair_rounds=3), fail_after=1,
        )
        self.assertEqual(result.status, RecoveryStatus.RECOVERED)
        phases = [r.phase for r in result.rounds]
        self.assertIn("receipt-completion", phases)
        completion = next(r for r in result.rounds if r.phase == "receipt-completion")
        self.assertEqual(completion.receipt.status, PlanStatus.APPLIED)
        self.assertEqual(
            sorted(completion.receipt.applied_region_ids), ["a", "b", "c"]
        )
        ids = completion.receipt.applied_region_ids
        self.assertEqual(len(ids), len(set(ids)))
        # The resumed state matches the baseline plan's targets.
        self.assertEqual(executor.state.copy_airflow(), {"a": 0.2, "b": 0.2, "c": 0.2})
        self.assertEqual(result.final_report.status.value, "pass")

    def test_duplicate_signature_is_blocked_before_execution(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 37.6, 32.0))
        executor = SimulationExecutor(snapshot, {"a": 0.4, "b": 0.4, "c": 0.4})
        planner = AirflowPlanner(snapshot)
        verifier = ForwardVerifier(snapshot, PERSISTENT_FWD)
        loop = RecoveryLoop(planner, executor, verifier, RecoveryConfig(max_repair_rounds=3))

        class DuplicateTargeter:
            def plan_repair(self, attributes, estimates_, current, *, state_version,
                            created_at_s, max_step=None):
                actions = tuple(
                    Action(r, snapshot.regions[r].fan_id, current[r], current[r],
                           "duplicate probe", channel_id="shared")
                    for r in sorted(current)
                )
                candidate = Plan("duplicate-signature", snapshot.version, 1, state_version,
                                 created_at_s, actions, 0.0, True, baseline_airflow=dict(current))
                return TargetedRepair(plan=candidate)

        loop.targeter = DuplicateTargeter()
        result = loop.run(estimates, now_s=60)
        self.assertEqual(result.status, RecoveryStatus.UNRESOLVED)
        self.assertEqual(result.stop_reason, "duplicate-plan-signature")
        terminal = result.last_round
        self.assertEqual(terminal.phase, "terminal")
        self.assertIsNone(terminal.receipt)
        # Baseline applied its three actions; the duplicate candidate never ran.
        self.assertEqual(executor.state.version, 3)
        self.assertEqual(executor.state.copy_airflow(), {"a": 0.2, "b": 0.6, "c": 0.2})

    def test_recovery_is_deterministic(self):
        _, snapshot = graph_fixture()
        estimates = estimate_fixture(snapshot, (30.0, 37.5, 32.0))
        _, _, _, _, first = build_loop(
            snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            CONVERGING_FWD, RecoveryConfig(max_repair_rounds=4),
        )
        _, _, _, _, second = build_loop(
            snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4},
            CONVERGING_FWD, RecoveryConfig(max_repair_rounds=4),
        )
        self.assertEqual(first.recovery_id, second.recovery_id)
        self.assertEqual(to_dict(first), to_dict(second))

    def test_config_rejects_bad_budget(self):
        with self.assertRaises(Exception):
            RecoveryConfig(max_repair_rounds=-1)
        with self.assertRaises(Exception):
            RecoveryConfig(now_step_s=0)


class ServiceRecoveryTests(unittest.TestCase):
    def test_service_run_recovery_on_shipped_samples(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"), load_json(ROOT / "samples/layout-v2.json")
        )
        outcomes = service.ingest(load_jsonl(ROOT / "samples/readings-v2.jsonl"))
        self.assertTrue(all(item["accepted"] for item in outcomes))
        recovery = service.run_recovery(start_s=0, end_s=60, now_s=60)
        self.assertEqual(recovery.status, RecoveryStatus.RECOVERED)
        # The shipped sample already passes the baseline verification, so the
        # loop keeps the single baseline round and preserves the workflow result.
        self.assertEqual(recovery.round_count, 1)
        self.assertEqual(recovery.final_report.status.value, "pass")
        json.dumps(to_dict(recovery))
        self.assertIn(recovery.final_plan.plan_id, service._plans)
        self.assertIn(recovery.final_receipt.receipt_id, service._receipts)

    def test_service_targeted_recovery_from_ingested_observations(self):
        _, snapshot = graph_fixture()
        service = RackThermService(
            snapshot,
            registry_fixture(),
            initial_airflow={"a": 0.4, "b": 0.4, "c": 0.4},
            forward_config=CONVERGING_FWD,
        )
        temperatures = {
            "ai": 25.0, "ao": 30.0,
            "bi": 25.0, "bo": 37.5,
            "ci": 25.0, "co": 32.0,
        }
        observations = [
            Observation(sensor_id, 1, 50.0, 51.0, temperature, Quality.GOOD, 2, 1, "test")
            for sensor_id, temperature in temperatures.items()
        ]
        outcomes = service.ingest(observations)
        self.assertTrue(all(item["accepted"] for item in outcomes))
        recovery = service.run_recovery(start_s=0, end_s=60, now_s=60)
        self.assertEqual(recovery.status, RecoveryStatus.RECOVERED, recovery.round_reasons())
        repair = recovery.rounds[1]
        self.assertEqual([a.region_id for a in repair.plan.actions], ["b"])
        self.assertEqual(service.status()["airflow"], {"a": 0.2, "b": 0.8, "c": 0.2})
        json.dumps(to_dict(recovery))

    def test_run_window_with_recovery_config_attaches_log(self):
        _, snapshot = graph_fixture()
        service = RackThermService(
            snapshot,
            registry_fixture(),
            initial_airflow={"a": 0.4, "b": 0.4, "c": 0.4},
            forward_config=CONVERGING_FWD,
        )
        temperatures = {
            "ai": 25.0, "ao": 30.0,
            "bi": 25.0, "bo": 37.5,
            "ci": 25.0, "co": 32.0,
        }
        service.ingest([
            Observation(sensor_id, 1, 50.0, 51.0, temperature, Quality.GOOD, 2, 1, "test")
            for sensor_id, temperature in temperatures.items()
        ])
        result = service.run_window(
            start_s=0, end_s=60, now_s=60, recovery_config=RecoveryConfig(max_repair_rounds=4)
        )
        self.assertIsNotNone(result.recovery)
        self.assertEqual(result.recovery.status, RecoveryStatus.RECOVERED)
        self.assertEqual([a.region_id for a in result.plan.actions], ["b"])
        serialized = result.to_dict()
        self.assertIn("recovery", serialized)
        self.assertEqual(serialized["verification"]["status"], "pass")
        # The explicit alias reaches the same implementation.
        self.assertIs(service.run_with_recovery.__func__, service.run_recovery.__func__)

    def test_legacy_workflow_dict_shape_has_no_recovery_key(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples/topology.json"), load_json(ROOT / "samples/layout-v2.json")
        )
        service.ingest(load_jsonl(ROOT / "samples/readings-v2.jsonl"))
        result = service.run_window(start_s=0, end_s=60, now_s=60)
        self.assertIsNone(result.recovery)
        self.assertEqual(set(result.to_dict()), {"estimates", "plan", "receipt", "verification"})

    def test_service_partial_execution_is_completed_by_recovery(self):
        _, snapshot = graph_fixture()
        service = RackThermService(
            snapshot,
            registry_fixture(),
            initial_airflow={"a": 0.4, "b": 0.4, "c": 0.4},
        )
        temperatures = {
            "ai": 25.0, "ao": 30.0,
            "bi": 25.0, "bo": 30.0,
            "ci": 25.0, "co": 30.0,
        }
        service.ingest([
            Observation(sensor_id, 1, 50.0, 51.0, temperature, Quality.GOOD, 2, 1, "test")
            for sensor_id, temperature in temperatures.items()
        ])
        recovery = service.run_recovery(
            start_s=0, end_s=60, now_s=60, fail_after=1,
            recovery_config=RecoveryConfig(max_repair_rounds=3),
        )
        self.assertEqual(recovery.status, RecoveryStatus.RECOVERED)
        phases = [r.phase for r in recovery.rounds]
        self.assertEqual(phases[0], "baseline")
        self.assertIn("receipt-completion", phases)
        baseline = recovery.rounds[0]
        self.assertEqual(baseline.receipt.status, PlanStatus.PARTIAL)
        self.assertEqual(baseline.receipt.applied_region_ids, ("a",))
        completion = next(r for r in recovery.rounds if r.phase == "receipt-completion")
        self.assertEqual(completion.receipt.status, PlanStatus.APPLIED)
        self.assertEqual(
            sorted(completion.receipt.applied_region_ids), ["a", "b", "c"]
        )
        # Both receipts and the single plan are retained in the service registries.
        self.assertIn(baseline.receipt.receipt_id, service._receipts)
        self.assertIn(completion.receipt.receipt_id, service._receipts)
        self.assertIn(baseline.plan.plan_id, service._plans)
        self.assertEqual(service.status()["airflow"], {"a": 0.2, "b": 0.2, "c": 0.2})

    def test_cli_emits_recovery_block_and_legacy_result(self):
        argv = [
            "--topology", str(ROOT / "samples/topology.json"),
            "--layout", str(ROOT / "samples/layout-v2.json"),
            "--observations", str(ROOT / "samples/readings-v2.jsonl"),
            "--start", "0", "--end", "60", "--now", "60",
            "--max-recovery-rounds", "2",
        ]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exit_code = cli_main(argv)
        self.assertEqual(exit_code, 0)
        document = json.loads(buffer.getvalue())
        self.assertEqual(document["recovery"]["status"], "recovered")
        self.assertEqual(document["result"]["verification"]["status"], "pass")
        self.assertEqual(len(document["recovery"]["rounds"]), 1)
        # The embedded workflow keeps the legacy four-key result shape.
        self.assertEqual(
            set(document["result"]), {"estimates", "plan", "receipt", "verification"}
        )

    def test_cli_single_pass_omits_recovery_block(self):
        argv = [
            "--topology", str(ROOT / "samples/topology.json"),
            "--layout", str(ROOT / "samples/layout-v2.json"),
            "--observations", str(ROOT / "samples/readings-v2.jsonl"),
            "--start", "0", "--end", "60", "--now", "60", "--single-pass",
        ]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exit_code = cli_main(argv)
        self.assertEqual(exit_code, 0)
        document = json.loads(buffer.getvalue())
        self.assertNotIn("recovery", document)
        self.assertEqual(document["result"]["verification"]["status"], "pass")


if __name__ == "__main__":
    unittest.main()
