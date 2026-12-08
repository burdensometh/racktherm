"""Recovery and plan/execution-boundary tests for the RT-09 refactor.

These tests exercise the property called out in the refactor request:

* plan publication, partial actions and receipts carry stable, re-openable
  identities;
* reopening a file-backed store in a fresh service/executor restores the
  association and the simulated state, and resume never re-applies a
  committed action;
* stale (state-version) and time-expired plans are still rejected, including
  from the reopened journal;
* the old in-memory calling convention keeps working by default;
* the store is the single owner shared by service and executor.

The CLI tests drive ``python -m racktherm`` in genuine child processes so the
process-interruption boundary is exercised, not just object reconstruction.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from racktherm.api import RackThermService
from racktherm.execution import (
    ExecutionConfig,
    ExecutionStore,
    FileExecutionStore,
    SimulationExecutor,
)
from racktherm.model import (
    Channel,
    Observation,
    PlanStatus,
    Position,
    Region,
    Sensor,
    SensorKind,
    to_dict,
)
from racktherm.policy import AirflowPlanner
from racktherm.sensing import SensorRegistry
from racktherm.topology import AirflowEdge, AirflowGraph, ProjectionIndex

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
INITIAL_AIRFLOW = {"a": 0.4, "b": 0.4, "c": 0.4}


def region(region_id: str, u0: float, u1: float, fan: str, heat: float = 1800.0) -> Region:
    # All three regions share max_outlet_c=38 so the hot fixture produces one
    # bounded increase per region (a, b, c), mirroring the native fixture.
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


def hot_observations() -> list[Observation]:
    return [
        Observation("ai", 1, 10, 10, 25.0),
        Observation("ao", 1, 10, 10, 40.0),
        Observation("bi", 1, 10, 10, 25.0),
        Observation("bo", 1, 10, 10, 40.0),
        Observation("ci", 1, 10, 10, 25.0),
        Observation("co", 1, 10, 10, 40.0),
    ]


class RecoveryUnitTests(unittest.TestCase):
    def _service(self, path: Path, *, ttl: float | None = None) -> RackThermService:
        _, snapshot = graph_fixture()
        kwargs: dict[str, object] = {
            "initial_airflow": dict(INITIAL_AIRFLOW),
            "state_dir": str(path),
        }
        if ttl is not None:
            kwargs["execution_config"] = ExecutionConfig(plan_ttl_s=ttl)
        service = RackThermService(snapshot, registry_fixture(), **kwargs)  # type: ignore[arg-type]
        service.ingest(hot_observations())
        service.estimate(start_s=0, end_s=60)
        return service

    def test_partial_progress_reopens_and_resume_applies_each_action_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            service = self._service(store_dir)
            plan = service.create_plan(now_s=60)
            self.assertEqual({a.region_id for a in plan.actions}, {"a", "b", "c"})

            partial = service.execute(plan.plan_id, now_s=61, fail_after=1)
            self.assertEqual(partial.status, PlanStatus.PARTIAL)
            self.assertEqual(partial.applied_region_ids, ("a",))

            journal = store_dir / "execution-events.jsonl"
            self.assertTrue(journal.is_file())
            event_types = [json.loads(line)["type"] for line in journal.read_text().splitlines()]
            self.assertEqual(
                event_types,
                ["state.initial", "plan.published", "action.committed", "receipt.issued"],
            )
            checkpoint = json.loads(journal.read_text().splitlines()[0])
            self.assertEqual(checkpoint["type"], "state.initial")
            self.assertEqual(checkpoint["state"]["airflow"], dict(INITIAL_AIRFLOW))
            action_record = service.store.action_records(plan.plan_id)[0]
            self.assertTrue(action_record.record_id.startswith("action-record-"))
            self.assertEqual(action_record.region_id, "a")
            service.close()  # clean process exit; journal is fsync'd

            # A brand-new service against the same directory is the reopened process.
            reopened = self._service(store_dir)
            self.assertIsInstance(reopened.store, FileExecutionStore)
            self.assertEqual(reopened.stored_plan(plan.plan_id), plan)

            # Execution state was rebuilt from committed actions, not from
            # the default initial airflow.
            self.assertEqual(reopened.executor.state.version, 1)
            self.assertEqual(reopened.executor.state.copy_airflow()["a"], 0.6)
            self.assertEqual(
                [r.region_id for r in reopened.store.action_records(plan.plan_id)], ["a"]
            )

            final = reopened.resume(plan.plan_id, now_s=62)
            self.assertEqual(final.status, PlanStatus.APPLIED)
            self.assertEqual(len(final.applied_region_ids), 3)
            self.assertEqual(len(set(final.applied_region_ids)), 3)
            self.assertEqual(
                reopened.executor.state.copy_airflow(),
                {"a": 0.6, "b": 0.6, "c": 0.6},
            )
            self.assertEqual(reopened.executor.state.version, 3)

            records = reopened.store.action_records(plan.plan_id)
            self.assertEqual({r.region_id for r in records}, {"a", "b", "c"})
            self.assertEqual(len(records), 3)
            # The carried partial action keeps its original application time;
            # the two resumed actions carry the resume timestamp.
            by_region = {r.region_id: r.applied for r in records}
            self.assertEqual(by_region["a"].applied_at_s, 61)
            self.assertEqual(by_region["b"].applied_at_s, 62)
            self.assertEqual(by_region["c"].applied_at_s, 62)

            # Repeated submission after completion is an identity replay and
            # commits no additional action records.
            replay = reopened.execute(plan.plan_id, now_s=70)
            self.assertEqual(replay.receipt_id, final.receipt_id)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(len(reopened.store.action_records(plan.plan_id)), 3)

            # The reopened receipt and restored state also satisfy the
            # independent verifier's completeness constraint.
            report = reopened.verify(plan.plan_id, final.receipt_id, now_s=63)
            self.assertEqual(report.plan_id, plan.plan_id)
            completeness = next(
                item for item in report.constraints if item.constraint == "receipt-completeness"
            )
            self.assertTrue(completeness.passed)
            json.dumps(to_dict(report))
            reopened.close()

    def test_reopen_without_explicit_initial_airflow_uses_journaled_baseline(self):
        # Phase 1 used explicit 0.4 airflow although the fixture regions
        # declare minima of 0.2.  A reopened service built the natural way
        # (from documents / defaults) must still reconstruct the 0.4 baseline
        # from the state.initial checkpoint and resume without a baseline
        # mismatch or a duplicated action.
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            first = self._service(store_dir)
            plan = first.create_plan(now_s=60)
            partial = first.execute(plan.plan_id, now_s=61, fail_after=1)
            self.assertEqual(partial.status, PlanStatus.PARTIAL)
            first.close()

            _, snapshot = graph_fixture()
            reopened = RackThermService(snapshot, registry_fixture(), state_dir=str(store_dir))
            # Constructor defaults would be region minima (0.2); the journaled
            # checkpoint restores the original 0.4 baseline, and the committed
            # partial action (a) is replayed on top of it.  b/c must stay 0.4
            # so resume validation matches the plan's action baselines.
            self.assertEqual(reopened.executor.state.version, 1)
            self.assertEqual(
                reopened.executor.state.copy_airflow(),
                {"a": 0.6, "b": 0.4, "c": 0.4},
            )
            final = reopened.resume(plan.plan_id, now_s=62)
            self.assertEqual(final.status, PlanStatus.APPLIED)
            self.assertEqual(
                reopened.executor.state.copy_airflow(),
                {"a": 0.6, "b": 0.6, "c": 0.6},
            )
            self.assertEqual(len(reopened.store.action_records(plan.plan_id)), 3)
            reopened.close()

    def test_completed_plan_reopens_with_same_receipt_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            service = self._service(store_dir)
            plan = service.create_plan(now_s=60)
            original = service.execute(plan.plan_id, now_s=61)
            self.assertEqual(original.status, PlanStatus.APPLIED)
            original_receipt_id = original.receipt_id
            service.close()

            reopened = self._service(store_dir)
            self.assertEqual(reopened.executor.state.copy_airflow(),
                             {"a": 0.6, "b": 0.6, "c": 0.6})
            self.assertEqual(reopened.executor.state.version, 3)
            stored = reopened.stored_receipt(original_receipt_id)
            self.assertIsNotNone(stored)
            self.assertEqual(stored.status, PlanStatus.APPLIED)
            replay = reopened.execute(plan.plan_id, now_s=80)
            self.assertEqual(replay.receipt_id, original_receipt_id)
            self.assertTrue(replay.idempotent_replay)
            reopened.close()

    def test_expired_plan_is_rejected_and_rejection_reopens(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            service = self._service(store_dir, ttl=1.0)
            plan = service.create_plan(now_s=60)
            rejected = service.execute(plan.plan_id, now_s=62)
            self.assertEqual(rejected.status, PlanStatus.REJECTED)
            self.assertIn("expired", rejected.rejected_reason or "")
            rejection_id = rejected.receipt_id
            service.close()

            reopened = self._service(store_dir, ttl=1.0)
            # The terminal rejection is part of the reopenable journal.
            replay = reopened.execute(plan.plan_id, now_s=99)
            self.assertEqual(replay.status, PlanStatus.REJECTED)
            self.assertEqual(replay.receipt_id, rejection_id)
            self.assertTrue(replay.idempotent_replay)
            reopened.close()

    def test_stale_state_plan_is_rejected_through_reopened_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            service = self._service(store_dir)
            plan_one = service.create_plan(now_s=60)
            partial = service.execute(plan_one.plan_id, now_s=61, fail_after=1)
            self.assertEqual(partial.status, PlanStatus.PARTIAL)

            # A second publication is based on the partially advanced state v1.
            plan_two = service.create_plan(now_s=61)
            self.assertEqual(plan_two.based_on_state_version, 1)

            final_one = service.resume(plan_one.plan_id, now_s=62)
            self.assertEqual(final_one.status, PlanStatus.APPLIED)
            self.assertEqual(service.executor.state.version, 3)

            # plan_two was based on state version 1; the world is now at v3.
            stale = service.execute(plan_two.plan_id, now_s=63)
            self.assertEqual(stale.status, PlanStatus.REJECTED)
            self.assertIn("stale execution state", stale.rejected_reason or "")
            stale_id = stale.receipt_id
            service.close()

            reopened = self._service(store_dir)
            stale_replay = reopened.execute(plan_two.plan_id, now_s=70)
            self.assertEqual(stale_replay.status, PlanStatus.REJECTED)
            self.assertEqual(stale_replay.receipt_id, stale_id)
            self.assertTrue(stale_replay.idempotent_replay)

            completed_replay = reopened.execute(plan_one.plan_id, now_s=70)
            self.assertEqual(completed_replay.status, PlanStatus.APPLIED)
            self.assertEqual(completed_replay.receipt_id, final_one.receipt_id)
            reopened.close()

    def test_store_is_single_shared_owner_and_default_is_in_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_service = self._service(Path(tmp) / "store")
            self.assertIs(file_service.store, file_service.executor.store)
            self.assertIsInstance(file_service.store, FileExecutionStore)
            # The service no longer keeps parallel association dictionaries.
            self.assertFalse(hasattr(file_service, "_plans"))
            self.assertFalse(hasattr(file_service, "_receipts"))
            file_service.close()

        _, snapshot = graph_fixture()
        memory_service = RackThermService(snapshot, registry_fixture())
        self.assertEqual(type(memory_service.store), ExecutionStore)
        self.assertIs(memory_service.store, memory_service.executor.store)
        self.assertFalse(hasattr(memory_service, "_plans"))
        self.assertFalse(hasattr(memory_service, "_receipts"))

        # The ``journal=`` keyword is the vocabulary alias for the same owner.
        shared = ExecutionStore()
        aliased = RackThermService(snapshot, registry_fixture(), journal=shared)
        self.assertIs(aliased.store, shared)
        self.assertIs(aliased.executor.store, shared)
        direct = SimulationExecutor(snapshot, dict(INITIAL_AIRFLOW), journal=ExecutionStore())
        self.assertIsInstance(direct.store, ExecutionStore)

    def test_rollback_effects_are_rebuilt_from_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            store = FileExecutionStore.open(store_dir)
            _, snapshot = graph_fixture()
            executor = SimulationExecutor(snapshot, dict(INITIAL_AIRFLOW), store=store)
            estimates = self._hot_estimates(snapshot)
            plan = AirflowPlanner(snapshot).plan(
                estimates, dict(INITIAL_AIRFLOW), state_version=0, created_at_s=60
            )
            receipt = executor.execute(plan, now_s=61)
            self.assertEqual(receipt.status, PlanStatus.APPLIED)
            rollback = executor.rollback(plan, receipt, now_s=62)
            self.assertEqual(rollback.status, PlanStatus.ROLLED_BACK)
            self.assertEqual(executor.state.copy_airflow(), dict(INITIAL_AIRFLOW))
            self.assertEqual(executor.state.version, 6)
            self.assertIsNone(store.terminal_receipt(plan.plan_id))
            store.close()

            reopened_store = FileExecutionStore.open(store_dir)
            reopened_executor = SimulationExecutor(
                snapshot, dict(INITIAL_AIRFLOW), store=reopened_store
            )
            self.assertEqual(reopened_executor.state.copy_airflow(), dict(INITIAL_AIRFLOW))
            self.assertEqual(reopened_executor.state.version, 6)
            self.assertIsNone(reopened_store.terminal_receipt(plan.plan_id))
            rolled = reopened_store.get_receipt(rollback.receipt_id)
            self.assertIsNotNone(rolled)
            self.assertEqual(rolled.status, PlanStatus.ROLLED_BACK)
            reopened_store.close()

    def test_torn_tail_append_is_truncated_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "store"
            store = FileExecutionStore.open(store_dir)
            _, snapshot = graph_fixture()
            executor = SimulationExecutor(snapshot, dict(INITIAL_AIRFLOW), store=store)
            plan = AirflowPlanner(snapshot).plan(
                self._hot_estimates(snapshot), dict(INITIAL_AIRFLOW),
                state_version=0, created_at_s=60,
            )
            store.publish_plan(plan)
            store.close()

            journal = store_dir / "execution-events.jsonl"
            with journal.open("ab") as handle:
                # Simulate a process killed mid-append: an incomplete line with
                # no trailing newline.
                handle.write(b'{"seq":99,"type":"plan.published","plan":{')
                handle.flush()

            reopened = FileExecutionStore.open(store_dir)
            self.assertEqual(reopened.get_plan(plan.plan_id), plan)
            reopened.close()
            # The torn tail was removed from the journal.
            self.assertTrue(journal.read_text().endswith("\n"))

    @staticmethod
    def _hot_estimates(snapshot):
        service_estimates = None
        registry = registry_fixture()
        index = ProjectionIndex(snapshot, registry)
        from racktherm.estimation import Estimator

        projected = index.project(hot_observations())
        return Estimator(snapshot).estimate_window(projected, start_s=0, end_s=60)


class CliRecoverySubprocessTests(unittest.TestCase):
    """End-to-end recovery through the shipped CLI in real child processes."""

    def _write_fixtures(self, tmp: Path) -> tuple[Path, Path, Path, Path]:
        fixture = tmp / "fixture"
        fixture.mkdir()
        topology = fixture / "topology.json"
        layout = fixture / "layout-v2.json"
        readings = fixture / "readings-v2.jsonl"
        state_dir = tmp / "state"

        topology.write_text(json.dumps({
            "version": 1,
            "regions": [
                {"region_id": "a", "rack": "r1", "u_min": 0, "u_max": 10,
                 "heat_capacity_j_per_c": 100000, "thermal_loss_w_per_c": 40,
                 "max_inlet_c": 28, "max_outlet_c": 38, "device_heat_w": 1800,
                 "fan_id": "fa", "min_airflow": 0.4, "max_airflow": 1.0},
                {"region_id": "b", "rack": "r1", "u_min": 10, "u_max": 20,
                 "heat_capacity_j_per_c": 100000, "thermal_loss_w_per_c": 40,
                 "max_inlet_c": 28, "max_outlet_c": 38, "device_heat_w": 2000,
                 "fan_id": "fb", "min_airflow": 0.4, "max_airflow": 1.0},
                {"region_id": "c", "rack": "r1", "u_min": 20, "u_max": 30,
                 "heat_capacity_j_per_c": 100000, "thermal_loss_w_per_c": 40,
                 "max_inlet_c": 28, "max_outlet_c": 38, "device_heat_w": 1400,
                 "fan_id": "fc", "min_airflow": 0.4, "max_airflow": 1.0},
            ],
            "channels": [
                {"channel_id": "shared", "capacity": 1.6,
                 "region_weights": {"a": 1.0, "b": 1.0, "c": 0.5}},
            ],
            "edges": [
                {"source": "a", "target": "b", "mixing_weight": 0.25, "delay_s": 5,
                 "channel_id": "shared"},
                {"source": "b", "target": "c", "mixing_weight": 0.20, "delay_s": 5,
                 "channel_id": "shared"},
            ],
        }), encoding="utf-8")

        layout.write_text(json.dumps({"version": 2, "sensors": [
            {"sensor_id": "ai", "kind": "inlet",
             "position": {"rack": "r1", "u": 2, "face": "front"}},
            {"sensor_id": "ao", "kind": "outlet",
             "position": {"rack": "r1", "u": 3, "face": "rear"}},
            {"sensor_id": "bi", "kind": "inlet",
             "position": {"rack": "r1", "u": 12, "face": "front"}},
            {"sensor_id": "bo", "kind": "outlet",
             "position": {"rack": "r1", "u": 13, "face": "rear"}},
            {"sensor_id": "ci", "kind": "inlet",
             "position": {"rack": "r1", "u": 22, "face": "front"}},
            {"sensor_id": "co", "kind": "outlet",
             "position": {"rack": "r1", "u": 23, "face": "rear"}},
        ]}), encoding="utf-8")

        lines = []
        for sensor_id, temperature in (
            ("ai", 25.0), ("ao", 40.0), ("bi", 25.0), ("bo", 40.0),
            ("ci", 25.0), ("co", 40.0),
        ):
            lines.append(json.dumps({
                "version": 2, "sensor_id": sensor_id, "sequence": 1,
                "event_time_s": 10, "received_time_s": 10,
                "temperature_c": temperature,
            }))
        readings.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return topology, layout, readings, state_dir

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PYTHONPATH": str(SRC)}
        return subprocess.run(
            [sys.executable, "-m", "racktherm", *args],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
        )

    def test_cli_partial_then_resume_across_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            topology, layout, readings, state_dir = self._write_fixtures(tmp_path)
            common = ["--topology", str(topology), "--layout", str(layout)]

            first = self._run_cli(
                *common, "--observations", str(readings),
                "--start", "0", "--end", "60", "--now", "60",
                "--fail-after", "1", "--state-dir", str(state_dir),
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            first_output = json.loads(first.stdout)
            plan_id = first_output["result"]["plan"]["plan_id"]
            self.assertTrue(plan_id.startswith("plan-"))
            receipt = first_output["result"]["receipt"]
            self.assertEqual(receipt["status"], "partial")
            self.assertEqual(len(receipt["applied"]), 1)
            self.assertEqual(receipt["applied"][0]["action"]["region_id"], "a")
            self.assertTrue((state_dir / "execution-events.jsonl").is_file())

            listed = self._run_cli(
                *common, "--list-plans", "--state-dir", str(state_dir)
            )
            self.assertEqual(listed.returncode, 0, listed.stderr)
            list_output = json.loads(listed.stdout)
            entry = next(item for item in list_output["plans"] if item["plan_id"] == plan_id)
            self.assertEqual(entry["committed_action_count"], 1)
            self.assertIsNone(entry["terminal_receipt_id"])
            self.assertIn("partial", [r["status"] for r in entry["receipts"]])

            resumed = self._run_cli(
                *common, "--resume", plan_id, "--now", "62",
                "--state-dir", str(state_dir),
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            resumed_output = json.loads(resumed.stdout)
            final_receipt = resumed_output["resume"]
            self.assertEqual(final_receipt["status"], "applied")
            regions = [item["action"]["region_id"] for item in final_receipt["applied"]]
            self.assertEqual(sorted(regions), ["a", "b", "c"])
            self.assertEqual(len(set(regions)), 3)
            self.assertEqual(
                resumed_output["status"]["airflow"],
                {"a": 0.6, "b": 0.6, "c": 0.6},
            )
            self.assertEqual(resumed_output["status"]["execution_state_version"], 3)

            replayed = self._run_cli(
                *common, "--resume", plan_id, "--now", "70",
                "--state-dir", str(state_dir),
            )
            self.assertEqual(replayed.returncode, 0, replayed.stderr)
            replay_output = json.loads(replayed.stdout)
            self.assertTrue(replay_output["resume"]["idempotent_replay"])
            self.assertEqual(
                replay_output["resume"]["receipt_id"], final_receipt["receipt_id"]
            )

    def test_cli_resume_requires_state_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            topology, layout, _, _ = self._write_fixtures(tmp_path)
            result = self._run_cli(
                "--topology", str(topology), "--layout", str(layout),
                "--resume", "plan-does-not-exist", "--now", "62",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("--resume and --list-plans require --state-dir", result.stderr)


if __name__ == "__main__":
    unittest.main()
