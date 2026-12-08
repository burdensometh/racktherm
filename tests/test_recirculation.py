"""Tests for stable directed recirculation with delayed feedback loops.

Covers the contract in the task statement:

* zero-delay algebraic loops are still rejected (topology order and estimator);
* positive-delay loops advance from historical state across windows;
* missing-region confidence decays with cyclic inference depth;
* long windows converge within budget or raise an explicit failure;
* the verification side re-derives the same direction/delay contract with a
  different algorithm (Tarjan SCC + delay-buffer RK4 + direct solve) and its
  cross-check has teeth against contract mutation.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from racktherm.api import RackThermService, load_json, load_jsonl, topology_from_document
from racktherm.estimation import (
    DelayedRecirculationSolver,
    Estimator,
    EstimatorConfig,
    RecirculationConvergenceError,
)
from racktherm.model import (
    Quality,
    RackThermError,
    Region,
    SensorKind,
    to_dict,
)
from racktherm.topology import (
    AlgebraicLoopError,
    AirflowEdge,
    AirflowGraph,
    RecirculationKind,
    analyze_recirculation,
)
from racktherm.topology.projection import ProjectedValue
from racktherm.verification import (
    DelayLine,
    DelayLineForwardModel,
    RecirculationContractVerifier,
    tarjan_contract,
)

ROOT = Path(__file__).resolve().parents[1]


def make_region(region_id: str, *, heat: float = 1200.0, capacity: float = 100000.0) -> Region:
    return Region(
        region_id, "rack", 0.0, 10.0, capacity, 40.0, 28.0, 38.0,
        heat, f"fan-{region_id}", 0.2, 1.0,
    )


def build_snapshot(nodes: tuple[str, ...], edges: tuple[tuple[str, str, float, float], ...]):
    """Build a snapshot from ``(source, target, weight, delay_s)`` tuples."""
    graph = AirflowGraph()
    for node in nodes:
        graph.upsert_region(make_region(node))
    for source, target, weight, delay in edges:
        graph.upsert_edge(AirflowEdge(source, target, weight, delay))
    return graph, graph.snapshot()


def projected(region_id: str, kind: SensorKind, temperature_c: float, topology_version: int,
              *, event_time_s: float = 10.0, quality: Quality = Quality.GOOD) -> ProjectedValue:
    return ProjectedValue(
        region_id=region_id,
        kind=kind,
        temperature_c=temperature_c,
        event_time_s=event_time_s,
        source_sensor_ids=(f"sensor-{region_id}-{kind.value}",),
        quality=quality,
        topology_version=topology_version,
        registry_version=1,
    )


THREE_CYCLE = (
    ("a", "b", 0.25, 10.0),
    ("b", "c", 0.10, 15.0),
    ("c", "a", 0.10, 8.0),
)


class TopologyContractTests(unittest.TestCase):
    def test_acyclic_graph_is_acyclic_contract(self):
        _, snapshot = build_snapshot(("a", "b", "c"), (("a", "b", 0.25, 5.0), ("b", "c", 0.2, 5.0)))
        contract = analyze_recirculation(snapshot)
        self.assertEqual(contract.kind, RecirculationKind.ACYCLIC)
        self.assertFalse(contract.has_loops)
        self.assertEqual(contract.instant_order, ("a", "b", "c"))

    def test_zero_delay_cycle_is_algebraic_and_rejected_by_order(self):
        graph, snapshot = build_snapshot(
            ("x", "y"), (("x", "y", 0.5, 0.0), ("y", "x", 0.5, 0.0))
        )
        contract = analyze_recirculation(snapshot)
        self.assertEqual(contract.kind, RecirculationKind.ALGEBRAIC)
        self.assertEqual(len(contract.algebraic_cycles), 1)
        self.assertTrue(contract.algebraic_cycles[0].algebraic)
        self.assertIn("x -> y -> x", contract.algebraic_cycles[0].path())
        with self.assertRaises(AlgebraicLoopError):
            contract.require_delay_resolvable()
        # The low-level strict ordering primitive keeps its historical contract.
        with self.assertRaisesRegex(RackThermError, "cycle"):
            graph.topological_order()

    def test_zero_delay_cycle_is_rejected_by_estimator(self):
        _, snapshot = build_snapshot(
            ("x", "y"), (("x", "y", 0.5, 0.0), ("y", "x", 0.5, 0.0))
        )
        estimator = Estimator(snapshot)
        with self.assertRaisesRegex(AlgebraicLoopError, "algebraic"):
            estimator.estimate_window((), start_s=0, end_s=60)

    def test_mixed_cycle_with_one_positive_delay_is_delay_broken(self):
        _, snapshot = build_snapshot(
            ("x", "y", "z"),
            (("x", "y", 0.3, 0.0), ("y", "z", 0.3, 0.0), ("z", "x", 0.3, 5.0)),
        )
        contract = analyze_recirculation(snapshot)
        self.assertEqual(contract.kind, RecirculationKind.DELAYED)
        self.assertEqual(len(contract.delayed_cycles), 1)
        # Zero-delay dependencies resolve in topological order; the delayed
        # back-edge is a history tap and is absent from the instant order.
        self.assertEqual(contract.instant_order, ("x", "y", "z"))
        self.assertEqual({edge.delay_s for edge in contract.delayed_edges}, {5.0})
        self.assertEqual(contract.cyclic_edge_keys, {("x", "y"), ("y", "z"), ("z", "x")})
        contract.require_delay_resolvable()  # does not raise

    def test_contract_signature_tracks_direction_and_delay(self):
        _, snapshot_a = build_snapshot(("x", "y"), (("x", "y", 0.3, 10.0), ("y", "x", 0.3, 10.0)))
        _, snapshot_b = build_snapshot(("x", "y"), (("x", "y", 0.3, 11.0), ("y", "x", 0.3, 10.0)))
        contract_a = analyze_recirculation(snapshot_a)
        self.assertEqual(contract_a.signature, analyze_recirculation(snapshot_a).signature)
        self.assertNotEqual(contract_a.signature, analyze_recirculation(snapshot_b).signature)
        self.assertEqual(
            contract_a.direction_delay_contract(),
            (("x", "y", 10.0), ("y", "x", 10.0)),
        )

    def test_shipped_recirc_sample_contract(self):
        snapshot = topology_from_document(load_json(ROOT / "samples/topology-recirc.json"))
        contract = analyze_recirculation(snapshot)
        self.assertEqual(contract.kind, RecirculationKind.DELAYED)
        self.assertEqual(len(contract.delayed_cycles), 1)
        cycle = contract.delayed_cycles[0]
        self.assertEqual(cycle.nodes, ("rack-a-high", "rack-b-low", "rack-a-low"))
        self.assertEqual(cycle.total_delay_s, 33.0)
        self.assertFalse(cycle.algebraic)


class EstimatorRecirculationTests(unittest.TestCase):
    def test_fully_observed_delayed_cycle_converges_with_trace(self):
        _, snapshot = build_snapshot(("a", "b", "c"), THREE_CYCLE)
        values = tuple(
            projected(region, kind, temp, snapshot.version, event_time_s=10.0)
            for region, temps in (
                ("a", (24.0, 34.0)), ("b", (26.0, 36.0)), ("c", (25.0, 33.0)),
            )
            for kind, temp in ((SensorKind.INLET, temps[0]), (SensorKind.OUTLET, temps[1]))
        )
        estimator = Estimator(snapshot)
        estimates = estimator.estimate_window(values, start_s=0, end_s=60)
        self.assertEqual({item.region_id for item in estimates}, {"a", "b", "c"})
        resolution = estimator.last_recirculation
        self.assertIsNotNone(resolution)
        self.assertTrue(resolution.converged)
        self.assertEqual(resolution.iterations, 1)  # every variable pinned by observations
        for estimate in estimates:
            self.assertIsNotNone(estimate.recirculation)
            self.assertEqual(estimate.recirculation.contract_kind, "delayed_loop")
            self.assertEqual(estimate.recirculation.cyclic_depth, 3)
            self.assertEqual(estimate.recirculation.confidence_factor, 1.0)  # direct inlets
        # Estimates remain JSON-serializable with the trace evidence.
        json.dumps(to_dict(estimates))

    def test_missing_cyclic_inlet_confidence_decays_per_hop(self):
        _, snapshot = build_snapshot(
            ("x", "y"), (("x", "y", 0.3, 10.0), ("y", "x", 0.3, 10.0))
        )
        values = (
            projected("x", SensorKind.OUTLET, 35.0, snapshot.version),
            projected("y", SensorKind.OUTLET, 35.0, snapshot.version),
        )
        estimator = Estimator(snapshot)
        estimates = {
            item.region_id: item
            for item in estimator.estimate_window(values, start_s=0, end_s=60)
        }
        # Base confidence for one direct outlet + missing inlet + cold start:
        # 1 - 0.25 (missing inlet) - 0.10 (cold start) = 0.65.
        # Cyclic depth 2 (both cycle edges in the backward closure) applies
        # 0.85 ** 2 = 0.7225.
        for region_id in ("x", "y"):
            estimate = estimates[region_id]
            trace = estimate.recirculation
            self.assertIsNotNone(trace)
            self.assertEqual(trace.cyclic_depth, 2)
            self.assertAlmostEqual(trace.confidence_factor, 0.85 ** 2, places=9)
            self.assertAlmostEqual(estimate.confidence, 0.65 * 0.85 ** 2, places=6)
            self.assertIn("inlet-inferred", estimate.reasons)
            self.assertIn("recirculation-inferred", estimate.reasons)
            self.assertIn("cyclic-confidence-decay", estimate.reasons)
        # Hand-check the delay-mixed inlet: ambient remainder 0.7*22 plus
        # 0.3 * pinned outlet 35 (outlet is directly observed, so the delayed
        # history blend cannot move it).
        self.assertAlmostEqual(estimates["x"].inlet_c, 0.7 * 22.0 + 0.3 * 35.0, places=6)

    def test_cyclic_decay_is_stronger_than_acyclic_missing_inference(self):
        cyclic_graph, cyclic_snap = build_snapshot(
            ("x", "y"), (("x", "y", 0.3, 10.0), ("y", "x", 0.3, 10.0))
        )
        cyclic_values = (
            projected("x", SensorKind.OUTLET, 35.0, cyclic_snap.version),
            projected("y", SensorKind.OUTLET, 35.0, cyclic_snap.version),
        )
        cyclic = {
            item.region_id: item
            for item in Estimator(cyclic_snap).estimate_window(
                cyclic_values, start_s=0, end_s=60
            )
        }
        acyclic_graph, acyclic_snap = build_snapshot(
            ("x", "y"), (("x", "y", 0.3, 10.0),)
        )
        acyclic_values = (
            projected("x", SensorKind.OUTLET, 35.0, acyclic_snap.version),
            projected("y", SensorKind.OUTLET, 35.0, acyclic_snap.version),
        )
        acyclic = {
            item.region_id: item
            for item in Estimator(acyclic_snap).estimate_window(
                acyclic_values, start_s=0, end_s=60
            )
        }
        for region_id in ("x", "y"):
            self.assertIsNone(acyclic[region_id].recirculation)
            self.assertAlmostEqual(acyclic[region_id].confidence, 0.65, places=6)
            self.assertLess(cyclic[region_id].confidence, acyclic[region_id].confidence)

    def test_three_hop_cycle_decays_three_times(self):
        _, snapshot = build_snapshot(("a", "b", "c"), THREE_CYCLE)
        estimates = Estimator(snapshot).estimate_window((), start_s=0, end_s=60)
        for estimate in estimates:
            trace = estimate.recirculation
            self.assertEqual(trace.cyclic_depth, 3)
            self.assertAlmostEqual(trace.confidence_factor, 0.85 ** 3, places=9)
            # 1 - missing inlet .25 - missing outlet .25 - cold .1 - no-direct .1
            base = 0.30
            self.assertAlmostEqual(estimate.confidence, base * 0.85 ** 3, places=6)

    def test_long_window_converges_within_budget(self):
        _, snapshot = build_snapshot(("a", "b", "c"), THREE_CYCLE)
        config = EstimatorConfig()  # default budget 1000, tolerance 1e-6
        estimator = Estimator(snapshot, config)
        estimates = estimator.estimate_window((), start_s=0, end_s=600)
        resolution = estimator.last_recirculation
        self.assertTrue(resolution.converged)
        self.assertLessEqual(resolution.iterations, config.recirc_max_iterations)
        self.assertLess(resolution.iterations, 50)
        self.assertLess(resolution.max_delta_c, 1e-5)
        self.assertLess(resolution.cycle_gain, 1.0)
        self.assertEqual(len(estimates), 3)
        self.assertTrue(all(math.isfinite(item.outlet_c) for item in estimates))

    def test_budget_exhaustion_is_explicit_failure(self):
        _, snapshot = build_snapshot(("a", "b", "c"), THREE_CYCLE)
        config = EstimatorConfig(recirc_max_iterations=2, recirc_tolerance_c=1e-12)
        estimator = Estimator(snapshot, config)
        with self.assertRaises(RecirculationConvergenceError):
            estimator.estimate_window((), start_s=0, end_s=60)

        # The lower-level solver also returns structured non-convergence evidence
        # instead of spinning or returning an arbitrary iterate.
        contract = analyze_recirculation(snapshot)
        solver = DelayedRecirculationSolver(
            contract, snapshot, max_iterations=2, tolerance_c=1e-12
        )
        regions = ("a", "b", "c")
        resolution = solver.solve(
            window_start_s=0.0,
            window_end_s=60.0,
            ambient_c=22.0,
            direct_inlet_c={r: None for r in regions},
            direct_outlet_c={r: None for r in regions},
            outlet_delta_c={r: 3.0 for r in regions},
            history_outlet_c={r: 27.0 for r in regions},
        )
        self.assertFalse(resolution.converged)
        self.assertIn(resolution.status, {"iteration-cap", "diverged"})
        with self.assertRaises(RecirculationConvergenceError):
            resolution.require_converged()

    def test_degenerate_pure_recirculation_fails_explicitly(self):
        # Weight 1.0 on both cycle edges with a tiny positive delay is a
        # near-algebraic pure-recirculation loop with essentially no contraction
        # per sweep; the bounded solver must report failure, not hang.
        _, snapshot = build_snapshot(
            ("x", "y"), (("x", "y", 1.0, 1e-6), ("y", "x", 1.0, 1e-6))
        )
        estimator = Estimator(snapshot)
        with self.assertRaises(RecirculationConvergenceError):
            estimator.estimate_window((), start_s=0, end_s=60)

    def test_second_window_advances_from_historical_state(self):
        _, snapshot = build_snapshot(
            ("x", "y"), (("x", "y", 0.4, 10.0), ("y", "x", 0.4, 10.0))
        )
        estimator = Estimator(snapshot)
        first = estimator.estimate_window((), start_s=0, end_s=60)
        first_memory = estimator.memory()
        second = estimator.estimate_window((), start_s=60, end_s=120)
        second_resolution = estimator.last_recirculation
        self.assertTrue(second_resolution.converged)
        for region_id in ("x", "y"):
            self.assertAlmostEqual(
                second_resolution.history_outlet_c[region_id],
                first_memory[region_id][1],  # stored outlet_c
                places=9,
            )
        self.assertEqual({item.region_id for item in second}, {"x", "y"})


class VerificationCrossCheckTests(unittest.TestCase):
    def _cyclic_fixture(self):
        _, snapshot = build_snapshot(
            ("x", "y"), (("x", "y", 0.3, 10.0), ("y", "x", 0.3, 10.0))
        )
        values = (
            projected("x", SensorKind.OUTLET, 35.0, snapshot.version),
            projected("y", SensorKind.OUTLET, 35.0, snapshot.version),
        )
        estimator = Estimator(snapshot)
        estimates = estimator.estimate_window(values, start_s=0, end_s=60)
        return snapshot, analyze_recirculation(snapshot), estimates, estimator.last_recirculation

    def test_tarjan_algorithm_rederives_same_contract(self):
        snapshot, contract, _, _ = self._cyclic_fixture()
        independent = tarjan_contract(snapshot)
        self.assertEqual(independent.kind, contract.kind.value)
        self.assertEqual(set(independent.cyclic_directions), contract.cyclic_edge_keys)
        self.assertEqual(set(independent.direction_delays), set(contract.direction_delay_contract()))
        self.assertEqual(len(independent.scc_member_counts), 1)

    def test_cross_check_passes_with_independent_algorithms(self):
        snapshot, contract, estimates, resolution = self._cyclic_fixture()
        verifier = RecirculationContractVerifier(snapshot)
        cross = verifier.cross_check(
            estimates,
            expected_contract=contract,
            resolution=resolution,
            airflow_after={"x": 0.4, "y": 0.4},
        )
        self.assertTrue(cross.passed, msg=cross.detail)
        self.assertTrue(cross.classification_match)
        self.assertTrue(cross.direction_match)
        self.assertTrue(cross.delay_match)
        self.assertEqual(cross.delay_fidelity_max_error_s, 0.0)
        self.assertIsNotNone(cross.agreement_max_error_c)
        self.assertLessEqual(cross.agreement_max_error_c, 1e-3)
        by_name = {item.constraint: item for item in cross.constraints}
        for name in (
            "recirculation-contract-classification",
            "recirculation-direction-contract",
            "recirculation-delay-contract",
            "recirculation-delay-fidelity",
            "recirculation-delay-response-finite",
            "recirculation-estimate-agreement",
        ):
            self.assertIn(name, by_name, msg=name)
            self.assertTrue(by_name[name].passed, msg=by_name[name].detail)
        # The verification side names its own algorithms, distinct from the
        # estimator's Gauss-Seidel path.
        self.assertIn("tarjan", cross.contract_algorithm)
        self.assertIn("rk4", cross.simulation_algorithm)

    def test_cross_check_catches_delay_contract_mutation(self):
        snapshot, contract, estimates, _ = self._cyclic_fixture()
        mutated = type(snapshot)(
            version=snapshot.version,
            regions=snapshot.regions,
            edges=(
                AirflowEdge("x", "y", 0.3, 99.0),
                AirflowEdge("y", "x", 0.3, 10.0),
            ),
            channels=snapshot.channels,
            identity=snapshot.identity,
        )
        cross = RecirculationContractVerifier(mutated).cross_check(
            estimates, expected_contract=contract
        )
        self.assertFalse(cross.passed)
        self.assertTrue(cross.classification_match)  # still a delayed 2-cycle
        self.assertTrue(cross.direction_match)
        self.assertFalse(cross.delay_match)
        failed = {item.constraint for item in cross.constraints if not item.passed}
        self.assertIn("recirculation-delay-contract", failed)

    def test_cross_check_catches_direction_contract_mutation(self):
        snapshot, contract, estimates, _ = self._cyclic_fixture()
        # Drop the return direction: both edges now route x -> y, so the
        # independent SCC analysis sees an acyclic graph while the estimator
        # contract says a directed cycle x <-> y.
        mutated = type(snapshot)(
            version=snapshot.version,
            regions=snapshot.regions,
            edges=(
                AirflowEdge("x", "y", 0.3, 10.0),
                AirflowEdge("x", "y", 0.3, 10.0),
            ),
            channels=snapshot.channels,
            identity=snapshot.identity,
        )
        cross = RecirculationContractVerifier(mutated).cross_check(
            estimates, expected_contract=contract
        )
        self.assertFalse(cross.passed)
        self.assertFalse(cross.classification_match)
        self.assertFalse(cross.direction_match)
        failed = {item.constraint for item in cross.constraints if not item.passed}
        self.assertIn("recirculation-direction-contract", failed)

    def test_delay_line_shifts_history_by_exact_delay(self):
        line = DelayLine(0.0, 0.0)
        for index in range(21):
            line.push(float(index), float(index))  # linear ramp v(t) = t
        self.assertAlmostEqual(line.at(10.0), 10.0)
        self.assertAlmostEqual(line.at(10.0 - 2.5), 7.5, places=12)
        self.assertEqual(line.at(-5.0), 0.0)  # cold-start clamp
        self.assertEqual(line.at(100.0), 20.0)  # latest sample clamp

    def test_delay_buffer_rk4_model_is_finite_on_cycle(self):
        snapshot, _, _, _ = self._cyclic_fixture()
        model = DelayLineForwardModel(snapshot, step_s=1.0, duration_s=30.0)
        trajectory = model.run({"x": 30.0, "y": 30.0}, {"x": 0.5, "y": 0.5})
        self.assertTrue(trajectory.all_finite())
        self.assertEqual(len(trajectory.times_s), 31)
        self.assertEqual(set(trajectory.temperatures_c), {"x", "y"})


class EndToEndRecirculationTests(unittest.TestCase):
    def test_shipped_recirc_sample_full_workflow(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples" / "topology-recirc.json"),
            load_json(ROOT / "samples" / "layout-v2.json"),
        )
        outcomes = service.ingest(load_jsonl(ROOT / "samples" / "readings-v2.jsonl"))
        self.assertTrue(all(item["accepted"] for item in outcomes))
        result = service.run_window(start_s=0, end_s=60, now_s=60)
        self.assertEqual(len(result.estimates), 3)
        self.assertEqual(result.verification.status.value, "pass")
        self.assertIsNotNone(result.recirculation)
        self.assertEqual(result.recirculation.contract_kind, "delayed_loop")
        self.assertTrue(result.recirculation.passed)
        recirc_constraints = {
            item.constraint: item
            for item in result.verification.constraints
            if item.constraint.startswith("recirculation-")
        }
        for name in (
            "recirculation-contract-classification",
            "recirculation-direction-contract",
            "recirculation-delay-contract",
            "recirculation-delay-fidelity",
            "recirculation-delay-response-finite",
            "recirculation-estimate-agreement",
        ):
            self.assertIn(name, recirc_constraints, msg=name)
            self.assertTrue(recirc_constraints[name].passed, msg=recirc_constraints[name].detail)
        # The complete JSON result (including the cross-check evidence) is
        # serializable through the product boundary.
        encoded = json.dumps(result.to_dict())
        self.assertIn("delayed_loop", encoded)

    def test_standard_acyclic_sample_still_passes_with_cross_check(self):
        service = RackThermService.from_documents(
            load_json(ROOT / "samples" / "topology.json"),
            load_json(ROOT / "samples" / "layout-v2.json"),
        )
        service.ingest(load_jsonl(ROOT / "samples" / "readings-v2.jsonl"))
        result = service.run_window(start_s=0, end_s=60, now_s=60)
        self.assertEqual(result.verification.status.value, "pass")
        self.assertEqual(result.recirculation.contract_kind, "acyclic")
        self.assertTrue(result.recirculation.passed)
        self.assertTrue(all(item.passed for item in result.verification.constraints))

    def test_recirc_cli_succeeds_and_emits_cross_check(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [
                sys.executable, "-m", "racktherm",
                "--topology", str(ROOT / "samples" / "topology-recirc.json"),
                "--layout", str(ROOT / "samples" / "layout-v2.json"),
                "--observations", str(ROOT / "samples" / "readings-v2.jsonl"),
                "--start", "0", "--end", "60", "--now", "60",
            ],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["result"]["recirculation"]["passed"])
        self.assertEqual(payload["result"]["recirculation"]["contract_kind"], "delayed_loop")
        self.assertEqual(payload["result"]["verification"]["status"], "pass")

    def test_algebraic_cli_fails_explicitly_with_error(self):
        source = load_json(ROOT / "samples" / "topology-recirc.json")
        source["version"] = 9
        for edge in source["edges"]:
            edge["delay_s"] = 0.0  # every cycle edge is now an algebraic loop
        with tempfile.TemporaryDirectory() as tmp:
            topology_path = Path(tmp) / "topology-algebraic.json"
            topology_path.write_text(json.dumps(source), encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [
                    sys.executable, "-m", "racktherm",
                    "--topology", str(topology_path),
                    "--layout", str(ROOT / "samples" / "layout-v2.json"),
                    "--observations", str(ROOT / "samples" / "readings-v2.jsonl"),
                    "--start", "0", "--end", "60", "--now", "60",
                ],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
            )
        self.assertEqual(proc.returncode, 2)
        error_payload = json.loads(proc.stderr)
        self.assertIn("algebraic", error_payload["error"])


if __name__ == "__main__":
    unittest.main()
