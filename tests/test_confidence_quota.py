"""Acceptance tests for confidence-classified protection quotas.

Covers the product contract from the feature request:

* a failed sensor can leave a high temperature estimate with collapsed
  confidence; the planner separates credible hotspots from evidence-gap
  hotspots and reserves quotas for each class;
* an evidence-gap zone never receives less protection than it currently has,
  even when shared-channel arbitration is tight;
* when shared channels cannot honor the reserved quotas the plan carries
  traceable shortage reasons and the service gate never hands the failed plan
  to the executor;
* new observations restore confidence and trigger a new revision, while the
  old plan remains archived and explainable against its original estimates.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from racktherm.api import RackThermService, load_json, load_jsonl
from racktherm.model import (
    Channel,
    Estimate,
    Observation,
    PlanStatus,
    Position,
    Quality,
    Region,
    Sensor,
    SensorKind,
    to_dict,
)
from racktherm.policy import AirflowPlanner, PlannerConfig
from racktherm.sensing import SensorRegistry
from racktherm.topology import AirflowEdge, AirflowGraph


ROOT = Path(__file__).resolve().parents[1]


def make_region(region_id: str, u0: float, u1: float, fan: str, *, max_outlet: float = 38.0) -> Region:
    return Region(region_id, "r1", u0, u1, 100000.0, 40.0, 28.0, max_outlet, 1800.0, fan, 0.2, 1.0)


def quota_graph(*, capacity: float = 1.6, weights: dict[str, float] | None = None):
    graph = AirflowGraph()
    graph.upsert_region(make_region("a", 0, 10, "fa"))
    graph.upsert_region(make_region("b", 10, 20, "fb"))
    graph.upsert_region(make_region("c", 20, 30, "fc"))
    graph.upsert_channel(Channel("shared", capacity, weights or {"a": 1.0, "b": 1.0, "c": 0.5}))
    graph.upsert_edge(AirflowEdge("a", "b", 0.25, 5, "shared"))
    graph.upsert_edge(AirflowEdge("b", "c", 0.20, 5, "shared"))
    return graph, graph.snapshot()


def quota_registry() -> SensorRegistry:
    return SensorRegistry([
        Sensor("ai", Position("r1", 2, "front"), SensorKind.INLET),
        Sensor("ao", Position("r1", 3, "rear"), SensorKind.OUTLET),
        Sensor("bi", Position("r1", 12, "front"), SensorKind.INLET),
        Sensor("bo", Position("r1", 13, "rear"), SensorKind.OUTLET),
        Sensor("ci", Position("r1", 22, "front"), SensorKind.INLET),
        Sensor("co", Position("r1", 23, "rear"), SensorKind.OUTLET),
    ])


def make_estimates(
    snapshot,
    outlets: tuple[float, float, float] = (40.0, 40.0, 40.0),
    confidences: tuple[float, float, float] = (0.9, 0.9, 0.9),
    *,
    revision: int = 1,
    reasons: dict[str, tuple[str, ...]] | None = None,
    slopes: tuple[float, float, float] = (0.01, 0.01, 0.01),
) -> tuple[Estimate, ...]:
    result = []
    for index, region_id in enumerate(("a", "b", "c")):
        outlet = outlets[index]
        result.append(Estimate(
            region_id, 0, 60, 25.0, outlet, (25.0 + outlet) / 2.0,
            slopes[index], confidences[index], 2, snapshot.version, revision,
            (reasons or {}).get(region_id, ()),
        ))
    return tuple(result)


def plan_with(
    snapshot,
    estimates,
    current: dict[str, float],
    *,
    config: PlannerConfig | None = None,
    now_s: float = 60.0,
):
    return AirflowPlanner(snapshot, config).plan(
        estimates, current, state_version=0, created_at_s=now_s
    )


class ProtectionClassificationTests(unittest.TestCase):
    def test_high_low_confidence_region_is_evidence_gap_hotspot(self):
        _, snapshot = quota_graph()
        estimates = make_estimates(
            snapshot, outlets=(42.0, 30.0, 30.0), confidences=(0.2, 0.9, 0.9)
        )
        plan = plan_with(snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4})
        classes = {q.region_id: q.protection_class for q in plan.protection.quotas}
        self.assertEqual(classes["a"], "evidence_gap_hotspot")
        self.assertEqual(classes["b"], "credible_normal")
        self.assertEqual(classes["c"], "credible_normal")
        quota_a = plan.protection.quota_for("a")
        self.assertTrue(quota_a.hotspot)
        self.assertAlmostEqual(quota_a.confidence, 0.2)
        self.assertEqual(quota_a.estimate_revision, 1)

    def test_two_hotspot_classes_keep_separate_channel_quota_buckets(self):
        _, snapshot = quota_graph(capacity=2.0)
        estimates = make_estimates(
            snapshot, outlets=(42.0, 42.0, 34.0), confidences=(0.2, 0.92, 0.9)
        )
        plan = plan_with(snapshot, estimates, {"a": 0.4, "b": 0.4, "c": 0.4})
        self.assertTrue(plan.feasible)
        classes = {q.region_id: q.protection_class for q in plan.protection.quotas}
        self.assertEqual(classes["a"], "evidence_gap_hotspot")
        self.assertEqual(classes["b"], "credible_hotspot")
        channel = plan.protection.channels[0]
        self.assertIn("evidence_gap_hotspot", channel.demand_by_class)
        self.assertIn("credible_hotspot", channel.demand_by_class)
        # Weighted class demands sum to the reserved channel demand.
        self.assertAlmostEqual(
            sum(channel.demand_by_class.values()), channel.reserved_demand, places=12
        )
        # The two class buckets are independently inspectable.
        gap_demand = plan.protection.reserved_demand_for_class("shared", "evidence_gap_hotspot")
        credible_demand = plan.protection.reserved_demand_for_class("shared", "credible_hotspot")
        quota_a = plan.protection.quota_for("a")
        quota_b = plan.protection.quota_for("b")
        self.assertAlmostEqual(gap_demand, quota_a.reserved_airflow * 1.0)
        self.assertAlmostEqual(credible_demand, quota_b.reserved_airflow * 1.0)

    def test_quota_trace_is_json_serializable_with_evidence(self):
        _, snapshot = quota_graph()
        estimates = make_estimates(
            snapshot,
            (42.0, 42.0, 42.0),
            (0.2, 0.9, 0.2),
            revision=4,
            reasons={"a": ("suspect-outlet", "missing-inlet"), "c": ("stale-prior",)},
        )
        plan = plan_with(snapshot, estimates, {"a": 0.6, "b": 0.6, "c": 0.6})
        encoded = json.dumps(to_dict(plan), ensure_ascii=False)
        self.assertIn("evidence_gap_hotspot", encoded)
        self.assertIn("suspect-outlet", encoded)
        self.assertIn("\"estimate_revision\": 4", encoded)


class EvidenceGapFloorTests(unittest.TestCase):
    def test_evidence_gap_zone_never_below_current_under_contention(self):
        cases = [
            (1.0, 0.8), (1.2, 0.8), (1.4, 0.6), (1.6, 0.6),
            (1.6, 0.4), (1.3, 0.4), (2.0, 0.8), (0.9, 0.2),
        ]
        for capacity, current_level in cases:
            with self.subTest(capacity=capacity, current=current_level):
                _, snapshot = quota_graph(capacity=capacity)
                estimates = make_estimates(
                    snapshot, (43.0, 43.0, 43.0), (0.18, 0.18, 0.18)
                )
                current = {"a": current_level, "b": current_level, "c": current_level}
                plan = plan_with(snapshot, estimates, current)
                for quota in plan.protection.quotas:
                    if quota.protection_class.startswith("evidence_gap"):
                        self.assertGreaterEqual(
                            quota.reserved_airflow,
                            quota.current_airflow - 1e-12,
                            f"gap region {quota.region_id} lost protection "
                            f"(cur={quota.current_airflow}, reserved={quota.reserved_airflow})",
                        )
                for action in plan.actions:
                    estimate = next(e for e in estimates if e.region_id == action.region_id)
                    if estimate.confidence < PlannerConfig().low_confidence:
                        self.assertGreaterEqual(
                            action.after, action.before - 1e-12,
                            f"action {action.region_id} reduces an evidence-gap zone",
                        )
                if plan.feasible:
                    for channel in plan.protection.channels:
                        self.assertLessEqual(channel.reserved_demand, channel.capacity + 1e-9)

    def test_gap_increment_can_be_shed_to_floor_but_not_below(self):
        # Capacity fits the current-protection floors (0.6*1+0.6*1+0.6*0.5=1.5)
        # but not the requested 0.8 targets (2.0).  The planner sheds the two
        # cheapest-to-restore increments and leaves c at its requested level.
        _, snapshot = quota_graph(capacity=1.6)
        estimates = make_estimates(snapshot, (42.0, 42.0, 42.0), (0.2, 0.2, 0.2))
        plan = plan_with(snapshot, estimates, {"a": 0.6, "b": 0.6, "c": 0.6})
        self.assertTrue(plan.feasible)
        reserved = {q.region_id: q.reserved_airflow for q in plan.protection.quotas}
        self.assertEqual(reserved, {"a": 0.6, "b": 0.6, "c": 0.8})
        self.assertEqual(
            {a.region_id: (a.before, a.after) for a in plan.actions},
            {"c": (0.6, 0.8)},
        )

    def test_all_gap_floors_overflow_produces_shortage_not_silent_cut(self):
        _, snapshot = quota_graph(capacity=1.2)
        estimates = make_estimates(snapshot, (43.0, 43.0, 43.0), (0.1, 0.1, 0.1))
        plan = plan_with(snapshot, estimates, {"a": 0.8, "b": 0.8, "c": 0.8})
        self.assertFalse(plan.feasible)
        self.assertEqual(len(plan.shortages), 1)
        shortage = plan.shortages[0]
        self.assertEqual(shortage.channel_id, "shared")
        self.assertGreater(shortage.shortfall, 0.0)
        # Every gap allocation stays at its current floor.
        for quota in plan.protection.quotas:
            self.assertAlmostEqual(quota.reserved_airflow, quota.current_airflow, places=12)


class ShortageTraceTests(unittest.TestCase):
    def _mixed_quota_shortage_plan(self):
        _, snapshot = quota_graph(capacity=1.6)
        estimates = make_estimates(
            snapshot, outlets=(42.0, 42.0, 42.0), confidences=(0.9, 0.9, 0.2)
        )
        # a,b are trusted hotspots whose one-step safety target is 0.8;
        # c is an evidence-gap hotspot whose inviolable floor is current 0.6.
        plan = plan_with(snapshot, estimates, {"a": 0.6, "b": 0.6, "c": 0.6})
        return snapshot, estimates, plan

    def test_shortage_reason_is_traceable_and_structured(self):
        _, estimates, plan = self._mixed_quota_shortage_plan()
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.violations, ("channel-capacity:shared",))
        shortages = plan.shortages
        self.assertEqual(len(shortages), 1)
        shortage = shortages[0]
        self.assertEqual(shortage.code, "channel-protection-quota-overflow")
        self.assertEqual(shortage.channel_id, "shared")
        self.assertEqual(shortage.region_ids, ("a", "b", "c"))
        # Contract floors: a=0.8, b=0.8 (credible safety quota), c=0.6 (gap floor),
        # weighted with 1.0, 1.0, 0.5 -> 1.9 against capacity 1.6.
        self.assertAlmostEqual(shortage.required_demand, 1.9, places=9)
        self.assertEqual(shortage.available_capacity, 1.6)
        self.assertAlmostEqual(shortage.shortfall, 0.3, places=9)
        self.assertIn("shared", shortage.detail)
        self.assertTrue(shortage.shortage_id.startswith("shortage-"))
        trace = shortage.trace
        self.assertEqual(trace["channel"]["capacity"], 1.6)
        self.assertEqual(trace["config"]["low_confidence"], 0.55)
        trace_by_region = {item["region_id"]: item for item in trace["regions"]}
        self.assertEqual(trace_by_region["c"]["protection_class"], "evidence_gap_hotspot")
        self.assertAlmostEqual(trace_by_region["c"]["confidence"], 0.2)
        self.assertEqual(trace_by_region["c"]["estimate_revision"], 1)
        self.assertAlmostEqual(trace_by_region["c"]["current_airflow"], 0.6)
        self.assertAlmostEqual(trace_by_region["c"]["floor_level"], 0.6)
        self.assertEqual(trace_by_region["a"]["protection_class"], "credible_hotspot")
        self.assertIn("demand", trace)
        self.assertIn("floor_demand_by_class", trace)
        # The whole reason is JSON-serializable for downstream audit/UI.
        json.dumps(to_dict(shortage), ensure_ascii=False)

    def test_shortage_plan_is_rejected_by_executor_boundary(self):
        from racktherm.execution import SimulationExecutor

        snapshot, _, plan = self._mixed_quota_shortage_plan()
        executor = SimulationExecutor(snapshot, {"a": 0.6, "b": 0.6, "c": 0.6})
        receipt = executor.execute(plan, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.REJECTED)
        self.assertIn("infeasible", receipt.rejected_reason)

    def test_service_gate_never_hands_shortage_plan_to_executor(self):
        snapshot = quota_graph()[1]
        service = RackThermService(
            snapshot, quota_registry(), initial_airflow={"a": 0.6, "b": 0.6, "c": 0.6}
        )
        estimates = make_estimates(
            snapshot, outlets=(42.0, 42.0, 42.0), confidences=(0.9, 0.9, 0.2)
        )

        def fake_estimate(*, start_s: float, end_s: float):
            service._last_estimates = estimates
            service._estimate_revisions[1] = estimates
            return estimates

        service.estimate = fake_estimate  # type: ignore[method-assign]
        run = service.run_window(start_s=0, end_s=60, now_s=60)

        self.assertEqual(run.run_status, "protection_shortage")
        self.assertIsNone(run.receipt)
        self.assertIsNone(run.verification)
        self.assertEqual(len(run.shortages), 1)
        # The plan was still archived for explanation, but nothing reached the
        # executor and no receipt/state transition exists.
        self.assertIn(run.plan.plan_id, service._plans)
        self.assertEqual(service.executor.state.version, 0)
        self.assertEqual(
            service.executor.state.copy_airflow(), {"a": 0.6, "b": 0.6, "c": 0.6}
        )
        self.assertEqual(service.executor.state.applied_plans, {})
        self.assertEqual(service._receipts, {})
        explanation = service.explain_plan(run.plan.plan_id)
        self.assertEqual(explanation.estimate_revision, 1)
        json.dumps(run.to_dict(), ensure_ascii=False)


class RecoveryAndRevisionTests(unittest.TestCase):
    """Three-phase sample scenario: healthy -> sensor failure -> recovery."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.topology = load_json(ROOT / "samples/topology.json")
        cls.layout = load_json(ROOT / "samples/layout-v2.json")
        cls.observations = load_jsonl(ROOT / "samples/scenario-sensor-failure.jsonl")

    def _service(self) -> RackThermService:
        return RackThermService.from_documents(
            self.topology,
            self.layout,
            planner_config=PlannerConfig(low_confidence=0.65, hotspot_margin_c=2.0),
            initial_airflow={
                "rack-a-low": 0.4,
                "rack-a-high": 0.5,
                "rack-b-low": 0.4,
            },
        )

    def test_all_scenario_records_are_accepted(self):
        service = self._service()
        outcomes = service.ingest(self.observations)
        self.assertEqual(len(outcomes), 36)
        self.assertTrue(all(item["accepted"] for item in outcomes),
                        [item["reason"] for item in outcomes if not item["accepted"]])

    def test_confidence_collapses_then_recovers_with_new_revisions(self):
        service = self._service()
        service.ingest(self.observations)

        first = service.run_window(start_s=0, end_s=60, now_s=60)
        failed = service.run_window(start_s=200, end_s=260, now_s=260)
        recovered = service.run_window(start_s=260, end_s=320, now_s=320)

        self.assertEqual(first.plan.estimate_revision, 1)
        self.assertEqual(failed.plan.estimate_revision, 2)
        self.assertEqual(recovered.plan.estimate_revision, 3)

        failed_a_high = next(e for e in failed.estimates if e.region_id == "rack-a-high")
        recovered_a_high = next(e for e in recovered.estimates if e.region_id == "rack-a-high")
        self.assertLess(failed_a_high.confidence, 0.65)
        self.assertGreaterEqual(recovered_a_high.confidence, 0.65)
        self.assertIn("inlet-inferred", failed_a_high.reasons)
        self.assertEqual(recovered_a_high.reasons, ())

        failed_classes = {q.region_id: q.protection_class for q in failed.plan.protection.quotas}
        self.assertEqual(failed_classes["rack-a-high"], "evidence_gap_hotspot")
        recovered_classes = {
            q.region_id: q.protection_class for q in recovered.plan.protection.quotas
        }
        self.assertNotEqual(recovered_classes["rack-a-high"], "evidence_gap_hotspot")

        # The failure-phase plan still honors the current-protection floor.
        gap_quota = failed.plan.protection.quota_for("rack-a-high")
        self.assertGreaterEqual(gap_quota.reserved_airflow, gap_quota.current_airflow - 1e-12)

    def test_old_plan_still_explains_original_judgment_after_recovery(self):
        service = self._service()
        service.ingest(self.observations)

        first = service.run_window(start_s=0, end_s=60, now_s=60)
        first_plan_id = first.plan.plan_id
        first_a_high_outlet = next(
            e.outlet_c for e in first.estimates if e.region_id == "rack-a-high"
        )
        service.run_window(start_s=200, end_s=260, now_s=260)
        recovered = service.run_window(start_s=260, end_s=320, now_s=320)

        # The live "last estimates" now belong to the recovered revision.
        self.assertEqual(
            {e.revision for e in service._last_estimates}, {recovered.plan.estimate_revision}
        )
        self.assertEqual({e.revision for e in service.estimates_for_revision(1)}, {1})
        self.assertEqual({e.revision for e in service.estimates_for_revision(2)}, {2})

        explanation = service.explain_plan(first_plan_id)
        self.assertEqual(explanation.estimate_revision, 1)
        self.assertIs(explanation.plan, service._plans[first_plan_id])
        basis_a_high = next(e for e in explanation.estimates if e.region_id == "rack-a-high")
        self.assertEqual(basis_a_high.revision, 1)
        self.assertAlmostEqual(basis_a_high.outlet_c, first_a_high_outlet)
        self.assertAlmostEqual(basis_a_high.confidence, 0.9, places=6)
        self.assertIn("cold-start", basis_a_high.reasons)
        narrative = "\n".join(explanation.narrative())
        self.assertIn(first_plan_id, narrative)
        self.assertIn("revision 1", narrative)
        # The explanation and the whole recovered run are JSON-serializable.
        json.dumps(explanation.to_dict(), ensure_ascii=False)
        json.dumps(recovered.to_dict(), ensure_ascii=False)

    def test_verification_of_old_plan_uses_its_original_estimate_basis(self):
        service = self._service()
        service.ingest(self.observations)
        first = service.run_window(start_s=0, end_s=60, now_s=60)
        service.run_window(start_s=200, end_s=260, now_s=260)
        service.run_window(start_s=260, end_s=320, now_s=320)

        report = service.verify(
            first.plan.plan_id, first.receipt.receipt_id, now_s=321.0
        )
        self.assertEqual(report.plan_id, first.plan.plan_id)
        # The forward model starts from the revision-1 outlet, not the newest.
        self.assertAlmostEqual(
            report.predicted_temperatures["rack-a-high"][0],
            next(e.outlet_c for e in first.estimates if e.region_id == "rack-a-high"),
            places=9,
        )
        self.assertTrue(
            any(c.constraint.startswith("channel-capacity") for c in report.constraints)
        )


class PlannerExecutorCompatibilityTests(unittest.TestCase):
    def test_feasible_quota_plan_executes_through_real_executor(self):
        from racktherm.execution import SimulationExecutor

        snapshot = quota_graph(capacity=1.6)[1]
        estimates = make_estimates(snapshot, (42.0, 42.0, 42.0), (0.2, 0.2, 0.2))
        current = {"a": 0.6, "b": 0.6, "c": 0.6}
        plan = plan_with(snapshot, estimates, current)
        self.assertTrue(plan.feasible)
        executor = SimulationExecutor(snapshot, current)
        receipt = executor.execute(plan, now_s=61)
        self.assertEqual(receipt.status, PlanStatus.APPLIED)
        self.assertEqual(
            executor.state.copy_airflow(), {"a": 0.6, "b": 0.6, "c": 0.8}
        )

class SensorFailureEvidenceTests(unittest.TestCase):
    def test_bad_observations_never_become_direct_projected_evidence(self):
        from racktherm.topology import ProjectionIndex

        _, snapshot = quota_graph()
        index = ProjectionIndex(snapshot, quota_registry())
        projected = index.project([
            Observation("ao", 1, 10.0, 10.0, 45.0, Quality.BAD),
            Observation("ao", 2, 50.0, 50.0, 46.0, Quality.BAD),
        ])
        self.assertEqual(projected, ())

    def test_shortage_result_is_deterministic(self):
        snapshot = quota_graph(capacity=1.6)[1]
        estimates = make_estimates(
            snapshot, outlets=(42.0, 42.0, 42.0), confidences=(0.9, 0.9, 0.2)
        )
        current = {"a": 0.6, "b": 0.6, "c": 0.6}
        p1 = plan_with(snapshot, estimates, current)
        p2 = plan_with(snapshot, estimates, current)
        self.assertEqual(p1.plan_id, p2.plan_id)
        self.assertEqual(
            [s.shortage_id for s in p1.shortages], [s.shortage_id for s in p2.shortages]
        )


if __name__ == "__main__":
    unittest.main()
