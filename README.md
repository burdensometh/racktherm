# RackTherm

RackTherm validates rack-temperature observations and airflow changes entirely offline. It ingests versioned sensor records, projects physical positions onto a directed airflow topology, estimates thermal accumulation under delayed observations, plans bounded fan changes across shared channels, applies them to a deterministic simulation state, and verifies the result with a separate forward model. It never sends a command to physical equipment.

## Reproducible run

The project has no runtime dependency outside Python 3.11+.

```bash
PYTHONPATH=src python -m racktherm \
  --topology samples/topology.json \
  --layout samples/layout-v2.json \
  --observations samples/readings-v2.jsonl \
  --start 0 --end 60 --now 60
```

The JSON result includes ingestion decisions, per-region estimates, a topology- and state-bound plan, an execution receipt, independent forward predictions, constraint results, and the final simulated state. `--fail-after N` creates a controlled offline partial execution so receipt and recovery behavior can be exercised.

## Confidence-classified protection quotas

A failing sensor can leave the estimated temperature high while the estimate confidence collapses (missing/inferred channels, suspect readings, stale priors). The planner treats confidence as part of the protection contract and records, on every `Plan.protection` (`ProtectionAllocation`):

- `ProtectionClass` per region: `credible_hotspot`, `evidence_gap_hotspot`, `credible_normal`, `evidence_gap_normal` (hotspot means the slope-projected outlet is within `PlannerConfig.hotspot_margin_c` of the region's protected outlet limit; the confidence boundary is `PlannerConfig.low_confidence`).
- A `ProtectionQuota` per region with `floor_airflow` (non-negotiable), `requested_airflow` (heat/confidence-driven target before channel arbitration) and `reserved_airflow` (the committed allocation), plus the estimate revision and evidence reasons.
- A `ChannelReservation` per shared channel with weighted demand split by protection class (`demand_by_class`, `floor_demand_by_class`) and requested/baseline/floor/reserved totals.

Arbitration order keeps the guarantees explicit: trusted cool regions shed discretionary airflow first; evidence-gap regions may only surrender the *extra* protective steps above their current airflow — their floor is always at least the protection they already receive, so an evidence-poor zone can never be allocated less airflow than before. Credible-hotspot safety targets are not shed. If the non-negotiable floors still exceed a channel capacity, the plan is returned with `feasible=false` and structured `ShortageReason` records (`code=channel-protection-quota-overflow`) carrying the channel, required floor demand, capacity, shortfall, per-region class/confidence/revision/reasons and weights in `trace`.

`RackThermService.run_window` is the gated entrypoint: a shortage returns a `WindowRun` with `run_status="protection_shortage"`, the plan and its shortages, and `receipt=None`/`verification=None` — the failed plan is never handed to the executor. The executor's own feasibility validation remains as a second boundary for direct callers.

Confidence recovery is handled by the revision model: each estimation window archives its `Estimate` tuple by revision (`RackThermService.estimates_for_revision`), and every plan pins its exact basis (`RackThermService.explain_plan(plan_id)` returns a `PlanExplanation` with the original estimates, quotas, shortages and a readable narrative). New good observations in a later window produce a new revision and a new plan, while the old plan still explains and can be independently verified against the judgment it was made from.

The three-phase failure→recovery story is in `samples/scenario-sensor-failure.jsonl` (healthy window `0–60`; failed `a-high-in` BAD readings plus a gap in window `200–260`; recovered sensors in `260–320`). A runnable two-story demonstration (recovery/replay plus a traceable channel shortage and the executor gate) is:

```bash
PYTHONPATH=src python scripts/confidence_quota_demo.py          # human report
PYTHONPATH=src python scripts/confidence_quota_demo.py --json   # full trace
```

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification. `tests/test_confidence_quota.py` adds coverage for credible/evidence-gap hotspot classification, class-separated quota accounting, the evidence-gap no-less-protection floor under contention, traceable shortage reasons, the service executor gate, and revision archiving/old-plan explanation across the failure-to-recovery scenario.
