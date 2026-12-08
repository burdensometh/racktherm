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

## Failure-driven targeted recovery

A single plan/execute/verify pass is only the first round.  The CLI runs the recovery loop by default (`--single-pass` restores the one-pass behavior).  After each independent verification, failed constraints are attributed to responsible objects in `racktherm.policy.recovery.attribute_failures`:

- `outlet-temperature` / `finite-response` belong to the named **region**; the repair raises only that region's fan by one discrete legal level.
- `channel-capacity:<id>` belongs to the **channel**; the targeted planner sheds one level from the minimum set of the channel's weighted members (coolest, highest-confidence first), never below a region minimum, and keeps every plan channel-feasible.
- `receipt-completeness` belongs to the **execution receipt**; a partial receipt is completed with `resume` instead of emitting new fan actions, and the missing regions are recorded.
- `executed-airflow` belongs to the named region and is treated as state/receipt reconciliation.

Repair rounds start from the executor's **latest** airflow and state version (`Plan.based_on_state_version`), so a round never replans from a stale baseline.  Regions absent from the attributions receive no action; safe regions are preserved unless a shared channel repair requires a member adjustment.  Each round records its phase, reason code, human-readable reason, motivations, plan/receipt/report and action signature in the `recovery.rounds` log.  The loop stops with `recovered` on a passing report, or `unresolved` with `max-repair-rounds-exhausted`, `no-legal-targeted-action`, `duplicate-plan-signature` or `repair-scope-infeasible` — an already-executed signature or a returning state cycle is never re-run.

Programmatic entrypoints:

```python
from racktherm import RackThermService
from racktherm.policy import RecoveryConfig

service = RackThermService.from_documents(topology_doc, layout_doc)
service.ingest(observations)
recovery = service.run_recovery(start_s=0, end_s=60, now_s=60,
                                recovery_config=RecoveryConfig(max_repair_rounds=4))
recovery.status          # RecoveryStatus.RECOVERED / UNRESOLVED
recovery.rounds          # one RecoveryRound per executed/terminal round
recovery.final_report    # last independent VerificationReport
```

`RackThermService.run_window(..., recovery_config=...)` runs the same loop and returns the final `WorkflowResult` with its `recovery` log attached; `run_window` without the config keeps the original four-field result shape.  The recovery core (`FailureAttribution`, `TargetedPlanner`, `RecoveryLoop`, `RecoveryResult`) is also usable directly with the planner/executor/verifier collaborators, and is re-exported from `racktherm.recovery`.

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification. `tests/test_recovery_loop.py` covers failure attribution to regions/channels/receipts, scope-limited targeted repairs that preserve safe regions, latest-state rebinding, receipt completion via resume, converging and exhausting recovery loops, per-round reason logging, duplicate-plan/state-cycle prevention, service integration and the CLI output.
