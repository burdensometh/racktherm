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

## Durable plan/execution boundary and recovery

Plans are content-addressed (`plan-<hash>`), each applied partial action gets a stable `action-record-<hash>` identity, and every receipt is content-addressed (`receipt-<hash>`). The single owner of the association between these records is `racktherm.execution.ExecutionStore`:

- the default `ExecutionStore()` is an in-memory commit log, so the original service/executor calling convention is unchanged and writes nothing to disk;
- `FileExecutionStore.open(path)` (or `RackThermService(..., state_dir=path)` / the CLI `--state-dir`) appends each commit to `execution-events.jsonl` with flush+`fsync` and rebuilds all plan/action/receipt indexes on open. A torn final append from a killed process is truncated, not fatal.

The ownership split is explicit: the planner owns plan content and identity; `RackThermService` owns one submission (estimate → publish → execute/resume → verify); `SimulationExecutor` owns validation and the simulated airflow state and commits progress/receipts through the shared store; the store owns the commit log and the durable association. The service and executor never keep parallel plan/receipt dictionaries (`service.store is service.executor.store`).

Cross-process recovery uses the same identities. A partial run persists the published plan, the committed action records and the partial receipt; a fresh process opened on the same directory reconstructs airflow and state version from the log, and `resume` skips regions whose action record already exists — committed actions are never re-applied. Stale state-version plans and time-expired plans (`ExecutionConfig(plan_ttl_s=...)` / `RackThermService(..., plan_ttl_s=...)`) are still rejected, including the persisted terminal rejection after reopen; completed or rejected plans replay their original receipt id with `idempotent_replay=True`.

CLI recovery walkthrough (the first process is interrupted after one action; the second process continues):

```bash
PYTHONPATH=src python -m racktherm \
  --topology samples/topology.json --layout samples/layout-v2.json \
  --observations samples/readings-v2.jsonl \
  --start 0 --end 60 --now 60 --fail-after 1 \
  --state-dir var/racktherm
# -> result.plan.plan_id, result.receipt.status == "partial"

PYTHONPATH=src python -m racktherm \
  --topology samples/topology.json --layout samples/layout-v2.json \
  --list-plans --state-dir var/racktherm

PYTHONPATH=src python -m racktherm \
  --topology samples/topology.json --layout samples/layout-v2.json \
  --resume <plan_id> --now 62 --state-dir var/racktherm
# -> resume.status == "applied"; every plan region appears exactly once
```

Python entry points keep the old calls working and add the store options:

```python
service = RackThermService.from_documents(topology_doc, layout_doc, state_dir="var/racktherm")
service.ingest(records)
service.estimate(start_s=0, end_s=60)
plan = service.create_plan(now_s=60)
receipt = service.execute(plan.plan_id, now_s=61, fail_after=1)  # PARTIAL, durably committed
# ...process restart: build a new service on the same state_dir...
final = service2.resume(plan.plan_id, now_s=62)                 # no action is redone
```

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification. `tests/test_recovery.py` adds durable-store round-trips, in-process reopen after a partial submission, stale/expired rejection across reopen, rollback reconstruction, torn-journal recovery, and a real two-process CLI `--state-dir`/`--resume` flow.
