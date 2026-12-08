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

### Bounded late revision

Outlet readings sometimes arrive after their window has closed. Normal ingestion still rejects anything behind the closed watermark. Passing `--late-observations` (and optionally `--revision-lateness S`, the number of seconds behind the watermark that revision is allowed) routes a batch through the bounded revision path instead:

```bash
PYTHONPATH=src python -m racktherm \
  --topology samples/topology.json \
  --layout samples/layout-v2.json \
  --observations samples/readings-v2.jsonl \
  --start 0 --end 60 --now 60 \
  --late-observations late.jsonl --revision-lateness 60
```

Each accepted late reading reopens only the estimated window that contains it, plus the contiguous window chain after it so later estimates stay continuous. Windows before the affected one are left untouched. Every replayed window gets a strictly larger revision, and the outcome reports the reopened boundaries and the new estimator revision. A receipt already applied to the thermal prior is replayed exactly once when its window is revised, so the same execution receipt never changes heat state twice. Readings farther behind the watermark than the declared bound are still discarded and reported as such.

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, independent verification, and bounded late revision with monotonic estimate revisions and replay-safe receipt feedback.
