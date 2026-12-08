# RackTherm

RackTherm validates rack-temperature observations and airflow changes entirely offline. It ingests versioned sensor records, projects physical positions onto a directed airflow topology, estimates thermal accumulation under delayed observations, plans bounded fan changes across shared channels, applies them to a deterministic simulation state, and verifies the result with a separate forward model. It never sends a command to physical equipment.

When verification fails after actions were applied, the service closes the rollback loop: it builds a rollback plan from the actual receipt state that restores each applied action's original baseline (actions never applied are left untouched), executes that plan under the same version and shared-channel constraints as any other plan, and re-verifies the rolled-back state with the independent forward model. The resulting boundary receipt records the restored baselines, the untouched regions, the post-rollback channel demand, and the predicted temperature bounds.

## Reproducible run

The project has no runtime dependency outside Python 3.11+.

```bash
PYTHONPATH=src python -m racktherm \
  --topology samples/topology.json \
  --layout samples/layout-v2.json \
  --observations samples/readings-v2.jsonl \
  --start 0 --end 60 --now 60
```

The JSON result includes ingestion decisions, per-region estimates, a topology- and state-bound plan, an execution receipt, independent forward predictions, constraint results, and the final simulated state. `--fail-after N` creates a controlled offline partial execution so receipt and recovery behavior can be exercised; when verification fails, the result also carries the rollback plan, its execution receipt, and the post-rollback boundary receipt.

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, independent verification, and closed-loop rollback recovery.
