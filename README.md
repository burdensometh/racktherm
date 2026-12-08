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

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Deployment generations and target pinning

Every planned action pins the exact device it actuates: the fan identity plus its deployment generation at plan time. A fan replacement (`AirflowGraph.replace_fan`, `TopologySnapshot.with_fan_replacement`, or `RackThermService.replace_fan`) leaves the business region — its identity, rack span and thermal contract — untouched, and advances only the deployment generation. The consequences are deliberate:

- Renaming a location or updating a thermal contract yields a new topology version, but published plans still locate the same target: execution validates each action materially (pinned deployment, execution state, region bounds, shared channels) instead of comparing topology versions.
- After a replacement, unexecuted actions pinned to the previous device are rejected at execution or resume; they must be re-planned against the new deployment, which pins the new generation.
- Actions already applied stay attributed to the original device in their receipt, including on a partially applied plan that is later rejected. Verification and rollback follow that executed target and refuse to measure or modify the replacement device.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, independent verification, and deployment-generation semantics (rename resolution, replacement rejection, original-device attribution, target-bound rollback).
