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

## Traceable calibration history

Each observation carries the calibration revision that was authoritative when it was recorded, and each sensor retains an immutable, append-only history of `(revision, offset)` entries rather than a single current offset:

- **Historical replay is explained by its own revision.** Replaying an old observation after the registry has moved on applies the offset recorded for that revision, never the current offset and never a silent zero. The v2 layout can seed this history through an optional per-sensor `calibration_history` array; repeated registry upserts extend the same history.
- **Unknown revisions block verification.** An observation referencing a revision the registry does not retain — older than every retained entry or newer than the current one — raises an explicit error at the projection boundary instead of being reinterpreted. The raw observation remains stored in the journal and readable; only its calibrated interpretation is refused until the missing revision is registered.
- **Live readings use the latest calibration.** New observations referencing the current revision resolve through the newest history entry exactly as before.
- **No double application on mixed streams.** A calibrated observation carries an internal `calibration_applied` marker (never serialized to the wire). Re-calibrating an already-calibrated value is an idempotent no-op, so a window mixing historical replay with live readings applies each offset exactly once. Every projected value records the `(revision, offset)` evidence it used.
- Registered revisions are immutable: re-registering an existing revision with a different offset is rejected, so a replay can never change meaning retroactively.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, traceable calibration history (per-revision offsets, unknown-revision blocking, immutable revisions and idempotent mixed replay), directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification.
