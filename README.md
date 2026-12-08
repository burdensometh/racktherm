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

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification.

## Recoverable layout migration

A topology revision can split or move thermal regions. Re-projecting the
historical sensor inventory directly would silently change which region a past
measurement point belongs to. The `racktherm.migration` package makes that
transition explicit and recoverable without modifying the normal single-
topology serving path.

The contract is:

1. **Freeze the old basis.** Preparation captures, for every enabled sensor,
   the exact region it projected to under the old topology together with its
   position and both topology/registry identities. This evidence is stored in
   a durable record and is never rewritten.
2. **Capture new region identities without guessing.** Each sensor is matched
   against the new region geometry. Exactly one containing region resolves it;
   zero regions (the point now sits in a gap) or several (the point lands on a
   split/overlap boundary) leave the sensor `pending`. Geometric lineage
   between old and new regions is recorded as reviewer evidence.
3. **Old projection stays readable during migration.** Observations with event
   time before the cutover are always served from the frozen basis, so
   historical points keep their historical ownership even while the migration
   is open.
4. **New observations switch after cutover.** Observations at or after the
   cutover use the new projection. Pending sensors are returned as explicit
   exclusions with a reason rather than being attached to a guessed region.
5. **Human decisions are bounded.** A multi-region ambiguity can be resolved to
   any region that contains the sensor; a sensor whose physical device moved
   is recorded as a relocation whose new position lands in exactly one region.
   Overrides outside the geometry are refused. Completion is blocked while any
   sensor remains pending.
6. **Idempotent and recoverable.** The migration id is derived from the two
   topology identities and the old registry identity, so preparing the same
   transition reopens the same record instead of performing a second
   migration. Records are written atomically; a fresh process can reopen the
   store and continue after an interruption.

A window that straddles the cutover would mix two region schemes and is
refused with an instruction to split it into old- and new-topology windows.

```bash
STORE=/tmp/racktherm-migration
COMMON="--store $STORE \
  --old-topology samples/migration/topology-v7-old.json \
  --new-topology samples/migration/topology-v8-new.json \
  --old-layout samples/migration/layout-old.json \
  --new-layout samples/migration/layout-new.json \
  --cutover 100 --prepared-at 90"

PYTHONPATH=src python -m racktherm.migration.cli $COMMON prepare     # analyse + persist
PYTHONPATH=src python -m racktherm.migration.cli $COMMON status      # inspect pending points
PYTHONPATH=src python -m racktherm.migration.cli $COMMON resolve  --sensor a-split-in --region rack-a-mid
PYTHONPATH=src python -m racktherm.migration.cli $COMMON relocate --sensor b-low-in --rack rack-b --u 14 --face front
PYTHONPATH=src python -m racktherm.migration.cli $COMMON complete    # only succeeds with no pending sensor
PYTHONPATH=src python -m racktherm.migration.cli $COMMON route --observations samples/migration/readings-migration.jsonl --start 0 --end 100
```

The same workflow is available in-process through
`racktherm.migration.MigrationWorkflow` and `MigrationStore`; the migration
state machine lives in `MigrationManager` and the dual-basis read path in
`ProjectionRouter`.
