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

## Recoverable multi-step ramp

A destination plan can ask a region to move farther than the executor's single-step rate limit (`ExecutionConfig.max_step`, default `0.2`); the strict executor rejects such a plan with `action exceeds maximum step`, so a hot region could never reach its target level in one plan. The ramp subsystem turns that destination into a recoverable schedule:

```python
from racktherm.model import Action, Plan
from racktherm.execution import RampExecutor, RampConfig, RampStatus
from racktherm.policy import RampPlanner

# `target` is any Plan, e.g. AirflowPlanner.plan_destination(...) which
# computes the full safety endpoint without the one-step clamp.
ramp_plan = RampPlanner(snapshot, RampConfig(max_step=0.2)).decompose(target)
# Every RampStep moves one region by at most max_step; steps are ordered by
# round (synchronized waypoint layer) and then region id.

ramp = RampExecutor(snapshot, initial_airflow, RampConfig(max_step=0.2))
partial = ramp.start(target, now_s=61, fail_after=2)   # commit 2 steps, then pause
assert partial.status == RampStatus.PARTIAL
final = ramp.resume(partial.ramp_id, now_s=62)         # continue at the next ordinal
assert final.status == RampStatus.COMPLETED            # value "applied", == PlanStatus.APPLIED
replay = ramp.resume(partial.ramp_id, now_s=63)         # repeated resume: same receipt id,
assert replay.idempotent_replay                         # no completed step is re-applied
```

Safety and recovery contracts:

* **Rate limit per step** — decomposition, the ramp loop and the underlying executor all enforce `|after - before| <= max_step`.
* **Between-step rechecks** — before every commit the ramp re-validates the live topology version, region/fan identity and state waypoint, and recomputes every shared-channel demand for the post-step candidate against the *current* topology snapshot (capacity/weights may change between steps). A topology revision or capacity violation halts the ramp with `RampStatus.STOPPED` and a `channel-capacity:*` / `topology-changed:*` reason; the offending step is never applied. `RampExecutor.update_topology(snapshot)` swaps the live topology for these rechecks.
* **Interruption and resume** — `fail_after`/`fail_after_steps` bound committed steps per call; the run record keeps each committed step's plan and receipt, and resume skips committed ordinals. The same ramp identity replay returns the same deterministic `receipt_id` with `idempotent_replay=True`.
* **Thermal deterioration stop + rollback** — attach a `ThermalGuard` with a probe `(region_id, check_index, now_s, airflow) -> outlet_c` (built-in `SequenceTemperatureProbe`, `FixedTemperatureProbe`, `EstimateTemperatureProbe`, or the flexible `temperature_readings=` mapping/series/checks input). A hard `max_outlet_c - safety_margin_c` breach or a `max_rise_c` rise stops the ramp after the offending check and attaches a serializable rollback `Plan` covering all committed steps. `ramp.rollback(ramp_id, now_s=...)` reverses committed step receipts in reverse order through `SimulationExecutor.rollback`, restoring the ramp baseline; repeated rollback is idempotent.

The same surface is available on the service (`RackThermService.plan_destination`, `build_ramp`, `start_ramp`, `resume_ramp`, `rollback_ramp`, `run_ramp_window`) and on `SimulationExecutor` (`execute_ramp`/`start_ramp`/`run_ramp`, `resume_ramp`, `rollback_ramp`, `plan_ramp`), all sharing one execution state machine. The CLI supports `--ramp`, `--ramp-fail-after`, `--thermal-margin-c` and `--thermal-max-rise-c`. `tests/test_ramp.py` covers decomposition, the reject-vs-ramp contrast, partial/resume and duplicate-resume identity, topology/channel rechecks, thermal stop/rollback, facades, service wiring and JSON serialization.

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification. `tests/test_ramp.py` adds the multi-step ramp contract: rate-limited decomposition, between-step topology/channel rechecks, interruption/resume from the last committed step, idempotent repeated resume, thermal deterioration stop with rollback generation and reversal, and service/CLI wiring.
