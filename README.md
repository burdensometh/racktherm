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

## Delayed directed recirculation

A directed airflow cycle is a physical recirculation loop only when it contains at least one edge with `delay_s > 0`: the delayed edge taps historical outlet state, so the loop is temporally broken and the zero-delay edge subgraph still has a topological evaluation order. A cycle made entirely of `delay_s = 0` edges is an algebraic loop with no history to advance from and is rejected with `AlgebraicLoopError` (the strict `AirflowGraph.topological_order()` primitive still rejects every cycle).

The estimator resolves delay-broken loops with a bounded Gauss-Seidel fixed point over window means. Each delayed edge blends the previous closed-window outlet (or the cold-start seed) over the delay-length fraction of the window with the current-window iterate for the remainder; positive-delay loops therefore advance from historical state, including across consecutive windows. A missing inlet whose backward inference closure crosses `d` cycle edges gets a multiplicative confidence decay `recirc_hop_decay ** d` (default `0.85 ** d`), recorded on `Estimate.recirculation` (`RecirculationTrace`) with the cycle depth, recirculation share and solver evidence. The solver stops on `recirc_tolerance_c` within `recirc_max_iterations` sweeps; exhaustion or a diverging/over-bound loop raises `RecirculationConvergenceError` — a long window converges or fails explicitly, never silently returns an arbitrary iterate.

The verification side re-checks the same direction and delay contract with separate algorithms: `RecirculationContractVerifier` re-derives the loop contract with recursive Tarjan SCC (vs. the topology analyzer's Kahn/Kosaraju plus canonical cycle enumeration), replays every delayed edge through timestamped delay lines in an RK4 thermal model (vs. the estimator's window relaxation and the baseline Euler verifier), and solves the same affine window contract by Gaussian elimination to confirm the iterative answer. The resulting `recirculation-contract-classification`, `recirculation-direction-contract`, `recirculation-delay-contract`, `recirculation-delay-fidelity`, `recirculation-delay-response-finite` and `recirculation-estimate-agreement` constraints join the verification report and can fail it (and trigger rollback) like any other constraint.

The three-region sample with a delayed `rack-b-low -> rack-a-low` feedback edge (cycle delays 10 + 15 + 8 s) runs the complete workflow:

```bash
PYTHONPATH=src python -m racktherm \
  --topology samples/topology-recirc.json \
  --layout samples/layout-v2.json \
  --observations samples/readings-v2.jsonl \
  --start 0 --end 60 --now 60
```

The JSON `result.recirculation` block carries the independent cross-check; a zero-delay-only cycle exits with code 2 and an `algebraic` error.

## Compatibility material

`samples/layout-v1.json` and `samples/readings-v1.jsonl` use the implemented v1 entrypoints: rack-unit positions, milli-Celsius temperatures, millisecond timestamps and legacy calibration field names. They are converted at the sensing boundary while their source version remains attached to each observation. They are representative old material, not hand-edited v2 files with a changed label.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The native suite covers old-format decoding, projection cache invalidation, event-time and duplicate semantics, directed heat propagation, shared-channel planning, exhaustive correctness comparison, stale-plan rejection, partial execution/resume, and independent verification. `tests/test_recirculation.py` adds the delayed-loop contract: algebraic-loop rejection, history advancement across windows, depth-proportional confidence decay, long-window convergence and explicit non-convergence failure, Tarjan/delay-buffer/Gaussian cross-algorithm agreement, contract-mutation detection, and CLI exit contracts.
