"""Independent verification of the directed recirculation contract.

This side deliberately uses algorithms that do **not** share the estimator's
Gauss-Seidel window relaxation or the topology analyzer's cycle enumeration:

1. :func:`tarjan_contract` re-derives the feedback structure with iterative-ish
   recursive Tarjan SCC on both the full graph and the zero-delay subgraph, then
   compares the exact direction set and ``(source, target, delay_s)`` contract
   against the :class:`~racktherm.topology.recirculation.RecirculationContract`
   the estimator consumed.
2. :class:`DelayLineForwardModel` advances the thermal ODE with RK4 while every
   positive-delay edge routes through a timestamped FIFO delay line
   (``source(t - delay)``); zero-delay edges mix from the current RK4 stage.
   This is a time-domain delay-buffer algorithm, distinct from the estimator's
   window-aggregate fixed point and from the baseline Euler verifier.
3. :func:`direct_window_solve` solves the same affine window contract with
   Gaussian elimination (direct method) and checks the estimator's iterative
   resolution converged to it.

A mismatch in direction, delay, classification, delay fidelity or solver
agreement becomes a normal :class:`ConstraintResult` so the existing
verification report status / rollback machinery applies unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Mapping, Sequence

from racktherm.model import ConstraintResult, Estimate, RackThermError
from racktherm.topology.graph import TopologySnapshot, incoming_edges
from racktherm.topology.recirculation import RecirculationContract, RecirculationKind

sys.setrecursionlimit(10000)

CONTRACT_ALGORITHM_ID = "racktherm-tarjan-scc-contract-v1"
SIMULATION_ALGORITHM_ID = "racktherm-delay-buffer-rk4-v1"
DIRECT_SOLVE_ALGORITHM_ID = "racktherm-gaussian-window-contract-v1"


@dataclass(frozen=True, slots=True)
class IndependentContract:
    """Contract re-derived by Tarjan SCC without using cycle enumeration."""

    kind: str
    cyclic_directions: tuple[tuple[str, str], ...]
    direction_delays: tuple[tuple[str, str, float], ...]
    algebraic_directions: tuple[tuple[str, str], ...]
    scc_member_counts: tuple[int, ...]
    algorithm: str = CONTRACT_ALGORITHM_ID


def _tarjan_scc(
    nodes: Sequence[str], adjacency: Mapping[str, list[str]]
) -> tuple[dict[str, int], tuple[tuple[str, ...], ...]]:
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[tuple[str, ...]] = []
    counter = 0

    def strong_connect(node: str) -> None:
        nonlocal counter
        index[node] = counter
        low[node] = counter
        counter += 1
        stack.append(node)
        on_stack.add(node)
        for target in adjacency.get(node, ()):
            if target not in index:
                strong_connect(target)
                low[node] = min(low[node], low[target])
            elif target in on_stack:
                low[node] = min(low[node], index[target])
        if low[node] == index[node]:
            members: list[str] = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                members.append(member)
                if member == node:
                    break
            components.append(tuple(sorted(members)))

    for node in sorted(nodes):
        if node not in index:
            strong_connect(node)
    component = {
        member: component_id
        for component_id, members in enumerate(components, start=1)
        for member in members
    }
    return component, tuple(components)


def tarjan_contract(snapshot: TopologySnapshot) -> IndependentContract:
    """Independently classify loops and extract the direction/delay contract."""
    nodes = tuple(sorted(snapshot.regions))
    full_adj: dict[str, list[str]] = {node: [] for node in nodes}
    zero_adj: dict[str, list[str]] = {node: [] for node in nodes}
    for edge in snapshot.edges:
        full_adj[edge.source].append(edge.target)
        if edge.delay_s == 0.0:
            zero_adj[edge.source].append(edge.target)
    for adjacency in (full_adj, zero_adj):
        for key in adjacency:
            adjacency[key] = sorted(set(adjacency[key]))

    full_component, full_components = _tarjan_scc(nodes, full_adj)
    zero_component, _zero_components = _tarjan_scc(nodes, zero_adj)

    cyclic_directions = tuple(
        sorted(
            (edge.source, edge.target)
            for edge in snapshot.edges
            if full_component[edge.source] == full_component[edge.target]
        )
    )
    cyclic_keys = set(cyclic_directions)
    direction_delays = tuple(
        sorted(
            (edge.source, edge.target, edge.delay_s)
            for edge in snapshot.edges
            if (edge.source, edge.target) in cyclic_keys
        )
    )
    algebraic_directions = tuple(
        sorted(
            (edge.source, edge.target)
            for edge in snapshot.edges
            if edge.delay_s == 0.0
            and zero_component[edge.source] == zero_component[edge.target]
        )
    )
    if algebraic_directions:
        kind = RecirculationKind.ALGEBRAIC.value
    elif cyclic_directions:
        kind = RecirculationKind.DELAYED.value
    else:
        kind = RecirculationKind.ACYCLIC.value
    return IndependentContract(
        kind=kind,
        cyclic_directions=cyclic_directions,
        direction_delays=direction_delays,
        algebraic_directions=algebraic_directions,
        scc_member_counts=tuple(sorted((len(members) for members in full_components), reverse=True)),
    )


class DelayLine:
    """Timestamped source-outlet history with linear interpolation lookup.

    The lookup ``at(t)`` returns the source value that a delayed edge must route
    at time ``t``; delayed edges query ``at(t - delay_s)``.  Queries before the
    first sample clamp to the seeded initial state, matching a cold start.
    """

    __slots__ = ("_times", "_values")

    def __init__(self, seed_time_s: float, seed_value_c: float) -> None:
        self._times = [float(seed_time_s)]
        self._values = [float(seed_value_c)]

    def push(self, time_s: float, value_c: float) -> None:
        if time_s < self._times[-1]:
            raise RackThermError("delay line samples must be pushed in non-decreasing time")
        self._times.append(float(time_s))
        self._values.append(float(value_c))

    def at(self, time_s: float) -> float:
        times = self._times
        values = self._values
        if time_s <= times[0]:
            return values[0]
        if time_s >= times[-1]:
            return values[-1]
        # Small histories: linear scan with interpolation.
        for index in range(len(times) - 1):
            t0, t1 = times[index], times[index + 1]
            if t0 <= time_s <= t1:
                if t1 == t0:
                    return values[index]
                fraction = (time_s - t0) / (t1 - t0)
                return values[index] + fraction * (values[index + 1] - values[index])
        return values[-1]


@dataclass(frozen=True, slots=True)
class DelayLineTrajectory:
    times_s: tuple[float, ...]
    temperatures_c: Mapping[str, tuple[float, ...]]
    step_s: float
    algorithm: str = SIMULATION_ALGORITHM_ID

    def all_finite(self) -> bool:
        return all(
            math.isfinite(value)
            for series in self.temperatures_c.values()
            for value in series
        )


class DelayLineForwardModel:
    """Independent RK4 lumped-thermal model with per-edge transport delays."""

    def __init__(
        self,
        snapshot: TopologySnapshot,
        *,
        step_s: float = 1.0,
        duration_s: float = 120.0,
        ambient_c: float = 22.0,
        airflow_cooling_w: float = 500.0,
    ) -> None:
        if step_s <= 0 or duration_s <= 0:
            raise RackThermError("delay-line model horizon and step must be positive")
        self.snapshot = snapshot
        self.step_s = float(step_s)
        self.duration_s = float(duration_s)
        self.ambient_c = float(ambient_c)
        self.airflow_cooling_w = float(airflow_cooling_w)
        self._incoming = incoming_edges(snapshot)
        self._regions = tuple(sorted(snapshot.regions))

    def run(
        self,
        initial_outlet_c: Mapping[str, float],
        airflow: Mapping[str, float],
    ) -> DelayLineTrajectory:
        if set(initial_outlet_c) != set(self.snapshot.regions):
            raise RackThermError("delay-line model requires an initial outlet per region")
        if set(airflow) != set(self.snapshot.regions):
            raise RackThermError("delay-line model requires airflow for every region")
        state = {r: float(initial_outlet_c[r]) for r in self._regions}
        lines = {r: DelayLine(0.0, state[r]) for r in self._regions}
        histories = {r: [state[r]] for r in self._regions}
        times = [0.0]
        steps = max(1, int(round(self.duration_s / self.step_s)))
        h = self.duration_s / steps

        def inlet_for(region_id: str, stage_state: Mapping[str, float], step_time: float) -> float:
            incoming = self._incoming[region_id]
            weight_sum = math.fsum(edge.mixing_weight for edge in incoming)
            inlet = max(0.0, 1.0 - weight_sum) * self.ambient_c
            for edge in incoming:
                if edge.delay_s > 0.0:
                    # Transport delay is sampled from the step-start history.
                    source_value = lines[edge.source].at(step_time - edge.delay_s)
                else:
                    source_value = stage_state[edge.source]
                inlet += edge.mixing_weight * source_value
            return inlet

        def derivative(
            stage_state: Mapping[str, float], step_time: float
        ) -> dict[str, float]:
            result: dict[str, float] = {}
            for region_id in self._regions:
                region = self.snapshot.regions[region_id]
                inlet = inlet_for(region_id, stage_state, step_time)
                current = stage_state[region_id]
                passive_loss = region.thermal_loss_w_per_c * (current - inlet)
                active_cooling = self.airflow_cooling_w * float(airflow[region_id])
                net_w = region.device_heat_w - passive_loss - active_cooling
                # ODE rate in C/s: power [W] / heat capacity [J/C].
                result[region_id] = net_w / region.heat_capacity_j_per_c
            return result

        for step in range(steps):
            t = step * h
            k1 = derivative(state, t)
            stage2 = {r: state[r] + 0.5 * h * k1[r] for r in self._regions}
            k2 = derivative(stage2, t)
            stage3 = {r: state[r] + 0.5 * h * k2[r] for r in self._regions}
            k3 = derivative(stage3, t)
            stage4 = {r: state[r] + h * k3[r] for r in self._regions}
            k4 = derivative(stage4, t)
            new_state = {
                r: state[r] + (h / 6.0) * (k1[r] + 2 * k2[r] + 2 * k3[r] + k4[r])
                for r in self._regions
            }
            next_time = t + h
            for region_id in self._regions:
                lines[region_id].push(next_time, new_state[region_id])
                histories[region_id].append(new_state[region_id])
            times.append(next_time)
            state = new_state

        return DelayLineTrajectory(
            times_s=tuple(times),
            temperatures_c={r: tuple(values) for r, values in histories.items()},
            step_s=h,
        )


def delay_fidelity_probe(snapshot: TopologySnapshot, *, samples: int = 200) -> float:
    """Replay a linear ramp through every delayed edge's buffer contract.

    A ramp source ``v(u) = u`` makes interpolation exact, so the routed value at
    query time ``T`` must equal ``T - delay_s`` to machine precision.  Returns
    the maximum timing/value error in seconds-equivalent degrees C.
    """
    max_error = 0.0
    for edge in snapshot.edges:
        if edge.delay_s <= 0.0:
            continue
        line = DelayLine(0.0, 0.0)
        for index in range(samples + 1):
            time_s = float(index)
            line.push(time_s, time_s)  # ramp: temperature equals time
        query_time = float(samples) - 1.0
        routed = line.at(query_time - edge.delay_s)
        expected = query_time - edge.delay_s
        max_error = max(max_error, abs(routed - expected))
    return max_error


def direct_window_solve(
    snapshot: TopologySnapshot, resolution: object, ambient_c: float = 22.0
) -> Mapping[str, float]:
    """Solve the estimator's affine window contract by Gaussian elimination.

    This is the verification-side independent solution of the SAME direction
    and delay contract; it does not iterate.  ``resolution`` is a
    :class:`~racktherm.estimation.recirculation.RecirculationResolution`
    (duck-typed to avoid an import cycle).
    """
    duration = resolution.window_end_s - resolution.window_start_s  # type: ignore[attr-defined]
    regions = tuple(sorted(snapshot.regions))
    free = tuple(
        r for r in regions if resolution.pin_outlet_c[r] is None  # type: ignore[attr-defined]
    )
    variable_index = {r: i for i, r in enumerate(free)}
    size = len(free)
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    incoming = incoming_edges(snapshot)

    for row_region in free:
        row = variable_index[row_region]
        pin_inlet = resolution.pin_inlet_c[row_region]  # type: ignore[attr-defined]
        delta = float(resolution.outlet_delta_c[row_region])  # type: ignore[attr-defined]
        if pin_inlet is not None:
            # Outlet follows the directly observed inlet: O = pin_in + delta.
            matrix[row][row] = 1.0
            rhs[row] = float(pin_inlet) + delta
            continue
        weight_sum = math.fsum(e.mixing_weight for e in incoming[row_region])
        ambient_term = max(0.0, 1.0 - weight_sum) * ambient_c
        rhs[row] = ambient_term + delta
        for edge in incoming[row_region]:
            fraction = min(max(edge.delay_s / duration, 0.0), 1.0)
            alpha = fraction
            beta = 1.0 - fraction
            history_value = float(resolution.history_outlet_c[edge.source])  # type: ignore[attr-defined]
            rhs[row] += edge.mixing_weight * alpha * history_value
            pinned_source = resolution.pin_outlet_c[edge.source]  # type: ignore[attr-defined]
            if pinned_source is not None:
                rhs[row] += edge.mixing_weight * beta * float(pinned_source)
            else:
                matrix[row][variable_index[edge.source]] -= edge.mixing_weight * beta
        matrix[row][row] += 1.0

    if size == 0:
        return {r: float(resolution.outlet_c[r]) for r in regions}  # type: ignore[attr-defined]

    # Gaussian elimination with partial pivoting.
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(matrix[r][col]))
        if abs(matrix[pivot][col]) < 1e-14:
            raise RackThermError("independent contract solve is singular")
        if pivot != col:
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        pivot_value = matrix[col][col]
        for row in range(col + 1, size):
            factor = matrix[row][col] / pivot_value
            if factor == 0.0:
                continue
            matrix[row][col] = 0.0
            for col_index in range(col + 1, size):
                matrix[row][col_index] -= factor * matrix[col][col_index]
            rhs[row] -= factor * rhs[col]
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        remainder = rhs[row] - sum(
            matrix[row][col] * solution[col] for col in range(row + 1, size)
        )
        solution[row] = remainder / matrix[row][row]
    return {region: solution[variable_index[region]] for region in free}


@dataclass(frozen=True, slots=True)
class RecirculationCrossCheck:
    """Result of the independent direction/delay contract re-verification."""

    passed: bool
    contract_kind: str
    independent_kind: str
    classification_match: bool
    direction_match: bool
    delay_match: bool
    delay_fidelity_max_error_s: float
    agreement_max_error_c: float | None
    constraints: tuple[ConstraintResult, ...]
    contract_algorithm: str
    simulation_algorithm: str
    detail: str


class RecirculationContractVerifier:
    """Cross-checks the estimator's recirculation contract with independent code."""

    def __init__(
        self,
        snapshot: TopologySnapshot,
        *,
        simulation_step_s: float = 1.0,
        simulation_duration_s: float = 120.0,
        ambient_c: float = 22.0,
        airflow_cooling_w: float = 500.0,
        agreement_tolerance_c: float = 1e-3,
    ) -> None:
        self.snapshot = snapshot
        self.independent = tarjan_contract(snapshot)
        self.model = DelayLineForwardModel(
            snapshot,
            step_s=simulation_step_s,
            duration_s=simulation_duration_s,
            ambient_c=ambient_c,
            airflow_cooling_w=airflow_cooling_w,
        )
        self.agreement_tolerance_c = agreement_tolerance_c

    def cross_check(
        self,
        estimates: Sequence[Estimate],
        *,
        expected_contract: RecirculationContract,
        resolution: object | None = None,
        airflow_after: Mapping[str, float] | None = None,
    ) -> RecirculationCrossCheck:
        constraints: list[ConstraintResult] = []
        expected_kind = expected_contract.kind.value

        classification_match = self.independent.kind == expected_kind
        constraints.append(
            ConstraintResult(
                constraint="recirculation-contract-classification",
                passed=classification_match,
                region_id=None,
                observed=self.independent.kind,
                limit=expected_kind,
                detail="Tarjan SCC re-classification of zero-delay vs delay-broken loops",
            )
        )

        expected_directions = set(expected_contract.cyclic_edge_keys)
        direction_match = set(self.independent.cyclic_directions) == expected_directions
        constraints.append(
            ConstraintResult(
                constraint="recirculation-direction-contract",
                passed=direction_match,
                region_id=None,
                observed=",".join(f"{s}->{t}" for s, t in self.independent.cyclic_directions),
                limit=",".join(
                    f"{s}->{t}"
                    for s, t in sorted(expected_directions)
                ),
                detail="independent SCC routing confirms every feedback edge direction source->target",
            )
        )

        expected_delays = set(expected_contract.direction_delay_contract())
        delay_match = set(self.independent.direction_delays) == expected_delays
        constraints.append(
            ConstraintResult(
                constraint="recirculation-delay-contract",
                passed=delay_match,
                region_id=None,
                observed=",".join(f"{s}->{t}:{d:g}s" for s, t, d in self.independent.direction_delays),
                limit=",".join(
                    f"{s}->{t}:{d:g}s" for s, t, d in sorted(expected_delays)
                ),
                detail="Tarjan-derived per-edge delays equal the estimator contract exactly",
            )
        )

        fidelity_error = delay_fidelity_probe(self.snapshot)
        fidelity_ok = fidelity_error <= 1e-9
        constraints.append(
            ConstraintResult(
                constraint="recirculation-delay-fidelity",
                passed=fidelity_ok,
                region_id=None,
                observed=fidelity_error,
                limit=1e-9,
                detail="ramp replay through timestamped delay lines shifts source history by exactly delay_s",
            )
        )

        trajectory_finite = True
        if airflow_after is not None and estimates:
            initial = {item.region_id: item.outlet_c for item in estimates}
            missing = set(self.snapshot.regions) - set(initial)
            if not missing and set(airflow_after) == set(self.snapshot.regions):
                trajectory = self.model.run(initial, airflow_after)
                trajectory_finite = trajectory.all_finite()
                constraints.append(
                    ConstraintResult(
                        constraint="recirculation-delay-response-finite",
                        passed=trajectory_finite,
                        region_id=None,
                        observed="finite" if trajectory_finite else "non-finite",
                        limit="finite",
                        detail=(
                            f"independent {SIMULATION_ALGORITHM_ID} delay-buffer RK4 "
                            f"horizon {self.model.duration_s:g}s step {self.model.step_s:g}s"
                        ),
                    )
                )

        agreement_error: float | None = None
        if resolution is not None:
            converged = bool(getattr(resolution, "converged", False))
            if not converged:
                constraints.append(
                    ConstraintResult(
                        constraint="recirculation-estimate-agreement",
                        passed=False,
                        region_id=None,
                        observed=str(getattr(resolution, "status", "unknown")),
                        limit="converged",
                        detail="estimator cyclic resolution did not converge",
                    )
                )
            else:
                direct = direct_window_solve(self.snapshot, resolution)
                agreement_error = max(
                    abs(direct[r] - float(resolution.outlet_c[r]))  # type: ignore[attr-defined]
                    for r in direct
                )
                constraints.append(
                    ConstraintResult(
                        constraint="recirculation-estimate-agreement",
                        passed=agreement_error <= self.agreement_tolerance_c,
                        region_id=None,
                        observed=agreement_error,
                        limit=self.agreement_tolerance_c,
                        detail=(
                            f"Gaussian-elimination {DIRECT_SOLVE_ALGORITHM_ID} vs estimator "
                            "Gauss-Seidel window means on the same direction/delay contract"
                        ),
                    )
                )

        passed = all(item.passed for item in constraints)
        detail = (
            f"contract {expected_kind}: direction/delay re-derived by {CONTRACT_ALGORITHM_ID} "
            f"and delay-buffer simulation {SIMULATION_ALGORITHM_ID}; "
            f"fidelity_error={fidelity_error:.2e}s"
            + (
                f"; solver agreement max error={agreement_error:.2e}C"
                if agreement_error is not None
                else ""
            )
        )
        return RecirculationCrossCheck(
            passed=passed,
            contract_kind=expected_kind,
            independent_kind=self.independent.kind,
            classification_match=classification_match,
            direction_match=direction_match,
            delay_match=delay_match,
            delay_fidelity_max_error_s=fidelity_error,
            agreement_max_error_c=agreement_error,
            constraints=tuple(constraints),
            contract_algorithm=CONTRACT_ALGORITHM_ID,
            simulation_algorithm=SIMULATION_ALGORITHM_ID,
            detail=detail,
        )


def cross_check_recirculation(
    snapshot: TopologySnapshot,
    estimates: Sequence[Estimate],
    *,
    expected_contract: RecirculationContract,
    resolution: object | None = None,
    airflow_after: Mapping[str, float] | None = None,
    **kwargs: object,
) -> RecirculationCrossCheck:
    """Convenience entrypoint for :class:`RecirculationContractVerifier`."""
    return RecirculationContractVerifier(snapshot, **kwargs).cross_check(  # type: ignore[arg-type]
        estimates,
        expected_contract=expected_contract,
        resolution=resolution,
        airflow_after=airflow_after,
    )


# Short alias for callers that think of this as the recirculation verifier.
RecirculationVerifier = RecirculationContractVerifier
