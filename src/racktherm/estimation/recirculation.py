"""Bounded iterative resolution of delay-broken directed recirculation.

Contract (see :mod:`racktherm.topology.recirculation`):

* zero-delay-only cycles are algebraic loops and are rejected by the topology
  analysis before this solver runs;
* a positive-delay edge is a history tap.  At window granularity the delayed
  source value is the window-average of the historical outlet (previous closed
  window, or the cold-start seed) over the delay-length fraction of the window
  and the current-window iterate over the remainder:

      H_e = alpha_e * P_source + beta_e * O_source,
      alpha_e = clamp(delay_s / window_duration_s, 0, 1), beta_e = 1 - alpha_e.

  For ``delay_s == 0`` this reduces to instantaneous same-window mixing; for
  ``delay_s >= window_duration_s`` the whole tap is historical.

The window mixing/thermal-delta equations are affine in the unknown outlet
means.  Gauss-Seidel sweeps advance the cyclic unknowns from the latest iterate
(each sweep is one more lap of the inferred loop).  A per-sweep delta tolerance
and an explicit iteration budget implement "converge or fail explicitly":
the solver never spins forever and never emits a plausible-looking answer for a
loop that cannot settle.

Confidence decay is structural rather than iteration-dependent: a region whose
inlet is missing and whose backward inference closure crosses ``depth``
cycle-member edges receives a multiplicative factor ``hop_decay ** depth``.
This keeps estimates deterministic for a fixed window and topology regardless
of the convergence tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from racktherm.model import RackThermError
from racktherm.topology.graph import TopologySnapshot, incoming_edges
from racktherm.topology.recirculation import (
    RecirculationContract,
    RecirculationKind,
    cyclic_dependency_depth,
)


class RecirculationConvergenceError(RackThermError):
    """Raised when a delayed loop cannot be resolved within the iteration budget."""


@dataclass(frozen=True, slots=True)
class RegionRecircTrace:
    region_id: str
    cyclic_depth: int
    cycle_count: int
    recirculation_share: float
    history_share: float
    confidence_factor: float
    used_direct_inlet: bool
    used_direct_outlet: bool


@dataclass(frozen=True, slots=True)
class RecirculationResolution:
    """Complete evidence for one window's cyclic inference."""

    converged: bool
    status: str
    stop_reason: str
    iterations: int
    max_delta_c: float
    residual_c: float
    cycle_gain: float
    window_start_s: float
    window_end_s: float
    inlet_c: Mapping[str, float]
    outlet_c: Mapping[str, float]
    history_outlet_c: Mapping[str, float]
    pin_inlet_c: Mapping[str, float | None]
    pin_outlet_c: Mapping[str, float | None]
    outlet_delta_c: Mapping[str, float]
    traces: Mapping[str, RegionRecircTrace]
    contract_signature: str

    def require_converged(self) -> None:
        if self.converged:
            return
        raise RecirculationConvergenceError(
            f"delayed recirculation did not converge ({self.status}: {self.stop_reason}); "
            f"iterations={self.iterations}, max_delta={self.max_delta_c:.3e} C, "
            f"residual={self.residual_c:.3e} C, cycle_gain={self.cycle_gain:.6f}; "
            "increase recirc_max_iterations/tolerance or reduce the loop's mixing gain"
        )


class DelayedRecirculationSolver:
    """Gauss-Seidel fixed-point solver for a delay-broken cyclic window."""

    def __init__(
        self,
        contract: RecirculationContract,
        snapshot: TopologySnapshot,
        *,
        max_iterations: int = 1000,
        tolerance_c: float = 1e-6,
        hop_decay: float = 0.85,
        max_temperature_c: float = 10000.0,
    ) -> None:
        if max_iterations < 1:
            raise RackThermError("recirc max_iterations must be positive")
        if not math.isfinite(tolerance_c) or tolerance_c <= 0:
            raise RackThermError("recirc tolerance must be positive and finite")
        if not 0.0 < hop_decay <= 1.0:
            raise RackThermError("recirc hop decay must lie in (0, 1]")
        if not math.isfinite(max_temperature_c) or max_temperature_c <= 0:
            raise RackThermError("recirc max temperature must be positive and finite")
        if contract.kind == RecirculationKind.ALGEBRAIC:
            contract.require_delay_resolvable()
        self.contract = contract
        self.snapshot = snapshot
        self.max_iterations = max_iterations
        self.tolerance_c = tolerance_c
        self.hop_decay = hop_decay
        self.max_temperature_c = max_temperature_c
        self._incoming = incoming_edges(snapshot)
        self._outgoing: dict[str, list[str]] = {region_id: [] for region_id in snapshot.regions}
        for edge in snapshot.edges:
            self._outgoing[edge.source].append(edge.target)
        self._regions = tuple(sorted(snapshot.regions))

    def solve(
        self,
        *,
        window_start_s: float,
        window_end_s: float,
        ambient_c: float,
        direct_inlet_c: Mapping[str, float | None],
        direct_outlet_c: Mapping[str, float | None],
        outlet_delta_c: Mapping[str, float],
        history_outlet_c: Mapping[str, float],
    ) -> RecirculationResolution:
        duration = window_end_s - window_start_s
        if duration <= 0:
            raise RackThermError("recirculation window must have positive duration")

        # Per-edge window delay blend coefficients.
        alpha: dict[tuple[str, str], float] = {}
        beta: dict[tuple[str, str], float] = {}
        effective_gain: dict[tuple[str, str], float] = {}
        for edge in self.snapshot.edges:
            fraction = min(max(edge.delay_s / duration, 0.0), 1.0)
            alpha[(edge.source, edge.target)] = fraction
            beta[(edge.source, edge.target)] = 1.0 - fraction
            effective_gain[(edge.source, edge.target)] = (
                edge.mixing_weight * (1.0 - fraction)
            )

        incoming_weight = {
            region_id: math.fsum(edge.mixing_weight for edge in self._incoming[region_id])
            for region_id in self._regions
        }
        ambient_term = {
            region_id: max(0.0, 1.0 - incoming_weight[region_id]) * ambient_c
            for region_id in self._regions
        }

        # Structural cyclic depth and per-cycle count feeding each region.
        depths = {
            region_id: cyclic_dependency_depth(region_id, self.snapshot, self.contract)
            for region_id in self._regions
        }
        cycle_count = {region_id: 0 for region_id in self._regions}
        for cycle in self.contract.cycles:
            members = set(cycle.nodes)
            for region_id in self._regions:
                if region_id in members or self._reaches_cycle(region_id, members):
                    cycle_count[region_id] += 1

        pin_in = {r: direct_inlet_c.get(r) for r in self._regions}
        pin_out = {r: direct_outlet_c.get(r) for r in self._regions}
        delta = {r: float(outlet_delta_c.get(r, 0.0)) for r in self._regions}
        history = {r: float(history_outlet_c[r]) for r in self._regions}

        outlet = {
            r: (pin_out[r] if pin_out[r] is not None else history[r])
            for r in self._regions
        }

        def mix_inlet(region_id: str, current_outlet: Mapping[str, float]) -> float:
            value = ambient_term[region_id]
            for edge in self._incoming[region_id]:
                key = (edge.source, edge.target)
                source_value = (
                    alpha[key] * history[edge.source]
                    + beta[key] * current_outlet[edge.source]
                )
                value += edge.mixing_weight * source_value
            return value

        inlet = {
            r: (pin_in[r] if pin_in[r] is not None else mix_inlet(r, outlet))
            for r in self._regions
        }

        # Contraction ceiling: strongest simple cycle of current-window
        # coefficients.  Every delay-broken cycle has at least one edge with
        # beta < 1, so this is strictly below 1 for the supported contract.
        cycle_gain = 0.0
        for cycle in self.contract.cycles:
            gain = 1.0
            for pair in cycle.edges:
                gain *= effective_gain[pair]
            cycle_gain = max(cycle_gain, gain)

        max_delta = math.inf
        residual = math.inf
        iterations = 0
        status = "iteration-cap"
        stop_reason = f"budget of {self.max_iterations} sweeps exhausted"
        converged = False

        for iteration in range(1, self.max_iterations + 1):
            iterations = iteration
            max_delta = 0.0
            for region_id in self._regions:
                calculated_inlet = mix_inlet(region_id, outlet)
                if pin_in[region_id] is not None:
                    inlet[region_id] = pin_in[region_id]
                else:
                    inlet[region_id] = calculated_inlet
                if pin_out[region_id] is not None:
                    new_outlet = pin_out[region_id]
                else:
                    new_outlet = inlet[region_id] + delta[region_id]
                if not math.isfinite(new_outlet):
                    status = "diverged"
                    stop_reason = f"non-finite outlet at iteration {iteration}"
                    break
                max_delta = max(max_delta, abs(new_outlet - outlet[region_id]))
                outlet[region_id] = new_outlet
            if status == "diverged":
                break
            if any(abs(value) > self.max_temperature_c for value in outlet.values()):
                status = "diverged"
                stop_reason = (
                    f"outlet exceeded sanity bound {self.max_temperature_c:.0f} C "
                    f"at iteration {iteration}; loop gain {cycle_gain:.6f} is too weak "
                    "for a stable window solution"
                )
                break
            if max_delta < self.tolerance_c:
                # Fixed-point residual of the mixing map at the final sweep.
                residual = 0.0
                for region_id in self._regions:
                    expected_inlet = mix_inlet(region_id, outlet)
                    if pin_in[region_id] is None:
                        residual = max(residual, abs(inlet[region_id] - expected_inlet))
                    if pin_out[region_id] is None:
                        residual = max(
                            residual,
                            abs(outlet[region_id] - (inlet[region_id] + delta[region_id])),
                        )
                converged = True
                status = "converged"
                stop_reason = f"max outlet sweep delta {max_delta:.3e} C < tolerance"
                break
        else:
            # Budget exhausted: report the final residual for the evidence record.
            residual = 0.0
            for region_id in self._regions:
                expected_inlet = mix_inlet(region_id, outlet)
                if pin_in[region_id] is None:
                    residual = max(residual, abs(inlet[region_id] - expected_inlet))
                if pin_out[region_id] is None:
                    residual = max(
                        residual,
                        abs(outlet[region_id] - (inlet[region_id] + delta[region_id])),
                    )

        traces: dict[str, RegionRecircTrace] = {}
        for region_id in self._regions:
            mixing_flux = 0.0
            cyclic_flux = 0.0
            history_flux = 0.0
            for edge in self._incoming[region_id]:
                key = (edge.source, edge.target)
                historical_part = alpha[key] * history[edge.source]
                current_part = beta[key] * outlet[edge.source]
                flux = edge.mixing_weight * (historical_part + current_part)
                mixing_flux += flux
                history_flux += edge.mixing_weight * historical_part
                if key in self.contract.cyclic_edge_keys:
                    cyclic_flux += flux
            share = cyclic_flux / mixing_flux if mixing_flux > 1e-12 else 0.0
            history_share = (
                history_flux / mixing_flux if mixing_flux > 1e-12 else 0.0
            )
            depth = depths[region_id]
            inferred_inlet = pin_in[region_id] is None
            factor = (self.hop_decay ** depth) if inferred_inlet and depth > 0 else 1.0
            traces[region_id] = RegionRecircTrace(
                region_id=region_id,
                cyclic_depth=depth,
                cycle_count=cycle_count[region_id],
                recirculation_share=min(1.0, max(0.0, share)),
                history_share=min(1.0, max(0.0, history_share)),
                confidence_factor=factor,
                used_direct_inlet=pin_in[region_id] is not None,
                used_direct_outlet=pin_out[region_id] is not None,
            )

        return RecirculationResolution(
            converged=converged,
            status=status,
            stop_reason=stop_reason,
            iterations=iterations,
            max_delta_c=max_delta if math.isfinite(max_delta) else math.inf,
            residual_c=residual,
            cycle_gain=cycle_gain,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
            inlet_c=dict(inlet),
            outlet_c=dict(outlet),
            history_outlet_c=history,
            pin_inlet_c=pin_in,
            pin_outlet_c=pin_out,
            outlet_delta_c=delta,
            traces=traces,
            contract_signature=self.contract.signature,
        )

    def _reaches_cycle(self, region_id: str, cycle_members: set[str]) -> bool:
        """True if ``region_id`` can flow (forward edges) into a cycle member."""
        if region_id in cycle_members:
            return True
        stack = [region_id]
        seen = {region_id}
        while stack:
            current = stack.pop()
            for target in self._outgoing.get(current, ()):
                if target in cycle_members:
                    return True
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        return False
