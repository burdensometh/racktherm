"""Directed recirculation contracts: cycle classification and delay accounting.

A directed cycle is a physical recirculation loop when it contains at least one
edge with a positive transport delay.  That delayed edge taps *historical*
state, so the cycle is temporally broken: at any single instant the remaining
zero-delay dependencies form a DAG and can be evaluated in topological order.

A cycle made entirely of zero-delay edges is an algebraic loop with no history
to break the circular dependency.  Such loops are rejected by every consumer
(estimator and verification cross-check alike); they are never silently
iterated into a physical contract.

The analysis here is intentionally pure over ``TopologySnapshot`` and is the
single contract artifact shared by the estimator and the independent
verification side.  The verifier re-derives the same contract with a different
algorithm (Tarjan SCC, see ``racktherm.verification.recirculation``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from typing import Iterable, Mapping

from racktherm.model import RackThermError, canonical_json

from .graph import AirflowEdge, TopologySnapshot


class RecirculationKind(str, Enum):
    """Classification of a topology's directed feedback structure."""

    ACYCLIC = "acyclic"
    DELAYED = "delayed_loop"
    ALGEBRAIC = "algebraic_loop"


class AlgebraicLoopError(RackThermError):
    """Raised when a topology contains a zero-delay-only directed cycle.

    Zero-delay cycles are algebraic equations with no historical state to
    advance from; the product deliberately refuses them instead of picking an
    arbitrary iteration order.
    """


class RecirculationError(RackThermError):
    """Base class for delayed-recirculation contract and solve failures."""


@dataclass(frozen=True, slots=True)
class DirectedCycle:
    """One simple directed cycle in the airflow graph."""

    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    delays_s: tuple[float, ...]
    mixing_weights: tuple[float, ...]

    @property
    def total_delay_s(self) -> float:
        return sum(self.delays_s)

    @property
    def loop_gain(self) -> float:
        """Product of mixing weights around the loop (contraction ceiling)."""
        result = 1.0
        for weight in self.mixing_weights:
            result *= weight
        return result

    @property
    def algebraic(self) -> bool:
        """True iff every edge on the cycle has zero transport delay."""
        return all(delay == 0.0 for delay in self.delays_s)

    def path(self) -> str:
        return " -> ".join((*self.nodes, self.nodes[0]))

    def contract_tuple(self) -> tuple[tuple[str, str, float], ...]:
        return tuple(
            (source, target, delay)
            for (source, target), delay in zip(self.edges, self.delays_s)
        )


@dataclass(frozen=True, slots=True)
class RecirculationContract:
    """The direction/delay contract of a topology's feedback structure.

    ``instant_order`` is a topological order of the zero-delay edge subgraph:
    evaluating regions in this order at one time step resolves every
    instantaneous mixing dependency, while positive-delay edges are read from
    history buffers.
    """

    kind: str
    cycles: tuple[DirectedCycle, ...]
    algebraic_cycles: tuple[DirectedCycle, ...]
    delayed_cycles: tuple[DirectedCycle, ...]
    instant_order: tuple[str, ...]
    zero_delay_acyclic: bool
    cyclic_edges: tuple[AirflowEdge, ...]
    delayed_edges: tuple[AirflowEdge, ...]
    zero_delay_edges: tuple[AirflowEdge, ...]
    cyclic_edge_keys: frozenset[tuple[str, str]]
    min_delay_s: float
    max_delay_s: float
    cycle_enumeration_truncated: bool
    signature: str

    @property
    def has_loops(self) -> bool:
        return self.kind != RecirculationKind.ACYCLIC

    def direction_delay_contract(self) -> tuple[tuple[str, str, float], ...]:
        """Canonical sorted ``(source, target, delay_s)`` contract."""
        return tuple(
            sorted((edge.source, edge.target, edge.delay_s) for edge in self.cyclic_edges)
        )

    def require_delay_resolvable(self) -> None:
        """Raise :class:`AlgebraicLoopError` for an all-zero-delay loop."""
        if self.kind == RecirculationKind.ALGEBRAIC:
            example = self.algebraic_cycles[0] if self.algebraic_cycles else None
            path = example.path() if example is not None else "unknown"
            raise AlgebraicLoopError(
                "topology contains a zero-delay algebraic recirculation loop "
                f"({path}); every edge in such a cycle has delay_s=0 so there is "
                "no historical state to advance from. Add a positive delay to at "
                "least one cycle edge or remove the feedback edge."
            )

    def describe(self) -> str:
        if self.kind == RecirculationKind.ACYCLIC:
            return "acyclic topology"
        if self.kind == RecirculationKind.ALGEBRAIC:
            paths = "; ".join(cycle.path() for cycle in self.algebraic_cycles[:3])
            return f"algebraic zero-delay loop(s): {paths}"
        paths = "; ".join(cycle.path() for cycle in self.delayed_cycles[:3])
        return f"delay-broken recirculation loop(s): {paths}"


def _sorted_adjacency(
    nodes: Iterable[str], edges: Iterable[AirflowEdge], *, delay_filter: str | None = None
) -> dict[str, list[str]]:
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    for edge in edges:
        if delay_filter == "zero" and edge.delay_s != 0.0:
            continue
        if delay_filter == "positive" and edge.delay_s <= 0.0:
            continue
        adjacency[edge.source].append(edge.target)
    return {node: sorted(targets) for node, targets in adjacency.items()}


def _kosaraju_scc(
    nodes: tuple[str, ...], adjacency: Mapping[str, list[str]]
) -> tuple[dict[str, int], tuple[tuple[str, ...], ...]]:
    """Iterative Kosaraju SCCs; deterministic with sorted adjacency."""
    seen: set[str] = set()
    finish_order: list[str] = []
    for start in nodes:
        if start in seen:
            continue
        seen.add(start)
        stack: list[tuple[str, int]] = [(start, 0)]
        while stack:
            node, next_index = stack[-1]
            neighbors = adjacency.get(node, ())
            if next_index < len(neighbors):
                nxt = neighbors[next_index]
                stack[-1] = (node, next_index + 1)
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append((nxt, 0))
            else:
                finish_order.append(node)
                stack.pop()
    reverse: dict[str, list[str]] = {node: [] for node in nodes}
    for source, targets in adjacency.items():
        for target in targets:
            reverse[target].append(source)
    component: dict[str, int] = {}
    components: list[tuple[str, ...]] = []
    for start in reversed(finish_order):
        if start in component:
            continue
        component_id = len(components) + 1
        members: list[str] = []
        stack = [start]
        component[start] = component_id
        while stack:
            node = stack.pop()
            members.append(node)
            for predecessor in reverse.get(node, ()):
                if predecessor not in component:
                    component[predecessor] = component_id
                    stack.append(predecessor)
        components.append(tuple(sorted(members)))
    return component, tuple(components)


def enumerate_directed_cycles(
    snapshot: TopologySnapshot,
    *,
    zero_delay_only: bool = False,
    max_cycles: int = 512,
) -> tuple[tuple[DirectedCycle, ...], bool]:
    """Enumerate simple directed cycles deterministically.

    Each cycle is reported once, rotated to start at its lexicographically
    smallest region id.  Enumeration is capped for adversarial dense graphs;
    classification itself uses linear SCC/Kahn analysis and never depends on
    the cap.  Returns ``(cycles, truncated)``.
    """
    nodes = tuple(sorted(snapshot.regions))
    edge_map: dict[tuple[str, str], AirflowEdge] = {
        (edge.source, edge.target): edge for edge in snapshot.edges
    }
    filtered = tuple(
        edge
        for edge in snapshot.edges
        if not zero_delay_only or edge.delay_s == 0.0
    )
    adjacency = _sorted_adjacency(nodes, filtered)
    index = {node: position for position, node in enumerate(nodes)}
    cycles: list[DirectedCycle] = []
    truncated = False

    for start in nodes:
        start_index = index[start]
        path: list[str] = [start]
        on_path = {start}

        def emit_closing(current: str) -> None:
            nonlocal truncated
            if len(cycles) >= max_cycles:
                truncated = True
                return
            edge_pairs = tuple(
                (path[i], path[i + 1]) for i in range(len(path) - 1)
            ) + ((current, start),)
            delays: list[float] = []
            weights: list[float] = []
            for pair in edge_pairs:
                edge = edge_map[pair]
                delays.append(edge.delay_s)
                weights.append(edge.mixing_weight)
            cycles.append(
                DirectedCycle(
                    nodes=tuple(path),
                    edges=edge_pairs,
                    delays_s=tuple(delays),
                    mixing_weights=tuple(weights),
                )
            )

        def walk(node: str) -> None:
            nonlocal truncated
            for target in adjacency.get(node, ()):
                if truncated:
                    return
                if target == start and len(path) >= 2:
                    emit_closing(node)
                    continue
                target_index = index[target]
                if target_index < start_index or target in on_path:
                    continue
                path.append(target)
                on_path.add(target)
                walk(target)
                on_path.remove(target)
                path.pop()

        walk(start)
    return tuple(cycles), truncated


def _zero_delay_order(
    nodes: tuple[str, ...], zero_edges: tuple[AirflowEdge, ...]
) -> tuple[tuple[str, ...], bool]:
    """Kahn order of the zero-delay subgraph; ``(order, acyclic)``."""
    indegree = {node: 0 for node in nodes}
    outgoing: dict[str, list[str]] = {node: [] for node in nodes}
    for edge in zero_edges:
        indegree[edge.target] += 1
        outgoing[edge.source].append(edge.target)
    ready = sorted(node for node, count in indegree.items() if count == 0)
    order: list[str] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for target in sorted(outgoing[node]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort()
    return tuple(order), len(order) == len(nodes)


def analyze_recirculation(
    snapshot: TopologySnapshot, *, max_cycles: int = 512
) -> RecirculationContract:
    """Classify all feedback loops and build the shared delay contract.

    Classification is linear-time (Kahn on the zero-delay subgraph plus Kosaraju
    SCCs on the full graph); cycle enumeration supplies the human/evidence
    payload and is budget-capped.
    """
    nodes = tuple(sorted(snapshot.regions))
    zero_edges = tuple(edge for edge in snapshot.edges if edge.delay_s == 0.0)
    positive_edges = tuple(edge for edge in snapshot.edges if edge.delay_s > 0.0)

    instant_order, zero_acyclic = _zero_delay_order(nodes, zero_edges)

    full_adjacency = _sorted_adjacency(nodes, snapshot.edges)
    component, _components = _kosaraju_scc(nodes, full_adjacency)
    cyclic_edge_keys = frozenset(
        (edge.source, edge.target)
        for edge in snapshot.edges
        if component[edge.source] == component[edge.target]
    )
    cyclic_edges = tuple(
        edge for edge in snapshot.edges if (edge.source, edge.target) in cyclic_edge_keys
    )

    all_cycles, full_truncated = enumerate_directed_cycles(
        snapshot, zero_delay_only=False, max_cycles=max_cycles
    )
    zero_cycles, zero_truncated = enumerate_directed_cycles(
        snapshot, zero_delay_only=True, max_cycles=max_cycles
    )
    algebraic_cycles = tuple(cycle for cycle in zero_cycles if cycle.algebraic)
    delayed_cycles = tuple(cycle for cycle in all_cycles if not cycle.algebraic)
    truncated = full_truncated or zero_truncated

    if not zero_acyclic or algebraic_cycles:
        kind = RecirculationKind.ALGEBRAIC
    elif cyclic_edge_keys or all_cycles:
        kind = RecirculationKind.DELAYED
    else:
        kind = RecirculationKind.ACYCLIC

    delays = [edge.delay_s for edge in snapshot.edges]
    body = {
        "kind": kind,
        "direction_delay": sorted(
            (edge.source, edge.target, edge.delay_s) for edge in snapshot.edges
        ),
        "cyclic_edges": sorted(
            (edge.source, edge.target, edge.delay_s) for edge in cyclic_edges
        ),
        "regions": list(nodes),
    }
    signature = "recirc-" + sha256(canonical_json(body).encode("utf-8")).hexdigest()[:20]
    return RecirculationContract(
        kind=kind,
        cycles=all_cycles,
        algebraic_cycles=algebraic_cycles,
        delayed_cycles=delayed_cycles,
        instant_order=instant_order if zero_acyclic else (),
        zero_delay_acyclic=zero_acyclic,
        cyclic_edges=tuple(sorted(cyclic_edges, key=lambda e: (e.source, e.target))),
        delayed_edges=tuple(sorted(positive_edges, key=lambda e: (e.source, e.target))),
        zero_delay_edges=tuple(sorted(zero_edges, key=lambda e: (e.source, e.target))),
        cyclic_edge_keys=cyclic_edge_keys,
        min_delay_s=min(delays) if delays else 0.0,
        max_delay_s=max(delays) if delays else 0.0,
        cycle_enumeration_truncated=truncated,
        signature=signature,
    )


def cyclic_dependency_depth(
    region_id: str, snapshot: TopologySnapshot, contract: RecirculationContract
) -> int:
    """Count cycle-member edges in the backward inference closure of a region.

    Starting at ``region_id`` and following incoming edges backwards (target ->
    source), every feedback-cycle edge traversed contributes one hop.  This is
    the structural "cyclic inference depth" used for confidence decay; it is
    independent of solver iteration count and observation arrival.
    """
    reverse: dict[str, list[AirflowEdge]] = {node: [] for node in snapshot.regions}
    for edge in snapshot.edges:
        reverse[edge.target].append(edge)
    seen_nodes: set[str] = {region_id}
    stack = [region_id]
    depth = 0
    while stack:
        current = stack.pop()
        for edge in reverse.get(current, ()):
            if (edge.source, edge.target) in contract.cyclic_edge_keys:
                depth += 1
            if edge.source not in seen_nodes:
                seen_nodes.add(edge.source)
                stack.append(edge.source)
    return depth
