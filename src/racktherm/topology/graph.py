"""Versioned directed airflow topology and mixing contracts."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from typing import Iterable, Mapping

from racktherm.model import Channel, RackThermError, Region, canonical_json


@dataclass(frozen=True, slots=True)
class AirflowEdge:
    source: str
    target: str
    mixing_weight: float
    delay_s: float
    channel_id: str | None = None

    def __post_init__(self) -> None:
        if not self.source or not self.target or self.source == self.target:
            raise RackThermError("airflow edge requires distinct endpoints")
        if not math.isfinite(self.mixing_weight) or self.mixing_weight <= 0:
            raise RackThermError("mixing weight must be positive and finite")
        if not math.isfinite(self.delay_s) or self.delay_s < 0:
            raise RackThermError("edge delay must be non-negative and finite")


@dataclass(frozen=True, slots=True)
class TopologySnapshot:
    version: int
    regions: Mapping[str, Region]
    edges: tuple[AirflowEdge, ...]
    channels: Mapping[str, Channel]
    identity: str

    def region(self, region_id: str) -> Region:
        try:
            return self.regions[region_id]
        except KeyError as exc:
            raise RackThermError(f"unknown region: {region_id}") from exc

    @property
    def fan_regions(self) -> Mapping[str, str]:
        return {region.fan_id: region.region_id for region in self.regions.values()}


class AirflowGraph:
    """Mutable authoring object that emits immutable version snapshots."""

    def __init__(
        self,
        regions: Iterable[Region] = (),
        edges: Iterable[AirflowEdge] = (),
        channels: Iterable[Channel] = (),
    ) -> None:
        self._regions: dict[str, Region] = {}
        self._edges: dict[tuple[str, str], AirflowEdge] = {}
        self._channels: dict[str, Channel] = {}
        self._version = 0
        for region in regions:
            self.upsert_region(region)
        for channel in channels:
            self.upsert_channel(channel)
        for edge in edges:
            self.upsert_edge(edge)

    @property
    def version(self) -> int:
        return self._version

    def upsert_region(self, region: Region) -> bool:
        previous = self._regions.get(region.region_id)
        if previous == region:
            return False
        if any(other.fan_id == region.fan_id and other.region_id != region.region_id for other in self._regions.values()):
            raise RackThermError(f"fan belongs to more than one region: {region.fan_id}")
        self._regions[region.region_id] = region
        self._version += 1
        return True

    def upsert_edge(self, edge: AirflowEdge) -> bool:
        self._require_region(edge.source)
        self._require_region(edge.target)
        if edge.channel_id and edge.channel_id not in self._channels:
            raise RackThermError(f"unknown channel on edge: {edge.channel_id}")
        key = (edge.source, edge.target)
        if self._edges.get(key) == edge:
            return False
        self._edges[key] = edge
        self._version += 1
        return True

    def upsert_channel(self, channel: Channel) -> bool:
        missing = set(channel.region_weights) - set(self._regions)
        if missing:
            raise RackThermError(f"channel references unknown regions: {sorted(missing)}")
        previous = self._channels.get(channel.channel_id)
        if previous == channel:
            return False
        self._channels[channel.channel_id] = channel
        self._version += 1
        return True

    def remove_edge(self, source: str, target: str) -> AirflowEdge:
        try:
            edge = self._edges.pop((source, target))
        except KeyError as exc:
            raise RackThermError(f"unknown edge: {source}->{target}") from exc
        self._version += 1
        return edge

    def _require_region(self, region_id: str) -> Region:
        try:
            return self._regions[region_id]
        except KeyError as exc:
            raise RackThermError(f"unknown region: {region_id}") from exc

    def snapshot(self) -> TopologySnapshot:
        self._validate()
        regions = dict(sorted(self._regions.items()))
        edges = tuple(sorted(self._edges.values(), key=lambda edge: (edge.source, edge.target)))
        channels = dict(sorted(self._channels.items()))
        body = {
            "version": self._version,
            "regions": [
                {
                    "id": region.region_id, "rack": region.rack, "u": [region.u_min, region.u_max],
                    "capacity": region.heat_capacity_j_per_c, "loss": region.thermal_loss_w_per_c,
                    "limits": [region.max_inlet_c, region.max_outlet_c], "heat": region.device_heat_w,
                    "fan": region.fan_id, "airflow": [region.min_airflow, region.max_airflow],
                }
                for region in regions.values()
            ],
            "edges": [
                [edge.source, edge.target, edge.mixing_weight, edge.delay_s, edge.channel_id]
                for edge in edges
            ],
            "channels": [
                [channel.channel_id, channel.capacity, sorted(channel.region_weights.items())]
                for channel in channels.values()
            ],
        }
        identity = sha256(canonical_json(body).encode()).hexdigest()
        return TopologySnapshot(self._version, regions, edges, channels, identity)

    def _validate(self) -> None:
        if not self._regions:
            raise RackThermError("topology must contain regions")
        for edge in self._edges.values():
            self._require_region(edge.source)
            self._require_region(edge.target)
        for channel in self._channels.values():
            if set(channel.region_weights) - set(self._regions):
                raise RackThermError(f"channel {channel.channel_id} contains unknown region")
        # For every target the incoming mixing fractions represent a share of
        # its intake and cannot exceed one.  A remainder is ambient intake.
        incoming: dict[str, float] = {region_id: 0.0 for region_id in self._regions}
        for edge in self._edges.values():
            incoming[edge.target] += edge.mixing_weight
        overflow = {region: weight for region, weight in incoming.items() if weight > 1.0 + 1e-12}
        if overflow:
            raise RackThermError(f"incoming mixing weights exceed one: {overflow}")

    def topological_order(self) -> tuple[str, ...]:
        """Return a deterministic order, rejecting every directed cycle.

        This strict acyclic order is the baseline contract for callers that
        only support one-pass propagation.  Delay-broken recirculation loops
        (cycles containing at least one positive-``delay_s`` edge) are
        supported by :func:`racktherm.topology.recirculation.analyze_recirculation`
        and the estimation solver; zero-delay algebraic loops are rejected
        there as well.  Rejecting any cycle here keeps this low-level ordering
        primitive's historical contract unchanged.
        """
        indegree = {region_id: 0 for region_id in self._regions}
        outgoing: dict[str, list[str]] = {region_id: [] for region_id in self._regions}
        for edge in self._edges.values():
            indegree[edge.target] += 1
            outgoing[edge.source].append(edge.target)
        ready = sorted(region for region, count in indegree.items() if count == 0)
        result: list[str] = []
        while ready:
            region = ready.pop(0)
            result.append(region)
            for target in sorted(outgoing[region]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
                    ready.sort()
        if len(result) != len(self._regions):
            raise RackThermError("airflow topology contains a directed cycle")
        return tuple(result)


def incoming_edges(snapshot: TopologySnapshot) -> Mapping[str, tuple[AirflowEdge, ...]]:
    grouped: dict[str, list[AirflowEdge]] = {region_id: [] for region_id in snapshot.regions}
    for edge in snapshot.edges:
        grouped[edge.target].append(edge)
    return {key: tuple(sorted(value, key=lambda item: item.source)) for key, value in grouped.items()}


def outgoing_edges(snapshot: TopologySnapshot) -> Mapping[str, tuple[AirflowEdge, ...]]:
    grouped: dict[str, list[AirflowEdge]] = {region_id: [] for region_id in snapshot.regions}
    for edge in snapshot.edges:
        grouped[edge.source].append(edge)
    return {key: tuple(sorted(value, key=lambda item: item.target)) for key, value in grouped.items()}
