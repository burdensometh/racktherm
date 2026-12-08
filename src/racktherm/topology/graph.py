"""Versioned directed airflow topology and mixing contracts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import math
from typing import Iterable, Mapping

from racktherm.model import Channel, FanDeployment, RackThermError, Region, canonical_json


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


def _identity_body(
    version: int,
    regions: Mapping[str, Region],
    edges: tuple[AirflowEdge, ...],
    channels: Mapping[str, Channel],
    deployments: Mapping[str, FanDeployment],
) -> dict:
    return {
        "version": version,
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
        "deployments": [
            [region_id, deployment.device_id, deployment.generation]
            for region_id, deployment in sorted(deployments.items())
        ],
    }


def snapshot_identity(
    version: int,
    regions: Mapping[str, Region],
    edges: tuple[AirflowEdge, ...],
    channels: Mapping[str, Channel],
    deployments: Mapping[str, FanDeployment],
) -> str:
    body = _identity_body(version, regions, edges, channels, deployments)
    return sha256(canonical_json(body).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class TopologySnapshot:
    version: int
    regions: Mapping[str, Region]
    edges: tuple[AirflowEdge, ...]
    channels: Mapping[str, Channel]
    identity: str
    deployments: Mapping[str, FanDeployment]

    def __post_init__(self) -> None:
        if set(self.deployments) != set(self.regions):
            raise RackThermError("deployments must cover exactly the topology regions")
        for region_id, deployment in self.deployments.items():
            if deployment.device_id != self.regions[region_id].fan_id:
                raise RackThermError(f"deployment device does not match region fan: {region_id}")

    def region(self, region_id: str) -> Region:
        try:
            return self.regions[region_id]
        except KeyError as exc:
            raise RackThermError(f"unknown region: {region_id}") from exc

    @property
    def fan_regions(self) -> Mapping[str, str]:
        return {region.fan_id: region.region_id for region in self.regions.values()}

    def _derive(
        self,
        regions: Mapping[str, Region],
        deployments: Mapping[str, FanDeployment],
    ) -> "TopologySnapshot":
        version = self.version + 1
        regions = dict(sorted(regions.items()))
        deployments = dict(sorted(deployments.items()))
        identity = snapshot_identity(version, regions, self.edges, self.channels, deployments)
        return TopologySnapshot(version, regions, self.edges, self.channels, identity, deployments)

    def with_region(self, region: Region) -> "TopologySnapshot":
        """Return a snapshot with one region updated, keeping its deployment.

        This is the rename path: a location (rack) or thermal-contract change
        keeps the region identity and the deployed device, so plans published
        against the previous snapshot still locate the same target.  Changing
        the fan itself is a replacement and must go through
        :meth:`with_fan_replacement` so the deployment generation advances.
        """
        previous = self.regions.get(region.region_id)
        if previous == region:
            return self
        if previous is not None and previous.fan_id != region.fan_id:
            raise RackThermError(
                f"region fan cannot change here: {region.region_id}; use with_fan_replacement"
            )
        if any(other.fan_id == region.fan_id and other.region_id != region.region_id for other in self.regions.values()):
            raise RackThermError(f"fan belongs to more than one region: {region.fan_id}")
        regions = dict(self.regions)
        regions[region.region_id] = region
        deployments = dict(self.deployments)
        if previous is None:
            deployments[region.region_id] = FanDeployment(region.fan_id, 1)
        return self._derive(regions, deployments)

    def with_fan_replacement(self, region_id: str, new_fan_id: str) -> "TopologySnapshot":
        """Return a snapshot with a replacement device at the region's slot.

        The business region is untouched; only the deployed device and its
        generation change.  Plans pinned to the previous generation therefore
        stop matching the deployment instead of being reinterpreted onto the
        replacement.
        """
        region = self.region(region_id)
        if not new_fan_id:
            raise RackThermError("replacement fan identity is required")
        current = self.deployments[region_id]
        if new_fan_id == current.device_id:
            raise RackThermError(f"device is already deployed at region: {region_id}")
        if any(other.fan_id == new_fan_id and other.region_id != region_id for other in self.regions.values()):
            raise RackThermError(f"fan belongs to more than one region: {new_fan_id}")
        regions = dict(self.regions)
        regions[region_id] = replace(region, fan_id=new_fan_id)
        deployments = dict(self.deployments)
        deployments[region_id] = FanDeployment(new_fan_id, current.generation + 1)
        return self._derive(regions, deployments)


class AirflowGraph:
    """Mutable authoring object that emits immutable version snapshots."""

    def __init__(
        self,
        regions: Iterable[Region] = (),
        edges: Iterable[AirflowEdge] = (),
        channels: Iterable[Channel] = (),
    ) -> None:
        self._regions: dict[str, Region] = {}
        self._deployments: dict[str, FanDeployment] = {}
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
        if previous is not None and previous.fan_id != region.fan_id:
            raise RackThermError(
                f"region fan cannot change via upsert: {region.region_id}; use replace_fan"
            )
        if any(other.fan_id == region.fan_id and other.region_id != region.region_id for other in self._regions.values()):
            raise RackThermError(f"fan belongs to more than one region: {region.fan_id}")
        self._regions[region.region_id] = region
        if previous is None:
            self._deployments[region.region_id] = FanDeployment(region.fan_id, 1)
        self._version += 1
        return True

    def replace_fan(self, region_id: str, new_fan_id: str) -> FanDeployment:
        """Deploy a replacement device at a region's fan slot.

        The business region keeps its identity and thermal contract; only the
        device changes and its deployment generation advances.  Plans already
        published against the previous generation stay pinned to it.
        """
        region = self._require_region(region_id)
        if not new_fan_id:
            raise RackThermError("replacement fan identity is required")
        previous = self._deployments[region_id]
        if new_fan_id == previous.device_id:
            raise RackThermError(f"device is already deployed at region: {region_id}")
        if any(other.fan_id == new_fan_id and other.region_id != region_id for other in self._regions.values()):
            raise RackThermError(f"fan belongs to more than one region: {new_fan_id}")
        self._regions[region_id] = replace(region, fan_id=new_fan_id)
        deployment = FanDeployment(new_fan_id, previous.generation + 1)
        self._deployments[region_id] = deployment
        self._version += 1
        return deployment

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
        deployments = dict(sorted(self._deployments.items()))
        identity = snapshot_identity(self._version, regions, edges, channels, deployments)
        return TopologySnapshot(self._version, regions, edges, channels, identity, deployments)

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
        """Return a deterministic order, rejecting directed recirculation.

        The baseline estimator treats delayed recirculation as a separate
        future capability.  Rejecting a cycle prevents an arbitrary iteration
        order from becoming a hidden physical contract.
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
