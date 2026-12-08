"""Deterministic constrained airflow planner.

The planner treats confidence as part of the protection contract.  Each
region is classified as a credible hotspot, an evidence-gap hotspot (a hot
estimate backed by a failed/degraded sensor), or the matching normal class.
Protection quotas are reserved per class and shared-channel pressure is
arbitrated with explicit, auditable floors:

* evidence-gap regions can never be allocated less airflow than they currently
  receive -- a high but untrusted temperature estimate must not buy less
  protection;
* credible hotspots keep the safety target derived from their observations;
* only discretionary reductions (trusted cool regions, then the extra
  protective steps of evidence-gap regions above their current floor) are
  shed to fit a channel;
* if the non-negotiable quotas themselves exceed a channel capacity the plan
  is returned as infeasible with structured :class:`ShortageReason` records
  carrying the exact evidence behind the shortfall.  The orchestration layer
  is expected to keep such a plan away from the executor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from racktherm.model import (
    Action,
    Estimate,
    Plan,
    ProtectionAllocation,
    ProtectionClass,
    ProtectionQuota,
    ChannelReservation,
    RackThermError,
    ShortageReason,
    stable_id,
)
from racktherm.topology.graph import TopologySnapshot


@dataclass(frozen=True, slots=True)
class PlannerConfig:
    levels: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
    max_step: float = 0.2
    safety_margin_c: float = 1.0
    low_confidence: float = 0.55
    temperature_weight: float = 10.0
    energy_weight: float = 1.0
    movement_weight: float = 0.5
    slope_horizon_s: float = 60.0
    # A region whose slope-projected outlet is within this many degrees of its
    # protected outlet limit is treated as a hotspot for quota separation.
    hotspot_margin_c: float = 2.0

    def __post_init__(self) -> None:
        if not self.levels or tuple(sorted(set(self.levels))) != self.levels:
            raise RackThermError("planner levels must be sorted and unique")
        if any(level < 0 or level > 1 for level in self.levels):
            raise RackThermError("planner levels must lie in [0, 1]")
        if self.max_step <= 0 or self.slope_horizon_s <= 0:
            raise RackThermError("planner step and horizon must be positive")
        if not 0.0 <= self.low_confidence <= 1.0:
            raise RackThermError("low_confidence must lie in [0, 1]")
        if self.safety_margin_c < 0 or self.hotspot_margin_c < 0:
            raise RackThermError("planner margins must be non-negative")


# Shedding priority: trusted cool regions give up discretionary airflow first;
# evidence-gap regions may only surrender increments above their current
# protection floor; credible hotspots are never shed below their safety quota.
_SHED_RANK = {
    ProtectionClass.CREDIBLE_NORMAL: 0,
    ProtectionClass.EVIDENCE_GAP_NORMAL: 1,
    ProtectionClass.EVIDENCE_GAP_HOTSPOT: 1,
    ProtectionClass.CREDIBLE_HOTSPOT: 2,
}


class AirflowPlanner:
    """Plan fan levels while respecting shared channel capacity and evidence.

    The implementation first derives each region's target, classifies the
    thermal risk by confidence, reserves class-separated protection quotas,
    and resolves channel pressure without lowering an evidence-gap region below
    its current protection.  A residual capacity shortfall is reported as a
    traceable shortage rather than silently under-protecting a region.
    """

    POLICY_ID = "class-quota-reservation-v1"

    def __init__(self, snapshot: TopologySnapshot, config: PlannerConfig | None = None) -> None:
        self.snapshot = snapshot
        self.config = config or PlannerConfig()

    def plan(
        self,
        estimates: Iterable[Estimate],
        current_airflow: Mapping[str, float],
        *,
        state_version: int,
        created_at_s: float,
    ) -> Plan:
        by_region = {item.region_id: item for item in estimates}
        missing = set(self.snapshot.regions) - set(by_region)
        if missing:
            raise RackThermError(f"missing estimates for regions: {sorted(missing)}")
        if any(item.topology_version != self.snapshot.version for item in by_region.values()):
            raise RackThermError("estimate topology does not match planner topology")
        if set(current_airflow) != set(self.snapshot.regions):
            raise RackThermError("current airflow must cover exactly the topology regions")

        current: dict[str, float] = {}
        requested: dict[str, float] = {}
        reasons: dict[str, str] = {}
        classes: dict[str, ProtectionClass] = {}
        projected_outlet: dict[str, float] = {}
        for region_id in sorted(self.snapshot.regions):
            region = self.snapshot.regions[region_id]
            level = float(current_airflow[region_id])
            if not region.min_airflow <= level <= region.max_airflow:
                raise RackThermError(f"current airflow outside region bounds: {region_id}")
            current[region_id] = level
            estimate = by_region[region_id]
            target, reason = self._target(region, estimate, level)
            requested[region_id] = target
            reasons[region_id] = reason
            projected = estimate.outlet_c + max(0.0, estimate.slope_c_per_s) * self.config.slope_horizon_s
            projected_outlet[region_id] = projected
            classes[region_id] = self._classify(region, estimate, projected)

        targets, allocation = self._allocate_protection(
            requested=requested,
            current=current,
            classes=classes,
            estimates=by_region,
            projected_outlet=projected_outlet,
        )

        violations = [f"channel-capacity:{shortage.channel_id}" for shortage in allocation.shortages]
        actions = tuple(
            Action(
                region_id=region_id,
                fan_id=self.snapshot.regions[region_id].fan_id,
                before=current[region_id],
                after=targets[region_id],
                reason=reasons[region_id],
                channel_id=self._primary_channel(region_id),
            )
            for region_id in sorted(targets)
            if not math.isclose(current[region_id], targets[region_id], abs_tol=1e-12)
        )
        objective = self.score(by_region, targets, current)
        identity_body = {
            "topology": self.snapshot.identity,
            "revision": max(item.revision for item in by_region.values()),
            "state_version": state_version,
            "created_at_s": created_at_s,
            "actions": [(item.region_id, item.before, item.after) for item in actions],
            "protection": [
                (
                    quota.region_id,
                    quota.protection_class,
                    quota.floor_airflow,
                    quota.requested_airflow,
                    quota.reserved_airflow,
                )
                for quota in allocation.quotas
            ],
            "shortages": [item.shortage_id for item in allocation.shortages],
        }
        return Plan(
            plan_id=stable_id("plan", identity_body),
            topology_version=self.snapshot.version,
            estimate_revision=max(item.revision for item in by_region.values()),
            based_on_state_version=state_version,
            created_at_s=created_at_s,
            actions=actions,
            objective=objective,
            feasible=not allocation.shortages,
            violations=tuple(sorted(set(violations))),
            baseline_airflow=dict(sorted(current.items())),
            protection=allocation,
        )

    def _classify(self, region, estimate: Estimate, projected_outlet: float) -> ProtectionClass:
        hotspot_line = region.max_outlet_c - self.config.hotspot_margin_c
        hotspot = projected_outlet >= hotspot_line - 1e-12
        credible = estimate.confidence >= self.config.low_confidence
        if hotspot and credible:
            return ProtectionClass.CREDIBLE_HOTSPOT
        if hotspot:
            return ProtectionClass.EVIDENCE_GAP_HOTSPOT
        if credible:
            return ProtectionClass.CREDIBLE_NORMAL
        return ProtectionClass.EVIDENCE_GAP_NORMAL

    def _target(self, region, estimate: Estimate, current: float) -> tuple[float, str]:
        projected_outlet = estimate.outlet_c + max(0.0, estimate.slope_c_per_s) * self.config.slope_horizon_s
        headroom = region.max_outlet_c - self.config.safety_margin_c - projected_outlet
        if estimate.confidence < self.config.low_confidence:
            desired = max(current, min(1.0, current + self.config.max_step))
            reason = "low-confidence protective increase"
        elif headroom < 0:
            demand = min(1.0, abs(headroom) / max(5.0, region.max_outlet_c - region.max_inlet_c))
            desired = current + max(self.config.max_step, demand)
            reason = "predicted outlet exceeds protected limit"
        elif headroom > 4.0 and estimate.slope_c_per_s <= 0:
            desired = current - self.config.max_step
            reason = "stable thermal headroom permits reduction"
        else:
            desired = current
            reason = "retain current airflow"
        desired = max(region.min_airflow, min(region.max_airflow, desired))
        lower = max(region.min_airflow, current - self.config.max_step)
        upper = min(region.max_airflow, current + self.config.max_step)
        desired = max(lower, min(upper, desired))
        return self._nearest_legal_level(desired, lower, upper, prefer_up=desired >= current), reason

    def _nearest_level(self, value: float, *, prefer_up: bool) -> float:
        distances = [(abs(level - value), -level if prefer_up else level, level) for level in self.config.levels]
        return min(distances)[2]

    def _nearest_legal_level(self, value: float, lower: float, upper: float, *, prefer_up: bool) -> float:
        """Nearest configured level inside the one-step legal window."""
        legal = [level for level in self.config.levels if lower - 1e-12 <= level <= upper + 1e-12]
        if not legal:
            return self._nearest_level(value, prefer_up=prefer_up)
        return min(
            legal,
            key=lambda level: (abs(level - value), -level if prefer_up else level, level),
        )

    def _admissible_levels(self, region, *, lower_bound: float, upper_bound: float | None = None) -> list[float]:
        upper = region.max_airflow if upper_bound is None else min(region.max_airflow, upper_bound)
        return [
            level
            for level in self.config.levels
            if region.min_airflow - 1e-12 <= level <= upper + 1e-12 and level >= lower_bound - 1e-12
        ]

    def _lowest_level_at_or_above(self, value: float, region) -> float:
        """Smallest discrete level that does not go below ``value``."""
        candidates = self._admissible_levels(region, lower_bound=value)
        if candidates:
            return min(candidates)
        # The contract bound sits above every configured level (unusual config
        # or state); fall back to the region's legal top so the shortage trace
        # reports the true unreachable requirement.
        return region.max_airflow

    def _hard_floor(self, region_id: str, cls: ProtectionClass, current: float, requested: float) -> float:
        region = self.snapshot.regions[region_id]
        step_floor = max(region.min_airflow, current - self.config.max_step)
        if cls.evidence_gap:
            # Evidence-poor protection is a status-quo right: never below the
            # airflow the zone already has.  The grid rounding happens later.
            return max(region.min_airflow, current)
        if cls is ProtectionClass.CREDIBLE_HOTSPOT:
            # Trusted heat evidence fixes the safety quota as non-negotiable.
            return requested
        return step_floor

    def _allocate_protection(
        self,
        *,
        requested: Mapping[str, float],
        current: Mapping[str, float],
        classes: Mapping[str, ProtectionClass],
        estimates: Mapping[str, Estimate],
        projected_outlet: Mapping[str, float],
    ) -> tuple[dict[str, float], ProtectionAllocation]:
        targets = dict(requested)
        floors = {
            region_id: self._hard_floor(
                region_id, classes[region_id], float(current[region_id]), requested[region_id]
            )
            for region_id in requested
        }

        # Resolve channels one at a time in identity order.  Shedding only
        # lowers targets, so a channel that reaches capacity stays feasible
        # when later channels arbitrate shared regions.
        for channel in sorted(self.snapshot.channels.values(), key=lambda item: item.channel_id):
            self._shed_for_channel(channel, targets, floors, classes, estimates)

        quotas: list[ProtectionQuota] = []
        for region_id in sorted(requested):
            estimate = estimates[region_id]
            quotas.append(ProtectionQuota(
                region_id=region_id,
                protection_class=classes[region_id].value,
                hotspot=classes[region_id].is_hotspot,
                confidence=estimate.confidence,
                current_airflow=float(current[region_id]),
                floor_airflow=self._lowest_level_at_or_above(floors[region_id], self.snapshot.regions[region_id]),
                requested_airflow=requested[region_id],
                reserved_airflow=targets[region_id],
                estimate_revision=estimate.revision,
                evidence_reasons=tuple(estimate.reasons),
            ))
        quota_by_region = {quota.region_id: quota for quota in quotas}

        reservations: list[ChannelReservation] = []
        shortages: list[ShortageReason] = []
        for channel in sorted(self.snapshot.channels.values(), key=lambda item: item.channel_id):
            weights = channel.region_weights
            region_ids = tuple(sorted(weights))
            baseline_demand = math.fsum(float(current[r]) * weights[r] for r in region_ids)
            requested_demand = math.fsum(requested[r] * weights[r] for r in region_ids)
            floor_demand = math.fsum(quota_by_region[r].floor_airflow * weights[r] for r in region_ids)
            reserved_demand = math.fsum(targets[r] * weights[r] for r in region_ids)
            demand_by_class: dict[str, float] = {}
            floor_by_class: dict[str, float] = {}
            for region_id in region_ids:
                quota = quota_by_region[region_id]
                weight = weights[region_id]
                demand_by_class[quota.protection_class] = (
                    demand_by_class.get(quota.protection_class, 0.0) + quota.reserved_airflow * weight
                )
                floor_by_class[quota.protection_class] = (
                    floor_by_class.get(quota.protection_class, 0.0) + quota.floor_airflow * weight
                )
            reservations.append(ChannelReservation(
                channel_id=channel.channel_id,
                capacity=channel.capacity,
                baseline_demand=baseline_demand,
                requested_demand=requested_demand,
                floor_demand=floor_demand,
                reserved_demand=reserved_demand,
                demand_by_class=dict(sorted(demand_by_class.items())),
                floor_demand_by_class=dict(sorted(floor_by_class.items())),
                region_ids=region_ids,
            ))
            if reserved_demand > channel.capacity + 1e-12:
                shortages.append(self._build_shortage(
                    channel=channel,
                    quota_by_region=quota_by_region,
                    classes=classes,
                    estimates=estimates,
                    projected_outlet=projected_outlet,
                    current=current,
                    requested=requested,
                    floors=floors,
                    reservation_demand=reserved_demand,
                    floor_demand=floor_demand,
                ))

        allocation = ProtectionAllocation(
            policy=self.POLICY_ID,
            credible_confidence=self.config.low_confidence,
            hotspot_margin_c=self.config.hotspot_margin_c,
            quotas=tuple(quotas),
            channels=tuple(reservations),
            shortages=tuple(shortages),
        )
        return targets, allocation

    def _shed_for_channel(
        self,
        channel,
        targets: dict[str, float],
        floors: Mapping[str, float],
        classes: Mapping[str, ProtectionClass],
        estimates: Mapping[str, Estimate],
    ) -> None:
        """Lower discrete targets until the channel fits or floors block us."""
        weights = channel.region_weights

        def demand() -> float:
            return math.fsum(targets[region_id] * weight for region_id, weight in weights.items())

        if demand() <= channel.capacity + 1e-12:
            return
        candidates = sorted(
            weights,
            key=lambda region_id: (
                _SHED_RANK[classes[region_id]],
                estimates[region_id].outlet_c,
                -estimates[region_id].confidence,
                region_id,
            ),
        )
        progress = True
        while demand() > channel.capacity + 1e-12 and progress:
            progress = False
            for region_id in candidates:
                region = self.snapshot.regions[region_id]
                lower_levels = [
                    level
                    for level in self.config.levels
                    if level < targets[region_id] - 1e-12 and level >= floors[region_id] - 1e-12
                    and region.min_airflow - 1e-12 <= level <= region.max_airflow + 1e-12
                ]
                if not lower_levels:
                    continue
                old = targets[region_id]
                new = max(lower_levels)  # one discrete level down
                targets[region_id] = new
                progress = True
                if demand() <= channel.capacity + 1e-12:
                    break

    def _build_shortage(
        self,
        *,
        channel,
        quota_by_region: Mapping[str, ProtectionQuota],
        classes: Mapping[str, ProtectionClass],
        estimates: Mapping[str, Estimate],
        projected_outlet: Mapping[str, float],
        current: Mapping[str, float],
        requested: Mapping[str, float],
        floors: Mapping[str, float],
        reservation_demand: float,
        floor_demand: float,
    ) -> ShortageReason:
        region_ids = tuple(sorted(channel.region_weights))
        shortfall = reservation_demand - channel.capacity
        trace_regions = []
        for region_id in region_ids:
            quota = quota_by_region[region_id]
            estimate = estimates[region_id]
            trace_regions.append({
                "region_id": region_id,
                "protection_class": quota.protection_class,
                "hotspot": quota.hotspot,
                "confidence": quota.confidence,
                "credible_threshold": self.config.low_confidence,
                "outlet_c": estimate.outlet_c,
                "slope_c_per_s": estimate.slope_c_per_s,
                "projected_outlet_c": projected_outlet[region_id],
                "hotspot_line_c": self.snapshot.regions[region_id].max_outlet_c - self.config.hotspot_margin_c,
                "estimate_revision": quota.estimate_revision,
                "evidence_reasons": list(quota.evidence_reasons),
                "channel_weight": channel.region_weights[region_id],
                "current_airflow": current[region_id],
                "hard_floor_continuous": floors[region_id],
                "floor_level": quota.floor_airflow,
                "requested_airflow": requested[region_id],
                "reserved_airflow": quota.reserved_airflow,
            })
        class_floor = {
            cls.value: math.fsum(
                quota_by_region[r].floor_airflow * channel.region_weights[r]
                for r in region_ids if classes[r] is cls
            )
            for cls in ProtectionClass
        }
        trace = {
            "policy": self.POLICY_ID,
            "channel": {
                "channel_id": channel.channel_id,
                "capacity": channel.capacity,
                "region_weights": dict(sorted(channel.region_weights.items())),
            },
            "demand": {
                "baseline_current": math.fsum(current[r] * channel.region_weights[r] for r in region_ids),
                "requested_targets": math.fsum(requested[r] * channel.region_weights[r] for r in region_ids),
                "contract_floors": floor_demand,
                "best_effort_reserved": reservation_demand,
                "capacity": channel.capacity,
                "shortfall_weighted": shortfall,
            },
            "floor_demand_by_class": {key: value for key, value in class_floor.items() if value > 0.0},
            "config": {
                "levels": list(self.config.levels),
                "max_step": self.config.max_step,
                "safety_margin_c": self.config.safety_margin_c,
                "hotspot_margin_c": self.config.hotspot_margin_c,
                "low_confidence": self.config.low_confidence,
                "slope_horizon_s": self.config.slope_horizon_s,
            },
            "regions": trace_regions,
        }
        body = {
            "channel": channel.channel_id,
            "revision": max(estimates[r].revision for r in region_ids),
            "reserved": [(r, quota_by_region[r].reserved_airflow) for r in region_ids],
            "capacity": channel.capacity,
            "demand": round(floor_demand, 12),
        }
        shortage_id = stable_id("shortage", body)
        required_shortfall = max(0.0, floor_demand - channel.capacity)
        detail = (
            f"shared channel {channel.channel_id} cannot honor the reserved protection quotas: "
            f"contract-floor weighted demand {floor_demand:.3f} exceeds capacity "
            f"{channel.capacity:.3f} by {required_shortfall:.3f} (best-effort allocation demand "
            f"{reservation_demand:.3f}). Evidence-gap floors stay at or above current airflow and "
            "credible-hotspot safety quotas are not shed; the plan must not be executed until "
            "capacity or evidence changes."
        )
        return ShortageReason(
            shortage_id=shortage_id,
            code="channel-protection-quota-overflow",
            channel_id=channel.channel_id,
            protection_class=None,
            region_ids=region_ids,
            required_demand=floor_demand,
            available_capacity=channel.capacity,
            shortfall=required_shortfall,
            detail=detail,
            trace=trace,
        )

    def _primary_channel(self, region_id: str) -> str | None:
        channels = sorted(
            channel.channel_id for channel in self.snapshot.channels.values() if region_id in channel.region_weights
        )
        return channels[0] if channels else None

    def score(
        self,
        estimates: Mapping[str, Estimate],
        airflow: Mapping[str, float],
        baseline: Mapping[str, float],
    ) -> float:
        score = 0.0
        for region_id, estimate in estimates.items():
            region = self.snapshot.regions[region_id]
            level = airflow[region_id]
            cooling = max(0.0, level - baseline[region_id]) * 8.0
            predicted = estimate.outlet_c + max(0.0, estimate.slope_c_per_s) * self.config.slope_horizon_s - cooling
            excess = max(0.0, predicted - (region.max_outlet_c - self.config.safety_margin_c))
            score += self.config.temperature_weight * excess * excess
            score += self.config.energy_weight * level ** 3
            score += self.config.movement_weight * abs(level - baseline[region_id])
            if estimate.confidence < self.config.low_confidence and level < baseline[region_id]:
                score += 1000.0
        return score
