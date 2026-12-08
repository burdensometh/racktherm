"""Deterministic constrained airflow planner."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from racktherm.model import Action, Estimate, Plan, RackThermError, stable_id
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

    def __post_init__(self) -> None:
        if not self.levels or tuple(sorted(set(self.levels))) != self.levels:
            raise RackThermError("planner levels must be sorted and unique")
        if any(level < 0 or level > 1 for level in self.levels):
            raise RackThermError("planner levels must lie in [0, 1]")
        if self.max_step <= 0 or self.slope_horizon_s <= 0:
            raise RackThermError("planner step and horizon must be positive")


class AirflowPlanner:
    """Plan fan levels while respecting shared channel capacity.

    The implementation first derives each region's minimum safe target, then
    resolves channel pressure jointly.  It never lowers a safety target to
    force feasibility; an infeasible plan reports the violated contract.
    """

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
        return self._build_plan(
            estimates,
            current_airflow,
            state_version=state_version,
            created_at_s=created_at_s,
            rate_limit=self.config.max_step,
        )

    def plan_destination(
        self,
        estimates: Iterable[Estimate],
        current_airflow: Mapping[str, float],
        *,
        state_version: int,
        created_at_s: float,
    ) -> Plan:
        """Plan the full safety endpoint without the one-step rate clamp.

        The returned actions may move a region by more than
        ``PlannerConfig.max_step``; :class:`racktherm.policy.ramp.RampPlanner`
        decomposes this destination into rate-limited recoverable steps.
        Endpoint channel resolution and all safety target rules still apply.
        """
        return self._build_plan(
            estimates,
            current_airflow,
            state_version=state_version,
            created_at_s=created_at_s,
            rate_limit=1.0,
        )

    def _build_plan(
        self,
        estimates: Iterable[Estimate],
        current_airflow: Mapping[str, float],
        *,
        state_version: int,
        created_at_s: float,
        rate_limit: float,
    ) -> Plan:
        by_region = {item.region_id: item for item in estimates}
        missing = set(self.snapshot.regions) - set(by_region)
        if missing:
            raise RackThermError(f"missing estimates for regions: {sorted(missing)}")
        if any(item.topology_version != self.snapshot.version for item in by_region.values()):
            raise RackThermError("estimate topology does not match planner topology")
        if set(current_airflow) != set(self.snapshot.regions):
            raise RackThermError("current airflow must cover exactly the topology regions")
        targets: dict[str, float] = {}
        reasons: dict[str, str] = {}
        violations: list[str] = []
        for region_id, region in sorted(self.snapshot.regions.items()):
            current = float(current_airflow[region_id])
            if not region.min_airflow <= current <= region.max_airflow:
                raise RackThermError(f"current airflow outside region bounds: {region_id}")
            estimate = by_region[region_id]
            target, reason = self._target(region, estimate, current, rate_limit=rate_limit)
            targets[region_id] = target
            reasons[region_id] = reason
        self._enforce_channels(targets, by_region, violations)
        actions = tuple(
            Action(
                region_id=region_id,
                fan_id=self.snapshot.regions[region_id].fan_id,
                before=float(current_airflow[region_id]),
                after=targets[region_id],
                reason=reasons[region_id],
                channel_id=self._primary_channel(region_id),
            )
            for region_id in sorted(targets)
            if not math.isclose(float(current_airflow[region_id]), targets[region_id], abs_tol=1e-12)
        )
        objective = self.score(by_region, targets, current_airflow)
        identity_body = {
            "topology": self.snapshot.identity,
            "revision": max(item.revision for item in by_region.values()),
            "state_version": state_version,
            "created_at_s": created_at_s,
            "actions": [(item.region_id, item.before, item.after) for item in actions],
        }
        return Plan(
            plan_id=stable_id("plan", identity_body),
            topology_version=self.snapshot.version,
            estimate_revision=max(item.revision for item in by_region.values()),
            based_on_state_version=state_version,
            created_at_s=created_at_s,
            actions=actions,
            objective=objective,
            feasible=not violations,
            violations=tuple(sorted(set(violations))),
            baseline_airflow=dict(sorted(current_airflow.items())),
        )

    def _target(
        self,
        region,
        estimate: Estimate,
        current: float,
        *,
        rate_limit: float,
    ) -> tuple[float, str]:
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
        lower = max(region.min_airflow, current - rate_limit)
        upper = min(region.max_airflow, current + rate_limit)
        desired = max(lower, min(upper, desired))
        return self._nearest_level(desired, prefer_up=desired >= current), reason

    def _nearest_level(self, value: float, *, prefer_up: bool) -> float:
        distances = [(abs(level - value), -level if prefer_up else level, level) for level in self.config.levels]
        return min(distances)[2]

    def _enforce_channels(
        self,
        targets: dict[str, float],
        estimates: Mapping[str, Estimate],
        violations: list[str],
    ) -> None:
        for channel in self.snapshot.channels.values():
            demand = math.fsum(targets[region] * weight for region, weight in channel.region_weights.items())
            if demand <= channel.capacity + 1e-12:
                continue
            # Shed coolest, highest-confidence regions first, but never below
            # their region minimum.  Each loop reduces one discrete level.
            candidates = sorted(
                channel.region_weights,
                key=lambda region_id: (
                    estimates[region_id].outlet_c,
                    -estimates[region_id].confidence,
                    region_id,
                ),
            )
            progress = True
            while demand > channel.capacity + 1e-12 and progress:
                progress = False
                for region_id in candidates:
                    region = self.snapshot.regions[region_id]
                    lower_levels = [level for level in self.config.levels if region.min_airflow <= level < targets[region_id]]
                    if not lower_levels:
                        continue
                    old = targets[region_id]
                    targets[region_id] = max(lower_levels)
                    demand -= (old - targets[region_id]) * channel.region_weights[region_id]
                    progress = True
                    if demand <= channel.capacity + 1e-12:
                        break
            if demand > channel.capacity + 1e-12:
                violations.append(f"channel-capacity:{channel.channel_id}")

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


# PEP 562 lazy re-export so ramp planner names are reachable from the
# planner module as well as from racktherm.policy.ramp.
def __getattr__(name: str):
    if name in {"RampPlanner", "RampConfig", "RampPlan", "segment_waypoints"}:
        from racktherm.policy import ramp as _ramp

        return getattr(_ramp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
