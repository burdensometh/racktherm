"""Deterministic decomposition of a far target plan into rate-limited ramp steps.

The planner is pure: it turns a :class:`~racktherm.model.Plan` whose actions
may cross the single-step change limit into a
:class:`~racktherm.model.RampPlan` whose every step moves one region by at
most ``RampConfig.max_step``.  Execution-time revalidation (live topology,
channel capacity, thermal guard, recovery) lives in
:mod:`racktherm.execution.ramp`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from racktherm.model import (
    Action,
    Plan,
    RampPlan,
    RampStep,
    RackThermError,
    stable_id,
)
from racktherm.topology.graph import TopologySnapshot


@dataclass(frozen=True, slots=True)
class RampConfig:
    """Rate and timing policy for a multi-step ramp.

    ``max_step`` is the largest absolute airflow change any single ramp step
    may make for one region.  It must agree with the executor's
    ``ExecutionConfig.max_step`` when the same state machine drives both.
    ``step_interval_s`` only stamps synthetic step timestamps; the offline
    loop itself is deterministic and does not sleep.
    """

    max_step: float = 0.2
    step_interval_s: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_step) or not 0 < self.max_step <= 1:
            raise RackThermError("ramp max_step must lie in (0, 1]")
        if not math.isfinite(self.step_interval_s) or self.step_interval_s < 0:
            raise RackThermError("ramp step interval must be finite and non-negative")

    @staticmethod
    def from_execution_config(config: object) -> "RampConfig":
        max_step = getattr(config, "max_step", None)
        if max_step is None:
            return RampConfig()
        return RampConfig(max_step=float(max_step))


def segment_waypoints(before: float, after: float, max_step: float) -> tuple[tuple[float, float], ...]:
    """Split ``before -> after`` into adjacent pairs each within ``max_step``.

    The final waypoint is exactly ``after`` (no accumulated drift); segments
    are equal fractional increments except for the endpoint pinning.  A move
    already within the limit yields a single segment.
    """
    if not all(math.isfinite(value) for value in (before, after, max_step)):
        raise RackThermError("ramp segment values must be finite")
    if max_step <= 0:
        raise RackThermError("ramp max_step must be positive")
    delta = after - before
    if math.isclose(delta, 0.0, abs_tol=1e-12):
        return ()
    count = max(1, int(math.ceil(abs(delta) / max_step - 1e-12)))
    # Round to kill binary float dust (e.g. 0.2 + 0.4 == 0.6000000000000001);
    # the residual is far inside the 1e-12 validation tolerance.  The final
    # waypoint is pinned to the exact requested target.
    waypoints = [
        round(before + (index + 1) * delta / count, 12)
        for index in range(count)
    ]
    waypoints[-1] = after
    pairs: list[tuple[float, float]] = [(before, waypoints[0])]
    pairs.extend((waypoints[index], waypoints[index + 1]) for index in range(count - 1))
    return tuple(pairs)


class RampPlanner:
    """Build a recoverable :class:`RampPlan` from a destination :class:`Plan`."""

    def __init__(self, snapshot: TopologySnapshot, config: RampConfig | None = None) -> None:
        self.snapshot = snapshot
        self.config = config or RampConfig()

    def decompose(self, target: Plan) -> RampPlan:
        if not isinstance(target, Plan):
            raise RackThermError("ramp decomposition requires a Plan")
        max_step = self.config.max_step
        source_by_region = {action.region_id: action for action in target.actions}
        if len(source_by_region) != len(target.actions):
            raise RackThermError("target plan contains duplicate region actions")

        segments_by_region: dict[str, tuple[tuple[float, float], ...]] = {}
        for region_id in sorted(source_by_region):
            source = source_by_region[region_id]
            segments_by_region[region_id] = segment_waypoints(
                source.before, source.after, max_step
            )

        max_rounds = max((len(segments) for segments in segments_by_region.values()), default=0)
        steps: list[RampStep] = []
        ordinal = 0
        for round_index in range(max_rounds):
            # Deterministic region order keeps the schedule and its identity
            # stable across replays and resumes.
            for region_id in sorted(segments_by_region):
                segments = segments_by_region[region_id]
                if round_index >= len(segments):
                    continue
                before, after = segments[round_index]
                source = source_by_region[region_id]
                region = self.snapshot.regions.get(region_id)
                fan_id = source.fan_id or (region.fan_id if region is not None else region_id)
                segment_count = len(segments)
                action = Action(
                    region_id=region_id,
                    fan_id=fan_id,
                    before=before,
                    after=after,
                    reason=(
                        f"ramp segment {round_index + 1}/{segment_count} "
                        f"of destination {target.plan_id}: {source.reason}"
                    ),
                    channel_id=source.channel_id,
                )
                steps.append(RampStep(ordinal=ordinal, round_index=round_index, action=action))
                ordinal += 1

        baseline: dict[str, float] = dict(target.baseline_airflow)
        for region_id, source in source_by_region.items():
            baseline.setdefault(region_id, source.before)

        identity_body = {
            "target_plan": target.plan_id,
            "topology_identity": self.snapshot.identity,
            "topology_version": self.snapshot.version,
            "max_step": max_step,
            "created_at_s": target.created_at_s,
            "baseline": dict(sorted(baseline.items())),
            "steps": [
                [step.ordinal, step.round_index, step.action.region_id,
                 step.action.before, step.action.after]
                for step in steps
            ],
        }
        ramp_id = stable_id("ramp", identity_body)
        return RampPlan(
            ramp_id=ramp_id,
            target_plan_id=target.plan_id,
            topology_version=self.snapshot.version,
            estimate_revision=target.estimate_revision,
            max_step=max_step,
            created_at_s=target.created_at_s,
            steps=tuple(steps),
            baseline_airflow=dict(sorted(baseline.items())),
            objective=target.objective,
            feasible=target.feasible,
            violations=target.violations,
        )

    def step_waypoints(self, target: Plan, region_id: str) -> Sequence[tuple[float, float]]:
        """Return the segmented pairs for one target region."""
        action = next((item for item in target.actions if item.region_id == region_id), None)
        if action is None:
            raise RackThermError(f"target plan has no action for region: {region_id}")
        return segment_waypoints(action.before, action.after, self.config.max_step)

    # Naming aliases for callers that prefer plan/build vocabulary.
    plan = decompose
    build = decompose
    build_ramp = decompose


__all__ = ["RampConfig", "RampPlanner", "segment_waypoints"]


# Convenience re-exports so callers can use ``racktherm.policy.ramp`` as the
# single ramp entry point.  The executor lives in the execution layer; the
# lazy lookup avoids an import cycle (execution.ramp imports this module).
def __getattr__(name: str):
    if name in {
        "RampExecutor",
        "RampRun",
        "RampResult",
        "ThermalGuard",
        "ThermalGuardConfig",
        "ThermalVerdict",
        "TemperatureProbe",
        "SequenceTemperatureProbe",
        "FixedTemperatureProbe",
        "EstimateTemperatureProbe",
        "execute_ramp",
    }:
        from racktherm.execution import ramp as _ramp

        return getattr(_ramp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
