"""Shared immutable values used at responsibility boundaries.

The dataclasses here deliberately contain no control logic.  Each production
directory owns the interpretation of the fields it consumes.  Boundary
objects are serializable so a caller can retain exact evidence for a run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
import json
import math
from typing import Any, Iterable, Mapping


class RackThermError(ValueError):
    """Base error for invalid product input or state transitions."""


class Quality(str, Enum):
    GOOD = "good"
    SUSPECT = "suspect"
    BAD = "bad"


class SensorKind(str, Enum):
    INLET = "inlet"
    OUTLET = "outlet"
    AMBIENT = "ambient"


class PlanStatus(str, Enum):
    PROPOSED = "proposed"
    APPLIED = "applied"
    PARTIAL = "partial"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class VerificationStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INDETERMINATE = "indeterminate"


class RampStatus(str, Enum):
    """Lifecycle of a recoverable multi-step ramp.

    The normal lifecycle values reuse the :class:`PlanStatus` strings so a
    ramp receipt compares equal to the execution vocabulary (for example
    ``RampStatus.COMPLETED == PlanStatus.APPLIED``).  ``STOPPED`` marks a
    safety halt (thermal deterioration or a failed between-step recheck)
    that is not a controlled interruption and is not yet rolled back.
    """

    PENDING = "pending"
    RUNNING = "running"
    PARTIAL = "partial"
    INTERRUPTED = "partial"  # alias of PARTIAL
    COMPLETED = "applied"
    APPLIED = "applied"  # alias of COMPLETED
    DONE = "applied"  # alias of COMPLETED
    STOPPED = "stopped"
    ABORTED = "stopped"  # alias of STOPPED
    FAILED = "stopped"  # alias of STOPPED
    ROLLED_BACK = "rolled_back"
    REJECTED = "rejected"

    @property
    def terminal(self) -> bool:
        return self in {
            RampStatus.COMPLETED,
            RampStatus.STOPPED,
            RampStatus.ROLLED_BACK,
            RampStatus.REJECTED,
        }

    @property
    def resumable(self) -> bool:
        return self in {RampStatus.PARTIAL, RampStatus.RUNNING}


def require_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise RackThermError(f"{name} must be finite")
    return float(value)


def canonical_json(value: Any) -> str:
    """Return the byte-stable JSON representation used by identities."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_id(prefix: str, value: Any) -> str:
    digest = sha256(canonical_json(value).encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


@dataclass(frozen=True, slots=True)
class Position:
    rack: str
    u: float
    face: str
    x: float = 0.0
    y: float = 0.0

    def __post_init__(self) -> None:
        if not self.rack:
            raise RackThermError("position.rack is required")
        if self.face not in {"front", "rear", "aisle"}:
            raise RackThermError("position.face must be front, rear, or aisle")
        require_finite("position.u", self.u)
        require_finite("position.x", self.x)
        require_finite("position.y", self.y)


@dataclass(frozen=True, slots=True)
class Sensor:
    sensor_id: str
    position: Position
    kind: SensorKind
    calibration_offset_c: float = 0.0
    calibration_version: int = 1
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.sensor_id:
            raise RackThermError("sensor_id is required")
        require_finite("calibration_offset_c", self.calibration_offset_c)
        if self.calibration_version < 1:
            raise RackThermError("calibration_version must be positive")


@dataclass(frozen=True, slots=True)
class Observation:
    sensor_id: str
    sequence: int
    event_time_s: float
    received_time_s: float
    temperature_c: float
    quality: Quality = Quality.GOOD
    source_version: int = 2
    calibration_version: int = 1
    source_id: str = "default"

    def __post_init__(self) -> None:
        if not self.sensor_id or not self.source_id:
            raise RackThermError("observation sensor_id and source_id are required")
        if self.sequence < 0:
            raise RackThermError("observation sequence cannot be negative")
        require_finite("event_time_s", self.event_time_s)
        require_finite("received_time_s", self.received_time_s)
        require_finite("temperature_c", self.temperature_c)
        if not -80.0 <= self.temperature_c <= 180.0:
            raise RackThermError("temperature outside supported physical range")
        if self.source_version not in {1, 2}:
            raise RackThermError("unsupported observation version")

    @property
    def identity(self) -> tuple[str, str, int]:
        return (self.source_id, self.sensor_id, self.sequence)


@dataclass(frozen=True, slots=True)
class Region:
    region_id: str
    rack: str
    u_min: float
    u_max: float
    heat_capacity_j_per_c: float
    thermal_loss_w_per_c: float
    max_inlet_c: float
    max_outlet_c: float
    device_heat_w: float
    fan_id: str
    min_airflow: float = 0.0
    max_airflow: float = 1.0

    def __post_init__(self) -> None:
        if not self.region_id or not self.rack or not self.fan_id:
            raise RackThermError("region identity, rack and fan are required")
        if self.u_min >= self.u_max:
            raise RackThermError("region u_min must be below u_max")
        for name in (
            "heat_capacity_j_per_c", "thermal_loss_w_per_c", "max_inlet_c",
            "max_outlet_c", "device_heat_w", "min_airflow", "max_airflow",
        ):
            require_finite(name, getattr(self, name))
        if self.heat_capacity_j_per_c <= 0 or self.thermal_loss_w_per_c < 0:
            raise RackThermError("invalid thermal coefficients")
        if not 0 <= self.min_airflow <= self.max_airflow <= 1:
            raise RackThermError("airflow bounds must lie in [0, 1]")

    def contains(self, position: Position) -> bool:
        return position.rack == self.rack and self.u_min <= position.u < self.u_max


@dataclass(frozen=True, slots=True)
class Projection:
    sensor_id: str
    region_id: str
    kind: SensorKind
    weight: float
    topology_version: int
    calibration_version: int


@dataclass(frozen=True, slots=True)
class Estimate:
    region_id: str
    window_start_s: float
    window_end_s: float
    inlet_c: float
    outlet_c: float
    thermal_mass_c: float
    slope_c_per_s: float
    confidence: float
    observation_count: int
    topology_version: int
    revision: int = 1
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.window_start_s >= self.window_end_s:
            raise RackThermError("estimate window must have positive duration")
        for name in ("inlet_c", "outlet_c", "thermal_mass_c", "slope_c_per_s", "confidence"):
            require_finite(name, getattr(self, name))
        if not 0 <= self.confidence <= 1:
            raise RackThermError("confidence must lie in [0, 1]")
        if self.observation_count < 0 or self.revision < 1:
            raise RackThermError("invalid estimate counters")


@dataclass(frozen=True, slots=True)
class Channel:
    channel_id: str
    capacity: float
    region_weights: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.channel_id or self.capacity <= 0:
            raise RackThermError("channel requires identity and positive capacity")
        if not self.region_weights:
            raise RackThermError("channel requires at least one region")
        if any(v <= 0 or not math.isfinite(v) for v in self.region_weights.values()):
            raise RackThermError("channel weights must be finite and positive")


@dataclass(frozen=True, slots=True)
class Action:
    region_id: str
    fan_id: str
    before: float
    after: float
    reason: str
    channel_id: str | None = None

    def __post_init__(self) -> None:
        if not self.region_id or not self.fan_id or not self.reason:
            raise RackThermError("action identity and reason are required")
        if not 0 <= self.before <= 1 or not 0 <= self.after <= 1:
            raise RackThermError("action airflow must lie in [0, 1]")

    @property
    def delta(self) -> float:
        return self.after - self.before


@dataclass(frozen=True, slots=True)
class Plan:
    plan_id: str
    topology_version: int
    estimate_revision: int
    based_on_state_version: int
    created_at_s: float
    actions: tuple[Action, ...]
    objective: float
    feasible: bool
    violations: tuple[str, ...] = ()
    baseline_airflow: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.plan_id:
            raise RackThermError("plan_id is required")
        require_finite("created_at_s", self.created_at_s)
        require_finite("objective", self.objective)
        if len({a.region_id for a in self.actions}) != len(self.actions):
            raise RackThermError("plan may contain at most one action per region")


@dataclass(frozen=True, slots=True)
class AppliedAction:
    action: Action
    applied_at_s: float
    ordinal: int


@dataclass(frozen=True, slots=True)
class Receipt:
    receipt_id: str
    plan_id: str
    status: PlanStatus
    state_version_before: int
    state_version_after: int
    applied: tuple[AppliedAction, ...]
    rejected_reason: str | None = None
    idempotent_replay: bool = False
    completed_at_s: float = 0.0

    @property
    def applied_region_ids(self) -> tuple[str, ...]:
        return tuple(item.action.region_id for item in self.applied)


@dataclass(frozen=True, slots=True)
class ConstraintResult:
    constraint: str
    passed: bool
    region_id: str | None
    observed: float | str
    limit: float | str
    detail: str


@dataclass(frozen=True, slots=True)
class VerificationReport:
    verification_id: str
    plan_id: str
    receipt_id: str
    status: VerificationStatus
    constraints: tuple[ConstraintResult, ...]
    predicted_temperatures: Mapping[str, tuple[float, ...]]
    independent_model: str
    rollback: Plan | None = None

    @property
    def failures(self) -> tuple[ConstraintResult, ...]:
        return tuple(item for item in self.constraints if not item.passed)


@dataclass(frozen=True, slots=True)
class RampStep:
    """One rate-limited transition in a ramp schedule.

    A ramp step moves exactly one region from one waypoint to the next;
    ``round_index`` groups the synchronized waypoint layer across regions
    for callers that think in coordinated ramp rounds.
    """

    ordinal: int
    round_index: int
    action: Action

    def __post_init__(self) -> None:
        if self.ordinal < 0 or self.round_index < 0:
            raise RackThermError("ramp step ordinals must be non-negative")
        if self.round_index > self.ordinal:
            raise RackThermError("ramp round index cannot exceed its ordinal")


@dataclass(frozen=True, slots=True)
class RampPlan:
    """Deterministic decomposition of a destination plan into ramp steps.

    The schedule is a flat, ordered sequence of :class:`RampStep` items;
    every step's action delta is at most ``max_step``.  The plan is pure
    data: topology/channel re-validation happens again at execution time
    against the live topology, because the contract can change between
    steps.
    """

    ramp_id: str
    target_plan_id: str
    topology_version: int
    estimate_revision: int
    max_step: float
    created_at_s: float
    steps: tuple[RampStep, ...]
    baseline_airflow: Mapping[str, float]
    objective: float = 0.0
    feasible: bool = True
    violations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.ramp_id or not self.target_plan_id:
            raise RackThermError("ramp identity and target plan are required")
        require_finite("created_at_s", self.created_at_s)
        require_finite("objective", self.objective)
        require_finite("max_step", self.max_step)
        if not 0 < self.max_step <= 1:
            raise RackThermError("ramp max_step must lie in (0, 1]")
        ordinals = [step.ordinal for step in self.steps]
        if ordinals != list(range(len(self.steps))):
            raise RackThermError("ramp step ordinals must be contiguous and ordered")
        for step in self.steps:
            if abs(step.action.after - step.action.before) > self.max_step + 1e-12:
                raise RackThermError(
                    f"ramp step {step.ordinal} for {step.action.region_id} exceeds max_step"
                )

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def rounds(self) -> tuple[tuple[RampStep, ...], ...]:
        grouped: dict[int, list[RampStep]] = {}
        for step in self.steps:
            grouped.setdefault(step.round_index, []).append(step)
        return tuple(tuple(grouped[key]) for key in sorted(grouped))

    def region_steps(self, region_id: str) -> tuple[RampStep, ...]:
        return tuple(step for step in self.steps if step.action.region_id == region_id)


# Naming aliases for callers that use schedule wording.
RampSchedule = RampPlan


@dataclass(frozen=True, slots=True)
class AppliedRampStep:
    """Evidence that one ramp step was committed."""

    ordinal: int
    step: RampStep
    receipt_id: str
    applied_at_s: float


@dataclass(frozen=True, slots=True)
class RampReceipt:
    """Result of a ramp run (or the current state of a resumable run).

    Identity is deterministic over the ramp identity, lifecycle status and
    committed step evidence; replaying a terminal run returns the same
    ``receipt_id`` with ``idempotent_replay=True`` and does not re-apply
    any step.
    """

    receipt_id: str
    ramp_id: str
    target_plan_id: str
    status: RampStatus
    state_version_before: int
    state_version_after: int
    applied: tuple[AppliedRampStep, ...]
    total_steps: int
    stop_reason: str | None = None
    idempotent_replay: bool = False
    completed_at_s: float = 0.0
    rollback: Plan | None = None
    rollback_receipt: Receipt | None = None
    receipts: tuple[Receipt, ...] = ()

    @property
    def committed_steps(self) -> int:
        return len(self.applied)

    @property
    def completed_steps(self) -> int:
        """Alias for :attr:`committed_steps` (steps durably committed)."""
        return len(self.applied)

    @property
    def applied_steps(self) -> tuple[AppliedRampStep, ...]:
        """Alias for :attr:`applied`."""
        return self.applied

    @property
    def remaining_steps(self) -> int:
        return max(0, self.total_steps - len(self.applied))

    @property
    def applied_region_ids(self) -> tuple[str, ...]:
        result: list[str] = []
        for item in self.applied:
            region_id = item.step.action.region_id
            if region_id not in result:
                result.append(region_id)
        return tuple(result)

    @property
    def plan_status(self) -> PlanStatus:
        """Map the ramp lifecycle onto the execution receipt vocabulary."""
        mapping = {
            RampStatus.COMPLETED: PlanStatus.APPLIED,
            RampStatus.PARTIAL: PlanStatus.PARTIAL,
            RampStatus.ROLLED_BACK: PlanStatus.ROLLED_BACK,
            RampStatus.REJECTED: PlanStatus.REJECTED,
        }
        return mapping.get(self.status, PlanStatus.PARTIAL)


def to_dict(value: Any) -> Any:
    """Convert public dataclasses and enums into JSON-compatible values."""
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_dict(val) for key, val in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): to_dict(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_dict(item) for item in value]
    return value


def mean(values: Iterable[float]) -> float:
    items = tuple(values)
    if not items:
        raise RackThermError("cannot average an empty collection")
    return math.fsum(items) / len(items)
