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


class ProtectionClass(str, Enum):
    """How much evidential weight backs a region's thermal risk.

    A sensor failure can leave the temperature estimate high while its
    confidence collapses.  The planner therefore keeps protection quotas for
    trusted hotspots and evidence-gap hotspots as separate buckets instead of
    treating every high reading as equally actionable.
    """

    CREDIBLE_HOTSPOT = "credible_hotspot"
    EVIDENCE_GAP_HOTSPOT = "evidence_gap_hotspot"
    CREDIBLE_NORMAL = "credible_normal"
    EVIDENCE_GAP_NORMAL = "evidence_gap_normal"

    @property
    def is_hotspot(self) -> bool:
        return self in {ProtectionClass.CREDIBLE_HOTSPOT, ProtectionClass.EVIDENCE_GAP_HOTSPOT}

    @property
    def evidence_gap(self) -> bool:
        return self in {ProtectionClass.EVIDENCE_GAP_HOTSPOT, ProtectionClass.EVIDENCE_GAP_NORMAL}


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
class ProtectionQuota:
    """One region's reserved protection allowance for a planning round.

    ``floor_airflow`` is the non-negotiable lower bound.  For evidence-gap
    regions it is at least the airflow the region currently receives, so a
    failed sensor can never make the planner pay less protection than before.
    ``requested_airflow`` is the heat/confidence-driven target before shared
    channel arbitration; ``reserved_airflow`` is the level the allocation
    actually commits to.
    """

    region_id: str
    protection_class: str
    hotspot: bool
    confidence: float
    current_airflow: float
    floor_airflow: float
    requested_airflow: float
    reserved_airflow: float
    estimate_revision: int
    evidence_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "confidence", "current_airflow", "floor_airflow",
            "requested_airflow", "reserved_airflow",
        ):
            require_finite(name, getattr(self, name))
        if not 0.0 <= self.confidence <= 1.0:
            raise RackThermError("quota confidence must lie in [0, 1]")
        if self.estimate_revision < 1:
            raise RackThermError("quota estimate revision must be positive")


@dataclass(frozen=True, slots=True)
class ChannelReservation:
    """Weighted shared-channel demand broken down by protection class."""

    channel_id: str
    capacity: float
    baseline_demand: float
    requested_demand: float
    floor_demand: float
    reserved_demand: float
    demand_by_class: Mapping[str, float]
    floor_demand_by_class: Mapping[str, float]
    region_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShortageReason:
    """A traceable explanation of why shared channels cannot honor the quotas.

    The ``trace`` bundle carries the exact estimates, classifications,
    floors/requests/reservations and channel weights behind the decision so a
    caller can audit the insufficiency without re-running the planner.
    """

    shortage_id: str
    code: str
    channel_id: str | None
    protection_class: str | None
    region_ids: tuple[str, ...]
    required_demand: float
    available_capacity: float
    shortfall: float
    detail: str
    trace: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProtectionAllocation:
    """Class-separated protection quotas and any channel shortage findings."""

    policy: str
    credible_confidence: float
    hotspot_margin_c: float
    quotas: tuple[ProtectionQuota, ...]
    channels: tuple[ChannelReservation, ...]
    shortages: tuple[ShortageReason, ...]

    @property
    def ok(self) -> bool:
        return not self.shortages

    def quota_for(self, region_id: str) -> ProtectionQuota | None:
        for quota in self.quotas:
            if quota.region_id == region_id:
                return quota
        return None

    def reserved_demand_for_class(self, channel_id: str, protection_class: str) -> float:
        for channel in self.channels:
            if channel.channel_id == channel_id:
                return float(channel.demand_by_class.get(protection_class, 0.0))
        raise RackThermError(f"unknown channel in protection allocation: {channel_id}")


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
    protection: ProtectionAllocation | None = None

    def __post_init__(self) -> None:
        if not self.plan_id:
            raise RackThermError("plan_id is required")
        require_finite("created_at_s", self.created_at_s)
        require_finite("objective", self.objective)
        if len({a.region_id for a in self.actions}) != len(self.actions):
            raise RackThermError("plan may contain at most one action per region")

    @property
    def shortages(self) -> tuple[ShortageReason, ...]:
        return self.protection.shortages if self.protection is not None else ()

    @property
    def protection_shortage(self) -> bool:
        return bool(self.shortages)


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
