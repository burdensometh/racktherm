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
class CalibrationRevision:
    """One immutable point in a sensor's calibration history.

    Historical observations are interpreted with the offset of the revision
    they were recorded under, never with a newer offset or a silent zero.
    """

    version: int
    offset_c: float

    def __post_init__(self) -> None:
        if self.version < 1:
            raise RackThermError("calibration revision version must be positive")
        require_finite("calibration offset_c", self.offset_c)


@dataclass(frozen=True, slots=True)
class Sensor:
    sensor_id: str
    position: Position
    kind: SensorKind
    calibration_offset_c: float = 0.0
    calibration_version: int = 1
    enabled: bool = True
    calibration_history: tuple[CalibrationRevision, ...] = ()

    def __post_init__(self) -> None:
        if not self.sensor_id:
            raise RackThermError("sensor_id is required")
        require_finite("calibration_offset_c", self.calibration_offset_c)
        if self.calibration_version < 1:
            raise RackThermError("calibration_version must be positive")
        if self.calibration_history:
            versions = [item.version for item in self.calibration_history]
            if len(set(versions)) != len(versions):
                raise RackThermError("calibration history contains duplicate revisions")
            if versions != sorted(versions):
                raise RackThermError("calibration history must be ordered by revision")
            current = {item.version: item.offset_c for item in self.calibration_history}
            if self.calibration_version not in current:
                raise RackThermError("calibration history must contain the current revision")
            if current[self.calibration_version] != self.calibration_offset_c:
                raise RackThermError("calibration history disagrees with the current offset")

    @property
    def revisions(self) -> tuple[CalibrationRevision, ...]:
        """Effective calibration history, including the current revision.

        Sensors constructed without an explicit history (for example legacy
        v1 layouts) still expose a single-entry history so every revision an
        observation can reference is resolvable through one interface.
        """
        if self.calibration_history:
            return self.calibration_history
        return (CalibrationRevision(self.calibration_version, self.calibration_offset_c),)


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
    # Internal-only marker: a projection/registry boundary has already applied
    # the offset for ``calibration_version``.  It is never read from or written
    # to the wire formats; it makes re-calibrating a mixed replay/live stream
    # idempotent so an offset cannot be applied twice.
    calibration_applied: bool = False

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
