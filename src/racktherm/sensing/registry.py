"""Sensor inventory and append-only observation journal."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from typing import Iterable, Iterator, Mapping

from racktherm.model import Observation, Quality, RackThermError, Sensor, canonical_json


@dataclass(frozen=True, slots=True)
class CalibrationChange:
    sensor_id: str
    previous_version: int
    new_version: int


class SensorRegistry:
    """Versioned sensor registry.

    Registry version changes whenever projection-relevant sensor metadata
    changes.  Callers can therefore key projection caches by both topology and
    registry version instead of silently retaining a stale calibration.
    """

    def __init__(self, sensors: Iterable[Sensor] = ()) -> None:
        self._lock = RLock()
        self._sensors: dict[str, Sensor] = {}
        self._version = 0
        for sensor in sensors:
            self.upsert(sensor)

    @property
    def version(self) -> int:
        return self._version

    def upsert(self, sensor: Sensor) -> bool:
        with self._lock:
            previous = self._sensors.get(sensor.sensor_id)
            if previous == sensor:
                return False
            if previous and sensor.calibration_version < previous.calibration_version:
                raise RackThermError("calibration version cannot move backwards")
            self._sensors[sensor.sensor_id] = sensor
            self._version += 1
            return True

    def remove(self, sensor_id: str) -> Sensor:
        with self._lock:
            try:
                removed = self._sensors.pop(sensor_id)
            except KeyError as exc:
                raise RackThermError(f"unknown sensor: {sensor_id}") from exc
            self._version += 1
            return removed

    def get(self, sensor_id: str) -> Sensor:
        try:
            return self._sensors[sensor_id]
        except KeyError as exc:
            raise RackThermError(f"unknown sensor: {sensor_id}") from exc

    def all(self, *, enabled_only: bool = False) -> tuple[Sensor, ...]:
        values = sorted(self._sensors.values(), key=lambda item: item.sensor_id)
        if enabled_only:
            values = [item for item in values if item.enabled]
        return tuple(values)

    @property
    def identity(self) -> str:
        body = [
            {
                "sensor_id": sensor.sensor_id,
                "position": {
                    "rack": sensor.position.rack,
                    "u": sensor.position.u,
                    "face": sensor.position.face,
                    "x": sensor.position.x,
                    "y": sensor.position.y,
                },
                "kind": sensor.kind.value,
                "offset": sensor.calibration_offset_c,
                "calibration_version": sensor.calibration_version,
                "enabled": sensor.enabled,
            }
            for sensor in self.all()
        ]
        return sha256(canonical_json(body).encode()).hexdigest()

    def calibrate(self, observation: Observation) -> Observation:
        sensor = self.get(observation.sensor_id)
        if not sensor.enabled:
            raise RackThermError(f"sensor is disabled: {sensor.sensor_id}")
        if observation.calibration_version > sensor.calibration_version:
            raise RackThermError("observation refers to an unknown future calibration")
        # The current offset is only valid for the same calibration revision.
        # Older observations retain their historical value for deterministic
        # replay rather than being silently reinterpreted.
        offset = sensor.calibration_offset_c if observation.calibration_version == sensor.calibration_version else 0.0
        return Observation(
            sensor_id=observation.sensor_id,
            sequence=observation.sequence,
            event_time_s=observation.event_time_s,
            received_time_s=observation.received_time_s,
            temperature_c=observation.temperature_c + offset,
            quality=observation.quality,
            source_version=observation.source_version,
            calibration_version=observation.calibration_version,
            source_id=observation.source_id,
        )


@dataclass(frozen=True, slots=True)
class AppendOutcome:
    accepted: bool
    duplicate: bool
    conflict: bool
    reason: str
    observation: Observation | None
    late: bool = False


class ObservationJournal:
    """Idempotent observation journal ordered by event time.

    An identity replay with identical bytes is harmless.  Reusing an identity
    for a different measurement is a conflict, not last-write-wins, because
    silently choosing one reading would make a historical estimate depend on
    arrival order.

    Late revision is deliberately bounded.  ``revision_lateness_s`` extends
    the acceptance horizon behind the normal closed watermark; it never makes
    the normal watermark move backwards and observations farther behind than
    the bound are still discarded.  Accepted late observations are retained in
    the same append-only journal and marked by ``AppendOutcome.late`` so a
    caller can decide which already-estimated windows to reopen.
    """

    def __init__(self, *, max_lateness_s: float = 30.0, revision_lateness_s: float = 0.0) -> None:
        if max_lateness_s < 0:
            raise RackThermError("max_lateness_s cannot be negative")
        if revision_lateness_s < 0:
            raise RackThermError("revision_lateness_s cannot be negative")
        self.max_lateness_s = float(max_lateness_s)
        self.revision_lateness_s = float(revision_lateness_s)
        self._lock = RLock()
        self._items: dict[tuple[str, str, int], Observation] = {}
        self._max_event_time = float("-inf")
        self._conflicts: list[tuple[Observation, Observation]] = []
        self._late_accepted: list[Observation] = []
        self._late_total = 0

    @property
    def watermark(self) -> float:
        if self._max_event_time == float("-inf"):
            return float("-inf")
        return self._max_event_time - self.max_lateness_s

    @property
    def revision_watermark(self) -> float:
        """Oldest event time still eligible for bounded late revision."""
        watermark = self.watermark
        if watermark == float("-inf"):
            return watermark
        return watermark - self.revision_lateness_s

    @property
    def conflicts(self) -> tuple[tuple[Observation, Observation], ...]:
        return tuple(self._conflicts)

    @property
    def late_accepted(self) -> tuple[Observation, ...]:
        return tuple(sorted(self._late_accepted, key=lambda item: (item.event_time_s, item.identity)))

    @property
    def late_accepted_total(self) -> int:
        """Cumulative count accepted through the bounded late-revision path."""
        return self._late_total

    def drain_late(self) -> tuple[Observation, ...]:
        """Return accepted late observations and clear the pending batch."""
        with self._lock:
            values = tuple(sorted(self._late_accepted, key=lambda item: (item.event_time_s, item.identity)))
            self._late_accepted.clear()
            return values

    def append(
        self,
        observation: Observation,
        *,
        allow_late: bool = False,
        late_revision_s: float | None = None,
    ) -> AppendOutcome:
        with self._lock:
            previous = self._items.get(observation.identity)
            if previous is not None:
                if previous == observation:
                    return AppendOutcome(False, True, False, "identical replay", previous)
                self._conflicts.append((previous, observation))
                return AppendOutcome(False, False, True, "identity reused with different content", None)
            watermark = self.watermark
            if observation.event_time_s < watermark:
                bound = self.revision_lateness_s if late_revision_s is None else float(late_revision_s)
                if allow_late and bound > 0 and observation.event_time_s >= watermark - bound:
                    self._items[observation.identity] = observation
                    self._late_accepted.append(observation)
                    self._late_total += 1
                    return AppendOutcome(
                        True, False, False, "accepted for bounded late revision", observation, late=True
                    )
                return AppendOutcome(False, False, False, "observation is behind the closed watermark", None)
            self._items[observation.identity] = observation
            self._max_event_time = max(self._max_event_time, observation.event_time_s)
            return AppendOutcome(True, False, False, "accepted", observation)

    def append_late(
        self,
        observation: Observation,
        *,
        late_revision_s: float | None = None,
    ) -> AppendOutcome:
        """Append through the bounded late-revision path.

        The journal's configured bound still applies unless a per-call bound is
        supplied.  A journal configured with a zero bound therefore requires
        the caller to state how far back revision is allowed.
        """
        return self.append(observation, allow_late=True, late_revision_s=late_revision_s)

    def append_many(self, observations: Iterable[Observation]) -> tuple[AppendOutcome, ...]:
        return tuple(self.append(item) for item in observations)

    def between(self, start_s: float, end_s: float, *, include_bad: bool = False) -> tuple[Observation, ...]:
        if start_s >= end_s:
            raise RackThermError("journal range must have positive duration")
        result = [
            item for item in self._items.values()
            if start_s <= item.event_time_s < end_s and (include_bad or item.quality != Quality.BAD)
        ]
        return tuple(sorted(result, key=lambda item: (item.event_time_s, item.sensor_id, item.sequence)))

    def by_sensor(self, sensor_id: str) -> tuple[Observation, ...]:
        return tuple(sorted(
            (item for item in self._items.values() if item.sensor_id == sensor_id),
            key=lambda item: (item.event_time_s, item.sequence),
        ))

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Observation]:
        return iter(sorted(self._items.values(), key=lambda item: (item.event_time_s, item.identity)))
