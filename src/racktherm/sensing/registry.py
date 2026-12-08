"""Sensor inventory and append-only observation journal."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from threading import RLock
from typing import Iterable, Iterator, Mapping

from racktherm.model import (
    CalibrationRevision,
    Observation,
    Quality,
    RackThermError,
    Sensor,
    canonical_json,
)


@dataclass(frozen=True, slots=True)
class CalibrationChange:
    sensor_id: str
    previous_version: int
    new_version: int


def _merge_revisions(existing: Sensor, incoming: Sensor) -> tuple[CalibrationRevision, ...]:
    """Combine two revision histories, rejecting any rewrite of the past.

    A calibration revision is immutable evidence: the same revision number
    must always map to the same offset.  Only genuinely new revisions may be
    appended, and revisions can never move backwards.
    """
    by_version: dict[int, CalibrationRevision] = {item.version: item for item in existing.revisions}
    for revision in incoming.revisions:
        prior = by_version.get(revision.version)
        if prior is not None and prior.offset_c != revision.offset_c:
            raise RackThermError(
                f"calibration revision {revision.version} of sensor {incoming.sensor_id} "
                "is immutable and cannot be re-registered with a different offset"
            )
        by_version[revision.version] = revision
    return tuple(by_version[key] for key in sorted(by_version))


class SensorRegistry:
    """Versioned sensor registry with an immutable per-sensor calibration history.

    Registry version changes whenever projection-relevant sensor metadata
    changes.  Callers can therefore key projection caches by both topology and
    registry version instead of silently retaining a stale calibration.

    Every calibration revision ever registered is retained.  Observations are
    interpreted against the revision they were recorded under, so updating the
    current calibration never changes the meaning of a historical replay.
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
            if previous is not None:
                if sensor.calibration_version < previous.calibration_version:
                    raise RackThermError("calibration version cannot move backwards")
                merged_history = _merge_revisions(previous, sensor)
                sensor = replace(sensor, calibration_history=merged_history)
                if previous == sensor:
                    return False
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
                "calibration_history": [
                    {"version": item.version, "offset_c": item.offset_c}
                    for item in sensor.revisions
                ],
                "enabled": sensor.enabled,
            }
            for sensor in self.all()
        ]
        return sha256(canonical_json(body).encode()).hexdigest()

    def calibration_revisions(self, sensor_id: str) -> tuple[CalibrationRevision, ...]:
        """Return the full retained calibration history for one sensor."""
        return self.get(sensor_id).revisions

    def offset_for_revision(self, sensor_id: str, calibration_version: int) -> float:
        """Return the offset recorded for a specific calibration revision.

        An unknown revision -- older than any retained entry or newer than the
        current one -- is an explicit error rather than a zero offset.  Falling
        back to zero would let an updated registry silently reinterpret a
        historical observation during replay.
        """
        sensor = self.get(sensor_id)
        for revision in sensor.revisions:
            if revision.version == calibration_version:
                return revision.offset_c
        raise RackThermError(
            f"observation for sensor {sensor_id} references unknown calibration "
            f"revision {calibration_version}; known revisions: "
            f"{[item.version for item in sensor.revisions]}"
        )

    def calibrate(self, observation: Observation) -> Observation:
        sensor = self.get(observation.sensor_id)
        if not sensor.enabled:
            raise RackThermError(f"sensor is disabled: {sensor.sensor_id}")
        # Idempotent boundary: a value already calibrated for its recorded
        # revision passes through unchanged, so mixing historical replay with
        # live reads can never apply an offset twice.
        if observation.calibration_applied:
            return observation
        # Resolve the offset that was authoritative when the observation was
        # recorded.  A missing revision blocks verification instead of being
        # silently treated as a zero offset.
        offset = self.offset_for_revision(observation.sensor_id, observation.calibration_version)
        return replace(
            observation,
            temperature_c=observation.temperature_c + offset,
            calibration_applied=True,
        )


@dataclass(frozen=True, slots=True)
class AppendOutcome:
    accepted: bool
    duplicate: bool
    conflict: bool
    reason: str
    observation: Observation | None


class ObservationJournal:
    """Idempotent observation journal ordered by event time.

    An identity replay with identical bytes is harmless.  Reusing an identity
    for a different measurement is a conflict, not last-write-wins, because
    silently choosing one reading would make a historical estimate depend on
    arrival order.
    """

    def __init__(self, *, max_lateness_s: float = 30.0) -> None:
        if max_lateness_s < 0:
            raise RackThermError("max_lateness_s cannot be negative")
        self.max_lateness_s = float(max_lateness_s)
        self._lock = RLock()
        self._items: dict[tuple[str, str, int], Observation] = {}
        self._max_event_time = float("-inf")
        self._conflicts: list[tuple[Observation, Observation]] = []

    @property
    def watermark(self) -> float:
        if self._max_event_time == float("-inf"):
            return float("-inf")
        return self._max_event_time - self.max_lateness_s

    @property
    def conflicts(self) -> tuple[tuple[Observation, Observation], ...]:
        return tuple(self._conflicts)

    def append(self, observation: Observation) -> AppendOutcome:
        with self._lock:
            previous = self._items.get(observation.identity)
            if previous is not None:
                if previous == observation:
                    return AppendOutcome(False, True, False, "identical replay", previous)
                self._conflicts.append((previous, observation))
                return AppendOutcome(False, False, True, "identity reused with different content", None)
            if observation.event_time_s < self.watermark:
                return AppendOutcome(False, False, False, "observation is behind the closed watermark", None)
            self._items[observation.identity] = observation
            self._max_event_time = max(self._max_event_time, observation.event_time_s)
            return AppendOutcome(True, False, False, "accepted", observation)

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
