"""Versioned input codecs.

Version 1 is retained as a real compatibility path.  It stores temperatures
in milli-Celsius and positions as rack-unit coordinates without an explicit
face.  Version 2 is the canonical external form.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from racktherm.model import (
    CalibrationRevision,
    Observation,
    Position,
    Quality,
    RackThermError,
    Sensor,
    SensorKind,
    to_dict,
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RackThermError(f"{name} must be an object")
    return value


def _required(data: Mapping[str, Any], key: str) -> Any:
    if key not in data:
        raise RackThermError(f"missing required field: {key}")
    return data[key]


def _decode_calibration_history(data: Mapping[str, Any]) -> tuple[CalibrationRevision, ...]:
    raw = data.get("calibration_history")
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw:
        raise RackThermError("calibration_history must be a non-empty array")
    history: list[CalibrationRevision] = []
    for item in raw:
        entry = _mapping(item, "calibration_history entry")
        history.append(CalibrationRevision(
            version=int(_required(entry, "calibration_version")),
            offset_c=float(_required(entry, "calibration_offset_c")),
        ))
    return tuple(history)


def decode_sensor(value: Mapping[str, Any], *, version: int) -> Sensor:
    data = _mapping(value, "sensor")
    if version == 1:
        position = Position(
            rack=str(_required(data, "rack")),
            u=float(_required(data, "rack_unit")),
            face=str(data.get("face", "front")),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
        )
        raw_kind = str(data.get("type", "inlet"))
        offset = float(data.get("offset_milli_c", 0.0)) / 1000.0
        calibration_version = int(data.get("calibration_revision", 1))
        # Legacy layouts carry only the current revision; the historical
        # revisions are reconstructed by the registry on later upserts.
        calibration_history: tuple[CalibrationRevision, ...] = ()
    elif version == 2:
        position_data = _mapping(_required(data, "position"), "position")
        position = Position(
            rack=str(_required(position_data, "rack")),
            u=float(_required(position_data, "u")),
            face=str(_required(position_data, "face")),
            x=float(position_data.get("x", 0.0)),
            y=float(position_data.get("y", 0.0)),
        )
        raw_kind = str(_required(data, "kind"))
        offset = float(data.get("calibration_offset_c", 0.0))
        calibration_version = int(data.get("calibration_version", 1))
        calibration_history = _decode_calibration_history(data)
    else:
        raise RackThermError(f"unsupported layout version: {version}")
    try:
        kind = SensorKind(raw_kind)
    except ValueError as exc:
        raise RackThermError(f"unsupported sensor kind: {raw_kind}") from exc
    return Sensor(
        sensor_id=str(_required(data, "sensor_id")),
        position=position,
        kind=kind,
        calibration_offset_c=offset,
        calibration_version=calibration_version,
        enabled=bool(data.get("enabled", True)),
        calibration_history=calibration_history,
    )


def decode_layout(document: Mapping[str, Any]) -> tuple[int, tuple[Sensor, ...]]:
    data = _mapping(document, "layout")
    version = int(data.get("version", 1))
    raw_sensors = _required(data, "sensors")
    if not isinstance(raw_sensors, list):
        raise RackThermError("layout sensors must be an array")
    sensors = tuple(decode_sensor(item, version=version) for item in raw_sensors)
    if len({item.sensor_id for item in sensors}) != len(sensors):
        raise RackThermError("layout contains duplicate sensor ids")
    return version, sensors


def decode_observation(value: Mapping[str, Any]) -> Observation:
    data = _mapping(value, "observation")
    version = int(data.get("version", 1))
    if version == 1:
        temperature_c = float(_required(data, "temperature_milli_c")) / 1000.0
        event_time_s = float(_required(data, "timestamp_ms")) / 1000.0
        received_time_s = float(data.get("received_ms", data["timestamp_ms"])) / 1000.0
        source_id = str(data.get("collector", "legacy"))
        quality_value = str(data.get("quality", "good")).lower()
        calibration_version = int(data.get("calibration_revision", 1))
    elif version == 2:
        temperature_c = float(_required(data, "temperature_c"))
        event_time_s = float(_required(data, "event_time_s"))
        received_time_s = float(data.get("received_time_s", event_time_s))
        source_id = str(data.get("source_id", "default"))
        quality_value = str(data.get("quality", "good")).lower()
        calibration_version = int(data.get("calibration_version", 1))
    else:
        raise RackThermError(f"unsupported observation version: {version}")
    try:
        quality = Quality(quality_value)
    except ValueError as exc:
        raise RackThermError(f"unsupported observation quality: {quality_value}") from exc
    return Observation(
        sensor_id=str(_required(data, "sensor_id")),
        sequence=int(_required(data, "sequence")),
        event_time_s=event_time_s,
        received_time_s=received_time_s,
        temperature_c=temperature_c,
        quality=quality,
        source_version=version,
        calibration_version=calibration_version,
        source_id=source_id,
    )


def encode_observation(observation: Observation, *, version: int = 2) -> dict[str, Any]:
    if version == 1:
        return {
            "version": 1,
            "sensor_id": observation.sensor_id,
            "sequence": observation.sequence,
            "timestamp_ms": round(observation.event_time_s * 1000),
            "received_ms": round(observation.received_time_s * 1000),
            "temperature_milli_c": round(observation.temperature_c * 1000),
            "quality": observation.quality.value,
            "collector": observation.source_id,
            "calibration_revision": observation.calibration_version,
        }
    if version != 2:
        raise RackThermError(f"unsupported output version: {version}")
    result = to_dict(observation)
    result["version"] = result.pop("source_version")
    # Internal calibration bookkeeping never leaves the process boundary.
    result.pop("calibration_applied", None)
    return result


def decode_observation_stream(values: Iterable[Mapping[str, Any]]) -> tuple[Observation, ...]:
    return tuple(decode_observation(value) for value in values)
