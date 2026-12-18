"""Unit conversion helpers with explicit dimensional validation."""

from __future__ import annotations

import math

from impacttrace.physics.constants import (
    AU_M,
    DAY_S,
    M_EARTH_KG,
    M_SUN_KG,
    R_EARTH_M,
    YEAR_S,
)
from impacttrace.schemas.common import ErrorCode, ImpactTraceError


_MASS_TO_KG = {
    "kg": 1.0,
    "g": 1e-3,
    "M_earth": M_EARTH_KG,
    "M_sun": M_SUN_KG,
}

_LENGTH_TO_M = {
    "m": 1.0,
    "km": 1e3,
    "cm": 1e-2,
    "R_earth": R_EARTH_M,
    "AU": AU_M,
}

_SPEED_TO_M_S = {
    "m/s": 1.0,
    "km/s": 1e3,
    "cm/s": 1e-2,
}

_TIME_TO_S = {
    "s": 1.0,
    "h": 3600.0,
    "hr": 3600.0,
    "day": DAY_S,
    "yr": YEAR_S,
}

_ANGLE_TO_RAD = {
    "rad": 1.0,
    "deg": math.pi / 180.0,
}


def _convert(value: float, from_unit: str, to_unit: str, table: dict[str, float], dim: str) -> float:
    """Convert a scalar value between two units in the same physical dimension table.

    Args:
        value: Numeric magnitude in `from_unit`.
        from_unit: Source unit identifier.
        to_unit: Target unit identifier.
        table: Mapping from unit names to SI scale factors.
        dim: Dimension label used in validation errors.

    Returns:
        Converted numeric value in `to_unit`.

    Raises:
        ValueError: If either unit is unsupported for `dim`.
    """
    if not math.isfinite(value):
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            f"Non-finite {dim} value: {value}",
            context={"dimension": dim, "from_unit": from_unit},
        )
    if from_unit not in table or to_unit not in table:
        raise ImpactTraceError(
            ErrorCode.UNIT_ERROR,
            f"Unsupported {dim} unit conversion: '{from_unit}' -> '{to_unit}'",
            context={"dimension": dim, "supported_units": sorted(table.keys())},
        )
    return value * (table[from_unit] / table[to_unit])


def convert_mass(value: float, from_unit: str, to_unit: str = "kg") -> float:
    """Convert a planetary mass between `kg`, `M_earth`, `M_mars`, `M_moon`, and `g`.

    Args:
        value: Mass magnitude in `from_unit`.
        from_unit: Source mass unit.
        to_unit: Destination mass unit (default `kg`).

    Returns:
        Mass converted to `to_unit`.
    """
    return _convert(value, from_unit, to_unit, _MASS_TO_KG, "mass")


def convert_length(value: float, from_unit: str, to_unit: str = "m") -> float:
    """Convert a length or radius between `m`, `km`, `cm`, `R_earth`, and `AU`.

    Args:
        value: Length magnitude in `from_unit`.
        from_unit: Source length unit.
        to_unit: Destination length unit (default `m`).

    Returns:
        Length converted to `to_unit`.
    """
    return _convert(value, from_unit, to_unit, _LENGTH_TO_M, "length")


def convert_speed(value: float, from_unit: str, to_unit: str = "m/s") -> float:
    """Convert a speed between `m/s`, `km/s`, and `cm/s`.

    Args:
        value: Speed magnitude in `from_unit`.
        from_unit: Source speed unit.
        to_unit: Destination speed unit (default `m/s`).

    Returns:
        Speed converted to `to_unit`.
    """
    return _convert(value, from_unit, to_unit, _SPEED_TO_M_S, "speed")


def convert_time(value: float, from_unit: str, to_unit: str = "s") -> float:
    """Convert a duration between `s`, `min`, `hr`, `day`, and `yr`.

    Args:
        value: Time magnitude in `from_unit`.
        from_unit: Source time unit.
        to_unit: Destination time unit (default `s`).

    Returns:
        Duration converted to `to_unit`.
    """
    return _convert(value, from_unit, to_unit, _TIME_TO_S, "time")


def convert_angle(value: float, from_unit: str, to_unit: str = "rad") -> float:
    """Convert an angle between `deg` and `rad`.

    Args:
        value: Angle magnitude in `from_unit`.
        from_unit: Source angle unit (`deg` or `rad`).
        to_unit: Destination angle unit (default `rad`).

    Returns:
        Angle converted to `to_unit`.
    """
    return _convert(value, from_unit, to_unit, _ANGLE_TO_RAD, "angle")
