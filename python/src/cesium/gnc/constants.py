"""
Astronomical time constants: sidereal day/year, year lengths, Julian dates, and
time-system offsets.

General unit conversions and physical constants live in cesium.core.constants.

References
----------
- David A. Vallado, Fundamentals of Astrodynamics and Applications,
  4th Edition, p. 132.

All values are in SI units unless otherwise indicated.
"""

# Sidereal time

SIDEREAL_DAY_TO_SEC = 86164.090517
"""Sidereal day [s]. Source: Vallado 4e, p. 132."""

SEC_TO_SIDEREAL_DAY = 1 / SIDEREAL_DAY_TO_SEC
"""Seconds to sidereal days [sidereal day/s]"""


# Years

JULIAN_YEAR_TO_DAY = 365.25

YEAR_TO_DAY = 365.2421897
"""Tropical year [mean solar days]. Source: Vallado 4e, p. 132."""

DAY_TO_YEAR = 1 / YEAR_TO_DAY
"""Mean solar days to tropical years [year/day]"""

SIDEREAL_YEAR_TO_DAY = 365.256363
"""Sidereal year [mean solar days]. Source: Vallado 4e, p. 132."""

DAY_TO_SIDEREAL_YEAR = 1 / SIDEREAL_YEAR_TO_DAY
"""Mean solar days to sidereal years [year/day]"""

ANOMALISTIC_YEAR_TO_DAY = 365.259636
"""Anomalistic year [mean solar days]. Source: Vallado 4e, p. 132."""

DAY_TO_ANOMALISTIC_YEAR = 1 / ANOMALISTIC_YEAR_TO_DAY
"""Mean solar days to anomalistic years [year/day]"""


# Julian dates

JD_CENTURY_TO_DAY = 36525.0
"""Julian century [days]"""

J2000_JD = 2451545.0
"""J2000 epoch [Julian date, TT and TDB]"""


# Time systems

UTC_TO_GPS = 18
"""GPS minus UTC [s]. Valid for the current leap-second regime, not historical dates."""

TAI_TO_TT = 32.184
"""TT minus TAI [s]. Add to TAI to make TT """

GPS_TO_UTC = -UTC_TO_GPS
"""UTC minus GPS [s]. Valid for the current leap-second regime, not historical dates."""

UTC_TO_TAI = 37.0
"""TAI minus UTC, accumulated leap seconds (Delta AT) [s]; = UTC_TO_GPS + 19. In effect since
2017-01-01 and assumed for future epochs (no later leap second announced). Not historical."""
