"""A constant air state over a start, for forced steps on pi without the JRA55-do files."""

from __future__ import annotations

import numpy as np

from fesom_jax.surface_forcing import StepForcing


def constant_air(s0, *, tair, shortwave, longwave, rain=0.0, wind=(6.0, -2.0), humidity=0.8, chl=0.1):
    """A ``StepForcing`` holding the air constant over the start ``s0``: ``tair`` [°C] (one value or one per node),
    the wind [m/s], the specific humidity at ``humidity`` of saturation at ``tair``, the radiation [W/m²] and the
    rain [m/s]; no snow, and the start's surface salinity as the monthly one."""
    sst = np.asarray(s0.T[:, 0], np.float64)
    full = lambda value: np.full_like(sst, value)                                  # noqa: E731
    tair = np.broadcast_to(np.asarray(tair, np.float64), sst.shape).copy()
    return StepForcing(u_air=full(wind[0]), v_air=full(wind[1]),
                       shum=humidity * 3.8e-3 * np.exp(17.27 * tair / (tair + 237.3)),
                       shortwave=full(shortwave), longwave=full(longwave), Tair=tair, prec_rain=full(rain),
                       prec_snow=full(0.0), Ssurf_month=np.asarray(s0.S[:, 0], np.float64), chl=full(chl))
