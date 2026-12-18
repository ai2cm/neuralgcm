"""The unrolled-iteration barriers (:func:`fesom_jax.ops.iteration_barrier`), data-free.

``FESOM_BULK_ITER_BARRIER`` and ``FESOM_ICE_NEWTON_BARRIER`` put an optimization barrier between the iterations of the
bulk formulae's Monin-Obukhov loop and of the sea ice's skin-temperature Newton loop. Off, they add nothing to the
program. On, they add barriers, leave the values bitwise unchanged on a CPU, and change the gradient only by rounding:
the bulk formulae's cotangent sums are grouped differently. As in ``_identity_gates``, what is not exact (the gradient,
and the values on a GPU, whose fusions may differ) is judged against a negligible input perturbation's effect."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing, ice_thermo
from fesom_jax.ice import IceConfig
from fesom_jax.tests._identity_gates import FWD_FRACTION_OF_PROBE, PROBE, on_cpu

# A few nodes spanning cold to warm air, light to strong wind, stable to unstable.
BULK_ARGS = tuple(np.asarray(values, np.float64) for values in (
    [-5.0, 5.0, 15.0, 25.0],            # air temperature, °C
    [2e-3, 5e-3, 1e-2, 1.8e-2],         # specific humidity, kg/kg
    [3.0, 8.0, -12.0, 0.5],             # wind, m/s
    [1.0, -4.0, 6.0, 2.0],
    [-1.0, 6.0, 14.0, 27.0],            # ocean surface temperature, °C
    [0.1, 0.0, -0.2, 0.05],             # surface current, m/s
    [0.0, 0.1, 0.05, -0.1],
))

# Ice classes from thin to thick, with and without snow, and one ice-free lane.
ICE_ARGS = tuple(np.asarray(values, np.float64) for values in (
    [0.5, 1.0, 2.0, 0.0],               # ice thickness, m
    [0.1, 0.0, 0.3, 0.0],               # snow thickness, m
    [-5.0, -2.0, -15.0, -1.0],          # skin temperature, °C
    [-10.0, -3.0, -25.0, 0.0],          # air temperature, °C
    [1e-3, 2e-3, 3e-4, 3e-3],           # specific humidity, kg/kg
    [100.0, 0.0, 250.0, 50.0],          # shortwave, W/m²
    [250.0, 300.0, 180.0, 280.0],       # longwave, W/m²
    [5.0, 8.0, 2.0, 10.0],              # wind speed, m/s
    [34.0, 33.0, 30.0, 35.0],           # ocean surface salinity, psu
    [1.75e-3] * 4,                      # Stanton number
    [1.75e-3] * 4,                      # Dalton number
))

LOOPS = {
    "FESOM_BULK_ITER_BARRIER": (forcing.ncar_ocean_fluxes_mode, BULK_ARGS),
    "FESOM_ICE_NEWTON_BARRIER": (lambda *args: ice_thermo._budget(IceConfig(), *args), ICE_ARGS),
}


def _trace(loop, args):
    """The loop's program and its jitted outputs, traced afresh: the switch is read at trace time."""
    program = jax.make_jaxpr(lambda *a: loop(*a))(*args)
    outputs = jax.jit(lambda *a: loop(*a))(*args)
    return str(program), outputs


def _gradient(loop, args):
    """The gradient of the sum of the loop's outputs with respect to every input, traced afresh."""
    total = lambda *a: sum(jnp.sum(output) for output in loop(*a))  # noqa: E731
    return [np.asarray(g) for g in jax.jit(jax.grad(total, argnums=tuple(range(len(args)))))(*args)]


def _probed(args):
    """The inputs changed by a negligible PROBE, relative."""
    return tuple(arg * (1.0 + PROBE) for arg in args)


def _assert_within_the_probe(on, off, probed, what):
    """Each array of ``on`` within ``FWD_FRACTION_OF_PROBE`` of what the probe moves that array (exactly ``off``
    where the probe does not move it), so that arrays of different sizes are each held to their own scale."""
    responses = []
    for index, (x, y, p) in enumerate(zip(on, off, probed, strict=True)):
        x, y, p = np.asarray(x), np.asarray(y), np.asarray(p)
        response, gap = float(np.abs(p - y).max()), float(np.abs(x - y).max())
        responses.append(response)
        if response == 0.0:
            np.testing.assert_array_equal(x, y, err_msg=f"{what} {index}: the probe does not move it")
        else:
            assert gap <= FWD_FRACTION_OF_PROBE * response, f"{what} {index}: moved {gap:.2e}, probe {response:.2e}"
    assert max(responses) > 0.0, f"{what}: the probe moves nothing, so there is nothing to compare against"


@pytest.mark.parametrize("switch", list(LOOPS))
def test_the_switch_adds_barriers_and_keeps_the_values(monkeypatch, switch):
    loop, args = LOOPS[switch]
    monkeypatch.delenv(switch, raising=False)
    program_off, outputs_off = _trace(loop, args)
    monkeypatch.setenv(switch, "1")
    program_on, outputs_on = _trace(loop, args)

    assert "optimization_barrier" not in program_off
    assert "optimization_barrier" in program_on
    if on_cpu():
        for off, on in zip(outputs_off, outputs_on, strict=True):
            np.testing.assert_array_equal(np.asarray(on), np.asarray(off))
    else:
        monkeypatch.delenv(switch)
        _, probed = _trace(loop, _probed(args))
        _assert_within_the_probe(outputs_on, outputs_off, probed, "the values")


@pytest.mark.parametrize("switch", list(LOOPS))
def test_the_switch_changes_the_gradient_only_by_rounding(monkeypatch, switch):
    loop, args = LOOPS[switch]
    monkeypatch.delenv(switch, raising=False)
    off = _gradient(loop, args)
    probed = _gradient(loop, _probed(args))
    monkeypatch.setenv(switch, "1")
    on = _gradient(loop, args)
    _assert_within_the_probe(on, off, probed, "the gradient")
