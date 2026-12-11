# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from pycaputo import fracevolve
from pycaputo.controller import make_fixed_controller
from pycaputo.derivatives import CaputoDerivative
from pycaputo.fode.caputo import L1, PECE, ForwardEuler, Trapezoidal

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

    from pycaputo import Solution
    from pycaputo.typing import Array1D

# {{{ problem setup


def source(t: float, y: Array1D[np.floating[Any]]) -> Array1D[np.floating[Any]]:
    return np.array(-y + np.sin(t), dtype=y.dtype)


@dataclass(frozen=True)
class DiagonalSolver:
    lam: float = 1.0

    def __call__(
        self,
        t: float,
        y0: Array1D[np.floating[Any]],
        c: Array1D[np.floating[Any]],
        r: Array1D[np.floating[Any]],
    ) -> Array1D[np.floating[Any]]:
        return (r + c * np.sin(t)) / (1.0 + self.lam * c)


def make_method(name: str, *, dof: int, nsteps: int) -> Any:
    s = DiagonalSolver()
    c = make_fixed_controller(1.0 / nsteps, tstart=0.0, tfinal=1.0)
    ds = tuple(CaputoDerivative(0.5) for _ in range(dof))
    y0 = (np.ones(dof),)

    if name == "ForwardEuler":
        return ForwardEuler(ds=ds, control=c, source=source, y0=y0, implicit_solve=s)
    elif name == "Trapezoidal":
        return Trapezoidal(ds=ds, control=c, source=source, y0=y0, implicit_solve=s)
    elif name == "PECE":
        return PECE(
            ds=ds,
            control=c,
            source=source,
            y0=y0,
            implicit_solve=s,
            corrector_iterations=1,
        )
    elif name == "L1":
        return L1(ds=ds, control=c, source=source, y0=y0, implicit_solve=s)
    else:
        raise ValueError(f"unknown method: {name!r}")


# }}}


# {{{ test_fode_caputo

METHODS = ("ForwardEuler", "Trapezoidal", "PECE", "L1")

SIZES = (
    (10, 512),
    (10, 1024),
    (10, 2048),
    (10, 4096),
    (1, 512),
    (100, 512),
    (1000, 512),
)


@pytest.mark.benchmark(group="fode")
@pytest.mark.parametrize(
    ("method", "dof", "nsteps"),
    [
        pytest.param(method, dof, nsteps, id=f"{method}-dof{dof}-N{nsteps}")
        for method in METHODS
        for dof, nsteps in SIZES
    ],
)
def test_caputo_fode(
    method: str,
    dof: int,
    nsteps: int,
    benchmark: BenchmarkFixture,
) -> None:
    m = make_method(method, dof=dof, nsteps=nsteps)
    dtinit = getattr(m.control, "dt", None)

    result: dict[str, Solution] = {}

    def run() -> None:
        result["sol"] = fracevolve(m, dtinit=dtinit, quiet=True)

    benchmark.extra_info["method"] = method
    benchmark.extra_info["dof"] = dof
    benchmark.extra_info["nsteps"] = nsteps
    benchmark.extra_info["alpha"] = 0.5
    # NOTE: peak size of a single (n, dof) float64 weight temporary
    benchmark.extra_info["weight_temp_bytes"] = nsteps * dof * 8

    # NOTE: `pedantic` with a single iteration: the larger cases take
    # seconds per run, and auto-calibration would repeat them many times.
    benchmark.pedantic(run, rounds=7, iterations=1, warmup_rounds=1)

    sol = result["sol"]
    assert sol.t.size == nsteps + 1
    assert sol.y.shape == (dof, nsteps + 1)
    assert np.all(np.isfinite(sol.y))


# }}}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        pytest.main([__file__])
