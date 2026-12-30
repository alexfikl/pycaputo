# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from pycaputo.utils import set_up_logging

if TYPE_CHECKING:
    from pycaputo.typing import Array1D, Array2D

set_up_logging()
log = logging.getLogger(__name__)

# {{{ Lorenz


def lorenz(
    t: float, y: Array1D[np.floating[Any]], *, sigma: float, rho: float, beta: float
) -> Array1D[np.floating[Any]]:
    return np.array([
        sigma * (y[1] - y[0]),
        y[0] * (rho - y[2]) - y[1],
        y[0] * y[1] - beta * y[2],
    ])


def lorenz_jac(
    t: float, y: Array1D[np.floating[Any]], *, sigma: float, rho: float, beta: float
) -> Array2D[np.floating[Any]]:
    # J_{ij} = d f_i / d y_j
    return np.array([
        [-sigma, sigma, 0],
        [rho - y[2], -1, -y[0]],
        [y[1], y[0], -beta],
    ])


# }}}

# {{{ solve

from pycaputo.controller import make_fixed_controller
from pycaputo.derivatives import CaputoDerivative as D
from pycaputo.fode import caputo
from pycaputo.implicit import ScipySolver

# NOTE: example taken from Figure 1 in https://doi.org/10.1103/PhysRevLett.91.034101
alpha = (0.99, 0.99, 0.99)
sigma = 10.0
rho = 28.0
beta = 8.0 / 3.0
y0 = np.array([10.0, 0.0, 10.0])

source = partial(lorenz, sigma=sigma, rho=rho, beta=beta)
source_jac = partial(lorenz_jac, sigma=sigma, rho=rho, beta=beta)
stepper = caputo.WeightedEuler(
    ds=tuple(D(a) for a in alpha),
    control=make_fixed_controller(1.0e-3, tstart=0.0, tfinal=25.0),
    source=source,
    implicit_solve=ScipySolver(source, source_jac),
    y0=(y0,),
    theta=0.5,
)

from pycaputo import fracevolve

solution = fracevolve(stepper)


# }}}


# {{{ plot

try:
    import matplotlib  # ruff:ignore[unused-import]
except ImportError as exc:
    raise SystemExit(0) from exc

from pycaputo.utils import figure, set_recommended_matplotlib

set_recommended_matplotlib()
y = solution.y

with figure("lorenz-cycle-xy") as fig:
    ax = fig.gca()

    ax.plot(y[0], y[1], ls="--")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")

with figure("lorenz-cycle-xz") as fig:
    ax = fig.gca()

    ax.plot(y[0], y[2], ls="--")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$z$")

with figure("lorenz-cycle-yz") as fig:
    ax = fig.gca()

    ax.plot(y[1], y[2], ls="--")
    ax.set_xlabel("$y$")
    ax.set_ylabel("$z$")

# }}}
