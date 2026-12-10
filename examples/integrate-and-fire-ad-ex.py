# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

# This model is taken from [Naud2008] with the same parameters
#
# .. [Naud2008] R. Naud, N. Marcille, C. Clopath, W. Gerstner,
#       *Firing Patterns in the Adaptive Exponential Integrate-and-Fire Model*,
#       Biological Cybernetics, Vol. 99, pp. 335--347, 2008,
#       `DOI <https://doi.org/10.1007/s00422-008-0264-7>`__.

from __future__ import annotations

import logging

import numpy as np

from pycaputo.derivatives import CaputoDerivative as D
from pycaputo.integrate_fire import ad_ex
from pycaputo.utils import set_up_logging

set_up_logging()
log = logging.getLogger(__name__)

# {{{ model

# time interval
tstart, tfinal = 0.0, 64.0
# fractional order
alpha = 0.999, 0.999

name = "Naud4h"
param = ad_ex.get_ad_ex_parameters(name)
model = ad_ex.AdExModel(param.nondim(alpha))

log.info("Parameters:\n%s", model.param)

# }}}

# {{{ setup

from pycaputo.controller import Controller, make_jannelli_controller

# initial condition
rng = np.random.default_rng(seed=42)
y0 = np.array([
    rng.uniform(model.param.v_reset - 10, model.param.v_reset),
    rng.uniform(),
])

dtinit = 1.0e-1
dtmin = 1.0e-5
c: Controller = make_jannelli_controller(
    tstart,
    tfinal,
    dtmin=dtmin,
    chimin=0.01,
    chimax=0.1,
)

stepper = ad_ex.CaputoAdExIntegrateFireL1Model(
    ds=(D(alpha[0]), D(alpha[1])),
    control=c,
    y0=(y0,),
    source=model,
    implicit_solve=ad_ex.AdExIntegrateFireSolver(model),
)

# }}}

# {{{ evolution

from pycaputo.integrate_fire import fracevolve

solution = fracevolve(stepper, dtinit=dtinit)

# }}}

# {{{ plotting

try:
    import matplotlib  # ruff:ignore[unused-import]
except ImportError as exc:
    raise SystemExit(0) from exc

from pycaputo.utils import figure, set_recommended_matplotlib

set_recommended_matplotlib()

# vectorize variables
s = solution.spikes
t = solution.t
y = solution.y
pre_spike = solution.pre_spike_values

# re-dimensionalize
ref = model.param.ref
t = ref.time(t)
y = ref.var(y)
pre_spike = ref.var(pre_spike)

basename = (
    f"integrate-fire-adex-{name.lower()}-{1000 * alpha[0]:.0f}-{1000 * alpha[1]:.0f}"
)
with figure(f"{basename}-v") as fig:
    ax = fig.gca()

    ax.plot(t, y[0], lw=3)
    ax.axhline(param.v_peak, color="k", ls="-")
    ax.axhline(param.v_reset, color="k", ls="--")
    ax.plot(t[s], pre_spike[0], "rv")
    ax.plot(t[s], y[0][s], "r^")

    ax.set_xlabel("$t$")
    ax.set_ylabel("$V$")

with figure(f"{basename}-w") as fig:
    ax = fig.gca()

    ax.plot(t, y[1], lw=3)
    ax.plot(t[s], pre_spike[1], "r^")
    ax.plot(t[s], y[1][s], "rv")

    ax.set_xlabel("$t$")
    ax.set_ylabel("$w$")

with figure(f"{basename}-dt") as fig:
    ax = fig.gca()

    ax.semilogy(t[:-1], np.diff(t))
    ax.axhline(dtinit, color="k", ls="--")
    ax.axhline(dtmin, color="k", ls="--")
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\Delta t$")

# }}}
