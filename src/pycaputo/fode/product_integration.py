# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from pycaputo.derivatives import FractionalOperator
from pycaputo.stepping import (
    FractionalDifferentialEquationMethod,
    IntegratorState,
    make_integrator_state,
    perform_step,
)
from pycaputo.typing import StateFunction

if TYPE_CHECKING:
    from pycaputo.history import History

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProductIntegrationMethod[D: FractionalOperator, F: StateFunction](
    FractionalDifferentialEquationMethod[D, F]
):
    """A generic class of methods based on Product Integration."""


@make_integrator_state.register(ProductIntegrationMethod)
def _make_integrator_state_pi[D: FractionalOperator, F: StateFunction](
    m: FractionalDifferentialEquationMethod[D, F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState:
    state = _make_integrator_state(m, history, dtinit=dtinit)
    return replace(
        state, history=state.history.add(state.t, m.source(state.t, state.y))
    )


def _make_integrator_state[D: FractionalOperator, F: StateFunction](
    m: FractionalDifferentialEquationMethod[D, F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState:
    from pycaputo.controller import estimate_initial_time_step

    t = m.control.tstart
    y0 = m.y0[0]

    if dtinit is None:
        # NOTE: mostly for fixed step size controllers
        dtinit = getattr(m.control, "dtinit", None)

    if dtinit is None:
        dt = estimate_initial_time_step(
            t, y0, m.source, m.smallest_derivative_order, trunc=m.order + 1
        )
    else:
        dt = dtinit

    if history is None:
        from pycaputo.history import make_in_memory_history

        n = m.control.nsteps or 512
        history = make_in_memory_history(n, y0.shape, dtype=y0.dtype)

    return IntegratorState(
        n=0,
        t=t,
        dt=dt,
        y=y0,
        history=history,
        eest=0.0,
        q=0.0,
        trunc=np.zeros_like(y0),
        nrejects=0,
    )


@perform_step.register(ProductIntegrationMethod)
def _perform_step_pi[D: FractionalOperator, F: StateFunction](
    m: FractionalDifferentialEquationMethod[D, F],
    state: IntegratorState,
) -> IntegratorState:
    from pycaputo.controller import (
        AdaptiveController,
        StepEstimateError,
        evaluate_error_estimate,
        evaluate_timestep_accept,
        evaluate_timestep_factor,
        evaluate_timestep_reject,
    )
    from pycaputo.stepping import accumulate_history, accumulate_init, advance_state

    c = m.control
    h = state.history
    t, dt, yprev = state.t, state.dt, state.y
    nrejects = 0

    while True:
        tnext = t + dt

        # advance solution
        acc = accumulate_init(m, h)
        for chunk in h.intervals():
            acc = accumulate_history(m, tnext, chunk, acc)
        result = advance_state(m, tnext, yprev, acc, dt)

        # determine the next time step
        try:
            # estimate error
            eest = evaluate_error_estimate(c, m, result.trunc, result.y, yprev)
            accepted = eest <= 1.0

            # estimate time step factor using the error
            q = evaluate_timestep_factor(c, m, eest)

            # finally estimate a good dt for the next step
            tmp_state = {"t": t, "n": state.n, "y": yprev, "eest": eest}
            if accepted:
                dtnext = evaluate_timestep_accept(c, m, q, dt, tmp_state)
                return replace(
                    state,
                    n=state.n + 1,
                    t=tnext,
                    dt=dtnext,
                    y=result.y,
                    history=h.add(tnext, result.storage),
                    eest=eest,
                    q=q,
                    trunc=result.trunc,
                    nrejects=nrejects,
                )
            else:
                nrejects += 1
                dt = evaluate_timestep_reject(c, m, q, dt, tmp_state)
        except StepEstimateError as exc:
            log.error("Failed to estimate timestep.", exc_info=exc)
            nrejects += 1

            # NOTE: some fallback for adaptive methods
            if isinstance(c, AdaptiveController):
                dt = c.safety_factor * dt

                if nrejects >= c.max_rejects:
                    raise
