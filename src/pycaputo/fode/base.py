# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from pycaputo.derivatives import FractionalOperator
from pycaputo.stepping import (
    FractionalDifferentialEquationMethod,
    IntegratorCache,
    IntegratorState,
)
from pycaputo.typing import StateFunction

if TYPE_CHECKING:
    from pycaputo.history import History

log = logging.getLogger(__name__)


def estimate_dtinit[D: FractionalOperator, F: StateFunction](
    m: FractionalDifferentialEquationMethod[D, F],
    *,
    dtinit: float | None = None,
) -> float:
    if dtinit is not None:
        return dtinit

    dtinit = getattr(m.control, "dtinit", None)
    if dtinit is not None:
        return dtinit

    from pycaputo.controller import estimate_initial_time_step

    return estimate_initial_time_step(
        m.control.tstart,
        m.y0[0],
        m.source,
        m.smallest_derivative_order,
        trunc=m.order + 1,
    )


def make_history_for_method[D: FractionalOperator, F: StateFunction](
    m: FractionalDifferentialEquationMethod[D, F],
    history: History | None = None,
) -> History:
    if history is not None:
        return history

    from pycaputo.history import chunk_size_from_bytes, make_chunked_history

    c = m.control
    y0 = m.y0[0]
    if c.nsteps is not None:
        # NOTE: the initial condition plus one point per accepted step
        capacity = c.nsteps + 1
        growable = False
    else:
        # NOTE: the number of steps is unknown, so we start with a single chunk
        # and let the history grow as needed
        capacity = chunk_size_from_bytes(y0.shape, dtype=y0.dtype)
        growable = True

    return make_chunked_history(capacity, y0.shape, dtype=y0.dtype, growable=growable)


def make_integrator_state_default[
    D: FractionalOperator,
    F: StateFunction,
    C: IntegratorCache,
](
    m: FractionalDifferentialEquationMethod[D, F],
    history: History,
    cache: C,
    *,
    dtinit: float | None = None,
) -> IntegratorState[C]:
    return IntegratorState(
        n=0,
        t=m.control.tstart,
        dt=estimate_dtinit(m, dtinit=dtinit),
        y=m.y0[0],
        history=history,
        cache=cache,
        eest=0.0,
        q=0.0,
        trunc=None,
        nrejects=0,
    )


def perform_step_default[D: FractionalOperator, F: StateFunction, C: IntegratorCache](
    m: FractionalDifferentialEquationMethod[D, F],
    state: IntegratorState[C],
) -> IntegratorState[C]:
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
        state = replace(state, dt=dt)

        # advance solution
        acc = accumulate_init(m, state)
        for chunk in h.intervals():
            acc = accumulate_history(m, state, chunk, acc)
        result = advance_state(m, state, acc)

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
                    t=t + dt,
                    dt=dtnext,
                    y=result.y,
                    history=h.add(t + dt, result.storage),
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
