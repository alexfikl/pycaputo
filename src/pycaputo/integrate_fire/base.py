# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast, override

import numpy as np
from scipy.special import gamma

from pycaputo import Solution
from pycaputo.derivatives import CaputoDerivative
from pycaputo.fode.caputo import L1Cache, _quadrature_l1_weights, _truncation_error
from pycaputo.history import make_in_memory_history
from pycaputo.stepping import (
    AdvanceResult,
    FractionalDifferentialEquationMethod,
    HistoryAccumulate,
    IntegratorState,
    accumulate_history,
    accumulate_init,
    advance_state,
    make_integrator_state,
    perform_step,
)

if TYPE_CHECKING:
    from pycaputo.history import History, HistoryView
    from pycaputo.typing import Array, Array1D, Array2D

log = logging.getLogger(__name__)

# {{{ model interface


class IntegrateFireModel(ABC):
    @abstractmethod
    def source(self, t: float, y: Array, /) -> Array:
        """Evaluate the right-hand side of the IF model."""

    @abstractmethod
    def source_jac(self, t: float, y: Array, /) -> Array:
        """Evaluate the Jacobian of the right-hand side of the IF model."""

    @abstractmethod
    def spiked(self, t: float, y: Array, /) -> float:
        """Check if the neuron has spiked.

        In most cases, this will simply be a delta of :math:`V - V_{peak}`, but
        it is generally left to the model itself to define how the spike is
        recognized.

        :returns: a positive value if the neuron spiked, a negative value
            if the neuron has not spiked yet and *0* if the spike threshold is
            achieved exactly.
        """

    @abstractmethod
    def reset(self, t: float, y: Array, /) -> Array:
        """Evaluate the reset values for the IF model.

        This function assumes that the neuron has spiked, i.e. that :meth:`spiked`
        returns a non-negative value. If this is not the case, the reset should
        not be applied.
        """

    # NOTE: this is here to satisfy the StateFunction protocol

    def __call__(self, t: float, y: Array, /) -> Array:
        """Evaluate the right-hand side of the IF model (see :meth:`source`)."""
        return self.source(t, y)


# }}}


# {{{ method


@dataclass(frozen=True)
class IntegrateFireAdvanceResult(AdvanceResult):
    spiked: bool
    """Flag to denote if the current accepted step was due to a spike."""
    dts: float
    """Time step taken by the method in case a spike occurred."""
    yspike: Array1D[np.floating[Any]]
    """Pre-reset state at the spike time, or an empty array if no spike occurred."""


@dataclass(frozen=True)
class IntegrateFireState(IntegratorState[L1Cache]):
    dtinit: float
    """Initial time step used to restart the evolution after a spike."""
    spiked: bool
    """Flag to denote if the last accepted step was due to a spike."""
    yspike: Array1D[np.floating[Any]]
    """Pre-reset state at the spike time, or an empty array if no spike occurred."""


@dataclass(frozen=True)
class IntegrateFireSolution(Solution):
    spikes: Array1D[np.integer[Any]]
    """Indices into :attr:`~pycaputo.Solution.t` and
    :attr:`~pycaputo.Solution.y` at which spikes occurred."""
    pre_spike_values: Array2D[np.floating[Any]]
    """Pre-reset states at the spike times, of shape ``(d, spikes.size)``."""


@dataclass(frozen=True)
class IntegrateFireMethod[F: IntegrateFireModel](
    FractionalDifferentialEquationMethod[CaputoDerivative, F]
):
    r"""A discretization of Integrate-and-Fire models using a fractional derivative.

    A generic Integrate-and-Fire model is given by

    .. math::

        D_C^\alpha[\mathbf{y}](t) = \mathbf{f}(t, \mathbf{y})

    together with a reset condition of the form

    .. math::

        \text{spiked}(t, \mathbf{y}) \ge 0
        \quad \text{then} \quad
        \mathbf{y} = \text{reset}(t, \mathbf{y}),

    where the ``spiked`` function and the ``reset`` functions are provided
    by the user. For example, a standard adaptive model has two variables
    :math:`(V, w)` and uses the reset condition

    .. math::

        V \ge V_{peak} \quad \text{then} \quad
        \begin{cases}
        V \gets V_r, \\
        w \gets w + b,
        \end{cases}

    so

    .. math::

        \begin{cases}
        \text{spiked}(t, [V, w]) = V - V_{peak}, \\
        \text{reset}(t, [V, w]) = (V_r, w + b)
        \end{cases}
    """

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            from pycaputo.derivatives import CaputoDerivative

            if not all(isinstance(d, CaputoDerivative) for d in self.ds):
                raise TypeError(f"Expected 'CaputoDerivative' operators: {self.ds}")

            if any(d.alpha > 1.0 or d.alpha < 0.0 for d in self.ds):
                raise ValueError(f"Expected 'alpha' in (0, 1): {self.derivative_order}")

            if self.implicit_solve is None:
                raise ValueError(
                    f"{type(self).__name__!r} is implicit and requires "
                    "an 'implicit_solve'"
                )

    @property
    @override
    def derivative_order(self) -> tuple[float, ...]:
        return tuple([d.alpha for d in self.ds])

    @property
    @override
    def order(self) -> float:
        return 1.0


@make_integrator_state.register(IntegrateFireMethod)
def _make_integrator_state_integrate_fire[F: IntegrateFireModel](
    m: IntegrateFireMethod[F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegrateFireState:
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
        n = m.control.nsteps or 512
        history = make_in_memory_history(n, y0.shape, dtype=y0.dtype)

    if history.size != 0:
        raise ValueError(f"'history' must be empty: got size={history.size}")

    if history.dtype != y0.dtype:
        raise ValueError(
            "'history' dtype does not match initial condition: "
            f"got {history.dtype} (expected {y0.dtype})"
        )

    history = history.add(t, np.zeros_like(y0))

    alpha = np.array([d.alpha for d in m.ds], dtype=y0.dtype)
    cache = L1Cache(alpha=alpha, g2m=gamma(2 - alpha))

    return IntegrateFireState(
        n=0,
        t=t,
        dt=dt,
        y=y0,
        history=history,
        cache=cache,
        eest=0.0,
        q=0.0,
        trunc=None,
        nrejects=0,
        dtinit=dt,
        spiked=False,
        yspike=np.empty(0, dtype=y0.dtype),
    )


@accumulate_init.register(IntegrateFireMethod)
def _accumulate_init_integrate_fire[F: IntegrateFireModel](
    m: IntegrateFireMethod[F],
    state: IntegrateFireState,
) -> HistoryAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return HistoryAccumulate(value)  # ty: ignore[invalid-argument-type]


@accumulate_history.register(IntegrateFireMethod)
def _accumulate_history_integrate_fire[F: IntegrateFireModel](
    m: IntegrateFireMethod[F],
    state: IntegrateFireState,
    chunk: HistoryView,
    acc: HistoryAccumulate,
) -> HistoryAccumulate:
    t = state.tnext
    omega = _quadrature_l1_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, chunk.storage[1:])

    return HistoryAccumulate(value)


@perform_step.register(IntegrateFireMethod)
def _perform_step_integrate_fire[F: IntegrateFireModel](
    m: IntegrateFireMethod[F],
    state: IntegrateFireState,
) -> IntegrateFireState:
    from pycaputo.controller import (
        AdaptiveController,
        StepEstimateError,
        evaluate_error_estimate,
        evaluate_timestep_accept,
        evaluate_timestep_factor,
        evaluate_timestep_reject,
    )

    c = m.control
    h = state.history
    t, dt, yprev = state.t, state.dt, state.y
    nrejects = 0

    while True:
        state = replace(state, dt=dt)
        tnext = t + dt

        # advance solution
        acc = accumulate_init(m, state)
        for chunk in h.intervals():
            acc = accumulate_history(m, state, chunk, acc)
        result = cast("IntegrateFireAdvanceResult", advance_state(m, state, acc))

        if result.spiked:
            # NOTE: a spike occurred, so we reset everything and restart with
            # the initial time step
            tnext = t + result.dts
            return replace(
                state,
                n=state.n + 1,
                t=tnext,
                dt=state.dtinit,
                y=result.y,
                history=h.add(tnext, result.storage),
                eest=0.0,
                q=1.0,
                trunc=result.trunc,
                nrejects=nrejects,
                spiked=True,
                yspike=result.yspike,
            )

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
                    spiked=False,
                    yspike=np.empty(0, dtype=yprev.dtype),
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


def advance_caputo_integrate_fire_l1[F: IntegrateFireModel](
    m: IntegrateFireMethod[F],
    state: IntegrateFireState,
    acc: HistoryAccumulate,
) -> tuple[IntegrateFireAdvanceResult, Array1D[np.floating[Any]]]:
    t = state.tnext
    dt = state.dt
    y = state.y

    c = dt**state.cache.alpha * state.cache.g2m

    assert m.implicit_solve is not None
    ynext = m.implicit_solve(t, y, c, y - c * acc.value)
    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, y)

    result = IntegrateFireAdvanceResult(
        ynext,
        trunc,
        ynext - y,
        spiked=False,
        dts=dt,
        yspike=np.empty(0, dtype=y.dtype),
    )

    return result, acc.value


# }}}


# {{{ advance helpers


def advance_caputo_integrate_fire_spike_linear(
    t: float,
    y: Array,
    ynext: Array,
    dt: float,
    *,
    v_peak: float,
    v_reset: float,
) -> IntegrateFireAdvanceResult:
    from pycaputo.integrate_fire.spikes import estimate_spike_time_linear

    # we have spiked, so we need to reconstruct our solution
    yprev = np.array([v_peak], dtype=y.dtype)
    yreset = np.array([v_reset], dtype=y.dtype)

    # estimate the time step used to get here
    ts = estimate_spike_time_linear(t, ynext[0], t - dt, y[0], v_peak)
    dts = float(ts - (t - dt))

    # set the truncation error to zero because we want to reset the next time
    # step to the maximum allowable value.
    trunc = np.zeros_like(y)

    return IntegrateFireAdvanceResult(
        yreset,
        trunc,
        yprev - y,
        spiked=True,
        dts=dts,
        yspike=yprev,
    )


# }}}


# {{{ fracevolve


def get_spikes(
    sol: IntegrateFireSolution,
) -> tuple[
    Array1D[np.floating[Any]],
    Array2D[np.floating[Any]],
    Array2D[np.floating[Any]],
]:
    """Get the spike times and the pre- and post-reset states.

    :returns: a tuple of spike times, pre-reset states, and post-reset states.
    """
    return sol.t[sol.spikes], sol.pre_spike_values, sol.y[:, sol.spikes]


def fracevolve[F: IntegrateFireModel](
    m: IntegrateFireMethod[F],
    *,
    dtinit: float | None = None,
    history: History | None = None,
    quiet: bool = False,
    log_per_step: int = 50,
) -> IntegrateFireSolution:
    """Evolve an integrate-and-fire method and capture spike information.

    The returned solution contains the accepted post-reset states. The
    :attr:`~IntegrateFireSolution.spikes` attribute contains indices into
    :attr:`~pycaputo.Solution.t` and :attr:`~pycaputo.Solution.y`, while
    :attr:`~IntegrateFireSolution.pre_spike_values` contains the corresponding
    pre-reset states.
    """
    from pycaputo.utils import TicTocTimer

    time = TicTocTimer()
    time.tic()

    integrator = make_integrator_state(m, history, dtinit=dtinit)

    ts = [integrator.t]
    ys = [integrator.y]
    spikes = []
    pre_spike_values = []

    while not m.control.finished(integrator.n, integrator.t):
        integrator = perform_step(m, integrator)

        if not quiet and integrator.n % log_per_step == 0:
            time.toc()
            log.info(
                "[%06d] t = %.5e dt = %.5e norm %.12e (%s)",
                integrator.n,
                integrator.t,
                integrator.dt,
                np.linalg.norm(integrator.y),
                time.short(),
            )
            time.tic()

        if integrator.spiked:  # ty: ignore[missing-attribute]
            spikes.append(len(ts))
            pre_spike_values.append(integrator.yspike)  # ty: ignore[missing-attribute]

        ts.append(integrator.t)
        ys.append(integrator.y)

    if pre_spike_values:
        yspike = np.array(pre_spike_values).T
    else:
        yspike = np.empty((m.y0[0].size, 0), dtype=m.y0[0].dtype)

    return IntegrateFireSolution(
        t=np.array(ts),
        y=np.array(ys).T,
        spikes=np.array(spikes, dtype=np.intp),
        pre_spike_values=yspike,
    )


# }}}
