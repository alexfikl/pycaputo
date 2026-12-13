# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING, Any, override

import numpy as np
from scipy.special import gamma

from pycaputo.derivatives import CaputoDerivative
from pycaputo.history import History, HistoryView  # ruff: ignore[typing-only-first-party-import]
from pycaputo.stepping import (
    AdvanceResult,
    FractionalDifferentialEquationMethod,
    HistoryAccumulate,
    IntegratorCache,
    IntegratorState,
    accumulate_history,
    accumulate_init,
    advance_state,
    make_integrator_state,
    perform_step,
)
from pycaputo.typing import Array1D, Array2D, StateFunction

if TYPE_CHECKING:
    from pycaputo.controller import Controller

log = logging.getLogger(__name__)


# {{{ weights


def _update_caputo_initial_condition(
    out: Array1D[np.floating[Any]],
    y0: tuple[Array1D[np.floating[Any]], ...],
    t: float,
) -> Array1D[np.floating[Any]]:
    """Adds the appropriate initial conditions to *out*."""
    for k, y0k in enumerate(y0):
        out += t**k / gamma(k + 1) * y0k

    return out


def _truncation_error(
    c: Controller,
    alpha: Array1D[np.floating[Any]],
    t: float,
    y: Array1D[np.floating[Any]],
    tprev: float,
    yprev: Array1D[np.floating[Any]],
) -> Array1D[np.floating[Any]] | None:
    if not c.is_adaptive:
        return None

    from pycaputo.controller import JannelliIntegralController

    # FIXME: this should not be our job: either let the controller or the method
    # figure out how to compute the truncation error estimates.
    assert t > tprev
    if isinstance(c, JannelliIntegralController):
        trunc = np.array(
            gamma(1 + alpha)
            * (t - tprev) ** alpha
            / (t**alpha - tprev**alpha)
            * np.abs(y - yprev)
        )
    else:
        raise TypeError(f"Unsupported controller type: {type(c)}")

    return trunc


def _quadrature_rectangular_weights[F: StateFunction](
    cache: CaputoProductIntegrationCache,
    t: float,
    ts: Array1D[np.floating[Any]],
) -> Array2D[np.floating[Any]]:
    alpha = cache.alpha
    g1p = cache.g1p

    dt = (t - ts).reshape(-1, 1)
    omega = (dt[:-1] ** alpha - dt[1:] ** alpha) / g1p

    return omega


def _quadrature_rectangular_last_weight[F: StateFunction](
    cache: CaputoProductIntegrationCache,
    dt: float,
) -> Array1D[np.floating[Any]]:
    return dt**cache.alpha / cache.g1p


def _quadrature_trapezoidal_weights[F: StateFunction](
    cache: CaputoProductIntegrationCache,
    t: float,
    ts: Array1D[np.floating[Any]],
) -> Array2D[np.floating[Any]]:
    if ts.size < 2:
        return np.zeros((ts.size, cache.alpha.size), dtype=ts.dtype)

    # get time history
    s = (t - ts).reshape(-1, 1)
    dt = np.diff(ts).reshape(-1, 1)

    alpha = cache.alpha
    g1p = cache.g1p
    g2p = cache.g2p

    # compute integrals
    I00 = s[0] ** alpha / g1p
    I01 = s[-1] ** alpha / g1p
    I1 = s ** (1.0 + alpha) / g2p

    # compute weights: see Equation 6 in [Garrappa2015b]
    omega = np.empty((ts.size, alpha.size), dtype=I1.dtype)
    omega[0] = I1[1] / dt[0] + I00 - I1[0] / dt[0]
    omega[1:-1] = (I1[2:] - I1[1:-1]) / dt[1:] + (I1[:-2] - I1[1:-1]) / dt[:-1]
    omega[-1] = I1[-2] / dt[-1] - I01 - I1[-1] / dt[-1]

    return omega


def _quadrature_trapezoidal_last_weight[F: StateFunction](
    cache: CaputoProductIntegrationCache,
    dt: float,
) -> Array1D[np.floating[Any]]:
    return dt**cache.alpha / cache.g2p


def _quadrature_trapezoidal_extrapolate[F: StateFunction](
    cache: CaputoProductIntegrationCache,
    t0: float | np.floating[Any],
    t1: np.floating[Any],
    fm1: Array1D[np.floating[Any]],
    t2: np.floating[Any],
    fm2: Array1D[np.floating[Any]],
) -> Array1D[np.floating[Any]]:
    alpha = cache.alpha
    g1p = cache.g1p
    g2p = cache.g2p

    # NOTE: this is a second-order extrapolation from (t[n - 2], t[n - 1])
    ts = t0 - t1
    dt2 = t1 - t2

    omegal = -(ts ** (1 + alpha)) / g2p / dt2
    result = omegal * fm2

    omegar = (ts ** (1 + alpha)) / g2p / dt2 + ts**alpha / g1p
    result += omegar * fm1

    return result


def _quadrature_l1_weights(
    cache: L1Cache, t: float, ts: Array1D[np.floating[Any]]
) -> Array2D[np.floating[Any]]:
    alpha = cache.alpha
    g2m = cache.g2m

    s = (t - ts).reshape(-1, 1)
    dt = np.diff(ts).reshape(-1, 1)

    # NOTE: computing the difference of powers directly is unstable for the first
    # (very small) steps of a graded mesh: `s[1:]` and `s[:-1]` can round to the
    # same value. Use `s[k + 1] = s[k] - dt[k]` and expm1 to avoid cancellation.
    r = dt / s[:-1]
    omega = s[:-1] ** (1 - alpha) * (-np.expm1((1 - alpha) * np.log1p(-r))) / g2m / dt
    return omega


# }}}


# {{{ CaputoProductIntegrationMethod


@dataclass(frozen=True)
class CaputoProductIntegrationMethod[F: StateFunction](
    FractionalDifferentialEquationMethod[CaputoDerivative, F]
):
    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if not all(isinstance(d, CaputoDerivative) for d in self.ds):
                raise TypeError(f"Expected 'CaputoDerivative' operators: {self.ds}")

    @property
    @override
    def derivative_order(self) -> tuple[float, ...]:
        return tuple([d.alpha for d in self.ds])


@dataclass(frozen=True)
class CaputoProductIntegrationCache(IntegratorCache):
    alpha: Array1D[np.floating[Any]]
    """Caputo derivative order."""
    g1p: Array1D[np.floating[Any]]
    r""":math:`\Gamma(1 + \alpha)`."""
    g2p: Array1D[np.floating[Any]]
    r""":math:`\Gamma(2 + \alpha)`."""


@make_integrator_state.register(CaputoProductIntegrationMethod)
def _make_integrator_state_caputo_pi[F: StateFunction](
    m: CaputoProductIntegrationMethod[F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState[CaputoProductIntegrationCache]:
    from pycaputo.fode.base import make_integrator_state_default

    y0 = m.y0[0]
    t0 = m.control.tstart

    if history is None:
        from pycaputo.history import make_in_memory_history

        n = m.control.nsteps or 512
        history = make_in_memory_history(n, y0.shape, dtype=y0.dtype)

    if history.size != 0:
        raise ValueError(f"'history' must be empty: got size={history.size}")

    if history.dtype != y0.dtype:
        raise ValueError(
            "'history' dtype does not match initial condition: "
            f"got {history.dtype} (expected {y0.dtype})"
        )

    history = history.add(t0, m.source(t0, y0))

    # NOTE: this might seem silly, but for large-dimensional systems, we need
    # to recompute gamma(1 + a) and gamma(2 + a) many times per step.
    alpha = np.array([d.alpha for d in m.ds], dtype=y0.dtype)
    g1p = gamma(1 + alpha)
    cache = CaputoProductIntegrationCache(
        alpha=alpha,
        g1p=g1p,
        g2p=(1 + alpha) * g1p,
    )

    return make_integrator_state_default(m, history, cache, dtinit=dtinit)


@perform_step.register(CaputoProductIntegrationMethod)
def _perform_step_caputo_pi[F: StateFunction](
    m: CaputoProductIntegrationMethod[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> IntegratorState[CaputoProductIntegrationCache]:
    from pycaputo.fode.base import perform_step_default

    return perform_step_default(m, state)


# }}}


# {{{ forward Euler


@dataclass(frozen=True)
class ForwardEuler[F: StateFunction](CaputoProductIntegrationMethod[F]):
    """The first-order forward Euler discretization of the Caputo derivative."""

    @property
    @override
    def order(self) -> float:
        return 1.0


@dataclass(frozen=True)
class ForwardEulerAccumulate(HistoryAccumulate):
    fprev: Array1D[np.floating[Any]]


@accumulate_init.register(ForwardEuler)
def _accumulate_init_forward_euler[F: StateFunction](
    m: ForwardEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> ForwardEulerAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return ForwardEulerAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        np.copy(value),
    )


@accumulate_history.register(ForwardEuler)
def _accumulate_history_forward_euler[F: StateFunction](
    m: ForwardEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: ForwardEulerAccumulate,
) -> ForwardEulerAccumulate:
    t = state.tnext
    omega = _quadrature_rectangular_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, chunk.storage[:-1])

    return ForwardEulerAccumulate(value, chunk.storage[-1])


@advance_state.register(ForwardEuler)
def _advance_state_forward_euler[F: StateFunction](
    m: ForwardEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: ForwardEulerAccumulate,
) -> AdvanceResult:
    t = state.tnext
    alpha = state.cache.alpha

    # add initial condition
    ynext = _update_caputo_initial_condition(acc.value, m.y0, t - m.control.tstart)
    # add terminal state
    omega = _quadrature_rectangular_last_weight(state.cache, state.dt)
    ynext += omega * acc.fprev

    trunc = _truncation_error(m.control, alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, m.source(t, ynext))


# }}}


# {{{ backward Euler


@dataclass(frozen=True)
class BackwardEuler[F: StateFunction](CaputoProductIntegrationMethod[F]):
    """The first-order backward Euler discretization of the Caputo derivative."""

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if self.implicit_solve is None:
                raise ValueError(
                    f"{type(self).__name__!r} is implicit and requires "
                    "an 'implicit_solve'"
                )

    @property
    @override
    def order(self) -> float:
        return 1.0


@accumulate_init.register(BackwardEuler)
def _accumulate_init_backward_euler[F: StateFunction](
    m: BackwardEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> HistoryAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return HistoryAccumulate(
        value,  # ty: ignore[invalid-argument-type]
    )


@accumulate_history.register(BackwardEuler)
def _accumulate_history_backward_euler[F: StateFunction](
    m: BackwardEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: HistoryAccumulate,
) -> HistoryAccumulate:
    t = state.tnext
    omega = _quadrature_rectangular_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, chunk.storage[1:])

    return HistoryAccumulate(value)


@advance_state.register(BackwardEuler)
def _advance_state_backward_euler[F: StateFunction](
    m: BackwardEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: HistoryAccumulate,
) -> AdvanceResult:
    t = state.tnext

    # add initial condition
    ynext = _update_caputo_initial_condition(acc.value, m.y0, t - m.control.tstart)
    # solve terminal state
    omega = _quadrature_rectangular_last_weight(state.cache, state.dt)

    assert m.implicit_solve is not None
    ynext = m.implicit_solve(t, state.y, omega, ynext)

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, m.source(t, ynext))


# }}}


# {{{ weighted Euler


@dataclass(frozen=True)
class WeightedEuler[F: StateFunction](CaputoProductIntegrationMethod[F]):
    r"""The weighted Euler discretization of the Caputo derivative.

    The weighted Euler method is a convex combination of the forward Euler
    and the backward Euler method. This implementation uses a parameter
    :attr:`theta` to interpolate between the two (see Section 3.3 in [Li2015]_).

    Then:

    * for :math:`\theta = 1` we get the first-order forward Euler method,
    * for :math:`\theta = 0` we get the first-order backward Euler method,
    * for :math:`\theta = 1/2` we get the order :math:`1 + \alpha` Crank-Nicolson
      method. The method becomes second-order in the limit :math:`\alpha \to 1`.
    """

    theta: float
    r"""Parameter weight between the forward and backward Euler methods. The value
    of :math:`\theta = 1/2` gives the standard Crank-Nicolson method.
    """

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if not 0.0 <= self.theta <= 1.0:
                raise ValueError(
                    f"'theta' parameter must be in [0, 1]: got {self.theta}"
                )

            if self.theta < 1.0 and self.implicit_solve is None:
                raise ValueError(
                    f"{type(self).__name__!r} is implicit for theta={self.theta} "
                    "and requires an 'implicit_solve'"
                )

    @property
    @override
    def order(self) -> float:
        return (
            (1.0 + self.smallest_derivative_order)
            if math.isclose(self.theta, 0.5)
            else 1.0
        )


@dataclass(frozen=True)
class WeightedEulerAccumulate(HistoryAccumulate):
    fprev: Array1D[np.floating[Any]]

    @property
    def eps(self) -> np.floating[Any]:
        return 10.0 * np.finfo(self.value.dtype).eps


@accumulate_init.register(WeightedEuler)
def _accumulate_init_weighted_euler[F: StateFunction](
    m: WeightedEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> WeightedEulerAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return WeightedEulerAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        np.copy(value),
    )


@accumulate_history.register(WeightedEuler)
def _accumulate_history_weighted_euler[F: StateFunction](
    m: WeightedEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: WeightedEulerAccumulate,
) -> WeightedEulerAccumulate:
    theta = m.theta
    t = state.tnext
    omega = _quadrature_rectangular_weights(state.cache, t, chunk.ts)
    fs = chunk.storage

    value = acc.value

    # add forward terms
    if abs(theta) > acc.eps:
        value = value + theta * np.einsum("ij,ij->j", omega, fs[:-1])

    # add backward terms
    if abs(theta - 1.0) > acc.eps:
        value = value + (1 - theta) * np.einsum("ij,ij->j", omega, fs[1:])

    return WeightedEulerAccumulate(value, chunk.storage[-1])


@advance_state.register(WeightedEuler)
def _advance_state_weighted_euler[F: StateFunction](
    m: WeightedEuler[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: WeightedEulerAccumulate,
) -> AdvanceResult:
    t = state.tnext

    # add initial condition
    ynext = _update_caputo_initial_condition(acc.value, m.y0, t - m.control.tstart)

    # add terminal state
    omega = _quadrature_rectangular_last_weight(state.cache, state.dt)
    ynext += m.theta * omega * acc.fprev

    if abs(m.theta - 1.0) > acc.eps:
        assert m.implicit_solve is not None
        ynext = m.implicit_solve(t, state.y, (1 - m.theta) * omega, ynext)

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, m.source(t, ynext))


# }}}


# {{{ Trapezoidal


@dataclass(frozen=True)
class Trapezoidal[F: StateFunction](CaputoProductIntegrationMethod[F]):
    """The trapezoidal method for discretizing the Caputo derivative.

    This is an implicit method described in [Garrappa2015b]_. It uses a linear
    interpolant on each time step.
    """

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if self.implicit_solve is None:
                raise ValueError(
                    f"{type(self).__name__!r} is implicit and requires "
                    "an 'implicit_solve'"
                )

    @property
    @override
    def order(self) -> float:
        return 2.0


@dataclass(frozen=True)
class TrapezoidalAccumulate(HistoryAccumulate):
    fprev: Array1D[np.floating[Any]]


@accumulate_init.register(Trapezoidal)
def _accumulate_init_trapezoidal[F: StateFunction](
    m: Trapezoidal[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> TrapezoidalAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return TrapezoidalAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        np.copy(value),
    )


@accumulate_history.register(Trapezoidal)
def _accumulate_history_trapezoidal[F: StateFunction](
    m: Trapezoidal[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: TrapezoidalAccumulate,
) -> TrapezoidalAccumulate:
    t = state.tnext
    omega = _quadrature_trapezoidal_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, chunk.storage)

    return TrapezoidalAccumulate(value, chunk.storage[-1])


@advance_state.register(Trapezoidal)
def _advance_state_trapezoidal[F: StateFunction](
    m: Trapezoidal[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: TrapezoidalAccumulate,
) -> AdvanceResult:
    t = state.tnext

    # add initial condition
    ynext = _update_caputo_initial_condition(acc.value, m.y0, t - m.control.tstart)

    # solve terminal state
    omega = _quadrature_trapezoidal_last_weight(state.cache, state.dt)
    ynext += state.cache.alpha * omega * acc.fprev

    assert m.implicit_solve is not None
    ynext = m.implicit_solve(t, state.y, omega, ynext)

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, m.source(t, ynext))


# }}}


# {{{ ExplicitTrapezoidal


@dataclass(frozen=True)
class ExplicitTrapezoidal[F: StateFunction](CaputoProductIntegrationMethod[F]):
    r"""An explicit trapezoidal method for discretizing the Caputo derivative.

    This is an explicit method described in [Garrappa2010]_. Unlike
    :class:`Trapezoidal`, the last step is estimated by extrapolation, making this
    an explicit method instead with decreased stability.
    """

    @property
    @override
    def order(self) -> float:
        return 1.0 + self.smallest_derivative_order


@dataclass(frozen=True)
class ExplicitTrapezoidalAccumulate(HistoryAccumulate):
    tlast: Array1D[np.floating[Any]]
    flast: Array2D[np.floating[Any]]


@accumulate_init.register(ExplicitTrapezoidal)
def _accumulate_init_explicit_trapezoidal[F: StateFunction](
    m: ExplicitTrapezoidal[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> ExplicitTrapezoidalAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return ExplicitTrapezoidalAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        np.empty(0, dtype=np.float64),
        np.empty((0, *state.history.shape), dtype=state.history.dtype),  # ty: ignore[invalid-argument-type]
    )


@accumulate_history.register(ExplicitTrapezoidal)
def _accumulate_history_explicit_trapezoidal[F: StateFunction](
    m: ExplicitTrapezoidal[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: ExplicitTrapezoidalAccumulate,
) -> ExplicitTrapezoidalAccumulate:
    t = state.tnext
    omega = _quadrature_trapezoidal_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, chunk.storage)

    return ExplicitTrapezoidalAccumulate(
        value, np.copy(chunk.ts[-2:]), np.copy(chunk.storage[-2:])
    )


@advance_state.register(ExplicitTrapezoidal)
def _advance_state_explicit_trapezoidal[F: StateFunction](
    m: ExplicitTrapezoidal[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: ExplicitTrapezoidalAccumulate,
) -> AdvanceResult:
    t = state.tnext

    # add initial condition
    ynext = _update_caputo_initial_condition(acc.value, m.y0, t - m.control.tstart)

    # solve terminal state
    if acc.tlast.size < 2:
        # NOTE: this is one step of forward Euler
        omega = _quadrature_rectangular_last_weight(state.cache, state.dt)
        ynext += omega * acc.flast[-1]
    else:
        assert acc.tlast.size == 2
        assert acc.flast.shape[0] == 2

        ynext += _quadrature_trapezoidal_extrapolate(
            state.cache, t, acc.tlast[-1], acc.flast[-1], acc.tlast[-2], acc.flast[-2]
        )

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, m.source(t, ynext))


# }}}


# {{{ Predictor-Corrector (PEC and PECE)


@dataclass(frozen=True)
class CaputoPredictorCorrectorMethod[F: StateFunction](
    CaputoProductIntegrationMethod[F]
):
    r"""The Predictor-Corrector discretization of the Caputo derivative.

    In their classic forms (see e.g. [Diethelm2002]_), these are methods of
    order :math:`1 + \alpha` with good stability properties.

    In general, the corrector step can be repeated multiple times to achieve
    convergence using :attr:`corrector_iterations`. In the limit of
    :math:`k \to \infty`, it is equivalent to a Adams-Moulton method solved by
    fixed point iteration.

    Note that using a high number of corrector iterations is not recommended, as
    the fixed point iteration is not guaranteed to converge, e.g. for very stiff
    problems. In that case it is better to use an implicit method and, e.g.,
    a Newton iteration to solve the root finding problem.
    """

    corrector_iterations: int
    """Number of repetitions of the corrector step."""

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if self.corrector_iterations < 1:
                raise ValueError(
                    "More than one corrector iteration is required:"
                    f" {self.corrector_iterations}"
                )

    @property
    @override
    def order(self) -> float:
        return 1.0 + self.smallest_derivative_order


@dataclass(frozen=True)
class PECE[F: StateFunction](CaputoPredictorCorrectorMethod[F]):
    """The Predict-Evaluate-Correct-Evaluate (PECE) discretization of the
    Caputo derivative.

    This method is described in [Diethelm2002]_ in its simplest case with a
    single corrector step, which effectively gives the so-called PECE scheme.
    The corrector step can be repeated any number of times to give the
    :math:`PE(CE)^k` methods (see
    :attr:`CaputoPredictorCorrectorMethod.corrector_iterations`).
    """

    @classmethod
    def corrector_iterations_from_order(
        cls, alpha: float, *, is_d_c2: bool = True
    ) -> int:
        r"""Guess an optimal number of corrector iterations.

        A detailed analysis in [Garrappa2010]_ has shown that the Predictor-Corrector
        method can achieve a maximum convergence order of 2 with a well-chosen
        number of iterations.

        :arg alpha: fractional order of the Caputo derivative assumed in :math:`(0, 1)`.
        :arg is_d_c2: if *True* assume that :math:`D_C^\alpha[y] \in \mathcal{C}^2`,
            otherwise assume that :math:`y \in \mathcal{C}^2`. If neither of
            these is assumptions is true a maximum order of :math:`1 + \alpha`
            can be achieved regardlss of the number of iterations.

        :returns: a recommended number of corrector iterations.
        """
        return ceil(1 / alpha) if is_d_c2 else ceil(1 / alpha - 1)


@dataclass(frozen=True)
class PEC[F: StateFunction](CaputoPredictorCorrectorMethod[F]):
    """The Predict-Evaluate-Correct (PEC) discretization of the Caputo derivative.

    This is a predictor-corrector similar to :class:`PECE`, where
    the evaluation at the predictor is reused to avoid an additional
    right-hand side call. Like the PECE method, the corrector step can be
    repeated multiple times for improved error results.

    .. warning::

        Since the right-hand side is stored at the predictor, a single
        corrector iteration is only first-order accurate. Additional corrector
        iterations recover the order of :class:`PECE` (roughly one iteration
        behind it). This makes the PEC mode less useful than it is for ODEs,
        where the single iteration variant maintains the higher order.
    """

    @property
    @override
    def order(self) -> float:
        if self.corrector_iterations == 1:
            return 1.0

        return super().order


@dataclass(frozen=True)
class CaputoPredictorCorrectorAccumulate(HistoryAccumulate):
    yp: Array1D[np.floating[Any]]
    fprev: Array1D[np.floating[Any]]

    @property
    def yc(self) -> Array1D[np.floating[Any]]:
        return self.value


@accumulate_init.register(CaputoPredictorCorrectorMethod)
def _accumulate_init_predictor_corrector[F: StateFunction](
    m: CaputoPredictorCorrectorMethod[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> CaputoPredictorCorrectorAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return CaputoPredictorCorrectorAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        np.copy(value),
        np.copy(value),
    )


@accumulate_history.register(CaputoPredictorCorrectorMethod)
def _accumulate_history_predictor_corrector[F: StateFunction](
    m: CaputoPredictorCorrectorMethod[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: CaputoPredictorCorrectorAccumulate,
) -> CaputoPredictorCorrectorAccumulate:
    t = state.tnext
    omega = _quadrature_rectangular_weights(state.cache, t, chunk.ts)
    yp = acc.yp + np.einsum("ij,ij->j", omega, chunk.storage[:-1])

    omega = _quadrature_trapezoidal_weights(state.cache, t, chunk.ts)
    yc = acc.yc + np.einsum("ij,ij->j", omega, chunk.storage)

    return CaputoPredictorCorrectorAccumulate(yc, yp, np.copy(chunk.storage[-1]))


@advance_state.register(CaputoPredictorCorrectorMethod)
def _advance_state_predictor_corrector[F: StateFunction](
    m: CaputoPredictorCorrectorMethod[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: CaputoPredictorCorrectorAccumulate,
) -> AdvanceResult:
    t = state.tnext

    # add initial condition
    y0 = np.zeros_like(state.y)
    y0 = _update_caputo_initial_condition(y0, m.y0, t - m.control.tstart)

    yp = y0 + acc.yp
    yc_acc = y0 + acc.yc

    # add terminal state
    omega = _quadrature_rectangular_last_weight(state.cache, state.dt)
    yp += omega * acc.fprev

    omega = _quadrature_trapezoidal_last_weight(state.cache, state.dt)
    yc_acc += state.cache.alpha * omega * acc.fprev

    # corrector iterations
    yc = yp
    for _ in range(m.corrector_iterations):
        fp = m.source(t, yc)
        yc = yc_acc + omega * fp

    ynext = yc
    fnext = fp if isinstance(m, PEC) else m.source(t, ynext)

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, fnext)


# }}}


# {{{ modified Predictor-Corrector


@dataclass(frozen=True)
class ModifiedPECE[F: StateFunction](CaputoPredictorCorrectorMethod[F]):
    r"""A modified Predict-Evaluate-Correct-Evaluate (PECE) discretization of the
    Caputo derivative.

    This method is described in [Garrappa2010]_ Equation 8 as a modification to
    the standard :class:`PECE` with improved performance due to reusing the
    convolution weights.

    Note that this method has an improved order, i.e. it achieves
    second-order with a single corrector iteration for all :math:`\alpha`, but
    a smaller stability region.
    """


@dataclass(frozen=True)
class ModifiedPECEAccumulate(HistoryAccumulate):
    tlast: Array1D[np.floating[Any]]
    flast: Array2D[np.floating[Any]]


@accumulate_init.register(ModifiedPECE)
def _accumulate_init_modified_pece[F: StateFunction](
    m: ModifiedPECE[F],
    state: IntegratorState[CaputoProductIntegrationCache],
) -> ModifiedPECEAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return ModifiedPECEAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        np.empty(0, dtype=np.float64),
        np.empty((0, *state.history.shape), dtype=state.history.dtype),  # ty: ignore[invalid-argument-type]
    )


@accumulate_history.register(ModifiedPECE)
def _accumulate_history_modified_pece[F: StateFunction](
    m: ModifiedPECE[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    chunk: HistoryView,
    acc: ModifiedPECEAccumulate,
) -> ModifiedPECEAccumulate:
    t = state.tnext
    omega = _quadrature_trapezoidal_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, chunk.storage)

    return ModifiedPECEAccumulate(
        value, np.copy(chunk.ts[-2:]), np.copy(chunk.storage[-2:])
    )


@advance_state.register(ModifiedPECE)
def _advance_state_modified_pece[F: StateFunction](
    m: ModifiedPECE[F],
    state: IntegratorState[CaputoProductIntegrationCache],
    acc: ModifiedPECEAccumulate,
) -> AdvanceResult:
    t = state.tnext

    # add initial condition
    y0 = np.zeros_like(state.y)
    y0 = _update_caputo_initial_condition(y0, m.y0, t - m.control.tstart)

    # add terminal state
    if acc.tlast.size < 2:
        # NOTE: this is a forward Euler for the first step
        omega = _quadrature_rectangular_last_weight(state.cache, state.dt)
        yp = y0 + acc.value + omega * acc.flast[-1]
    else:
        # NOTE: otherwise, we extrapolate the trapezoidal
        yp = (
            y0
            + acc.value
            + _quadrature_trapezoidal_extrapolate(
                state.cache,
                t,
                acc.tlast[-1],
                acc.flast[-1],
                acc.tlast[-2],
                acc.flast[-2],
            )
        )

    omega = _quadrature_trapezoidal_last_weight(state.cache, state.dt)
    yc_acc = y0 + acc.value + state.cache.alpha * omega * acc.flast[-1]

    # corrector iterations
    yc = yp
    for _ in range(m.corrector_iterations):
        fp = m.source(t, yc)
        yc = yc_acc + omega * fp

    ynext = yc
    fnext = m.source(t, ynext)

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, fnext)


# }}}


# {{{ L1 method


@dataclass(frozen=True)
class L1Cache(IntegratorCache):
    alpha: Array1D[np.floating[Any]]
    """Caputo derivative order."""
    g2m: Array1D[np.floating[Any]]
    r""":math:`\Gamma(2 - \alpha)`."""


@dataclass(frozen=True)
class L1[F: StateFunction](FractionalDifferentialEquationMethod[CaputoDerivative, F]):
    """The first-order implicit L1 discretization of the Caputo derivative.

    Note that, unlike the :class:`ForwardEuler` method, the L1 method discretizes
    the Caputo derivative directly and does not use the Volterra formulation of
    the equation.
    """

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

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
        return 2.0 - self.largest_derivative_order


@make_integrator_state.register(L1)
def _make_integrator_state_caputo_l1[F: StateFunction](
    m: L1[F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState[L1Cache]:
    from pycaputo.fode.base import make_integrator_state_default

    y0 = m.y0[0]
    if history is None:
        from pycaputo.history import make_in_memory_history

        n = m.control.nsteps or 512
        history = make_in_memory_history(n, y0.shape, dtype=y0.dtype)

    if history.size != 0:
        raise ValueError(f"'history' must be empty: got size={history.size}")

    if history.dtype != y0.dtype:
        raise ValueError(
            "'history' dtype does not match initial condition: "
            f"got {history.dtype} (expected {y0.dtype})"
        )

    history = history.add(m.control.tstart, y0)

    alpha = np.array([d.alpha for d in m.ds], dtype=y0.dtype)
    cache = L1Cache(alpha=alpha, g2m=gamma(2 - alpha))

    return make_integrator_state_default(m, history, cache, dtinit=dtinit)


@perform_step.register(L1)
def _perform_step_caputo_l1[F: StateFunction](
    m: L1[F],
    state: IntegratorState[L1Cache],
) -> IntegratorState[L1Cache]:
    from pycaputo.fode.base import perform_step_default

    return perform_step_default(m, state)


@accumulate_init.register(L1)
def _accumulate_init_caputo_l1[F: StateFunction](
    m: L1[F],
    state: IntegratorState[L1Cache],
) -> HistoryAccumulate:
    value = np.zeros(state.history.shape, dtype=state.history.dtype)
    return HistoryAccumulate(value)  # ty: ignore[invalid-argument-type]


@accumulate_history.register(L1)
def _accumulate_history_caputo_l1[F: StateFunction](
    m: L1[F],
    state: IntegratorState[L1Cache],
    chunk: HistoryView,
    acc: HistoryAccumulate,
) -> HistoryAccumulate:
    t = state.tnext
    omega = _quadrature_l1_weights(state.cache, t, chunk.ts)
    value = acc.value + np.einsum("ij,ij->j", omega, np.diff(chunk.storage, axis=0))

    return HistoryAccumulate(value)


@advance_state.register(L1)
def _advance_state_caputo_l1[F: StateFunction](
    m: L1[F],
    state: IntegratorState[L1Cache],
    acc: HistoryAccumulate,
) -> AdvanceResult:
    t = state.tnext
    ynext = acc.value

    # add terminal state
    omega = state.dt**state.cache.alpha * state.cache.g2m

    assert m.implicit_solve is not None
    ynext = m.implicit_solve(t, state.y, omega, state.y - omega * ynext)

    trunc = _truncation_error(m.control, state.cache.alpha, t, ynext, state.t, state.y)
    return AdvanceResult(ynext, trunc, ynext)


# }}}
