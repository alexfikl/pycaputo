# SPDX-FileCopyrightText: 2025 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, override

import numpy as np
import numpy.linalg as la

from pycaputo.controller import FixedController
from pycaputo.derivatives import VariableExponentialCaputoDerivative
from pycaputo.stepping import (
    AdvanceResult,
    HistoryAccumulate,
    IntegratorState,
    accumulate_history,
    accumulate_init,
    advance_state,
    make_integrator_state,
)
from pycaputo.typing import Array, StateFunction
from pycaputo.utils import cached_on_first_arg

from .product_integration import ProductIntegrationMethod
from .special import Function

if TYPE_CHECKING:
    from pycaputo.history import History, HistoryView

log = logging.getLogger(__name__)


# {{{ gallery


@dataclass(frozen=True)
class Relaxation(Function):
    r"""Implements the right-hand side of the relaxation problem Equation 12 in
    [Garrappa2023]_.

    .. math::

        D^{\alpha(t)}[y](t) = -\omega y,

    The exact solution is also computed in :meth:`__call__` using an approximate
    inverse Laplace transform.

    .. automethod:: __call__
    """

    d: VariableExponentialCaputoDerivative
    """Description of the variable-order Caputo derivative used."""

    y0: float
    """Initial condition for the equation."""
    omega: float
    """Relaxation parameter (i.e. eigenvalue of the operator)."""

    def __call__(self, t: float) -> Array:
        """Evaluate the exact solution at time *t*."""

        if t == 0:
            return np.array([self.y0])

        import mpmath

        alpha1, alpha2 = self.d.alpha
        c = self.d.c

        def y_laplace_transform(s: mpmath.mpf) -> mpmath.mpf:  # ty: ignore[invalid-type-form]
            # Equation 13 from [Garrappa2023]
            sA = (alpha1 * s + alpha2 * c) / (s + c)
            H = 1.0 / (s + self.omega * s ** (1 - sA))
            return H * self.y0

        return np.array([mpmath.invertlaplace(y_laplace_transform, t, method="talbot")])

    @override
    def source(self, t: float, y: Array) -> Array:
        return -self.omega * y

    @override
    def source_jac(self, t: float, y: Array) -> Array:
        return np.array(-self.omega)


# }}}


# {{{ VariableExponentialBackwardEuler


@dataclass(frozen=True)
class VariableExponentialBackwardEuler[F: StateFunction](
    ProductIntegrationMethod[VariableExponentialCaputoDerivative, F]
):
    source_jac: F | None
    r"""Jacobian of
    :attr:`~pycaputo.stepping.FractionalDifferentialEquationMethod.source`.
    By default, :mod:`scipy` is used to provide root finding algorithms, so setting
    this to *None* will fall back to finite difference approximations.
    """

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if not isinstance(self.control, FixedController):
                raise TypeError(f"Only 'FixedController' is supported: {self.control}")

    @property
    @override
    def order(self) -> float:
        return 1.0

    @cached_property
    @override
    def derivative_order(self) -> tuple[float, ...]:
        return tuple([max(d.alpha) for d in self.ds])

    # NOTE: this is cleverly copy pasted from CaputoImplicitProductIntegrationMethod

    # NOTE: `_get_kwargs` is meant to be overwritten for testing purposes or
    # some specific application (undocumented for now).

    def _get_kwargs(self, *, scalar: bool = True) -> dict[str, object]:
        """
        :returns: additional keyword arguments for :func:`scipy.optimize.root_scalar`.
            or :func:`scipy.optimize.root`.
        """
        if scalar:
            return {}
        else:
            # NOTE: the default hybr does not use derivatives, so use lm instead
            # FIXME: will need to maybe benchmark these a bit?
            return {"method": "lm" if self.source_jac else None}

    def solve(self, t: float, y0: Array, c: Array, r: Array) -> Array:
        """Wrapper around :func:`~pycaputo.implicit.solve` to solve the
        implicit equation.

        This function should be overwritten for specific applications if better
        solvers are known. For example, many problems can be solved explicitly
        or approximated to a very good degree to provide a better *y0*.
        """
        from pycaputo.implicit import solve

        result = solve(
            self.source,
            self.source_jac,
            t,
            y0,
            c,
            r,
            **self._get_kwargs(scalar=y0.size == 1),
        )

        if __debug__:
            error = la.norm(result - c * self.source(t, result) - r)
            rtol = 1.0e-6 * la.norm(result)
            assert error < rtol, (error, rtol)

        return result


@cached_on_first_arg
def variable_caputo_backwards_euler_weights[F: StateFunction](
    m: VariableExponentialBackwardEuler[F],
) -> Array:
    from pycaputo.quadrature.variable_riemann_liouville import _gl_scarpi_exp_weights

    c = m.control
    assert isinstance(c, FixedController)
    n = c.nsteps
    assert n is not None
    h = c.dt

    # FIXME: ideally, `_gl_scarpi_exp_weights` would support vector alpha
    omega = np.empty((n + 1, len(m.ds)), dtype=np.array(h).dtype)
    for i, d in enumerate(m.ds):
        omega[:, i] = _gl_scarpi_exp_weights(
            n,
            h,
            d.alpha[0],
            d.alpha[1],
            d.c,
            # FIXME: Allow passing in additional parameters for the weights?
            # These are taken from the MATLAB code to match the results
            tau=1.0e-12,
            r=0.99,
            safety_factor=0.01,
        )

    return omega


@make_integrator_state.register(VariableExponentialBackwardEuler)
def _make_integrator_state_vo_caputo_backward_euler[F: StateFunction](
    m: VariableExponentialBackwardEuler[F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState:
    c = m.control
    if not isinstance(c, FixedController):
        raise TypeError(
            f"{type(m).__name__!r} only supports a uniform 'FixedController': "
            f"{type(c).__name__!r}"
        )

    from pycaputo.fode.product_integration import _make_integrator_state

    state = _make_integrator_state(m, history, dtinit=c.dt)
    return replace(
        state,
        history=state.history.add(state.t, m.source(state.t, state.y)),
    )


@dataclass(frozen=True)
class VariableExponentialBackwardEulerAccumulate(HistoryAccumulate):
    n: int
    """Number of entries in the history at the current iteration."""


@accumulate_init.register(VariableExponentialBackwardEuler)
def _accumulate_init_vo_caputo_backward_euler[F: StateFunction](
    m: VariableExponentialBackwardEuler[F],
    history: History,
) -> VariableExponentialBackwardEulerAccumulate:
    value = np.zeros(history.shape, dtype=history.dtype)
    return VariableExponentialBackwardEulerAccumulate(
        value,  # ty: ignore[invalid-argument-type]
        history.size,
    )


@accumulate_history.register(VariableExponentialBackwardEuler)
def _accumulate_history_vo_caputo_backward_euler[F: StateFunction](
    m: VariableExponentialBackwardEuler[F],
    t: float,
    chunk: HistoryView,
    acc: VariableExponentialBackwardEulerAccumulate,
) -> VariableExponentialBackwardEulerAccumulate:
    omega = variable_caputo_backwards_euler_weights(m)

    # NOTE: the first `overlap` entries repeat the previous chunk.
    offset = chunk.overlap
    indices = acc.n - (chunk.start + np.arange(offset, chunk.size))
    value = acc.value + np.einsum("ij,ij->j", omega[indices], chunk.storage[offset:])

    return VariableExponentialBackwardEulerAccumulate(value, acc.n)


@advance_state.register(VariableExponentialBackwardEuler)
def _advance_state_vo_caputo_backward_euler[F: StateFunction](
    m: VariableExponentialBackwardEuler[F],
    t: float,
    y: Array,
    acc: VariableExponentialBackwardEulerAccumulate,
    dt: float,
) -> AdvanceResult:
    # initialize solution
    # FIXME: VariableExponentialCaputoDerivative only supports 0 < alpha < 1
    # so the initial condition always simplifies to just this
    fnext = m.y0[0].copy()
    fnext += acc.value

    # solve `ynext = fac * f(t, ynext) + fnext`
    omega = variable_caputo_backwards_euler_weights(m)
    ynext = m.solve(t, y, omega[0], fnext)

    return AdvanceResult(ynext, np.zeros_like(ynext), m.source(t, ynext))


# }}}
