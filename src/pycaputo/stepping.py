# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property, singledispatch
from typing import TYPE_CHECKING, Any

from pycaputo.derivatives import FractionalOperator
from pycaputo.history import History, HistoryView  # ruff: ignore[typing-only-first-party-import]
from pycaputo.typing import Array1D, StateFunction

if TYPE_CHECKING:
    import numpy as np

    from pycaputo.controller import Controller
    from pycaputo.implicit import ImplicitSolver

# {{{ FractionalDifferentialEquationMethod


@dataclass(frozen=True)
class IntegratorCache:
    """Per-run cache of method-specific constants.

    Subclasses hold values that are pure functions of the fractional operators,
    computed once in :func:`make_integrator_state` and reused at every step.
    For example, this can hold uniform-grid weights that get reused at every
    time step.
    """


@dataclass(frozen=True)
class IntegratorState[IntegratorCacheT: IntegratorCache]:
    n: int
    """Current iteration."""
    t: float
    """Current time."""
    dt: float
    """Time step from :attr:`t` to :attr:`tnext`."""

    y: Array1D[np.floating[Any]]
    """State variable at time :attr:`t`."""
    history: History
    """History up to time :attr:`t`."""

    cache: IntegratorCacheT
    """A cache for method specific values."""

    eest: float
    """Relative error estimate (useful when using adaptive step size)."""
    q: float
    """Time step adaptation factor (useful when using adaptive step size)."""
    trunc: Array1D[np.floating[Any]] | None
    """Estimated truncation error (useful when using adaptive step size)."""
    nrejects: int
    """Number of rejected time steps (useful when using adaptive step size)."""

    @property
    def tnext(self) -> float:
        """Time at the end of the current (trial) step, i.e. ``t + dt``."""
        return self.t + self.dt


@dataclass(frozen=True)
class HistoryAccumulate:
    """Data used by :func:`accumulate_history`."""

    value: Array1D[np.floating[Any]]


@dataclass(frozen=True)
class AdvanceResult:
    """Result of :func:`advance_state`."""

    y: Array1D[np.floating[Any]]
    """Estimated solution at the next time step."""
    trunc: Array1D[np.floating[Any]] | None
    """Estimated truncation error at the next time step."""
    storage: Array1D[np.floating[Any]]
    """Array to add to the history storage."""


@dataclass(frozen=True)
class FractionalDifferentialEquationMethod[
    D: FractionalOperator,
    F: StateFunction,
](ABC):
    r"""A generic method used to solve fractional ordinary differential
    equations (FODE).

    The simplest such example is a scalar single-term equation

    .. math::

        \begin{cases}
        D^\alpha_C[y](t) = f(t, y), & \quad t \in [0, T], \\
        y(0) = y_0.
        \end{cases}

    where the Caputo derivative :math:`D_C^\alpha` is used with
    :math:`\alpha \in (0, 1)`. In this case, only :math:`y(0)` is required
    as an initial condition. Different derivatives or higher-order derivatives
    will required additional initial data.
    """

    ds: tuple[D, ...]
    """The fractional operators used for each equation."""
    control: Controller
    """An instance describing the discrete time being simulated."""

    source: F
    """Right-hand side source term."""
    y0: tuple[Array1D[np.floating[Any]], ...]
    """Values used to reconstruct the required initial conditions."""

    implicit_solve: ImplicitSolver | None
    """A solver for implicit equations (only used if the method is implicit)."""

    if __debug__:

        def __post_init__(self) -> None:
            if not self.ds:
                raise ValueError("No fractional operators given")

            if not self.y0:
                raise ValueError("No initial conditions given")

            shape = self.y0[0]
            if not all(y0.shape == shape for y0 in self.y0[1:]):
                raise ValueError(
                    "Initial conditions have different shapes: "
                    f"{[y0.shape for y0 in self.y0]}"
                )

            if self.y0[0].size != len(self.ds):
                raise ValueError(
                    f"Fractional operator must match state size: got {len(self.ds)} "
                    f"operators for initial conditions of size {self.y0[0].size}"
                )

            # FIXME: self.source could be very expensive. This is not a check to
            # put in a constructor. Just let the perform_step or whomever check it
            y = self.source(0.0, self.y0[0])
            if y.shape != self.y0[0].shape:
                raise ValueError(
                    "Array returned by 'source' does not match y0: "
                    f"got shape {y.shape} for y0 of shape {shape}"
                )

    @property
    def name(self) -> str:
        """An identifier for the method."""
        return type(self).__name__.replace("Method", "")

    @property
    @abstractmethod
    def derivative_order(self) -> tuple[float, ...]:
        r"""A number that represents the *fractional* order of the operators in
        :attr:`~pycaputo.stepping.FractionalDifferentialEquationMethod.ds`. For
        example, in the case of the Caputo derivative, this is just the order
        :math:`\alpha`.
        """

    @cached_property
    def smallest_derivative_order(self) -> float:
        """Smallest value of the
        :attr:`~pycaputo.stepping.FractionalDifferentialEquationMethod.derivative_order`.
        """
        return min(self.derivative_order)

    @cached_property
    def largest_derivative_order(self) -> float:
        """Largest value of the
        :attr:`~pycaputo.stepping.FractionalDifferentialEquationMethod.derivative_order`.
        """
        return max(self.derivative_order)

    @property
    @abstractmethod
    def order(self) -> float:
        r"""Expected order of convergence of the method.

        In general, the order of convergence will depend on the parameters of
        the fractional operator (e.g. the order :math:`\alpha` of the Caputo
        derivative), but also on the smoothness of the solutions and the temporal
        mesh that is used. The meaning of the order is therefore not clear.
        """


# }}}


# {{{ interface


@singledispatch
def make_integrator_state[D: FractionalOperator, F: StateFunction, C: IntegratorCache](
    m: FractionalDifferentialEquationMethod[D, F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState[C]:
    """Create the initial :class:`IntegratorState` for the method *m*."""
    raise NotImplementedError(type(m).__name__)


@singledispatch
def perform_step[D: FractionalOperator, F: StateFunction, C: IntegratorCache](
    m: FractionalDifferentialEquationMethod[D, F],
    state: IntegratorState[C],
) -> IntegratorState[C]:
    """Perform a single accepted time step of the method *m*."""
    raise NotImplementedError(type(m).__name__)


@singledispatch
def accumulate_init[D: FractionalOperator, F: StateFunction, C: IntegratorCache](
    m: FractionalDifferentialEquationMethod[D, F],
    state: IntegratorState[C],
) -> HistoryAccumulate:
    """Initialize the accumulation of the history terms for the method *m*."""
    raise NotImplementedError(type(m).__name__)


@singledispatch
def accumulate_history[D: FractionalOperator, F: StateFunction, C: IntegratorCache](
    m: FractionalDifferentialEquationMethod[D, F],
    state: IntegratorState[C],
    chunk: HistoryView,
    acc: HistoryAccumulate,
) -> HistoryAccumulate:
    """Accumulate the history contribution of *chunk* at time *t* into *acc*."""
    raise NotImplementedError(type(m).__name__)


@singledispatch
def advance_state[D: FractionalOperator, F: StateFunction, C: IntegratorCache](
    m: FractionalDifferentialEquationMethod[D, F],
    state: IntegratorState[C],
    acc: HistoryAccumulate,
) -> AdvanceResult:
    """Advance the solution *y* to time *t* using the accumulated *acc*."""
    raise NotImplementedError(type(m).__name__)


# }}}
