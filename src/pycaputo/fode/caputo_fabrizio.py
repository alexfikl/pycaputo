# SPDX-FileCopyrightText: 2025 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, override

import numpy as np

from pycaputo.controller import FixedController
from pycaputo.derivatives import CaputoFabrizioOperator
from pycaputo.history import LimitedMemoryHistory
from pycaputo.stepping import (
    AdvanceResult,
    FractionalDifferentialEquationMethod,
    HistoryAccumulate,
    IntegratorCache,
    IntegratorState,
    advance_state,
    make_integrator_state,
    perform_step,
)
from pycaputo.typing import Array1D, Array2D, StateFunction

if TYPE_CHECKING:
    from pycaputo.history import History

log = logging.getLogger(__name__)


# {{{ AtanganaSeda


@dataclass(frozen=True)
class AtanganaSeda[F: StateFunction](
    FractionalDifferentialEquationMethod[CaputoFabrizioOperator, F]
):
    """Discretizations of the :class:`~pycaputo.derivatives.CaputoFabrizioOperator`
    based on the work from [Atangana2021]_.

    .. [Atangana2021] A. Atangana, S. I. Araz,
        *New Numerical Scheme With Newton Polynomial - Theory, Methods, and
        Applications*,
        Elsevier Science & Technology, 2021.
    """

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if not all(isinstance(d, CaputoFabrizioOperator) for d in self.ds):
                raise TypeError(
                    f"Expected 'CaputoFabrizioOperator' operators: {self.ds}"
                )

            if not isinstance(self.control, FixedController):
                raise TypeError(f"Only 'FixedController' is supported: {self.control}")

    @property
    @override
    def derivative_order(self) -> tuple[float, ...]:
        return tuple([d.alpha for d in self.ds])


@dataclass(frozen=True)
class AtanganaSedaCache(IntegratorCache):
    m1: Array1D[np.floating[Any]]
    r"""Coefficients :math:`(1 - \alpha) / M(\alpha)`."""
    m2: Array1D[np.floating[Any]]
    r"""Coefficients :math:`\alpha / M(\alpha)`."""


@dataclass(frozen=True)
class AtanganaSedaAccumulate(HistoryAccumulate):
    """Accumulated data for the Atangana--Seda methods.

    These methods only use the last (up to) three source evaluations, so
    there is no chunk accumulation: ``fs`` is that window sliced from the
    history in ``perform_step``, and the inherited ``value`` mirrors its
    last entry.
    """

    fs: Array2D[np.floating[Any]]
    """Last (up to) three source evaluations, oldest first."""


@make_integrator_state.register(AtanganaSeda)
def _make_integrator_state_caputo_fabrizio_atangana_seda[F: StateFunction](
    m: AtanganaSeda[F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState[AtanganaSedaCache]:
    c = m.control
    if not isinstance(c, FixedController):
        raise TypeError(
            f"{type(m).__name__!r} only supports a uniform 'FixedController': "
            f"{type(c).__name__!r}"
        )

    t0 = c.tstart
    y0 = m.y0[0]
    if history is None:
        from pycaputo.history import make_limited_memory_history

        history = make_limited_memory_history(3, y0.shape, dtype=y0.dtype)

    if not isinstance(history, LimitedMemoryHistory):
        raise TypeError(
            f"{type(m).__name__!r} only supports a 'LimitedMemoryHistory': "
            f"{type(history).__name__!r}"
        )

    if history.storage.shape[0] < 3:
        raise ValueError(
            f"{type(m).__name__!r} requires a history capacity >= 3: "
            f"{history.storage.shape[0]}"
        )

    if history.size != 0:
        raise ValueError(f"'history' must be empty: got size={history.size}")

    if history.dtype != y0.dtype:
        raise ValueError(
            "'history' dtype does not match initial condition: "
            f"got {history.dtype} (expected {y0.dtype})"
        )

    from pycaputo.fode.base import make_integrator_state_default

    history = history.add(t0, m.source(t0, y0))

    alpha = np.array([d.alpha for d in m.ds], dtype=y0.dtype)
    norm = np.array([d.normalization() for d in m.ds], dtype=y0.dtype)
    cache = AtanganaSedaCache(m1=(1.0 - alpha) / norm, m2=alpha / norm)

    return make_integrator_state_default(m, history, cache, dtinit=c.dt)


@perform_step.register(AtanganaSeda)
def _perform_step_atangana_seda[F: StateFunction](
    m: AtanganaSeda[F],
    state: IntegratorState[AtanganaSedaCache],
) -> IntegratorState[AtanganaSedaCache]:
    # initialize
    history = state.history
    assert isinstance(history, LimitedMemoryHistory)

    tnext = state.tnext

    # NOTE: the limited memory history always contains the last three source
    # term evaluations, so there is nothing to actually accumulate here
    fs = history.storage[max(history.size - 3, 0) : history.size]
    acc = AtanganaSedaAccumulate(value=fs[-1], fs=fs)
    result = advance_state(m, state, acc)

    return replace(
        state,
        n=state.n + 1,
        t=tnext,
        y=result.y,
        history=history.add(tnext, result.storage),
        nrejects=0,
    )


# }}}


# {{{ AtanganaSeda2


@dataclass(frozen=True)
class AtanganaSeda2[F: StateFunction](AtanganaSeda[F]):
    r"""Discretization of the :class:`~pycaputo.derivatives.CaputoFabrizioOperator`
    based on Section 2.3 from [Atangana2021]_.

    .. warning::

        This method is first order as published in [Atangana2021]. The non-integral
        term is evaluated at :math:`t_k` instead of :math:`t_{k+1}`, giving an
        :math:`O(\Delta t)` error. The :math:`O(\Delta t^3)` bound in Section 2.3.1
        is local and only covers the integral remainder.
    """

    @property
    @override
    def order(self) -> float:
        return 1.0


@advance_state.register(AtanganaSeda2)
def _advance_state_caputo_fabrizio_atangana_seda2[F: StateFunction](
    m: AtanganaSeda2[F],
    state: IntegratorState[AtanganaSedaCache],
    acc: AtanganaSedaAccumulate,
) -> AdvanceResult:
    t = state.tnext
    dt = state.dt
    y = state.y
    M1 = state.cache.m1
    M2 = state.cache.m2
    fs = acc.fs

    f = fs[-1]
    if fs.shape[0] == 1:
        # NOTE: first iteration: standard Forward Euler
        dy = M1 * f + dt * M2 * f
    else:
        # NOTE: otherwise: Equation 2.60
        fp = fs[-2]
        dy = M1 * (f - fp) + dt * M2 * (1.5 * f - 0.5 * fp)

    ynext = y + dy
    return AdvanceResult(ynext, None, m.source(t, ynext))


# }}}


# {{{ ExtrapolatedAtanganaSeda2


@dataclass(frozen=True)
class ExtrapolatedAtanganaSeda2[F: StateFunction](AtanganaSeda2[F]):
    r"""Explicit second-order variant of :class:`AtanganaSeda2`.

    The non-integral term is evaluated at :math:`t_{k+1}` using a quadratic
    extrapolation, which restores the second order of the underlying integral
    rule. The first step uses an explicit predictor-corrector with
    :attr:`startup_corrector_iterations` iterations.
    """

    startup_corrector_iterations: int
    """Number of repetitions of the corrector step in the first time step."""

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()

            if self.startup_corrector_iterations < 1:
                raise ValueError(
                    "'startup_corrector_iterations' must be >= 1:"
                    f" {self.startup_corrector_iterations}"
                )

    @property
    @override
    def order(self) -> float:
        return 2.0


@advance_state.register(ExtrapolatedAtanganaSeda2)
def _advance_state_caputo_fabrizio_atangana_seda2_extrapolated[F: StateFunction](
    m: ExtrapolatedAtanganaSeda2[F],
    state: IntegratorState[AtanganaSedaCache],
    acc: AtanganaSedaAccumulate,
) -> AdvanceResult:
    t = state.tnext
    dt = state.dt
    y = state.y
    M1 = state.cache.m1
    M2 = state.cache.m2
    fs = acc.fs

    # NOTE: keep in sync with AtanganaSeda2 -- the n > 1 parts are the same

    f = fs[-1]
    if fs.shape[0] == 1:
        # NOTE: explicit predictor-corrector for the first step
        ynext = y + M1 * f + dt * M2 * f
        for _ in range(m.startup_corrector_iterations):
            fnext = m.source(t, ynext)
            ynext = y + M1 * (fnext - f) + dt * M2 * f
    elif fs.shape[0] == 2:
        fp = fs[-2]
        # NOTE: linear extrapolation for f(t_2, y_2)
        dy = M1 * (f - fp) + dt * M2 * (1.5 * f - 0.5 * fp)
        ynext = y + dy
    else:
        fp = fs[-2]
        fpp = fs[-3]
        # NOTE: quadratic extrapolation for f(t_{k+1}, y_{k+1})
        dy = M1 * (2.0 * f - 3.0 * fp + fpp) + dt * M2 * (1.5 * f - 0.5 * fp)
        ynext = y + dy

    return AdvanceResult(ynext, None, m.source(t, ynext))


# }}}


# {{{ AtanganaSeda3


@dataclass(frozen=True)
class AtanganaSeda3[F: StateFunction](AtanganaSeda[F]):
    r"""Discretization of the :class:`~pycaputo.derivatives.CaputoFabrizioOperator`
    based on Section 5 from [Atangana2021]_.

    This method is implemented in the ``AS_Method_for_Chaotic_with_CF_Fractional.m``
    code snippet shown in the Appendix. It uses the third-order integral
    quadrature from Eq. (5.12) together with the Euler/AB2 start-up.

    .. warning::

        The method is first order as published. It shares the lagged non-integral
        term of :class:`AtanganaSeda2`, so the higher-order quadrature does not
        change the global order.
    """

    @property
    @override
    def order(self) -> float:
        return 1.0


@advance_state.register(AtanganaSeda3)
def _advance_state_caputo_fabrizio_atangana_seda3[F: StateFunction](
    m: AtanganaSeda3[F],
    state: IntegratorState[AtanganaSedaCache],
    acc: AtanganaSedaAccumulate,
) -> AdvanceResult:
    t = state.tnext
    dt = state.dt
    y = state.y
    M1 = state.cache.m1
    M2 = state.cache.m2
    fs = acc.fs

    # NOTE: code in Atangana2021, Appendix A the first two equations are
    #       y1 = y0 + dt * f0
    #       y2 = y1 + dt * (1.5 * f1 - 0.5 * f0)
    # which is not consistent with Section 5, Equation 5.5. We use the correct
    # formulas instead, although some of the results no longer match..

    f = fs[-1]
    if fs.shape[0] == 1:
        # NOTE: first iteration: standard Forward Euler
        dy = M1 * f + dt * M2 * f
    elif fs.shape[0] == 2:
        # NOTE: second iteration: AtanganaSeda2
        fp = fs[-2]
        dy = M1 * (f - fp) + dt * M2 * (1.5 * f - 0.5 * fp)
    else:
        # NOTE: otherwise: Equation 5.12
        fp = fs[-2]
        fpp = fs[-3]

        dy = M1 * (f - fp) + dt * M2 * (
            23.0 / 12.0 * f - 4.0 / 3.0 * fp + 5.0 / 12.0 * fpp
        )

    ynext = y + dy
    return AdvanceResult(ynext, None, m.source(t, ynext))


# }}}
