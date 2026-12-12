# SPDX-FileCopyrightText: 2024 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, override

import numpy as np

from pycaputo.derivatives import CaputoDerivative
from pycaputo.stepping import (
    FractionalDifferentialEquationMethod,
    IntegratorCache,
    IntegratorState,
    make_integrator_state,
    perform_step,
)
from pycaputo.typing import Array1D, StateFunction

if TYPE_CHECKING:
    from pycaputo.history import History

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplineCollocationMethod[F: StateFunction](
    FractionalDifferentialEquationMethod[CaputoDerivative, F]
):
    """A spline collocation method for the Caputo fractional derivative."""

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
class SplineCollocationCache(IntegratorCache):
    alpha: Array1D[np.floating[Any]]
    """Caputo derivative order."""


@make_integrator_state.register(SplineCollocationMethod)
def _make_integrator_state_caputo_spline_collocation[F: StateFunction](
    m: SplineCollocationMethod[F],
    history: History | None = None,
    *,
    dtinit: float | None = None,
) -> IntegratorState[SplineCollocationCache]:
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

    alpha = np.array([d.alpha for d in m.ds], dtype=y0.dtype)
    cache = SplineCollocationCache(alpha=alpha)

    return make_integrator_state_default(m, history, cache, dtinit=dtinit)


@perform_step.register(SplineCollocationMethod)
def _perform_step_caputo_spline_collocation[F: StateFunction](
    m: SplineCollocationMethod[F],
    state: IntegratorState[SplineCollocationCache],
) -> IntegratorState[SplineCollocationCache]:
    from pycaputo.fode.base import perform_step_default

    return perform_step_default(m, state)
