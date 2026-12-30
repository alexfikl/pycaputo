# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.linalg as la

if TYPE_CHECKING:
    from pycaputo.typing import Array1D, Array2D, StateFunction

log = logging.getLogger(__name__)


class ImplicitSolver(Protocol):
    def __call__(
        self,
        t: float,
        y0: Array1D[np.floating[Any]],
        c: Array1D[np.floating[Any]],
        r: Array1D[np.floating[Any]],
    ) -> Array1D[np.floating[Any]]:
        r"""Find the root :math:`\mathbf{y}_{n + 1}` of implicit methods of the form

        .. math::

            \mathbf{y}_{n + 1}
            - \mathbf{c}_{n + 1} \mathbf{f}(t_{n + 1}, \mathbf{y}_{n + 1})
            = \mathbf{r}_n.

        :arg t: known time of the solution :math:`\mathbf{y}`.
        :arg y0: initial guess to the solution, mainly used by iterative methods.
        :arg c: factor multiplying the nonlinear-right-hand side :math:`\mathbf{f}`.
        :arg r: explicit terms in the equation that do not depend on
            :math:`(t_{n + 1}, \mathbf{y}_{n + 1})`.
        """


@dataclass(frozen=True, eq=False)
class ScipySolver:
    """A wrapper class around ``scipy.optimize`` used to solve the implicit
    equation.
    """

    __hash__ = None

    f: StateFunction
    """The differential equation right-hand side function."""
    # NOTE: 'df' is typed as a 'StateFunction' for convenience, but it must
    # return the Jacobian of 'f' (with shape ``(n, n)``), not an array with
    # the same shape as the state.
    df: StateFunction | None
    r"""The Jacobian of :math:`\mathbf{f}`."""
    kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional arguments to pass to the ``scipy`` solver."""

    def __call__(
        self,
        t: float,
        y0: Array1D[np.floating[Any]],
        c: Array1D[np.floating[Any]],
        r: Array1D[np.floating[Any]],
    ) -> Array1D[np.floating[Any]]:
        import scipy.optimize as so

        assert c.shape == y0.shape, (
            f"'c' shape {c.shape} does not match 'y0' shape {y0.shape}"
        )

        def func(y: Array1D[np.floating[Any]]) -> Array1D[np.floating[Any]]:
            fv = self.f(t, y)
            assert fv.shape == y.shape, (
                f"'f' returned shape {fv.shape} for 'y' with shape {y.shape}"
            )
            return np.array(y - c * fv - r, dtype=y0.dtype)

        def jac(y: Array1D[np.floating[Any]]) -> Array2D[np.floating[Any]]:
            assert self.df is not None

            df = np.atleast_2d(self.df(t, y))
            assert df.shape == (y.size, y.size), (
                f"'df' returned shape {df.shape} for 'y' with size {y.size}: "
                f"expected {(y.size, y.size)}"
            )
            return np.eye(y.size, dtype=y0.dtype) - np.diag(c) @ df

        # NOTE: the default `hybr` method seems to be working fast enough. For
        # scalar methods, it's not really worth doing anything fancier either
        result = so.root(
            func,
            y0,
            jac=jac if self.df is not None else None,
            **self.kwargs,
        )

        y = np.array(result.x)
        if __debug__:
            error = la.norm(y - c * self.f(t, y) - r)
            rtol = 1.0e-6 * la.norm(y)
            assert error < rtol, (error, rtol)

        return y
