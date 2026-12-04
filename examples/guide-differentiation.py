# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

"""This example showcases how to create a new differentiation method.

The definition is given by registering a new method using ``diff.register``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, override

import numpy as np

from pycaputo.derivatives import RiemannLiouvilleDerivative, Side
from pycaputo.typing import (
    Array1D,
    Array2D,
    ArrayOrScalarFunction,
    Scalar,
    is_scalar_function,
)

if TYPE_CHECKING:
    from pycaputo.grid import Points

# {{{

# [class-definition-start]
from pycaputo.differentiation import DerivativeMethod


@dataclass(frozen=True)
class RiemannLiouvilleDerivativeMethod(DerivativeMethod):
    alpha: float

    @property
    @override
    def name(self) -> str:
        return "RLdiff"

    @property
    @override
    def d(self) -> RiemannLiouvilleDerivative:
        return RiemannLiouvilleDerivative(self.alpha, side=Side.Left)
        # [class-definition-end]


# }}}


# {{{

# [register-start]
from pycaputo.differentiation import (
    diff,
    differentiation_matrix,
    diffs,
    quadrature_weights,
)


@quadrature_weights.register(RiemannLiouvilleDerivativeMethod)
def _quadrature_weights_rl(
    m: RiemannLiouvilleDerivativeMethod,
    p: Points,
    n: int,
) -> Array1D[np.floating[Any]]:
    # ... add an actual implementation here ...
    return np.zeros(n, dtype=p.x.dtype)


@differentiation_matrix.register(RiemannLiouvilleDerivativeMethod)
def _differentiation_matrix_rl(
    m: RiemannLiouvilleDerivativeMethod,
    p: Points,
) -> Array2D[np.floating[Any]]:
    # ... add an actual implementation here ...
    return np.zeros((p.size, p.size), dtype=p.x.dtype)


@diffs.register(RiemannLiouvilleDerivativeMethod)
def _diffs_rl(
    m: RiemannLiouvilleDerivativeMethod,
    f: ArrayOrScalarFunction,
    p: Points,
    n: int,
) -> Scalar:
    # ... add an actual implementation here ...
    return np.float64(0.0)


@diff.register(RiemannLiouvilleDerivativeMethod)
def _diff_rl(
    m: RiemannLiouvilleDerivativeMethod,
    f: ArrayOrScalarFunction,
    p: Points,
) -> Array1D[np.floating[Any]]:
    fx = f(p.x) if is_scalar_function(f) else f
    # ... add an actual implementation here ...
    return np.zeros_like(fx)
    # [register-end]


# }}}


m = RiemannLiouvilleDerivativeMethod(alpha=0.9)
