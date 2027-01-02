# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

r"""Convolution weights and generating functions for FLMMs.

Throughout this module, a positive :math:`\alpha` denotes the order of the
fractional integral :math:`I^\alpha`, while a negative :math:`\alpha` denotes
the corresponding fractional derivative.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import DTypeLike

    from pycaputo.typing import Array1D, Array2D

# {{{ FLMM: Starting Weights


def lmm_starting_weights(
    w: Array1D[np.floating[Any]],
    sigma: Array1D[np.floating[Any]],
    alpha: float,
    *,
    atol: float | None = None,
) -> Iterator[tuple[int, Array1D[np.floating[Any]]]]:
    r"""Constructs starting weights for a given set of weights *w* of a
    fractional-order linear multistep method (FLMM).

    The starting weights are introduced to handle a lack of smoothness of the
    function :math:`f(x)` being integrated. They are constructed in such a way
    that they are exact for a series of monomials, which results in an accurate
    quadrature for functions of the form :math:`f(x) = f_i x^{\sigma_i} +
    x^{\beta} g(x)`, where :math:`g` is smooth and :math:`\beta < p` (see
    Remark 3.6 and Eq. (3.49) in [Li2020]_). This ensures that the Taylor
    expansion near the origin is sufficiently accurate.

    Therefore, they are obtained by solving

    .. math::

        \sum_{j = 0}^{s} w_{n, j} j^{\sigma_k}
        =
        \frac{\Gamma(\sigma_k + 1)}{\Gamma(\sigma_k + \alpha + 1)}
        n^{\sigma_k + \alpha}
        -
        \sum_{j = 0}^n \omega_{n - j} j^{\sigma_k},
        \qquad k = 0, \dots, s,

    for a set of :math:`s + 1` powers :math:`\sigma_k`, where :math:`\omega_j`
    are the convolution weights and :math:`w_{n, j}` are the starting weights
    (see Eq. (3.40) and Remark 3.6 in [Li2020]_, as well as Eq. (16) in
    [Garrappa2015b]_). In the simplest case, we can just set :math:`\sigma \in
    \{0, 1, \dots, p - 1\}` and obtain integer powers. Other values can be
    chosen depending on the behaviour of :math:`f(x)` near the origin.

    Note that the starting weights are only computed for :math:`n \ge s + 1`,
    where :math:`s = \sigma.size - 1`. The initial :math:`s + 1` steps are
    expected to be computed in some other fashion.

    :arg w: convolution weights :math:`\omega_j` of an FLMM for the fractional
        integral of order :math:`\alpha`.
    :arg sigma: an array of non-negative monomial powers for which the starting
        weights are exact.
    :arg alpha: order of the fractional integral to approximate.
    :arg atol: absolute tolerance used for the GMRES solver. If *None*, an
        exact LU-based solver is used instead (see Section 3.2 in [Diethelm2006]_
        for a discussion of these methods).

    :returns: the index and starting weights for every point :math:`n \ge s + 1`.
    """

    from scipy.linalg import lu_factor, lu_solve
    from scipy.sparse.linalg import gmres
    from scipy.special import gamma

    q = sigma.size
    if q == 0:
        return

    if (smin := sigma[np.argmin(sigma)]) < 0:
        raise ValueError(f"negative starting powers are not supported: {smin}")

    # construct the Vandermonde matrix
    j = np.arange(q, dtype=w.dtype)
    V = j[None, :] ** sigma[:, None]
    assert np.all(np.isfinite(V))

    if atol is None:
        lu_p = lu_factor(V)

    j = np.arange(w.size, dtype=w.dtype)
    jsigma = j[None, :] ** sigma[:, None]

    for n in range(q, w.size):
        conv = jsigma[:, : n + 1] @ w[: n + 1][::-1]
        rhs = gamma(sigma + 1) / gamma(sigma + alpha + 1) * n ** (sigma + alpha) - conv

        if atol is None:
            omega = lu_solve(lu_p, rhs)
        else:
            omega, _ = gmres(V, rhs, atol=atol)  # ty: ignore[no-matching-overload]

        assert omega.dtype == w.dtype
        assert np.all(np.isfinite(omega))

        yield n, omega


def diethelm_starting_powers(
    order: int, alpha: float, *, dtype: DTypeLike | None = None
) -> Array1D[np.floating[Any]]:
    r"""Generate monomial powers for the starting weights from [Diethelm2006]_.

    The proposed starting weights are given in Section 3.1 from [Diethelm2006]_ as

    .. math::

        \sigma \in \{i + \alpha j \mid i, j \ge 0, i + \alpha j \le p - 1 \},

    where :math:`p` is the desired order. For certain values of :math:`\alpha`,
    these monomials can repeat, e.g. for :math:`\alpha = 0.1` we get the same
    value for :math:`(i, j) = (1, 0)` and :math:`(i, j) = (0, 10)`. This function
    returns only unique powers.

    Note that this is the same set of powers as in [Garrappa2015b]_.

    :arg order: order of the LMM method.
    :arg alpha: order of the fractional integral.
    """
    from math import floor

    if dtype is None:
        dtype = np.dtype(np.float64)

    a = abs(alpha)
    limit = order - 1
    result = []

    for i in range(order):
        jmax = floor((limit - i) / a)
        result.extend(i + a * j for j in range(jmax + 1))

    return np.asarray(np.unique(result), dtype=dtype)


# }}}


# {{{ backward differentiation formulas


def lubich_starting_powers(
    order: int,
    alpha: float,
    *,
    beta: float | Sequence[float] = 1.0,
    dtype: DTypeLike | None = None,
) -> Array1D[np.floating[Any]]:
    r"""Generate monomial powers for the starting weights from [Lubich1986]_.

    The proposed starting weights are given in Section 4.2, Theorem 2.4 from
    [Lubich1986]_ as

    .. math::

        \sigma \in \{
            q + \beta - 1 \mid
            q \in \mathbb{N}_0,\;
            q + \beta - 1 \le p - 1 \text{ or } q + \alpha + \beta - 1 < p
        \}.

    This is meant to model functions such as :math:`f(x) = x^{\beta - 1} g(x)`,
    where :math:`g(x)` is smooth. If the singularity is known exactly, then
    that :math:`\beta` should be used. Otherwise, choosing multiple values for
    *beta* could be beneficial to improve accuracy.

    :arg order: order of the FLMM method.
    :arg alpha: order of the fractional integral.
    """
    from math import floor

    if isinstance(beta, (int, float)):
        beta = (beta,)

    if dtype is None:
        dtype = np.dtype(np.float64)

    if not beta:
        return np.array([], dtype=dtype)

    result = []
    for beta_i in beta:
        qmax = floor(max(order - beta_i, order - alpha - beta_i + 1))
        if qmax < 0:
            q = np.array([], dtype=dtype)
        else:
            q = np.arange(qmax + 1, dtype=dtype)
            q = q[(q + beta_i - 1 <= order - 1) | (q + alpha + beta_i - 1 < order)]

        result.append(q + beta_i - 1)

    # NOTE: need to wrap here to preserve dtype -- otherwise an `np.int64` dtype
    # with a floating point `beta` would incorrectly give a `float64` result
    return np.asarray(np.unique(np.hstack(result)), dtype=dtype)


def lubich_starting_weights(
    w: Array1D[np.floating[Any]],
    sigma: Array1D[np.floating[Any]],
    alpha: float,
) -> Array2D[np.floating[Any]]:
    r"""Construct starting weights following Section 4.2 of [Lubich1986]_.

    The starting weights are defined by Eq. (4.1) from [Lubich1986]_ as

    .. math::

        \sum_{j = 1}^s w_{n, j} j^{\sigma_k}
        =
        \frac{\Gamma(\sigma_k + 1)}{\Gamma(\sigma_k + \alpha + 1)}
        n^{\sigma_k + \alpha}
        -
        \sum_{j = 1}^n \omega_{n - j} j^{\sigma_k},

    for :math:`k = 0, \dots, s - 1`. To use the powers from the paper, use
    :func:`lubich_starting_powers` to compute *sigma*.

    :arg w: convolution weights :math:`\omega_j` of an FLMM for the fractional
        integral of order :math:`\alpha`.
    :arg sigma: an array of monomial powers for which the starting weights are exact.
    :arg alpha: order of the fractional integral to approximate.

    :returns: an array of shape ``(N - 1, s)`` containing the starting weights.
    """
    from scipy.signal import fftconvolve
    from scipy.special import gamma

    s = sigma.size
    npoints = max(w.size - 1, 0)
    if s == 0 or npoints == 0:
        return np.empty((npoints, s), dtype=w.dtype)

    # construct the Vandermonde matrix on the one-indexed nodes
    j = np.arange(1, s + 1, dtype=w.dtype)
    V = j[None, :] ** sigma[:, None]
    assert np.all(np.isfinite(V))

    # compute right-hand side
    n = np.arange(1, w.size, dtype=w.dtype)
    jsigma = n[None, :] ** sigma[:, None]
    scale = gamma(sigma + 1) / gamma(sigma + alpha + 1)

    rhs = np.asarray(scale[:, None] * jsigma * n[None, :] ** alpha, dtype=w.dtype)
    for k in range(s):
        rhs[k] -= fftconvolve(jsigma[k], w[:npoints], mode="full")[:npoints]

    # solve: each system is at most 6x6 for [Lubich1986], so this is fine
    # conditioning wise, unlike [Diethelm2006] which might have bigger matrices.
    omega = np.linalg.solve(V, rhs)

    assert omega.dtype == w.dtype
    assert np.all(np.isfinite(omega))

    return omega.T


def lubich_bdf_weights(alpha: float, order: int, n: int) -> Array1D[np.floating[Any]]:
    r"""This function generates the weights for the p-BDF methods of [Lubich1986]_.

    Table 1 from [Lubich1986]_ gives the generating functions. The weights
    constructed here are the coefficients of the Taylor expansion of the
    generating functions. In particular, the generating functions are given by

    .. math::

        w^\alpha_p(\zeta) \triangleq
            \left(\sum_{k = 1}^p \frac{1}{k} (1 - \zeta)^k\right)^{-\alpha}.

    The corresponding weights can be computed from the recursion formula
    (see Theorem 4 in [Garrappa2015b]_)

    .. math::

        w^\alpha_k \triangleq \frac{1}{k c_0} \sum_{j = 0}^{k - 1}
            (-\alpha (k - j) - j) c_{k - j} w^\alpha_j

    where :math:`c_k` represent the coefficients of :math:`\zeta^k` in the
    generating function (with :math:`c_k = 0` for :math:`k > p`). While this
    formula is valid for larger order :math:`p`, we restrict here to a maximum
    order of 6, as the classical BDF methods of larger orders are not stable.

    :arg alpha: order of the fractional operator, where a positive value is
        used to approximate the integral and a negative value is used to
        approximate the derivative.
    :arg order: order of the method, only :math:`1 \le p \le 6` is supported.
    :arg n: highest index of the coefficients

    :returns: an array of shape ``(n + 1,)`` of quadrature weights.
    """
    if order <= 0:
        raise ValueError(f"negative orders are not supported: {order}")

    if n <= order:
        raise ValueError(
            f"number of points '{n}' cannot be smaller than the order '{order}'"
        )

    if order == 1:
        c = np.array([1.0, -1.0])
    elif order == 2:
        c = np.array([3.0 / 2.0, -2.0, 1.0 / 2.0])
    elif order == 3:
        c = np.array([11.0 / 6.0, -3.0, 3.0 / 2.0, -1.0 / 3.0])
    elif order == 4:
        c = np.array([25.0 / 12.0, -4.0, 3.0, -4.0 / 3.0, 1.0 / 4.0])
    elif order == 5:
        c = np.array([137.0 / 60.0, -5.0, 5.0, -10.0 / 3.0, 5.0 / 4.0, -1.0 / 5.0])
    elif order == 6:
        c = np.array([
            49.0 / 20.0,
            -6.0,
            15.0 / 2.0,
            -20.0 / 3.0,
            15.0 / 4.0,
            -6.0 / 5.0,
            1.0 / 6.0,
        ])
    else:
        raise ValueError(f"Unsupported order '{order}'")

    w = np.empty(n + 1)
    w[0] = c[0] ** -alpha

    p = c.size - 1
    cl = c[1:]
    lcoef = np.arange(1, p + 1, dtype=float) * (1.0 - alpha) * cl
    c0_inv = 1.0 / c[0]

    for k in range(1, min(n, p - 1) + 1):
        wk = w[k - 1 :: -1]
        w[k] = (np.dot(lcoef[:k], wk) - k * np.dot(cl[:k], wk)) * c0_inv / k

    for k in range(p, n + 1):
        wk = w[k - p : k][::-1]
        w[k] = (np.dot(lcoef, wk) - k * np.dot(cl, wk)) * c0_inv / k

    return w


# }}}


# {{{ trapezoidal formulas


def trapezoidal_weights(alpha: float, n: int) -> Array1D[np.floating[Any]]:
    r"""This function constructions the weights for the trapezoidal method
    from Section 4.1 in [Garrappa2015b]_.

    The trapezoidal method has the generating function

    .. math::

        w^\alpha(\zeta) \triangleq \left(
            \frac{1}{2} \frac{1 + \zeta}{1 - \zeta}
        \right)^\alpha,

    which expands into an infinite series. This function returns the truncation
    of that series to its first *n + 1* terms (orders :math:`0` through *n*),
    which give the desired weights.

    :arg alpha: order of the fractional operator, where a positive value is
        used to approximate the integral and a negative value is used to
        approximate the derivative.
    :arg n: highest index of the coefficients in the power series of
        :math:`w^\alpha(\zeta)`.
    """

    # NOTE: the generating function from Section 4.1 in [Garrappa2015b]_ satisfies
    #
    #   (1 - z**2) w'(z) = 2 * alpha * w(z).
    #
    # Expanding both sides and matching terms gives the recurrence below. The
    # paper recommends using an FFT, but that's O(n log n) compared to the O(N)
    # recurrence. The Python loop may slow it down, but not anytime soon.

    omega = np.empty(n + 1)
    omega[0] = 2.0 ** (-alpha)
    if n == 0:
        return omega

    omega[1] = 2.0 * alpha * omega[0]
    for k in range(1, n):
        omega[k + 1] = (2.0 * alpha * omega[k] + (k - 1) * omega[k - 1]) / (k + 1)

    return omega


# }}}


# {{{ Newton-Gregory formulas


def newton_gregory_weights(alpha: float, k: int, n: int) -> Array1D[np.floating[Any]]:
    r"""This function constructions the weights for the Newton-Gregory method
    from Section 4.2 in [Garrappa2015b]_.

    The Newton-Gregory family of methods have the generating functions

    .. math::

        w^\alpha_k(\zeta) \triangleq
            \frac{[(G(\zeta))^\alpha]_k}{(1 - \zeta)^\alpha},

    where :math:`[(G(\zeta))^\alpha]_k` is the truncated power series
    expansion of

    .. math::

        (G(\zeta))^\alpha = \left(\frac{\zeta - 1}{\log \zeta}\right)^\alpha

    around :math:`\zeta = 1`, keeping terms up to :math:`(1 - \zeta)^k`.

    Note that this is not a classic expansion in the sense of [Lubich1986]_
    because the :math:`G(\zeta)` function is first raised to the
    :math:`\alpha` power and then truncated to :math:`k + 1` terms. In a
    standard scheme, the generating function :math:`w^\alpha_k(\zeta)` is the
    one that is truncated.

    :arg alpha: order of the fractional operator, where a positive value is
        used to approximate the integral and a negative value is used to
        approximate the derivative.
    :arg k: degree of the truncated power series expansion of
        :math:`(G(\zeta))^\alpha`. Only ``k = 1`` (a two-term truncation) is
        currently supported.
    :arg n: highest index of the coefficients in the power series of
        :math:`w^\alpha_k(\zeta)`.
    """
    if k != 1:
        raise ValueError(f"only 2-term truncations (k = 1) are supported: got k = {k}")

    omega = np.empty(n + 1)
    omega[0] = 1.0
    for i in range(1, n + 1):
        omega[i] = (1 + (alpha - 1) / i) * omega[i - 1]

    omega[1:] = (1 - alpha / 2) * omega[1:] + alpha / 2 * omega[:-1]
    omega[0] = 1 - alpha / 2.0

    return omega


# }}}
