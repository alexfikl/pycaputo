# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pytest

from pycaputo.utils import get_environ_bool, set_recommended_matplotlib

TEST_FILENAME = pathlib.Path(__file__)
TEST_DIRECTORY = TEST_FILENAME.parent
ENABLE_VISUAL = get_environ_bool("ENABLE_VISUAL")

log = logging.getLogger(__name__)
if ENABLE_VISUAL:
    set_recommended_matplotlib()


# {{{ test_starting_weights


@pytest.mark.parametrize("name", ["diethelm", "lubich"])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("alpha", [0.5, 0.9, 1.75])
def test_starting_weights_shape(name: str, order: int, alpha: float) -> None:
    import pycaputo.lmm_weights as lmm

    npoints = 128
    w = lmm.lubich_bdf_weights(alpha, order, npoints)

    if name == "diethelm":
        sigma = lmm.diethelm_starting_powers(order, alpha)
        weights = lmm.diethelm_starting_weights(w, sigma, alpha)
        empty = lmm.diethelm_starting_weights(w[:1], sigma, alpha)
    elif name == "lubich":
        sigma = lmm.lubich_starting_powers(order, alpha)
        weights = lmm.lubich_starting_weights(w, sigma, alpha)
        empty = lmm.lubich_starting_weights(w[:1], sigma, alpha)
    else:
        raise ValueError(f"Unknown starting weights: {name!r}")

    assert weights.shape == (w.size - 1, sigma.size)
    assert np.all(np.isfinite(weights))
    assert empty.shape == (0, sigma.size)


@pytest.mark.parametrize("weight_name", ["trapezoidal", "newton_gregory", "bdf"])
@pytest.mark.parametrize("alpha", [0.25, 0.5, 1.75])
def test_diethelm_starting_weights_exactness(weight_name: str, alpha: float) -> None:
    from scipy.special import gamma

    import pycaputo.lmm_weights as lmm

    npoints = 32
    if weight_name == "trapezoidal":
        w = lmm.trapezoidal_weights(alpha, npoints)
    elif weight_name == "newton_gregory":
        w = lmm.newton_gregory_weights(alpha, 1, npoints)
    elif weight_name == "bdf":
        w = lmm.lubich_bdf_weights(alpha, 2, npoints)
    else:
        raise ValueError(f"Unknown weights: {weight_name!r}")

    sigma = lmm.diethelm_starting_powers(2, alpha)
    omega = lmm.diethelm_starting_weights(w, sigma, alpha)
    assert omega.shape == (w.size - 1, sigma.size)

    nodes = np.arange(sigma.size, dtype=float)
    for n in range(1, w.size):
        ws = omega[n - 1]
        assert np.all(np.isfinite(ws))

        j = np.arange(n + 1, dtype=float)
        conv = (j[None, :] ** sigma[:, None]) @ w[: n + 1][::-1]
        corr = (nodes[None, :] ** sigma[:, None]) @ ws
        exact = (
            gamma(sigma + 1) / gamma(sigma + alpha + 1) * float(n) ** (sigma + alpha)
        )

        np.testing.assert_allclose(conv + corr, exact, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("alpha", [0.25, 0.5, 1.75])
def test_diethelm_starting_weights_constant(alpha: float) -> None:
    from scipy.special import gamma

    import pycaputo.lmm_weights as lmm

    npoints = 16
    w = lmm.trapezoidal_weights(alpha, npoints)
    sigma = np.array([0.0])
    omega = lmm.diethelm_starting_weights(w, sigma, alpha)
    assert omega.shape == (npoints, 1)

    n = np.arange(1, w.size, dtype=float)
    expected = n**alpha / gamma(alpha + 1) - np.cumsum(w)[1:]
    np.testing.assert_allclose(omega[:, 0], expected, rtol=1e-12, atol=1e-12)


def test_diethelm_starting_weights_negative_sigma() -> None:
    import pycaputo.lmm_weights as lmm

    w = lmm.lubich_bdf_weights(0.5, 2, 16)
    with pytest.raises(ValueError, match="negative starting powers"):
        lmm.diethelm_starting_weights(w, np.array([-0.5, 1.0]), 0.5)


# }}}


# {{{ test_trapezoidal_weights


@pytest.mark.parametrize("alpha", [0.25, 0.5, 1.5, 1.75, -0.5])
def test_trapezoidal_weights_generating_function(alpha: float) -> None:
    import pycaputo.lmm_weights as lmm

    n = 128
    z = 0.25
    w = lmm.trapezoidal_weights(alpha, n)
    assert w.shape == (n + 1,)

    ref = ((1.0 + z) / (2.0 * (1.0 - z))) ** alpha
    val = np.sum(w * z ** np.arange(w.size, dtype=float))
    np.testing.assert_allclose(val, ref, rtol=1e-12, atol=1e-13)


def test_trapezoidal_weights_analytic() -> None:
    import pycaputo.lmm_weights as lmm

    n = 8
    np.testing.assert_allclose(
        lmm.trapezoidal_weights(0.0, n), [1.0] + [0.0] * n, atol=1e-15
    )
    np.testing.assert_allclose(
        lmm.trapezoidal_weights(1.0, n), [0.5] + [1.0] * n, atol=1e-15
    )
    np.testing.assert_allclose(lmm.trapezoidal_weights(0.5, 0), [2.0**-0.5])


# }}}


# {{{ test_newton_gregory_weights


@pytest.mark.parametrize("alpha", [0.25, 0.5, 1.5, 1.75, -0.5])
def test_newton_gregory_weights_generating_function(alpha: float) -> None:
    import pycaputo.lmm_weights as lmm

    n = 128
    z = 0.25
    w = lmm.newton_gregory_weights(alpha, 1, n)
    assert w.shape == (n + 1,)

    ref = (1.0 - z) ** (-alpha) * (1.0 - 0.5 * alpha * (1.0 - z))
    val = np.sum(w * z ** np.arange(w.size, dtype=float))
    np.testing.assert_allclose(val, ref, rtol=1e-12, atol=1e-13)


def test_newton_gregory_weights_analytic() -> None:
    import pycaputo.lmm_weights as lmm

    n = 8
    np.testing.assert_allclose(
        lmm.newton_gregory_weights(0.0, 1, n), [1.0] + [0.0] * n, atol=1e-15
    )
    np.testing.assert_allclose(
        lmm.newton_gregory_weights(1.0, 1, n), [0.5] + [1.0] * n, atol=1e-15
    )
    np.testing.assert_allclose(lmm.newton_gregory_weights(0.5, 1, 0), [0.75])


@pytest.mark.parametrize("k", [0, 2])
def test_newton_gregory_weights_unsupported_k(k: int) -> None:
    import pycaputo.lmm_weights as lmm

    with pytest.raises(ValueError, match="only 2-term truncations"):
        lmm.newton_gregory_weights(0.5, k, 4)


# }}}


# {{{ test_starting_powers


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [
        (0.1, [i / 10.0 for i in range(11)]),
        (0.25, [0.0, 0.25, 0.5, 0.75, 1.0]),
        (0.5, [0.0, 0.5, 1.0]),
        (1.0, [0.0, 1.0]),
        (1.25, [0.0, 1.0]),
        (2.0, [0.0, 1.0]),
    ],
)
def test_diethelm_starting_powers(alpha: float, expected: list[float]) -> None:
    from pycaputo.lmm_weights import diethelm_starting_powers

    sigma = diethelm_starting_powers(2, alpha)
    np.testing.assert_allclose(sigma, expected, atol=1e-12)


def test_lubich_starting_powers() -> None:
    from pycaputo.lmm_weights import lubich_starting_powers

    np.testing.assert_allclose(lubich_starting_powers(2, 0.5), [0.0, 1.0])
    np.testing.assert_allclose(lubich_starting_powers(2, 1.0), [0.0, 1.0])
    np.testing.assert_allclose(lubich_starting_powers(1, 1.75), [0.0])
    np.testing.assert_allclose(lubich_starting_powers(3, 2.5), [0.0, 1.0, 2.0])


# }}}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        pytest.main([__file__])
