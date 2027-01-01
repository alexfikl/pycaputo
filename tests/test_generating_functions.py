# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import pathlib

import numpy as np
import numpy.linalg as la
import pytest

from pycaputo.utils import get_environ_bool, set_recommended_matplotlib

TEST_FILENAME = pathlib.Path(__file__)
TEST_DIRECTORY = TEST_FILENAME.parent
ENABLE_VISUAL = get_environ_bool("ENABLE_VISUAL")

log = logging.getLogger(__name__)
if ENABLE_VISUAL:
    set_recommended_matplotlib()


# {{{ test_lmm_starting_weights


@pytest.mark.parametrize("name", ["diethelm", "lubich"])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("alpha", [0.5, 0.9, 1.75])
def test_lmm_starting_weights_shape(name: str, order: int, alpha: float) -> None:
    import pycaputo.generating_functions as lmm

    if name == "diethelm":
        sigma = lmm.diethelm_starting_powers(order, alpha)
    elif name == "lubich":
        sigma = lmm.lubich_starting_powers(order, alpha)
    else:
        raise ValueError(f"Unknown starting weights: {name!r}")

    npoints = 128
    w = lmm.lubich_bdf_weights(alpha, order, npoints)

    for k, ws in lmm.lmm_starting_weights(w, sigma, alpha):
        assert k >= sigma.size
        assert ws.shape == sigma.shape
        assert np.all(np.isfinite(ws))


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("alpha", [0.5, 1.75])
@pytest.mark.parametrize("atol", [None, 1.0e-12])
def test_lmm_starting_weights_exactness(
    order: int, alpha: float, atol: float | None
) -> None:
    from scipy.special import gamma

    import pycaputo.generating_functions as lmm

    npoints = 32
    sigma = lmm.lubich_starting_powers(order, alpha)
    w = lmm.lubich_bdf_weights(alpha, order, npoints)
    start = np.arange(sigma.size, dtype=float)

    for n, ws in lmm.lmm_starting_weights(w, sigma, alpha, atol=atol):
        assert n >= sigma.size
        assert ws.shape == sigma.shape
        assert np.all(np.isfinite(ws))

        j = np.arange(n + 1, dtype=float)
        jw = (j[None, :] ** sigma[:, None]) @ w[: n + 1][::-1]

        corr = (start[None, :] ** sigma[:, None]) @ ws
        exact = gamma(sigma + 1) / gamma(sigma + alpha + 1) * n ** (sigma + alpha)

        tol = 1.0e-8 if atol is None else 1.0e-7
        np.testing.assert_allclose(jw + corr, exact, rtol=tol, atol=tol)


def test_lmm_starting_weights_negative_sigma() -> None:
    import pycaputo.generating_functions as lmm

    w = lmm.lubich_bdf_weights(0.5, 2, 16)
    with pytest.raises(ValueError, match="negative starting powers"):
        for _ in lmm.lmm_starting_weights(w, np.array([-0.5, 1.0]), 0.5):
            pass


# }}}


# {{{ test_starting_powers


def test_diethelm_starting_powers() -> None:
    from pycaputo.generating_functions import diethelm_starting_powers

    sigma = diethelm_starting_powers(2, 0.25)
    np.testing.assert_allclose(sigma, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-12)


def test_lubich_starting_powers() -> None:
    from pycaputo.generating_functions import lubich_starting_powers

    np.testing.assert_allclose(lubich_starting_powers(2, 0.5), [0.0, 1.0])
    np.testing.assert_allclose(lubich_starting_powers(2, 1.0), [0.0, 1.0])
    np.testing.assert_allclose(lubich_starting_powers(1, 1.75), [0.0])
    np.testing.assert_allclose(lubich_starting_powers(3, 2.5), [0.0, 1.0, 2.0])


# }}}


# {{{ test_lubich_bdf_weights


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("alpha", [0.1, 0.5, 1.25, 2.5, 5.27])
def test_lubich_bdf_weights(order: int, alpha: float) -> None:
    """
    Check that the Lubich weights can integrate a smooth function.
    """

    from pycaputo.generating_functions import lubich_bdf_weights
    from pycaputo.utils import EOCRecorder, savefig

    eoc = EOCRecorder(order=order)
    a, b = 0.0, 1.0

    if ENABLE_VISUAL:
        import matplotlib.pyplot as mp

        fig = mp.figure()
        ax = fig.gca()

    from math import gamma

    for n in [64, 128, 256, 512, 1024]:
        t = np.linspace(a, b, n)
        h = t[1] - t[0]
        w = lubich_bdf_weights(alpha, order, n)

        int_ref = (t - a) ** alpha / gamma(1 + alpha)
        int_bdf = np.empty_like(int_ref)

        fx = np.ones_like(w)
        for k in range(1, n - 1):
            int_bdf[k] = h**alpha * np.sum(w[: k + 1] * fx[: k + 1])

        error = la.norm(int_ref[5:-5] - int_bdf[5:-5], ord=np.inf) / la.norm(
            int_ref[5:-5], ord=np.inf
        )
        log.info("ref %.12e bdf %.12e error %.12e", int_ref[-5], int_bdf[-5], error)

        eoc.add_data_point(h, error)

        if ENABLE_VISUAL:
            ax.semilogy(t, abs(int_ref - int_bdf) + 1.0e-16)
            # ax.plot(t, int_ref, "k--")
            # ax.plot(t, int_bdf)

    log.info("\n%s", eoc)

    if ENABLE_VISUAL:
        ax.set_xlabel("$t$")
        ax.set_ylabel(f"$I^{{{alpha}}}_{{RL}}[1]$")

        filename = f"test_lmm_lubich_bdf_{order}_{alpha}".replace(".", "_")
        savefig(fig, TEST_DIRECTORY / filename)


# }}}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        pytest.main([__file__])
