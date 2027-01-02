# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from pycaputo.derivatives import CaputoDerivative
from pycaputo.utils import get_environ_bool, set_recommended_matplotlib

if TYPE_CHECKING:
    from pycaputo.controller import Controller
    from pycaputo.history import History, HistoryView
    from pycaputo.typing import Array1D, Array2D

TEST_FILENAME = pathlib.Path(__file__)
TEST_DIRECTORY = TEST_FILENAME.parent
ENABLE_VISUAL = get_environ_bool("ENABLE_VISUAL")

log = logging.getLogger(__name__)
if ENABLE_VISUAL:
    set_recommended_matplotlib()


# {{{ history helpers


def make_history_data(
    n: int,
    shape: tuple[int, ...],
    *,
    rng: np.random.Generator | None = None,
) -> tuple[Array1D[np.floating[Any]], Array2D[np.floating[Any]]]:
    if rng is None:
        rng = np.random.default_rng()

    ts = 0.1 * np.arange(n, dtype=np.float64)
    ys = rng.random((n, *shape))
    return ts, ys


def fill_history[T: History](
    history: T,
    ts: Array1D[np.floating[Any]],
    ys: Array2D[np.floating[Any]],
) -> T:
    for t, y in zip(ts, ys, strict=True):
        history = history.add(t, y)
    return history


def check_intervals(
    history: History,
    ts: Array1D[np.floating[Any]],
    ys: Array2D[np.floating[Any]],
) -> None:
    covered = np.zeros(max(history.size - 1, 0), dtype=np.int64)

    prev: HistoryView | None = None
    for view in history.intervals():
        assert view.size > 0
        assert 0 <= view.overlap <= view.size
        assert np.array_equal(view.ts, ts[view.start : view.start + view.size])
        assert np.array_equal(view.storage, ys[view.start : view.start + view.size])

        if prev is not None and view.overlap > 0:
            assert view.overlap <= prev.size
            assert np.array_equal(
                view.ts[: view.overlap], prev.ts[prev.size - view.overlap :]
            )
            assert np.array_equal(
                view.storage[: view.overlap],
                prev.storage[prev.size - view.overlap :],
            )

        # NOTE: the first `overlap` entries belong to the previous view
        lo = view.start + max(view.overlap - 1, 0)
        covered[lo : view.start + view.size - 1] += 1
        prev = view

    expected = np.ones(max(history.size - 1, 0), dtype=np.int64)
    assert np.array_equal(covered, expected)


# }}}

# {{{ test_history_growth


def test_history_growth() -> None:
    from pycaputo.history import make_chunked_history

    history = make_chunked_history(32, (2,), dtype=np.float64, growable=True)

    nsizes = 512
    sizes = np.empty(nsizes, dtype=np.int64)
    sizes[0] = history.capacity

    for i in range(nsizes - 1):
        if i >= history.capacity:
            history = history.grow()

        sizes[i + 1] = history.capacity
        assert history.capacity > i

    # the capacity grows geometrically with the number of chunks
    assert history.nchunks > 1

    if not ENABLE_VISUAL:
        return

    from pycaputo.utils import figure

    with figure(TEST_DIRECTORY / "test_history_growth", normalize=True) as fig:
        ax = fig.gca()

        ax.plot(sizes[2:] / sizes[1:-1], "o-")
        ax.axhline(1.15, ls="--", color="k")
        ax.set_xlabel("$i$")
        ax.set_ylabel("Capacity")


# }}}

# {{{ test_history_append


def test_history_append() -> None:
    from pycaputo.history import make_chunked_history

    n = 32
    history = make_chunked_history(16, (2,), dtype=np.float64, growable=True)
    assert not history

    dt = 0.1
    rng = np.random.default_rng(seed=42)

    ts = np.empty(n, dtype=np.float64)
    ys = np.empty((n, 2), dtype=np.float64)
    for i in range(n):
        ts[i] = i * dt
        ys[i] = rng.random(size=2)

        history = history.add(ts[i], ys[i])

        assert history
        assert len(history) == i + 1

    assert len(history) == n
    check_intervals(history, ts, ys)


# }}}


# {{{ test_history_intervals


def test_history_intervals() -> None:
    from pycaputo.history import make_chunked_history

    rng = np.random.default_rng(42)

    n = 32
    ts, ys = make_history_data(n, (2,), rng=rng)

    # start small on purpose, so the history grows while filling
    history = make_chunked_history(4, ys.shape[1:], dtype=ys.dtype, growable=True)
    history = fill_history(history, ts, ys)

    assert len(history) == n
    assert history.shape == ys.shape[1:]
    assert history.dtype == ys.dtype
    assert history.capacity >= n

    check_intervals(history, ts, ys)

    # a preallocated history does not grow while filling
    history = make_chunked_history(n, ys.shape[1:], chunk_size=4, dtype=ys.dtype)
    nchunks = history.nchunks

    history = fill_history(history, ts, ys)

    assert history.nchunks == nchunks
    assert len(history) == n
    check_intervals(history, ts, ys)


# }}}


# {{{ test_history_limited_memory


def test_history_limited_memory() -> None:
    from pycaputo.history import make_limited_memory_history

    rng = np.random.default_rng(42)

    capacity = 8
    n = 3 * capacity
    ts, ys = make_history_data(n, (2,), rng=rng)

    history = make_limited_memory_history(capacity, ys.shape[1:], dtype=ys.dtype)
    history = fill_history(history, ts, ys)

    assert len(history) == capacity
    assert history.capacity == capacity
    assert np.array_equal(history.ts, ts[-capacity:])
    assert np.array_equal(history.storage, ys[-capacity:])

    check_intervals(history, ts[-capacity:], ys[-capacity:])
    assert [view.start for view in history.intervals()] == [0]


# }}}


# {{{ test_history_chunked


@pytest.mark.parametrize("chunk_size", [2, 3, 4, 7])
def test_history_chunked(chunk_size: int) -> None:
    from pycaputo.history import make_chunked_history

    rng = np.random.default_rng(42)

    # n - 1 is not generally divisible by chunk_size - 1, so the last
    # chunk is partially filled as well
    n = 20
    ts, ys = make_history_data(n, (2,), rng=rng)

    history = make_chunked_history(
        n, ys.shape[1:], chunk_size=chunk_size, dtype=ys.dtype
    )
    history = fill_history(history, ts, ys)

    assert len(history) == n
    assert history.chunk_size == chunk_size
    assert history.capacity >= n

    # every closed interval is covered exactly once, including boundaries
    check_intervals(history, ts, ys)

    # the first view has no overlap and later views repeat one point
    views = list(history.intervals())
    assert views[0].overlap == 0
    assert all(view.overlap == 1 for view in views[1:])

    # each chunk after the first repeats the previous chunk's last point; the
    # history can over-allocate, so only check chunks that are fully contained
    # in the stored data
    c = 1
    while c * (chunk_size - 1) < n - 1:
        i = c * (chunk_size - 1)
        assert history.ts[c][0] == ts[i]
        assert np.array_equal(history.storage[c][0], ys[i])
        c += 1


# }}}


# {{{ test_history_growable


def test_history_growable() -> None:
    from pycaputo.history import make_chunked_history

    rng = np.random.default_rng(42)

    n = 20
    ts, ys = make_history_data(n, (2,), rng=rng)
    shape = ys.shape[1:]

    # growing allocates more than one chunk at a time
    history = make_chunked_history(4, shape, dtype=ys.dtype, growable=True)
    assert history.growable
    assert history.nchunks == 1

    grown = history.grow()
    assert grown.nchunks > history.nchunks
    assert grown.capacity > history.capacity

    grown = fill_history(grown, ts, ys)
    assert len(grown) == n
    check_intervals(grown, ts, ys)

    # non-growable histories raise once they are full
    history = make_chunked_history(4, shape, dtype=ys.dtype, growable=False)
    assert not history.growable

    with pytest.raises(RuntimeError):
        history.grow()

    history = fill_history(history, ts[:4], ys[:4])
    assert len(history) == history.capacity

    with pytest.raises(RuntimeError):
        history.add(ts[4], ys[4])

    # but can be preallocated to the required size
    history = make_chunked_history(
        n, shape, chunk_size=4, dtype=ys.dtype, growable=False
    )
    nchunks = history.nchunks

    history = fill_history(history, ts, ys)
    assert history.nchunks == nchunks
    assert len(history) == n
    check_intervals(history, ts, ys)


# }}}


# {{{ test_history_default_chunks


def test_history_default_chunks() -> None:
    from pycaputo.history import (
        DEFAULT_CHUNK_BYTES,
        MIN_CHUNK_SIZE,
        default_chunk_size,
        make_chunked_history,
    )

    shape = (1,)
    dtype = np.float64

    # small histories fit in a single chunk
    history = make_chunked_history(64, shape, dtype=dtype)
    assert history.nchunks == 1
    assert history.chunk_size == 64

    # large histories are split to target the default chunk size
    capacity = 1 << 20
    history = make_chunked_history(capacity, shape, dtype=dtype)

    assert history.nchunks > 1
    assert history.capacity >= capacity
    assert history.chunk_size * 16 <= DEFAULT_CHUNK_BYTES
    assert default_chunk_size(capacity, shape, dtype=dtype) == history.chunk_size

    # wide states are clamped by the minimum chunk size
    chunk_size = default_chunk_size(capacity, (1024,), dtype=dtype)
    assert chunk_size >= MIN_CHUNK_SIZE
    assert chunk_size < default_chunk_size(capacity, shape, dtype=dtype)

    # the number of chunks can be requested directly
    history = make_chunked_history(capacity, shape, nchunks=8, dtype=dtype)
    assert history.nchunks <= 8
    assert history.capacity >= capacity

    with pytest.raises(ValueError, match="only one"):
        make_chunked_history(capacity, shape, chunk_size=16, nchunks=8, dtype=dtype)


# }}}


# {{{ test_fixed_controller


def _check_fixed_controller_evolution(
    c: Controller,
    dtinit: float,
    *,
    is_increasing: bool = True,
    rtol: float = 3.0e-12,
) -> None:
    from pycaputo.fode import caputo

    assert c.tfinal is not None
    assert c.nsteps is not None

    ncomponents = 7
    rng = np.random.default_rng(seed=42)
    y = rng.normal(size=ncomponents)
    yprev = rng.normal(size=ncomponents)

    m = caputo.ForwardEuler(
        ds=(CaputoDerivative(0.8),) * y.size,
        control=c,
        source=lambda t, y: np.zeros_like(y),
        y0=(yprev,),
        implicit_solve=None,
    )

    from pycaputo.history import make_chunked_history
    from pycaputo.stepping import make_integrator_state, perform_step

    n = 0
    t = c.tstart
    dtmax = dt = dtinit

    history = make_chunked_history(c.nsteps + 1, yprev.shape, dtype=yprev.dtype)
    integrator = make_integrator_state(m, history, dtinit=dt)
    while not c.finished(integrator.n, integrator.t):
        integrator = perform_step(m, integrator)

        n = integrator.n
        t = integrator.t
        dtnext = integrator.dt

        if is_increasing:
            # fmt: off
            assert dtnext >= min(dt, c.tfinal - t), (
                f"[{n:04d}] dt = {dt:.8e} dtnext {dtnext:.8e} error {dt - dtnext:.8e}"
                )
            # fmt: on

        dt = dtnext
        dtmax = max(dtmax, dt)

    # fmt: off
    assert n == c.nsteps, c.nsteps - n
    assert abs(t - c.tfinal) < rtol * dtmax, (
        f"t = {t:.8e} tfinal {c.tfinal:.8e} error {t - c.tfinal:.8e}"
        )
    # fmt: on


def test_fixed_controller() -> None:
    """
    Test that the :class:`FixedController` computes the correct timestep.
    """

    from pycaputo.controller import make_fixed_controller

    dt = 1.0e-2
    with pytest.raises(ValueError, match="Must provide"):
        make_fixed_controller(dt)

    c = make_fixed_controller(dt, tstart=0.0, tfinal=1.0, nsteps=27)
    assert c.tfinal is not None
    assert c.nsteps is not None
    assert abs(c.tfinal - c.tstart - c.dt * c.nsteps) < 1.0e-15

    _check_fixed_controller_evolution(c, c.dtinit)


# }}}


# {{{ test_fixed_controller_time_step


@pytest.mark.parametrize(
    ("dt", "tstart", "tfinal", "nsteps"),
    [
        # NOTE: (tfinal - tstart) / dt is an integer up to rounding errors
        (0.1, 0.0, 0.3, 3),
        (0.1, 0.0, 0.6, 6),
        (0.1, 0.0, 1.0, 10),
        (0.01, 0.0, 0.29, 29),
        (0.1, 100.0, 100.3, 3),
        (0.1, 1.0e6, 1.0e6 + 0.3, 3),
        # NOTE: dt does not divide the interval
        (0.3, 0.0, 1.0, 4),
        (0.6, 0.0, 1.0, 2),
        (2.0, 0.0, 1.0, 1),
    ],
)
def test_fixed_controller_time_step(
    dt: float, tstart: float, tfinal: float, nsteps: int
) -> None:
    """
    Test that the :class:`FixedController` does not increase the time step.
    """

    from pycaputo.controller import make_fixed_controller

    # NOTE: these *nsteps* reach *tfinal*, so they should not change the result
    for max_nsteps in (None, nsteps, 1000):
        c = make_fixed_controller(dt, tstart=tstart, tfinal=tfinal, nsteps=max_nsteps)
        assert c.tfinal is not None
        assert c.tfinal == tfinal
        assert c.nsteps == nsteps
        assert c.dt <= dt * (1.0 + 1.0e-9)
        assert abs(c.tfinal - c.tstart - c.dt * c.nsteps) < 1.0e-15

        # NOTE: the tolerance allows for rounding errors when *tstart* is large
        _check_fixed_controller_evolution(c, c.dtinit, rtol=5.0e-9)


# }}}


# {{{ test_graded_controller


def test_graded_controller() -> None:
    """
    Test that the :class:`GradedController` computes the correct time steps.
    """

    from pycaputo.controller import evaluate_timestep_accept, make_graded_controller

    with pytest.raises(ValueError, match="Must provide"):
        make_graded_controller()

    with pytest.raises(ValueError, match="Must provide"):
        make_graded_controller(tfinal=1.0)

    with pytest.raises(ValueError, match="Grading estimate"):
        make_graded_controller(tfinal=1.0, nsteps=27, alpha=2.0)

    alpha = 0.75
    r = (2.0 - alpha) / alpha
    c = make_graded_controller(tfinal=1.0, nsteps=27, r=r)
    assert c.tfinal is not None
    assert c.nsteps is not None

    from pycaputo.fode import caputo

    y0 = np.zeros(7)
    m = caputo.ForwardEuler(
        ds=(CaputoDerivative(0.8),) * y0.size,
        control=c,
        source=lambda t, y: np.zeros_like(y0),
        y0=(y0,),
        implicit_solve=None,
    )

    q = 1.0
    xi = np.arange(c.nsteps + 1) / c.nsteps
    t_ref = c.tstart + (c.tfinal - c.tstart) * xi**r

    t = dt = c.dtinit
    for i in range(1, c.nsteps):
        dt = evaluate_timestep_accept(c, m, q, dt, {"t": t, "n": i - 1})

        assert abs(t - t_ref[i]) < 3.0e-14, (i, abs(t - t_ref[i]))
        t += dt


# }}}


# {{{ test_given_controller


@pytest.mark.parametrize("name", ["random", "graded", "stretch"])
def test_given_controller(name: str) -> None:
    from pycaputo.controller import (
        GivenStepController,
        make_graded_controller,
        make_random_controller,
    )

    rng = np.random.default_rng(seed=42)
    tstart, tfinal = 0.0, 1.0
    nsteps = 31

    c: GivenStepController
    if name == "random":
        rtol = 1.0e-10
        c = make_random_controller(tstart, tfinal, rng=rng)
    elif name == "graded":
        rtol = 5.0e-12
        c = make_graded_controller(tstart, tfinal, nsteps=nsteps, alpha=0.75)
    elif name == "stretch":
        from pycaputo.grid import make_stretched_points

        rtol = 5.0e-13
        p = make_stretched_points(nsteps + 1, tstart, tfinal)
        c = GivenStepController(
            tstart=tstart, tfinal=tfinal, nsteps=nsteps, timesteps=p.dx
        )
    else:
        raise ValueError(f"Unknown controller name: {name!r}")

    _check_fixed_controller_evolution(c, c.dtinit, rtol=rtol, is_increasing=False)


# }}}


# {{{ test_fixed_controller_doubling


def test_fixed_controller_doubling() -> None:
    """
    Test that the :class:`FixedController` doubles times steps consistently.
    """

    from pycaputo.controller import make_fixed_controller

    dt = 1.0e-2
    with pytest.raises(ValueError, match="Must provide"):
        make_fixed_controller(dt)

    c0 = make_fixed_controller(dt, tstart=0.0, tfinal=1.0)
    assert c0.tfinal is not None
    assert c0.nsteps is not None
    assert abs(c0.tfinal - c0.tstart - c0.dt * c0.nsteps) < 1.0e-15

    _check_fixed_controller_evolution(c0, c0.dt, rtol=5.0e-11)

    c1 = make_fixed_controller(dt / 2.0, tstart=0.0, tfinal=1.0)
    assert c1.tfinal is not None
    assert c1.nsteps is not None
    assert abs(c1.tfinal - c1.tstart - c1.dt * c1.nsteps) < 1.0e-15

    _check_fixed_controller_evolution(c1, c1.dt, rtol=5.0e-11)

    assert c1.nsteps == 2 * c0.nsteps


# }}}

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        pytest.main([__file__])
