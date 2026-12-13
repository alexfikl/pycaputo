# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from pycaputo.controller import make_fixed_controller
from pycaputo.derivatives import CaputoDerivative
from pycaputo.fode.caputo import ForwardEuler
from pycaputo.history import ChunkedHistory, default_chunk_size, nchunks_for_capacity
from pycaputo.stepping import (
    accumulate_history,
    accumulate_init,
    make_integrator_state,
)

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

    from pycaputo.stepping import HistoryAccumulate

# {{{ setup


# NOTE: total size of each history, so that all configurations are comparable
TOTAL_BYTES = 1 << 26

# NOTE: `None` is the single chunk configuration used as a baseline
CHUNK_BYTES = (
    pytest.param(None, id="single"),
    pytest.param(1 << 18, id="256KiB"),
    pytest.param(1 << 20, id="1MiB"),
    pytest.param(1 << 22, id="4MiB"),
)

DOFS = (
    pytest.param(1, id="dof1"),
    pytest.param(64, id="dof64"),
    pytest.param(512, id="dof512"),
)


def make_method(dof: int, nsteps: int = 512) -> Any:
    c = make_fixed_controller(1.0 / nsteps, tstart=0.0, tfinal=1.0)
    return ForwardEuler(
        ds=(CaputoDerivative(0.5),) * dof,
        control=c,
        source=lambda t, y: np.array(-y, dtype=y.dtype),
        y0=(np.ones(dof),),
        implicit_solve=None,
    )


def make_history(dof: int, chunk_bytes: int | None) -> ChunkedHistory:
    entry_size = np.dtype(np.float64).itemsize * (dof + 1)
    size = max(TOTAL_BYTES // entry_size, 64)

    if chunk_bytes is None:
        chunk_size = size
    else:
        chunk_size = default_chunk_size(
            size, (dof,), dtype=np.float64, chunk_bytes=chunk_bytes
        )

    nchunks = nchunks_for_capacity(size, chunk_size)
    return ChunkedHistory(
        size=size,
        ts=np.zeros((nchunks, chunk_size), dtype=np.float64),
        storage=np.zeros((nchunks, chunk_size, dof), dtype=np.float64),
        growable=False,
    )


# }}}


# {{{ test_chunked_history_accumulate


@pytest.mark.benchmark(group="history")
@pytest.mark.parametrize("dof", DOFS)
@pytest.mark.parametrize("chunk_bytes", CHUNK_BYTES)
def test_chunked_history_accumulate(
    dof: int,
    chunk_bytes: int | None,
    benchmark: BenchmarkFixture,
) -> None:
    """Time a single history accumulation step for different chunk sizes.

    The total history size is fixed, so only the number of chunks (and the
    size of the temporaries allocated per chunk) changes between the cases.
    """

    m = make_method(dof)
    state = make_integrator_state(m, None, dtinit=1.0 / 512)
    history = make_history(dof, chunk_bytes)
    state = replace(state, history=history)

    result: dict[str, HistoryAccumulate] = {}

    def run() -> None:
        acc = accumulate_init(m, state)
        for chunk in history.intervals():
            acc = accumulate_history(m, state, chunk, acc)
        result["acc"] = acc

    benchmark.extra_info["dof"] = dof
    benchmark.extra_info["target_bytes"] = chunk_bytes
    benchmark.extra_info["size"] = history.size
    benchmark.extra_info["chunk_size"] = history.chunk_size
    benchmark.extra_info["nchunks"] = history.nchunks
    benchmark.extra_info["capacity"] = history.capacity
    benchmark.extra_info["chunk_mib"] = history.chunk_size * (dof + 1) * 8 / (1 << 20)
    benchmark.extra_info["duplication"] = history.chunk_size / (history.chunk_size - 1)

    benchmark.pedantic(run, rounds=10, iterations=1, warmup_rounds=1)

    assert np.all(np.isfinite(result["acc"].value))


# }}}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        pytest.main([__file__])
