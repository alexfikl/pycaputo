# SPDX-FileCopyrightText: 2023 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple, Self, override

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import DTypeLike

    from pycaputo.typing import Array1D, Array2D, ArrayND

log = logging.getLogger(__name__)


# {{{ interface


class HistoryView(NamedTuple):
    """A view of a subset of the history storage."""

    start: int
    """The start index of this view in the full array."""
    overlap: int
    """Starting overlap with previous data. This can only be non-zero if start
    is non-zero to indicate if the view has common data.
    """

    ts: Array1D[np.floating[Any]]
    """Time steps in this view."""
    storage: ArrayND[np.floating[Any]]
    """Stored data values in this view."""

    @property
    def size(self) -> int:
        return self.ts.shape[0]


@dataclass(frozen=True, eq=False)
class History(ABC):
    """A class handling the history checkpointing of an evolution equation."""

    size: int
    """The amount of time steps that are currently stored."""

    __hash__ = None

    def __iadd__(
        self,
        item: tuple[float | np.floating[Any], ArrayND[np.floating[Any]]],
    ) -> Self:
        t, y = item
        return self.add(t, y)

    def __bool__(self) -> bool:
        return self.size > 0

    def __len__(self) -> int:
        return self.size

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """The shape of the stored data."""

    @property
    @abstractmethod
    def dtype(self) -> np.dtype[np.floating[Any]]:
        """The :class:`~numpy.dtype` of the stored data."""

    @abstractmethod
    def add(
        self,
        t: float | np.floating[Any],
        y: ArrayND[np.floating[Any]],
    ) -> Self:
        """Add a new element to the history.

        Note that adding can reuse buffers, so it should not be called multiple
        times on the same history object. The history is also automatically
        grown if it exceeds the current capacity and the implementation
        supports growing.
        """

    @abstractmethod
    def intervals(
        self,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[HistoryView]:
        """Iterate over the history in interval chunks.

        The chunk size is implementation defined. The arrays in each chunk are
        views and should be treated as read-only views.
        """


# }}}


# {{{ ChunkedHistory


DEFAULT_CHUNK_BYTES = 1 << 20
"""Default target size (in bytes) for the time steps and values of a chunk."""

MIN_CHUNK_SIZE = 64
"""Minimum number of time steps in a chunk."""


def index_to_chunk(i: int, chunk_size: int) -> tuple[int, int]:
    if i < chunk_size:
        return 0, i

    q, r = divmod(i - chunk_size, chunk_size - 1)
    return q + 1, r + 1


def nchunks_for_capacity(capacity: int, chunk_size: int) -> int:
    if capacity <= chunk_size:
        return 1

    q, r = divmod(capacity - chunk_size, chunk_size - 1)
    return q + 1 + int(bool(r))


def chunk_size_for_nchunks(capacity: int, nchunks: int) -> int:
    if nchunks < 1:
        raise ValueError(f"number of chunks must be >= 1: {nchunks}")

    return max(2, 1 + -(-(capacity - 1) // nchunks))


def chunk_size_from_bytes(
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> int:
    """Number of time steps that fit in about *chunk_bytes* of storage."""
    itemsize = np.dtype(np.float64 if dtype is None else dtype).itemsize
    # ts (float64) + storage (dtype) size
    entry_size = (
        np.dtype(np.float64).itemsize + int(np.prod(shape, dtype=np.int64)) * itemsize
    )

    return max(chunk_bytes // entry_size, MIN_CHUNK_SIZE)


def default_chunk_size(
    capacity: int,
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> int:
    """Estimate the chunk size given the state size and the required capacity."""
    chunk_size = chunk_size_from_bytes(shape, dtype=dtype, chunk_bytes=chunk_bytes)

    return min(chunk_size, max(capacity, 2))


@dataclass(frozen=True, eq=False)
class ChunkedHistory(History):
    """An in-memory history implementation using chunks.

    Every chunk after the first repeats the last point of the previous chunk in
    its first entry, so that each chunk spans complete intervals.

    The number of chunks can be preallocated using :func:`make_chunked_history`.
    If :attr:`growable` is set, new chunks are allocated geometrically when the
    capacity is exceeded, otherwise :meth:`add` raises a :class:`RuntimeError`.
    """

    size: int
    """The amount of :attr:`ts` and :attr:`storage` that is currently filled."""
    ts: Array2D[np.floating[Any]] = field(repr=False)
    """An array of shape ``(nchunks, chunk_size)`` containing the time steps."""
    storage: ArrayND[np.floating[Any]] = field(repr=False)
    """An array of shape ``(nchunks, chunk_size, ...)`` containing the values."""
    growable: bool = True
    """If ``False``, new chunks are not allocated when the history is full."""

    __hash__ = None

    if __debug__:

        def __post_init__(self) -> None:
            if self.ts.ndim != 2:
                raise ValueError(f"'ts' must be 2D: got {self.ts.shape}")

            if self.storage.ndim < 2:
                raise ValueError(
                    f"'storage' must be at least 2D: got {self.storage.shape}"
                )

            if self.ts.shape[0] != self.storage.shape[0]:
                raise ValueError(
                    f"number of chunks does not match: got {self.storage.shape[0]} "
                    f"(expected {self.ts.shape[0]})"
                )

            if self.ts.shape[1] != self.storage.shape[1]:
                raise ValueError(
                    f"chunk size does not match: got {self.storage.shape[1]} "
                    f"(expected {self.ts.shape[1]})"
                )

            if self.nchunks < 1:
                raise ValueError(f"history has no chunks: {self.nchunks}")

            if self.chunk_size < 2:
                raise ValueError(f"chunk size must be at least 2: {self.chunk_size}")

            if self.size < 0 or self.size > self.capacity:
                raise ValueError(
                    "history size is invalid: "
                    f"got capacity={self.capacity} and size={self.size}"
                )

    @property
    @override
    def shape(self) -> tuple[int, ...]:
        return self.storage.shape[2:]

    @property
    @override
    def dtype(self) -> np.dtype[np.floating[Any]]:
        return self.storage.dtype

    @property
    def nchunks(self) -> int:
        """The number of currently allocated chunks."""
        return self.ts.shape[0]

    @property
    def chunk_size(self) -> int:
        """The size of a single chunk."""
        return self.ts.shape[1]

    @property
    def capacity(self) -> int:
        """Total number of time steps that fit in the allocated chunks."""
        return self.chunk_size + (self.nchunks - 1) * (self.chunk_size - 1)

    @property
    def should_grow(self) -> bool:
        return self.size >= self.capacity

    def grow(self) -> Self:
        """Allocate more chunks and copy the existing data into them.

        Note that this function always increases the capacity, even if the
        history is not full. :meth:`add` calls this automatically, so it should
        not be called unless needed.
        """
        if not self.growable:
            raise RuntimeError(f"{type(self).__name__!r} cannot grow")

        # NOTE: mostly following the growth pattern of python lists
        # https://github.com/python/cpython/blob/76bef3832bae64664882e27ecb6f89800a12cf43/Objects/listobject.c#L73
        new_nchunks = self.nchunks
        new_nchunks += (new_nchunks >> 3) + (3 if new_nchunks < 9 else 6)

        ts = np.empty((new_nchunks, self.chunk_size), dtype=self.ts.dtype)
        ts[: self.nchunks] = self.ts

        storage = np.empty(
            (new_nchunks, self.chunk_size, *self.shape), dtype=self.storage.dtype
        )
        storage[: self.nchunks] = self.storage

        return replace(self, ts=ts, storage=storage)

    @override
    def add(
        self,
        t: float | np.floating[Any],
        y: ArrayND[np.floating[Any]],
    ) -> Self:
        if np.shape(y) != self.shape:
            raise ValueError(
                "input shape does not match history: "
                f"got {np.shape(y)} (expected {self.shape})"
            )

        k = self.size
        i_chunk, i_offset = index_to_chunk(k, self.chunk_size)

        result = self
        while i_chunk >= result.nchunks:
            result = result.grow()

        if i_chunk > 0 and i_offset == 1:
            # NOTE: first point in a chunk: we duplicate it so that downstreams
            # don't need to know about multiple chunks
            j_chunk, j_offset = index_to_chunk(k - 1, result.chunk_size)
            result.ts[i_chunk, 0] = result.ts[j_chunk, j_offset]
            result.storage[i_chunk, 0] = result.storage[j_chunk, j_offset]

        result.ts[i_chunk, i_offset] = t
        result.storage[i_chunk, i_offset] = y

        return replace(result, size=k + 1)

    @override
    def intervals(
        self,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[HistoryView]:
        start = max(start, 0)
        stop = self.size if stop is None else min(max(stop, 0), self.size)
        if start >= stop:
            return

        chunk_size = self.chunk_size
        first = True
        for c in range(self.nchunks):
            L = c * (chunk_size - 1)

            if c > 0 and stop <= L + 1:
                break

            R = min(L + chunk_size - 1, self.size - 1)

            lo = max(start, L)
            hi = min(stop - 1, R)
            if lo > hi:
                continue

            # NOTE: chunks after the first repeat the previous chunk's last point
            # (see `add`), so mark it as an overlap to avoid double counting.
            yield HistoryView(
                start=lo,
                overlap=0 if first else 1,
                ts=self.ts[c, lo - L : hi - L + 1],
                storage=self.storage[c, lo - L : hi - L + 1],
            )
            first = False


def make_chunked_history(
    capacity: int,
    shape: tuple[int, ...],
    *,
    chunk_size: int | None = None,
    nchunks: int | None = None,
    dtype: DTypeLike | None = None,
    growable: bool = False,
) -> ChunkedHistory:
    """Create a new empty :class:`ChunkedHistory` for *capacity* time steps.

    All the chunks needed to store the given capacity are allocated up front,
    so no reallocation is necessary while filling the history.

    :arg capacity: total number of time steps to store.
    :arg shape: shape of the stored data.
    :arg chunk_size: number of time steps stored in a single chunk. If not
        given, a size targeting :data:`DEFAULT_CHUNK_BYTES` is used (and at
        least :data:`MIN_CHUNK_SIZE` time steps).
    :arg nchunks: desired number of chunks. Only one of ``chunk_size`` and
        ``nchunks`` can be given.
    :arg dtype: dtype of the stored data.
    :arg growable: if ``False``, no new chunks are allocated when the history is
        full and :meth:`ChunkedHistory.add` raises a :class:`RuntimeError`.
    """
    if chunk_size is not None and nchunks is not None:
        raise ValueError("only one of 'chunk_size' and 'nchunks' can be given")

    if chunk_size is None:
        if nchunks is None:
            chunk_size = default_chunk_size(capacity, shape, dtype=dtype)
        else:
            chunk_size = chunk_size_for_nchunks(capacity, nchunks)

    if chunk_size < 2:
        raise ValueError(f"chunk size must be at least 2: {chunk_size}")

    nchunks = nchunks_for_capacity(capacity, chunk_size)

    return ChunkedHistory(
        size=0,
        ts=np.empty((nchunks, chunk_size), dtype=np.float64),
        storage=np.empty((nchunks, chunk_size, *shape), dtype=dtype),
        growable=growable,
    )


# }}}


# {{{ LimitedMemoryHistory


@dataclass(frozen=True, eq=False)
class LimitedMemoryHistory(History):
    """An in-memory history implementation that discards the oldest data.

    The data is stored in flat arrays of shape ``(capacity,)`` and
    ``(capacity, ...)``. Once the capacity is reached, every new point shifts
    the existing data by one and discards the oldest point.
    """

    size: int
    """The amount of :attr:`ts` and :attr:`storage` that is currently filled."""
    ts: Array1D[np.floating[Any]] = field(repr=False)
    """An array of shape ``(capacity,)`` containing the time steps."""
    storage: ArrayND[np.floating[Any]] = field(repr=False)
    """An array of shape ``(capacity, ...)`` containing the stored values."""

    __hash__ = None

    if __debug__:

        def __post_init__(self) -> None:
            if self.ts.shape != self.storage.shape[:1]:
                raise ValueError(
                    f"history capacity does not match: got {self.storage.shape[0]} "
                    f"(expected {self.ts.shape[0]})"
                )

            if self.capacity == 0:
                raise ValueError(f"capacity must be > 0: {self.capacity}")

            if self.size < 0 or self.size > self.capacity:
                raise ValueError(
                    "history size is invalid: "
                    f"got capacity={self.capacity} and size={self.size}"
                )

    @property
    @override
    def shape(self) -> tuple[int, ...]:
        return self.storage.shape[1:]

    @property
    @override
    def dtype(self) -> np.dtype[np.floating[Any]]:
        return self.storage.dtype

    @property
    def capacity(self) -> int:
        """Total number of time steps that can be stored."""
        return self.ts.shape[0]

    @override
    def add(
        self,
        t: float | np.floating[Any],
        y: ArrayND[np.floating[Any]],
    ) -> Self:
        if np.shape(y) != self.shape:
            raise ValueError(
                "input shape does not match history: "
                f"got {np.shape(y)} (expected {self.shape})"
            )

        if self.size == self.capacity:
            self.ts[:-1] = self.ts[1:]
            self.storage[:-1] = self.storage[1:]
            k = self.size - 1
        else:
            k = self.size

        self.ts[k] = t
        self.storage[k] = y

        return replace(
            self,
            ts=self.ts,
            storage=self.storage,
            size=min(self.size + 1, self.capacity),
        )

    @override
    def intervals(
        self,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[HistoryView]:
        start = max(start, 0)
        stop = self.size if stop is None else min(max(stop, 0), self.size)

        if start >= stop:
            return

        yield HistoryView(
            start=start,
            overlap=0,
            ts=self.ts[start:stop],
            storage=self.storage[start:stop],
        )


def make_limited_memory_history(
    capacity: int,
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
) -> LimitedMemoryHistory:
    """Create a new empty :class:`LimitedMemoryHistory`.

    :arg capacity: total capacity of the new history.
    :arg shape: shape of the stored data.
    :arg dtype: dtype of the stored data.
    """
    return LimitedMemoryHistory(
        size=0,
        ts=np.empty(capacity, dtype=np.float64),
        storage=np.empty((capacity, *shape), dtype=dtype),
    )


# }}}
