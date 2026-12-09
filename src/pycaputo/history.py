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

    from pycaputo.typing import Array1D, ArrayND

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
        grown if it exceeds the current capacity.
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


# {{{ InMemoryHistory


@dataclass(frozen=True, eq=False)
class InMemoryHistory(History):
    """A simple in-memory history implementation."""

    size: int
    """The amount of :attr:`ts` and :attr:`storage` that is currently filled."""
    ts: Array1D[np.floating[Any]] = field(repr=False)
    """An array of shape ``(n,)`` containing the fixed time steps."""
    storage: ArrayND[np.floating[Any]] = field(repr=False)
    """An array of shape ``(n, ...)`` containing the stored values."""

    if __debug__:

        def __post_init__(self) -> None:
            if self.ts.shape != self.storage.shape[:1]:
                raise ValueError(
                    f"history capacity does not match: got {self.storage.shape[0]} "
                    f"(expected {self.ts.shape[0]})"
                )

            if self.size < 0 or self.size > self.ts.shape[0]:
                raise ValueError(
                    "history size is invalid: "
                    f"got capacity={self.ts.shape[0]} and size={self.size}"
                )

    __hash__ = None

    @property
    @override
    def shape(self) -> tuple[int, ...]:
        return self.storage.shape[1:]

    @property
    @override
    def dtype(self) -> np.dtype[np.floating[Any]]:
        return self.storage.dtype

    @property
    def should_grow(self) -> bool:
        return self.size == self.ts.shape[0]

    def grow(self) -> Self:
        """Grow the capacity of the in memory history.

        Note that this function always increases the capacity, even if the history
        is not full. :meth:`add` calls this automatically, so it should not be
        called unless needed.
        """

        # NOTE: mostly following the growth pattern of python lists
        # https://github.com/python/cpython/blob/76bef3832bae64664882e27ecb6f89800a12cf43/Objects/listobject.c#L73
        new_size = self.ts.shape[0]
        new_size = new_size + (new_size >> 3) + (3 if new_size < 9 else 6)

        # NOTE: avoiding going through self.empty to keep the ts dtype
        ts = np.empty(new_size, dtype=self.ts.dtype)
        ts[: self.size] = self.ts[: self.size]

        storage = np.empty((new_size, *self.shape), dtype=self.storage.dtype)
        storage[: self.size] = self.storage[: self.size]

        return type(self)(size=self.size, ts=ts, storage=storage)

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

        result = self
        if self.should_grow:
            result = result.grow()

        k = result.size
        result.ts[k] = t
        result.storage[k] = y

        return replace(
            result,
            ts=result.ts,
            storage=result.storage,
            size=result.size + 1,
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


def make_in_memory_history(
    capacity: int,
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
) -> InMemoryHistory:
    """Create a new empty :class:`InMemoryHistory`.

    :arg capacity: total capacity of the new history.
    :arg shape: shape of the stored data.
    :arg dtype: dtype of the stored data.
    """
    return InMemoryHistory(
        size=0,
        ts=np.empty(capacity, dtype=np.float64),
        storage=np.empty((capacity, *shape), dtype=dtype),
    )


# }}}


# {{{ LimitedMemoryHistory


@dataclass(frozen=True, eq=False)
class LimitedMemoryHistory(InMemoryHistory):
    """An extension of :class:`InMemoryHistory` that does not grow."""

    if __debug__:

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.ts.shape[0] == 0:
                raise ValueError(f"capacity must be > 0: {self.ts.shape[0]}")

    @property
    @override
    def should_grow(self) -> bool:
        return False

    @override
    def grow(self) -> Self:
        raise RuntimeError(f"{type(self).__name__!r} cannot grow")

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

        if self.size == self.ts.shape[0]:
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
            size=min(self.size + 1, self.ts.shape[0]),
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


# {{{ ChunkedHistory


def index_to_chunk(i: int, chunk_size: int) -> tuple[int, int]:
    if i < chunk_size:
        return 0, i

    q, r = divmod(i - chunk_size, chunk_size - 1)
    return q + 1, r + 1


@dataclass(frozen=True, eq=False)
class ChunkedHistory(History):
    """A simple in-memory implementation of a chunked history.

    Unlike :class:`InMemoryHistory`, this implementation supports multiple chunks.
    In particular, when growing the memory space, we do not resize the existing
    buffers, but allocate another chunk and add it to the list.

    This offers no benefits compared to :class:`InMemoryHistory` and is mainly
    used for testing.
    """

    size: int
    """The current size of the history."""
    ts: tuple[Array1D[np.floating[Any]], ...] = field(repr=False)
    """A tuple of length ``nchunks`` of time step chunks of uniform size."""
    storage: tuple[ArrayND[np.floating[Any]], ...] = field(repr=False)
    """A tuple of length ``nchunks`` of stored value chunks of uniform size."""

    if __debug__:

        def __post_init__(self) -> None:
            if len(self.ts) != len(self.storage):
                raise ValueError(
                    f"number of chunks does not match: got {len(self.storage)} "
                    f"(expected {len(self.ts)})"
                )

            if not self.ts:
                raise ValueError("history has no chunks")

            chunk_size = self.ts[0].shape[0]
            if chunk_size < 2:
                raise ValueError(f"chunk size must be at least 2: {chunk_size}")

            if any(ts.shape[0] != chunk_size for ts in self.ts[1:]):
                raise ValueError(
                    f"chunk size does not match: expected size '{chunk_size}'"
                )

            if any(storage.shape[0] != chunk_size for storage in self.storage):
                raise ValueError(
                    f"chunk size does not match: expected size '{chunk_size}'"
                )

            if self.size < 0 or self.size > self.capacity:
                raise ValueError(
                    "history size is invalid: "
                    f"got capacity={self.capacity} and size={self.size}"
                )

    @property
    @override
    def shape(self) -> tuple[int, ...]:
        return self.storage[0].shape[1:]

    @property
    @override
    def dtype(self) -> np.dtype[np.floating[Any]]:
        return self.storage[0].dtype

    @property
    def capacity(self) -> int:
        chunk_size = self.chunk_size
        return chunk_size + (len(self.ts) - 1) * (chunk_size - 1)

    @property
    def chunk_size(self) -> int:
        return self.ts[0].shape[0]

    def grow(self) -> Self:
        ts = np.empty(self.chunk_size, dtype=self.ts[0].dtype)
        storage = np.empty((self.chunk_size, *self.shape), dtype=self.dtype)
        return replace(self, ts=(*self.ts, ts), storage=(*self.storage, storage))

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
        chunk_size = self.chunk_size
        i_chunk, i_offset = index_to_chunk(k, chunk_size)

        result = self
        while i_chunk >= len(result.ts):
            result = result.grow()

        if i_chunk > 0 and i_offset == 1:
            # NOTE: first point in a chunk: we duplicate it so that downstreams
            # don't need to know about multiple chunks
            j_chunk, j_offset = index_to_chunk(k - 1, chunk_size)
            result.ts[i_chunk][0] = result.ts[j_chunk][j_offset]
            result.storage[i_chunk][0] = result.storage[j_chunk][j_offset]

        result.ts[i_chunk][i_offset] = t
        result.storage[i_chunk][i_offset] = y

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
        for c, (ts, storage) in enumerate(zip(self.ts, self.storage, strict=True)):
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
                ts=ts[lo - L : hi - L + 1],
                storage=storage[lo - L : hi - L + 1],
            )
            first = False


def make_chunked_history(
    chunk_size: int,
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
) -> ChunkedHistory:
    if chunk_size < 2:
        raise ValueError(f"chunk size must be at least 2: {chunk_size}")

    return ChunkedHistory(
        size=0,
        ts=(np.empty(chunk_size, dtype=np.float64),),
        storage=(np.empty((chunk_size, *shape), dtype=dtype),),
    )


# }}}
