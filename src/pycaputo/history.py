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
    ts: Array1D[np.floating[Any]]
    storage: ArrayND[np.floating[Any]]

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
    """A class handling the history checkpointing of an evolution equation."""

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
    @property
    def capacity(self) -> int:
        """The maximum size currently available for storage."""
        return self.ts.size

    @property
    @override
    def stateinfo(self) -> StateInfo:
        return StateInfo(self.storage.shape[1:], self.storage.dtype)

    @property
    def current_time(self) -> float:
        """The current time instance stored in the history."""
        return float(self.ts[self.filled - 1])

    @override
    def __bool__(self) -> bool:
        return self.filled > 0

    @override
    def __len__(self) -> int:
        return self.filled

    @override
    def clear(self) -> None:
        object.__setattr__(self, "filled", 0)

    def resize(self, new_size: int) -> None:
        """Forcefully resize the storage of the history.

        :arg new_size: the new desired size.
        """
        # NOTE: mostly following the growth pattern of python lists
        # https://github.com/python/cpython/blob/76bef3832bae64664882e27ecb6f89800a12cf43/Objects/listobject.c#L73
        new_size = new_size + (new_size >> 3) + (3 if new_size < 9 else 6)

        # NOTE: `np.resize` is being deprecated, so this should be updated
        #   https://github.com/numpy/numpy/issues/28800
        object.__setattr__(
            self,
            "storage",
            np.resize(self.storage, (new_size, *self.storage.shape[1:])),
        )
        object.__setattr__(self, "ts", np.resize(self.ts, (new_size,)))

    @override
    def append(self, t: float, y: Array) -> None:
        k = self.filled
        if k == self.capacity - 1:
            self.resize(k + 1)

        self.storage[k] = y
        self.ts[k] = t

        object.__setattr__(self, "filled", self.filled + 1)

    @classmethod
    def empty(
        cls,
        n: int = 512,
        shape: tuple[int, ...] = (1,),
        dtype: Any = None,
    ) -> Self:
        """Construct a :class:`InMemoryHistory` for given sizes.

        :arg n: number of time steps that will be stored.
        :arg shape: shape of each state array that will be stored.
        """
        dtype = np.dtype(dtype)
        return cls(
            storage=np.empty((n, *shape), dtype=dtype),
            ts=np.empty(n, dtype=dtype),
        )

    @classmethod
    def empty_like(cls, y: Array, n: int = 512) -> Self:
        """Construct a :class:`InMemoryHistory` for *y*."""
        return cls.empty(n=n, shape=y.shape, dtype=y.dtype)


# }}}


# {{{ ProductIntegrationHistory


@dataclass(frozen=True)
class ProductIntegrationState(State):
    """A state history that holds the right-hand side evaluations used by
    standard Product Integration methods.
    """

    t: float
    """Time of the evaluation."""
    f: Array
    """Evaluation of the right-hand side."""


@dataclass(frozen=True)
class ProductIntegrationHistory(InMemoryHistory[ProductIntegrationState]):
    """A history for Product Integration methods with variable time step."""

    @override
    def __getitem__(self, k: int) -> ProductIntegrationState:
        if k <= -1:
            k = self.filled + k

        if not 0 <= k < self.filled:
            raise IndexError(f"History index out of range: 0 <= {k} < {self.filled}")

        return ProductIntegrationState(self.ts[k], self.storage[k])


# }}}
