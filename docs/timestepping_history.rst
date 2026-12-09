History (Checkpointing)
=======================

As is well-known, fractional-order derivatives use the whole history of a process.
The :class:`~pycaputo.history.History` class is meant to provide a way to store
and iterate over the history in a uniform way, independent on the way the
data is actually stored. For example, the whole history can reside in memory
or it can reside on disk and be loaded only when necessary.

In general, the data that is stored depends on the type of equation that is being
solved and the numerical method used to solve it. However, the usage will always be

.. code:: python

    # iterate over chunks of the currently stored history
    for chunk in history.intervals():
        ts = chunk.ts
        values = chunk.storage
        # ... perform some computations with the stored data ...

    # store the new value
    history = history.add(t + dt, ynext)

Users that are just trying to obtain the solution of an FODE will not have to
interact with this functionality. The :func:`~pycaputo.fracevolve` function
returns a :class:`~pycaputo.Solution` containing the time steps and the
corresponding solution values.

.. automodule:: pycaputo.history
