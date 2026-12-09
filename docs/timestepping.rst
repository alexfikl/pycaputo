.. _sec-fode:

Time Stepping
=============

This section provides an API reference for the time stepping interface of
``pycaputo``. The time stepping has three components

* A **method** interface. This consists of a subclass of
  :class:`~pycaputo.stepping.FractionalDifferentialEquationMethod` together with
  implementations of the singledispatch functions
  :func:`~pycaputo.stepping.make_integrator_state`,
  :func:`~pycaputo.stepping.perform_step`,
  :func:`~pycaputo.stepping.accumulate_init`,
  :func:`~pycaputo.stepping.accumulate_history`, and
  :func:`~pycaputo.stepping.advance_state`. These define how a single time step
  is taken and how the history is accumulated.
* A **history** (checkpointing) interface. This consists of a subclass of
  :class:`~pycaputo.history.History` that handles retrieving and storing the
  history for a fractional differential equation. The interface is intentionally
  general to allow retrieving data from disk for large problems.
* A **step size selection** (controller) interface. This consists of a subclass of
  :class:`~pycaputo.controller.Controller` that can be used to estimate the next
  step size and accept or reject a time step.

.. toctree::
    :maxdepth: 1
    :caption: Table of Contents

    timestepping_interface
    timestepping_history
    timestepping_controller
