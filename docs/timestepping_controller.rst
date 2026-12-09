.. _sec-step-size-selection:

Step Size Selection
===================

This module implements a simple time step selection interface that can be used
by fractional order differential equation solvers. It is largely based on the
ideas from [Hairer2008]_ and [Hairer2010]_ for integer order methods and
uses the implementation from
`OrdinaryDiffEq.jl <https://docs.sciml.ai/DiffEqDocs/latest/extras/timestepping/>`__
as an inspiration.

A controller must inherit from :class:`~pycaputo.controller.Controller` and
implement the 4 following functions in an appropriate way:

* :func:`~pycaputo.controller.evaluate_error_estimate`: evaluates a scaled
  error estimate that can be used for time step control. The error estimate
  should be :math:`E_{\text{est}} \in [0, 1]` if the step is meant to be accepted
  and in :math:`(1, \infty)` otherwise.
* :func:`~pycaputo.controller.evaluate_timestep_factor`: computes a factor to
  increase or decrease the time step based on :math:`E_{\text{est}}`.
* :func:`~pycaputo.controller.evaluate_timestep_accept` and
  :func:`~pycaputo.controller.evaluate_timestep_reject`: evaluates the time
  step for the next iteration.

In broad strokes, an algorithm using the adaptive step size controllers should
be structured as follows

.. code:: python

    from pycaputo.controller import (
        evaluate_error_estimate,
        evaluate_timestep_factor,
        evaluate_timestep_accept,
        evaluate_timestep_reject)
    from pycaputo.stepping import (
        accumulate_history,
        accumulate_init,
        advance_state)

    while not c.finished(n, t):
        # Accumulate the history up to the candidate time t + dt
        acc = accumulate_init(m, history)
        for chunk in history.intervals():
            acc = accumulate_history(m, t + dt, chunk, acc)

        # Evaluate the solution and the truncation error at t + dt
        result = advance_state(m, t + dt, y, acc, dt)

        # Use the controller to appropriately scale the truncation error and
        # obtain an error estimator that can be used to scale the time step
        eest = evaluate_error_estimate(c, m, result.trunc, result.y, y)
        accepted = eest < 1.0
        q = evaluate_timestep_factor(c, m, eest)

        state = {"t": t, "n": n, "y": y}
        if accepted:
            # Step is accepted: update the solution and the history
            history = history.add(t + dt, result.storage)
            y = result.y
            t = t + dt
            n += 1

            dt = evaluate_timestep_accept(c, m, q, dt, state)
        else:
            # Step is rejected: only update the time step
            dt = evaluate_timestep_reject(c, m, q, dt, state)

This logic is implemented by :func:`~pycaputo.stepping.perform_step` for each
method, so most users will not have to write it by hand.

The methods used to define the control algorithm use the
:func:`~functools.singledispatch` mechanism and must be implemented for every
new controller. Note that not all time stepping methods will accept or handle
adaptive time step selection in this fashion.

.. warning::

    This is an experimental interface and more research is needed into time
    step selection for fractional methods. Currently only the
    :class:`~pycaputo.controller.JannelliIntegralController` has been tested
    and published in the literature.

    If in doubt, use one of the fixed step size controllers, such as
    :class:`~pycaputo.controller.FixedController` or
    :class:`~pycaputo.controller.GradedController`, to compare your results
    against.

API Reference
-------------

.. automodule:: pycaputo.controller
