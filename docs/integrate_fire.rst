.. _sec-fire:

Integrate-and-Fire Models
=========================

Interfaces
----------

The integrate-and-fire methods follow the same time stepping interface as the
other fractional methods, but provide their own
:func:`~pycaputo.integrate_fire.fracevolve` helper and
:class:`~pycaputo.integrate_fire.IntegrateFireSolution`. In addition to the
time steps and solution values, these contain the indices of the spikes and the
pre-reset states at the spike times.

.. automodule:: pycaputo.integrate_fire

Perfect Integrate-and-Fire Model
--------------------------------

.. automodule:: pycaputo.integrate_fire.pif

Leaky Integrate-and-Fire Model
------------------------------

.. automodule:: pycaputo.integrate_fire.lif

Exponential Integrate-and-Fire Model
------------------------------------

.. automodule:: pycaputo.integrate_fire.eif

Adaptive Exponential Integrate-and-Fire Model
---------------------------------------------

.. automodule:: pycaputo.integrate_fire.ad_ex
