"""Target-specific domain approximation capabilities owned by SLAI STEM.

``DomainSurrogate`` is a fast point approximation of a registered reference
calculation and ``DomainUncertaintyModel`` is a calibrated predictive interval
for its residuals.  Both are advisory: the reference methods in
:mod:`src.agents.stem` remain authoritative.

Importing this package reads no configuration, loads no model and performs no
network access.  Import the concrete modules directly.
"""
