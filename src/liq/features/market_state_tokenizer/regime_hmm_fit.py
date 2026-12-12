"""Fit-only Baum-Welch path for the regime filtered HMM (FR-5). Filtering never imports it.

The fit starts from explicit parameters on an explicit fit window: there is no initializer, seed,
restart, pseudo-count or smoothing, so a structural zero stays exactly 0.0. A state with zero
responsibility, or an updated variance that is non-finite or at or below ``variance_floor``,
refuses with :class:`DegenerateModel`; nothing is clamped.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .contracts import (
    RegimeHmmFit,
    RegimeHmmParameters,
    RegimeHmmSettings,
    canonical_json,
    regime_hmm_parameters_sha256,
    require_bound,
    unbound_settings,
)
from .errors import DegenerateModel, SchemaMismatch, UnboundSetting
from .regime_hmm import emission_log_likelihoods, forward_log, log_parameters

type Array = NDArray[np.float64]


def _expectations(
    rows: list[list[float]], parameters: RegimeHmmParameters, settings: RegimeHmmSettings
) -> tuple[float, Array, Array]:
    """Fit-window log-likelihood, state posteriors and summed transition posteriors."""
    table = np.array(emission_log_likelihoods(rows, parameters, settings))
    log_initial, log_transition = log_parameters(parameters, settings)
    log_alpha, log_evidence = forward_log(table, log_initial, log_transition, None)
    log_beta = np.zeros_like(table)
    for t in range(len(rows) - 2, -1, -1):
        ahead = log_transition + table[t + 1] + log_beta[t + 1]
        log_beta[t] = np.logaddexp.reduce(ahead, axis=1) - log_evidence[t + 1]
    log_xi = (
        log_alpha[:-1, :, np.newaxis]
        + log_transition
        + (table[1:] + log_beta[1:])[:, np.newaxis, :]
        - log_evidence[1:, np.newaxis, np.newaxis]
    )
    gamma = np.exp(log_alpha + log_beta)
    return math.fsum(log_evidence.tolist()), gamma, np.exp(log_xi).sum(axis=0)


def _maximize(
    y: Array, gamma: Array, transitions: Array, floor: float, previous: RegimeHmmParameters
) -> RegimeHmmParameters:
    occupancy = gamma.sum(axis=0)
    leaving = transitions.sum(axis=1)
    empty = np.flatnonzero((occupancy == 0.0) | (leaving == 0.0))
    if empty.size:
        raise DegenerateModel(f"state {int(empty[0])} has zero responsibility in the fit window")
    with np.errstate(over="ignore", invalid="ignore"):  # overflow is refused just below
        means = gamma.T @ y / occupancy[:, np.newaxis]
        squared = (y[:, np.newaxis, :] - means[np.newaxis, :, :]) ** 2
        variances = (gamma[:, :, np.newaxis] * squared).sum(axis=0) / occupancy[:, np.newaxis]
    bad = np.argwhere(~np.isfinite(variances) | (variances <= floor) | (variances <= 0.0))
    if bad.size:
        state, dimension = (int(i) for i in bad[0])
        raise DegenerateModel(
            f"state {state} dimension {dimension}: updated variance "
            f"{float(variances[state, dimension])!r} is non-finite or <= variance_floor {floor!r}"
        )
    return RegimeHmmParameters(
        family=previous.family,
        n_states=previous.n_states,
        dimension=previous.dimension,
        initial=tuple(gamma[0].tolist()),
        transition=tuple(map(tuple, (transitions / leaving[:, np.newaxis]).tolist())),
        means=tuple(map(tuple, means.tolist())),
        variances=tuple(map(tuple, variances.tolist())),
    )


def fit_regime_hmm(
    observations: Sequence[Sequence[float]],
    start: RegimeHmmParameters,
    settings: RegimeHmmSettings,
) -> RegimeHmmFit:
    """Baum-Welch from ``start`` over the fit window ``observations``; never used by filtering.

    ``converged`` is True when an update changes the log-likelihood by at most ``fit_tolerance``.
    """
    missing = unbound_settings(settings, "regime_hmm")
    if missing:
        raise UnboundSetting(missing)
    max_iterations = require_bound(settings.fit_max_iterations, "regime_hmm.fit_max_iterations")
    tolerance = require_bound(settings.fit_tolerance, "regime_hmm.fit_tolerance")
    floor = require_bound(settings.variance_floor, "regime_hmm.variance_floor")
    if not (math.isfinite(tolerance) and math.isfinite(floor)):
        raise SchemaMismatch("fit_tolerance and variance_floor must be finite")
    log_parameters(start, settings)
    if len(observations) < 2:
        raise SchemaMismatch("the fit window needs at least 2 rows")
    emission_log_likelihoods(observations, start, settings)  # validates width and finiteness
    y = np.array(observations, dtype=np.float64)
    rows = y.tolist()

    parameters = start
    log_likelihood, gamma, transitions = _expectations(rows, parameters, settings)
    trace = [log_likelihood]
    iterations, converged = 0, False
    while iterations < max_iterations and not converged:
        parameters = _maximize(y, gamma, transitions, floor, parameters)
        iterations += 1
        log_likelihood, gamma, transitions = _expectations(rows, parameters, settings)
        trace.append(log_likelihood)
        converged = abs(trace[-1] - trace[-2]) <= tolerance
    return RegimeHmmFit(
        parameters=parameters,
        iterations=iterations,
        converged=converged,
        log_likelihood_trace=tuple(trace),
        start_parameters_sha256=regime_hmm_parameters_sha256(start),
        settings_sha256=hashlib.sha256(canonical_json(settings)).hexdigest(),
    )
