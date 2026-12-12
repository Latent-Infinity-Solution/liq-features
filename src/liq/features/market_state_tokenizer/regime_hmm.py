"""Log-space filtered-HMM kernel with diagonal-Gaussian emissions (FR-5, FR-23).

The filter is causal: row t of the output is P(S_t | y_0..y_t), using ``parameters.initial`` as
the law of S_0 before y_0 and the carried state as the filtered vector after the previous row.
Supplied values are never floored, clipped or renormalized; malformed input refuses with a typed
error before any computation. Fitting lives in ``regime_hmm_fit`` and is never called here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from .contracts import (
    EmissionFamily,
    RegimeFilterResult,
    RegimeFilterState,
    RegimeHmmParameters,
    RegimeHmmSettings,
    regime_hmm_parameters_sha256,
    require_bound,
)
from .errors import ArtifactIncompatible, DegenerateModel, SchemaMismatch, UnsupportedSetting

type Array = NDArray[np.float64]

# Refusal-only input validity: |log(row sum)| of a stochastic row. It never alters a value.
_LOG_ROW_SUM_TOLERANCE: Final = 1e-12


def _as_array(values: object, name: str) -> Array:
    try:
        return np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SchemaMismatch(f"{name} is not a rectangular numeric table") from error


def _array(values: object, shape: tuple[int, ...], name: str) -> Array:
    array = _as_array(values, name)
    if array.shape != shape:
        raise SchemaMismatch(f"{name} has shape {array.shape}, expected {shape}")
    return array


def _table(values: object, width: int, name: str) -> Array:
    array = _as_array(values, name)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != width:
        raise SchemaMismatch(f"{name} has shape {array.shape}, expected (n >= 1, {width})")
    return array


def _require_stochastic(rows: Array, name: str) -> None:
    if not (np.isfinite(rows).all() and (rows >= 0.0).all()):
        raise SchemaMismatch(f"{name} must hold finite non-negative probabilities")
    for row in rows.tolist():
        total = math.fsum(row)
        if total <= 0.0 or abs(math.log(total)) > _LOG_ROW_SUM_TOLERANCE:
            raise SchemaMismatch(f"{name} row sums to {total!r}, not 1")


def _validated(
    parameters: RegimeHmmParameters, settings: RegimeHmmSettings
) -> tuple[Array, Array, Array, Array]:
    n_states = require_bound(settings.n_states, "regime_hmm.n_states")
    family = require_bound(settings.emission_family, "regime_hmm.emission_family")
    if family is not EmissionFamily.DIAGONAL_GAUSSIAN:
        raise UnsupportedSetting(f"regime_hmm.emission_family {family!r}")
    if parameters.family is not family:
        raise SchemaMismatch("parameters.family differs from regime_hmm.emission_family")
    if parameters.n_states != n_states:
        raise SchemaMismatch("parameters.n_states differs from regime_hmm.n_states")
    k, d = parameters.n_states, parameters.dimension
    if k < 1 or d < 1:
        raise SchemaMismatch("n_states and dimension must be positive")
    initial = _array(parameters.initial, (k,), "initial")
    transition = _array(parameters.transition, (k, k), "transition")
    means = _array(parameters.means, (k, d), "means")
    variances = _array(parameters.variances, (k, d), "variances")
    _require_stochastic(initial[np.newaxis, :], "initial")
    _require_stochastic(transition, "transition")
    if not np.isfinite(means).all():
        raise SchemaMismatch("means must be finite")
    if not (np.isfinite(variances).all() and (variances > 0.0).all()):
        raise SchemaMismatch("variances must be finite and positive")
    return initial, transition, means, variances


def log_parameters(
    parameters: RegimeHmmParameters, settings: RegimeHmmSettings
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validated read-only log initial vector and log transition matrix (0 maps to -inf)."""
    initial, transition, _, _ = _validated(parameters, settings)
    with np.errstate(divide="ignore"):
        logs = (np.log(initial), np.log(transition))
    for array in logs:
        array.flags.writeable = False
    return logs


def forward_log(
    table: Array, log_initial: Array, log_transition: Array, previous: Array | None
) -> tuple[Array, Array]:
    """Log filtered rows and per-row log evidence for a validated table.

    ``previous`` is the log filtered vector before row 0, or None to start from the initial law.
    """
    log_filtered = np.empty_like(table)
    log_evidence = np.empty(table.shape[0])
    for t, row in enumerate(table):
        if previous is None:
            predicted = log_initial
        else:
            predicted = np.logaddexp.reduce(previous[:, np.newaxis] + log_transition, axis=0)
        joint = predicted + row
        evidence = float(np.logaddexp.reduce(joint))
        if evidence == -math.inf:
            raise DegenerateModel(f"row {t} has zero evidence under every reachable state")
        previous = joint - evidence
        log_filtered[t] = previous
        log_evidence[t] = evidence
    return log_filtered, log_evidence


def _carried(state: RegimeFilterState, digest: str, k: int) -> Array:
    if state.parameters_sha256 != digest:
        raise ArtifactIncompatible("carried regime-filter state belongs to other parameters")
    vector = _array(state.log_filtered, (k,), "carried state")
    if np.isnan(vector).any() or np.isposinf(vector).any():
        raise SchemaMismatch("carried state must hold finite or -inf log probabilities")
    if abs(float(np.logaddexp.reduce(vector))) > _LOG_ROW_SUM_TOLERANCE:
        raise SchemaMismatch("carried state is not a normalized log vector")
    return vector


def emission_log_likelihoods(
    observations: Sequence[Sequence[float]],
    parameters: RegimeHmmParameters,
    settings: RegimeHmmSettings,
) -> tuple[tuple[float, ...], ...]:
    """Per-row, per-state diagonal-Gaussian log densities, ``n`` x ``n_states``."""
    _, _, means, variances = _validated(parameters, settings)
    table = _table(observations, parameters.dimension, "observations")
    if not np.isfinite(table).all():
        raise SchemaMismatch("observations must be finite")
    squared = (table[:, np.newaxis, :] - means[np.newaxis, :, :]) ** 2 / variances
    log_density = -0.5 * (math.log(2.0 * math.pi) + np.log(variances) + squared)
    return tuple(map(tuple, log_density.sum(axis=2).tolist()))


def filter_regime(
    log_likelihoods: Sequence[Sequence[float]],
    parameters: RegimeHmmParameters,
    settings: RegimeHmmSettings,
    *,
    state: RegimeFilterState | None,
) -> RegimeFilterResult:
    """Causal log-space forward filter over any finite/-inf table (FR-5/FR-23)."""
    log_initial, log_transition = log_parameters(parameters, settings)
    k = log_initial.shape[0]
    table = _table(log_likelihoods, k, "log_likelihoods")
    if np.isnan(table).any() or np.isposinf(table).any():
        raise SchemaMismatch("log-likelihoods must be finite or -inf")
    digest = regime_hmm_parameters_sha256(parameters)
    previous = None if state is None else _carried(state, digest, k)
    log_filtered, log_evidence = forward_log(table, log_initial, log_transition, previous)
    return RegimeFilterResult(
        probabilities=tuple(map(tuple, np.exp(log_filtered).tolist())),
        log_evidence=tuple(log_evidence.tolist()),
        state=RegimeFilterState(digest, tuple(log_filtered[-1].tolist())),
    )
