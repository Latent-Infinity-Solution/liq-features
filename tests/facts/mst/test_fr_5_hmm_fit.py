"""FR-3 / FR-5 UNIT tests for the fit-only Baum-Welch path (source-free).

Expected counts come from full-path enumeration in ``hmm_known_answer``, with closed-form
Gaussian densities computed here. Observations are hand-chosen UNIT scalars and every setting is
TEST-ONLY; no price, return, volume or bar-shaped series appears and no admitted data is fit.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import inspect
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import regime_hmm as hmm
from liq.features.market_state_tokenizer import regime_hmm_fit as fit

from . import hmm_known_answer as ka

TOL = 1e-12
DG = c.EmissionFamily.DIAGONAL_GAUSSIAN

UNIT_Y = (
    (0.0, 1.0, -0.5),
    (0.5, -1.0, 2.0),
    (-1.5, 0.25, 0.0),
    (2.0, 0.5, -1.0),
    (0.25, -0.75, 1.5),
    (-0.5, 1.5, 0.5),
    (1.5, -0.25, -1.5),
    (-1.0, 0.75, 1.0),
    (0.75, -1.5, 0.25),
    (-0.25, 2.0, -0.75),
)  # UNIT neutral scalars, TEST-ONLY
UNIT_MEANS = ((0.0, 0.5, -0.5), (1.0, -0.5, 1.0), (-1.0, 0.0, 0.25))
UNIT_VARIANCES = ((1.0, 0.5, 2.0), (0.25, 1.5, 1.0), (2.0, 1.0, 0.5))
UNIT_INITIAL = {2: (0.5, 0.5), 3: (0.5, 0.25, 0.25)}
# The K=3 start carries a structural zero at transition[2][0].
UNIT_TRANSITION = {
    2: ((0.75, 0.25), (0.25, 0.75)),
    3: ((0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.0, 0.5, 0.5)),
}
SHAPES = [(k, d) for k in (2, 3) for d in (1, 2, 3)]


def settings(
    k: int, *, iterations: int = 1, tolerance: float = 0.0, floor: float = 0.0, **overrides: object
) -> c.RegimeHmmSettings:
    values: dict[str, object] = {
        "n_states": k,
        "emission_family": DG,
        "fit_max_iterations": iterations,
        "fit_tolerance": tolerance,
        "variance_floor": floor,
    }  # TEST-ONLY
    values.update(overrides)
    return c.RegimeHmmSettings(**values)  # type: ignore[arg-type]


def start(k: int, d: int, **overrides: object) -> c.RegimeHmmParameters:
    values: dict[str, object] = {
        "family": DG,
        "n_states": k,
        "dimension": d,
        "initial": UNIT_INITIAL[k],
        "transition": UNIT_TRANSITION[k],
        "means": tuple(row[:d] for row in UNIT_MEANS[:k]),
        "variances": tuple(row[:d] for row in UNIT_VARIANCES[:k]),
    }  # TEST-ONLY
    values.update(overrides)
    return c.RegimeHmmParameters(**values)  # type: ignore[arg-type]


def window(d: int, n: int) -> tuple[tuple[float, ...], ...]:
    return tuple(row[:d] for row in UNIT_Y[:n])


def density(y: Sequence[float], mean: Sequence[float], variance: Sequence[float]) -> float:
    return math.exp(
        math.fsum(
            -0.5 * (math.log(2.0 * math.pi * v) + (x - m) ** 2 / v)
            for x, m, v in zip(y, mean, variance, strict=True)
        )
    )


def brute_force(
    params: c.RegimeHmmParameters, y: Sequence[Sequence[float]]
) -> tuple[float, c.RegimeHmmParameters]:
    """Log-evidence and the M-step from enumerated expected counts (no pseudo-counts)."""
    k, n, d = params.n_states, len(y), params.dimension
    rows = [[density(yt, params.means[s], params.variances[s]) for s in range(k)] for yt in y]
    gamma, xi, evidence = ka.expected_counts(
        list(params.initial), [list(r) for r in params.transition], rows
    )
    occupancy = [math.fsum(gamma[t][s] for t in range(n)) for s in range(k)]
    leaving = [math.fsum(gamma[t][s] for t in range(n - 1)) for s in range(k)]
    transition = tuple(
        tuple(math.fsum(xi[t][i][j] for t in range(n - 1)) / leaving[i] for j in range(k))
        for i in range(k)
    )
    means = tuple(
        tuple(math.fsum(gamma[t][s] * y[t][j] for t in range(n)) / occupancy[s] for j in range(d))
        for s in range(k)
    )
    variances = tuple(
        tuple(
            math.fsum(gamma[t][s] * (y[t][j] - means[s][j]) ** 2 for t in range(n)) / occupancy[s]
            for j in range(d)
        )
        for s in range(k)
    )
    updated = c.RegimeHmmParameters(DG, k, d, tuple(gamma[0]), transition, means, variances)
    return math.log(evidence), updated


def gap(left: object, right: object) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))))


# --- signature of record ------------------------------------------------------------------


def test_fit_signature_equals_the_contract_signature_of_record() -> None:
    assert inspect.signature(fit.fit_regime_hmm, eval_str=True) == inspect.signature(
        c.fit_regime_hmm, eval_str=True
    )


# --- one EM iteration against enumerated expected counts ----------------------------------


@pytest.mark.parametrize(("k", "d"), SHAPES)
def test_one_em_iteration_equals_the_brute_force_m_step(k: int, d: int) -> None:
    params, y = start(k, d), window(d, 6)
    result = fit.fit_regime_hmm(y, params, settings(k, iterations=1))
    log_evidence, expected = brute_force(params, y)
    after, _ = brute_force(expected, y)
    got = result.parameters
    assert (got.family, got.n_states, got.dimension) == (DG, k, d)
    for name in ("initial", "transition", "means", "variances"):
        assert gap(getattr(got, name), getattr(expected, name)) <= TOL, name
    assert result.iterations == 1
    assert len(result.log_likelihood_trace) == 2
    assert abs(result.log_likelihood_trace[0] - log_evidence) <= TOL
    assert abs(result.log_likelihood_trace[1] - after) <= TOL


def test_structural_zeros_in_the_start_transition_stay_exactly_zero() -> None:
    params = start(3, 2, initial=(0.75, 0.25, 0.0))
    result = fit.fit_regime_hmm(window(2, 8), params, settings(3, iterations=10))
    assert result.iterations == 10  # no pseudo-count or smoothing over ten updates
    assert result.parameters.transition[2][0] == 0.0
    assert result.parameters.initial[2] == 0.0


@pytest.mark.parametrize(("k", "d"), SHAPES)
def test_fit_window_log_likelihood_never_decreases(k: int, d: int) -> None:
    n = 10 if k == 2 else 8
    result = fit.fit_regime_hmm(window(d, n), start(k, d), settings(k, iterations=25))
    trace = result.log_likelihood_trace
    assert 1 <= result.iterations <= 25
    assert len(trace) == result.iterations + 1
    assert all(later >= earlier - TOL for earlier, later in zip(trace, trace[1:], strict=False))
    assert all(math.isfinite(v) for v in trace)
    values = (*result.parameters.initial, *np.ravel(result.parameters.transition))
    assert all(math.isfinite(v) for v in values)
    assert all(v > 0.0 for row in result.parameters.variances for v in row)


def test_convergence_flag_follows_the_tolerance() -> None:
    y, params = window(1, 10), start(2, 1)
    loose = fit.fit_regime_hmm(y, params, settings(2, iterations=5, tolerance=1e6))
    assert (loose.iterations, loose.converged) == (1, True)
    capped = fit.fit_regime_hmm(y, params, settings(2, iterations=3, tolerance=0.0))
    assert (capped.iterations, capped.converged) == (3, False)
    assert capped.log_likelihood_trace[:2] == loose.log_likelihood_trace


# --- explicit inputs, outputs and isolation from filtering -------------------------------


def test_fit_uses_explicit_inputs_never_mutates_them_and_identifies_its_inputs() -> None:
    params, bound = start(2, 2), settings(2, iterations=3)
    array = np.array(window(2, 10), dtype=np.float64)
    before = array.tobytes()
    nested = [list(row) for row in window(2, 10)]
    snapshot = copy.deepcopy(nested)
    digest = c.regime_hmm_parameters_sha256(params)
    first = fit.fit_regime_hmm(cast(Sequence[Sequence[float]], array), params, bound)
    second = fit.fit_regime_hmm(nested, params, bound)
    assert array.tobytes() == before and array.flags.writeable
    assert nested == snapshot
    assert c.regime_hmm_parameters_sha256(params) == digest
    assert first == second  # deterministic: no initializer, seed or restart
    assert isinstance(first.parameters, c.RegimeHmmParameters)
    assert first.parameters != params
    assert first.start_parameters_sha256 == digest
    assert first.settings_sha256 == hashlib.sha256(c.canonical_json(bound)).hexdigest()
    assert all(type(v) is float for row in first.parameters.variances for v in row)


def test_filtering_never_calls_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    for name, value in vars(fit).items():
        if inspect.isfunction(value) and value.__module__ == fit.__name__:
            monkeypatch.setattr(fit, name, lambda *args, _n=name, **kwargs: calls.append(_n))
    params = start(2, 1)
    table = hmm.emission_log_likelihoods(window(1, 4), params, settings(2))
    hmm.filter_regime(table, params, settings(2), state=None)
    assert calls == []


FIT_ALLOWED_RELATIVE = {"contracts", "errors", "regime_hmm"}
NO_LOADING_OR_RANDOMNESS = {"random", "secrets", "io", "os", "pathlib", "pickle", "shelve", "json"}
FORBIDDEN = ("liq.features.regime", "scipy", "sklearn", "statsmodels", "hmmlearn", "pomegranate")


def _imports(path: Path) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or ""))
    return found


def test_fit_and_filter_containment() -> None:
    kernel = [m for level, m in _imports(Path(hmm.__file__)) if level]
    assert "regime_hmm_fit" not in kernel
    imports = _imports(Path(fit.__file__))
    for level, module in imports:
        top = module.split(".")[0]
        if level:
            assert level == 1 and module in FIT_ALLOWED_RELATIVE, module
        else:
            assert top in sys.stdlib_module_names or top in {"numpy", "__future__"}, module
            assert top not in NO_LOADING_OR_RANDOMNESS, module
        assert not any(module == f or module.startswith(f + ".") for f in FORBIDDEN), module
    names = {
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(ast.parse(Path(fit.__file__).read_text(encoding="utf-8")))
        if isinstance(node, ast.Name | ast.Attribute)
    }
    assert not names & {"random", "seed", "open", "load", "default_rng"}


# --- typed refusal ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["n_states", "emission_family", "fit_max_iterations", "fit_tolerance", "variance_floor"]
)
def test_each_unbound_setting_refuses(name: str) -> None:
    with pytest.raises(e.UnboundSetting) as caught:
        fit.fit_regime_hmm(
            window(1, 6), start(2, 1), dataclasses.replace(settings(2), **{name: c.UNBOUND})
        )
    assert caught.value.settings == (f"regime_hmm.{name}",)


def test_the_unbound_template_names_every_setting() -> None:
    with pytest.raises(e.UnboundSetting) as caught:
        fit.fit_regime_hmm(window(1, 6), start(2, 1), c.unbound_regime_hmm_settings())
    assert len(caught.value.settings) == 5


def test_unsupported_family_refuses() -> None:
    bound = settings(2, emission_family=cast(c.EmissionFamily, "student_t"))
    with pytest.raises(e.UnsupportedSetting):
        fit.fit_regime_hmm(window(1, 6), start(2, 1), bound)


@pytest.mark.parametrize(
    ("y", "params", "bound"),
    [
        (window(1, 6), start(2, 1), settings(3)),
        (window(2, 6), start(2, 1), settings(2)),
        (window(1, 6), start(2, 2), settings(2)),
        (window(1, 1), start(2, 1), settings(2)),
        ((), start(2, 1), settings(2)),
        (((0.0,), (math.nan,)), start(2, 1), settings(2)),
        (window(1, 6), start(2, 1), settings(2, tolerance=math.nan)),
        (window(1, 6), start(2, 1), settings(2, floor=math.inf)),
    ],
    ids=[
        "start-vs-n_states",
        "data-wider-than-start",
        "start-wider-than-data",
        "one-row-window",
        "empty-window",
        "nan-observation",
        "nan-tolerance",
        "infinite-floor",
    ],
)
def test_shape_and_input_refusals_are_schema_mismatch(
    y: tuple[tuple[float, ...], ...], params: c.RegimeHmmParameters, bound: c.RegimeHmmSettings
) -> None:
    with pytest.raises(e.SchemaMismatch):
        fit.fit_regime_hmm(y, params, bound)


def test_zero_responsibility_state_is_degenerate_and_named() -> None:
    params = start(2, 1, initial=(1.0, 0.0), transition=((1.0, 0.0), (0.0, 1.0)))
    with pytest.raises(e.DegenerateModel, match="state 1 has zero responsibility"):
        fit.fit_regime_hmm(window(1, 6), params, settings(2))


@pytest.mark.parametrize(
    ("y", "params", "floor", "where"),
    [
        (tuple((row[0], 0.5) for row in UNIT_Y[:6]), start(2, 2), 0.0, "state 0 dimension 1"),
        (window(1, 6), start(2, 1), 100.0, "state 0 dimension 0"),
        (
            # UNIT extremes: each squared deviation is finite, the weighted sum overflows.
            tuple((1.3e154 * (-1) ** t,) for t in range(6)),
            start(2, 1, means=((0.0,), (0.0,)), variances=((1e300,), (1e300,))),
            0.0,
            "state 0 dimension 0",
        ),
    ],
    ids=["zero-variance-equals-floor", "below-floor", "non-finite"],
)
def test_degenerate_variance_refuses_naming_state_and_dimension_never_clamps(
    y: tuple[tuple[float, ...], ...], params: c.RegimeHmmParameters, floor: float, where: str
) -> None:
    with pytest.raises(e.DegenerateModel, match=where):
        fit.fit_regime_hmm(y, params, settings(params.n_states, floor=floor))
