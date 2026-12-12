"""FR-5 / FR-3 / FR-23 UNIT tests for the log-space filtered-HMM kernel (source-free).

Known answers come from ``hmm_known_answer`` (path enumeration and an exact ``Fraction``
recursion derived from the model definition). Every table is a hand-chosen TEST-ONLY rational
transition/likelihood table or a UNIT scalar; no price, return, volume or bar-shaped series
appears, and nothing is fit. Settings are TEST-ONLY; the fit settings stay UNBOUND here.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import math
import sys
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from scipy import stats

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import regime_hmm as hmm

from . import hmm_known_answer as ka

TOL = 1e-12
DG = c.EmissionFamily.DIAGONAL_GAUSSIAN
NEG_INF = -math.inf

# TEST-ONLY K=2 table without structural zeros.
INIT2 = (F(3, 5), F(2, 5))
TRANS2 = ((F(9, 10), F(1, 10)), (F(1, 5), F(4, 5)))
POOL2 = (
    (F(1, 2), F(1, 8)),
    (F(1, 8), F(3, 4)),
    (F(2, 3), F(1, 3)),
    (F(1, 5), F(4, 5)),
    (F(3, 4), F(1, 4)),
)

# TEST-ONLY K=3 table with structural zeros in the initial vector, transition and likelihoods.
INIT3 = (F(2, 3), F(1, 3), F(0))
TRANS3 = ((F(1, 2), F(1, 2), F(0)), (F(0), F(2, 3), F(1, 3)), (F(1, 4), F(0), F(3, 4)))
POOL3 = (
    (F(1, 2), F(0), F(1, 4)),
    (F(1, 3), F(1, 2), F(1, 6)),
    (F(1, 8), F(5, 8), F(1, 4)),
    (F(3, 5), F(1, 5), F(0)),
    (F(1, 4), F(1, 4), F(1, 2)),
    (F(0), F(2, 3), F(1, 3)),
)

type Rows = list[tuple[F, ...]]


def rows2(n: int) -> Rows:
    return [POOL2[(7 * t * t + 3 * t) % len(POOL2)] for t in range(n)]


def rows3(n: int) -> Rows:
    return [POOL3[(5 * t * t + 2 * t + 1) % len(POOL3)] for t in range(n)]


CASES = {
    "k2": (INIT2, TRANS2, rows2, 10),
    "k3_structural_zeros": (INIT3, TRANS3, rows3, 8),
}


def settings(k: int, **overrides: object) -> c.RegimeHmmSettings:
    values: dict[str, object] = {
        "n_states": k,
        "emission_family": DG,
        "fit_max_iterations": c.UNBOUND,
        "fit_tolerance": c.UNBOUND,
        "variance_floor": c.UNBOUND,
    }  # TEST-ONLY
    values.update(overrides)
    return c.RegimeHmmSettings(**values)  # type: ignore[arg-type]


def parameters(
    initial: Sequence[F | float],
    transition: Sequence[Sequence[F | float]],
    *,
    means: tuple[tuple[float, ...], ...] | None = None,
    variances: tuple[tuple[float, ...], ...] | None = None,
) -> c.RegimeHmmParameters:
    k = len(initial)
    means = means if means is not None else tuple((float(i),) for i in range(k))
    variances = variances if variances is not None else tuple((1.0,) * len(means[0]) for _ in means)
    return c.RegimeHmmParameters(
        family=DG,
        n_states=k,
        dimension=len(means[0]),
        initial=tuple(float(x) for x in initial),
        transition=tuple(tuple(float(x) for x in row) for row in transition),
        means=means,
        variances=variances,
    )  # TEST-ONLY


def log_rows(
    rows: Sequence[Sequence[F | float]], shift: float = 0.0
) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple((math.log(float(x)) if x else NEG_INF) + shift for x in row) for row in rows)


def run(
    rows: Sequence[Sequence[float]],
    params: c.RegimeHmmParameters,
    *,
    state: c.RegimeFilterState | None = None,
) -> c.RegimeFilterResult:
    return hmm.filter_regime(rows, params, settings(params.n_states), state=state)


def bits(values: object) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


def gap(left: Sequence[float], right: Sequence[F | float]) -> float:
    return max(abs(float(a) - float(b)) for a, b in zip(left, right, strict=True))


def roundtrip(state: c.RegimeFilterState) -> c.RegimeFilterState:
    """Bit-exact text round trip through the contract StateEntry mapping (-inf preserved)."""
    entry = c.regime_filter_state_entry(state)
    text = json.dumps(
        {
            "key": entry.key,
            "values": [float(v).hex() for v in entry.values],
            "n": entry.eligible_count,
        }
    )
    data = json.loads(text)
    restored = c.StateEntry(
        c.StateComponent.REGIME_FILTER,
        data["key"],
        c.AtomState.VALUE,
        tuple(float.fromhex(v) for v in data["values"]),
        data["n"],
    )
    return c.regime_filter_state_from_entry(restored)


# --- signatures of record -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["emission_log_likelihoods", "filter_regime"])
def test_kernel_signatures_equal_the_contract_signatures_of_record(name: str) -> None:
    assert inspect.signature(getattr(hmm, name), eval_str=True) == inspect.signature(
        getattr(c, name), eval_str=True
    )


# --- exact known answers --------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(CASES))
def test_reference_recursion_equals_its_enumeration_exactly(case: str) -> None:
    initial, transition, make_rows, n = CASES[case]
    rows = make_rows(n)
    enumerated = ka.enumerate_filter(initial, transition, rows)
    filtered, normalizers = ka.forward(initial, transition, rows)
    for t in range(n):
        assert filtered[t] == enumerated[t][0]
        assert math.prod(normalizers[: t + 1]) == enumerated[t][1]


@pytest.mark.parametrize("case", sorted(CASES))
def test_filter_equals_brute_force_enumeration(case: str) -> None:
    initial, transition, make_rows, n = CASES[case]
    rows = make_rows(n)
    result = run(log_rows(rows), parameters(initial, transition))
    enumerated = ka.enumerate_filter(initial, transition, rows)
    assert len(result.probabilities) == len(result.log_evidence) == n
    for t, (expected, evidence) in enumerate(enumerated):
        assert gap(result.probabilities[t], expected) <= TOL
        assert abs(math.fsum(result.log_evidence[: t + 1]) - ka.log_sum([evidence])) <= TOL
        for got, want in zip(result.probabilities[t], expected, strict=True):
            if want == 0:
                assert got == 0.0  # structural zero, exactly


@pytest.mark.parametrize("case", sorted(CASES))
def test_filter_equals_exact_fraction_recursion_over_1000_rows(case: str) -> None:
    initial, transition, make_rows, _ = CASES[case]
    rows = make_rows(1000)
    result = run(log_rows(rows), parameters(initial, transition))
    filtered, normalizers = ka.forward(initial, transition, rows)
    assert (
        max(gap(got, want) for got, want in zip(result.probabilities, filtered, strict=True)) <= TOL
    )
    assert abs(math.fsum(result.log_evidence) - ka.log_sum(normalizers)) <= TOL
    zeros = [(t, k) for t, row in enumerate(filtered) for k, value in enumerate(row) if value == 0]
    assert all(result.probabilities[t][k] == 0.0 for t, k in zeros)
    if case == "k3_structural_zeros":
        assert zeros


# --- absolute causal anchors ----------------------------------------------------------------


def test_causal_anchor_separates_filter_from_prediction_previous_row_and_smoothers() -> None:
    rows = rows2(10)
    t = 3
    got = run(log_rows(rows), parameters(INIT2, TRANS2)).probabilities
    filtered = ka.enumerate_filter(INIT2, TRANS2, rows)[t][0]
    assert gap(got[t], filtered) <= TOL
    alternatives = {
        "one-step prediction": ka.enumerate_prediction(INIT2, TRANS2, rows, t),
        "previous filtered row": ka.enumerate_filter(INIT2, TRANS2, rows)[t - 1][0],
        "lag-1 smoother": ka.enumerate_smoother(INIT2, TRANS2, rows, t, t + 1),
        "full smoother": ka.enumerate_smoother(INIT2, TRANS2, rows, t, len(rows) - 1),
    }
    for name, value in alternatives.items():
        assert gap(got[t], value) > 1e-3, name


def test_initial_vector_is_the_law_of_s0_before_the_first_observation() -> None:
    uninformative = ((0.0, 0.0), *log_rows(rows2(3)))  # log 1: y_0 carries no information
    result = run(uninformative, parameters(INIT2, TRANS2))
    assert gap(result.probabilities[0], INIT2) <= 1e-15
    assert abs(result.log_evidence[0]) <= 1e-15
    one_step_earlier = [sum(INIT2[i] * TRANS2[i][j] for i in range(2)) for j in range(2)]
    assert gap(result.probabilities[0], one_step_earlier) > 1e-3
    informative = run(log_rows(rows2(1)), parameters(INIT2, TRANS2)).probabilities[0]
    assert gap(informative, ka.posterior(INIT2, TRANS2, rows2(1), 0)[0]) <= TOL


def test_rows_after_t_leave_outputs_through_t_bitwise_unchanged() -> None:
    rows = log_rows(rows2(10))
    params = parameters(INIT2, TRANS2)
    base = run(rows, params)
    for t in range(len(rows) - 1):
        changed = (*rows[: t + 1], *log_rows(rows2(len(rows) - t - 1)[::-1], shift=-3.0))
        other = run(changed, params)
        assert bits(other.probabilities[: t + 1]) == bits(base.probabilities[: t + 1])
        assert bits(other.log_evidence[: t + 1]) == bits(base.log_evidence[: t + 1])
        assert bits(other.probabilities[t + 1 :]) != bits(base.probabilities[t + 1 :])


# --- log-space stability --------------------------------------------------------------------


@pytest.mark.parametrize("shift", [-800.0, -1000.0])
@pytest.mark.parametrize("case", sorted(CASES))
def test_uniform_log_likelihood_shift_matches_the_exact_reference(case: str, shift: float) -> None:
    initial, transition, make_rows, _ = CASES[case]
    rows = make_rows(1000)
    result = run(log_rows(rows, shift=shift), parameters(initial, transition))
    filtered, normalizers = ka.forward(initial, transition, rows)
    assert (
        max(gap(got, want) for got, want in zip(result.probabilities, filtered, strict=True)) <= TOL
    )
    expected = ka.log_sum(normalizers) + shift * len(rows)
    assert abs(math.fsum(result.log_evidence) - expected) <= TOL * abs(expected)


def test_100000_shifted_rows_stay_finite_and_normalized() -> None:
    rows = log_rows(rows3(100_000), shift=-1000.0)
    result = run(rows, parameters(INIT3, TRANS3))
    probabilities = np.asarray(result.probabilities)
    assert probabilities.shape == (100_000, 3)
    assert np.isfinite(probabilities).all()
    assert np.max(np.abs(probabilities.sum(axis=1) - 1.0)) <= TOL
    assert np.isfinite(result.log_evidence).all()
    assert math.isfinite(math.fsum(result.log_evidence))


# --- carried state (kernel-level FR-23) -----------------------------------------------------


def test_split_and_resume_is_bitwise_identical_for_every_cut_through_serialization() -> None:
    rows = log_rows(rows3(12))
    params = parameters(INIT3, TRANS3)
    full = run(rows, params)
    carried_minus_inf = False
    for k in range(1, len(rows)):
        head = run(rows[:k], params)
        restored = roundtrip(head.state)
        assert bits(restored.log_filtered) == bits(head.state.log_filtered)
        carried_minus_inf |= NEG_INF in restored.log_filtered
        tail = run(rows[k:], params, state=restored)
        assert bits(head.probabilities + tail.probabilities) == bits(full.probabilities)
        assert bits(head.log_evidence + tail.log_evidence) == bits(full.log_evidence)
        assert tail.state == full.state
        assert bits(tail.state.log_filtered) == bits(full.state.log_filtered)
    assert carried_minus_inf


def test_state_records_the_parameter_identity_and_exact_log_vector() -> None:
    params = parameters(INIT3, TRANS3)
    result = run(log_rows(rows3(5)), params)
    assert result.state.parameters_sha256 == c.regime_hmm_parameters_sha256(params)
    assert result.state.log_filtered[0] == NEG_INF  # state 0 is unreachable after row 4
    assert bits(np.exp(result.state.log_filtered)) == bits(result.probabilities[-1])


def test_state_from_other_parameters_refuses_as_artifact_incompatible() -> None:
    head = run(log_rows(rows3(4)), parameters(INIT3, TRANS3))
    other = parameters(INIT3, ((F(1, 2), F(1, 2), F(0)), (F(0), F(1, 2), F(1, 2)), TRANS3[2]))
    with pytest.raises(e.ArtifactIncompatible):
        run(log_rows(rows3(2)), other, state=head.state)


# --- emissions ------------------------------------------------------------------------------

UNIT_OBSERVATIONS = (
    (0.0, 1.0, -0.5),
    (0.5, -1.0, 2.0),
    (-1.5, 0.25, 0.0),
    (2.0, 0.5, -1.0),
    (0.25, -0.75, 1.5),
    (-0.5, 1.5, 0.5),
)  # UNIT neutral scalars, TEST-ONLY
UNIT_MEANS = ((0.0, 0.5, -0.5), (1.0, -0.5, 1.0), (-1.0, 0.0, 0.25))
UNIT_VARIANCES = ((1.0, 0.5, 2.0), (0.25, 1.5, 1.0), (2.0, 1.0, 0.5))


def closed_form(y: Sequence[float], mean: Sequence[float], variance: Sequence[float]) -> float:
    return math.fsum(
        -0.5 * (math.log(2.0 * math.pi * v) + (x - m) ** 2 / v)
        for x, m, v in zip(y, mean, variance, strict=True)
    )


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_diagonal_gaussian_emissions_match_closed_form_and_give_enumeration_filtering(
    dimension: int,
) -> None:
    means = tuple(row[:dimension] for row in UNIT_MEANS)
    variances = tuple(row[:dimension] for row in UNIT_VARIANCES)
    observations = tuple(row[:dimension] for row in UNIT_OBSERVATIONS)
    initial = (F(1, 2), F(1, 3), F(1, 6))
    transition = (
        (F(3, 4), F(1, 8), F(1, 8)),
        (F(1, 6), F(2, 3), F(1, 6)),
        (F(1, 5), F(1, 5), F(3, 5)),
    )
    params = parameters(initial, transition, means=means, variances=variances)
    table = hmm.emission_log_likelihoods(observations, params, settings(3))
    assert len(table) == len(observations)
    densities = []
    for y, row in zip(observations, table, strict=True):
        expected = [closed_form(y, means[k], variances[k]) for k in range(3)]
        independent = [
            float(stats.multivariate_normal(means[k], np.diag(variances[k])).logpdf(y))
            for k in range(3)
        ]
        assert gap(row, expected) <= TOL
        assert gap(row, independent) <= TOL
        densities.append([math.exp(value) for value in independent])
    result = run(table, params)
    float_initial = [float(x) for x in initial]
    float_transition = [[float(x) for x in row] for row in transition]
    for t, (expected, _) in enumerate(
        ka.enumerate_filter(float_initial, float_transition, densities)
    ):
        assert gap(result.probabilities[t], expected) <= TOL


def test_filter_reads_only_the_table_and_ignores_emission_parameters() -> None:
    rows = log_rows(rows3(6))
    one = parameters(INIT3, TRANS3)
    other = parameters(INIT3, TRANS3, means=((5.0,), (6.0,), (7.0,)), variances=((3.0,),) * 3)
    first, second = run(rows, one), run(rows, other)
    assert bits(first.probabilities) == bits(second.probabilities)
    assert bits(first.log_evidence) == bits(second.log_evidence)


# --- typed refusal before computation -------------------------------------------------------


def _family(value: str) -> c.EmissionFamily:
    return cast(c.EmissionFamily, value)


@pytest.mark.parametrize("entry_point", ["filter", "emission"])
@pytest.mark.parametrize(
    ("overrides", "error", "names"),
    [
        ({"n_states": c.UNBOUND}, e.UnboundSetting, ("regime_hmm.n_states",)),
        ({"emission_family": c.UNBOUND}, e.UnboundSetting, ("regime_hmm.emission_family",)),
        ({"emission_family": _family("full_covariance")}, e.UnsupportedSetting, None),
        ({"n_states": 3}, e.SchemaMismatch, None),
    ],
)
def test_settings_refuse_before_computation(
    entry_point: str, overrides: dict[str, object], error: type[Exception], names: object
) -> None:
    params = parameters(INIT2, TRANS2)
    bound = settings(2, **overrides)
    with pytest.raises(error) as caught:
        if entry_point == "filter":
            hmm.filter_regime(log_rows(rows2(2)), params, bound, state=None)
        else:
            hmm.emission_log_likelihoods(((0.0,),), params, bound)
    if names is not None:
        assert cast(e.UnboundSetting, caught.value).settings == names


BAD_PARAMETERS = {
    "family differs from settings": {"family": _family("other")},
    "n_states not positive": {
        "n_states": 0,
        "initial": (),
        "transition": (),
        "means": (),
        "variances": (),
    },
    "dimension not positive": {"dimension": 0},
    "initial length": {"initial": (1.0,)},
    "transition not square": {"transition": ((1.0,), (1.0,))},
    "transition ragged": {"transition": ((0.5, 0.5), (1.0,))},
    "means shape": {"means": ((0.0, 0.0), (0.0, 0.0))},
    "variances shape": {"variances": ((1.0,),)},
    "initial negative": {"initial": (1.5, -0.5)},
    "initial sum": {"initial": (0.5, 0.25)},
    "initial NaN": {"initial": (math.nan, 1.0)},
    "initial +inf": {"initial": (math.inf, 0.0)},
    "transition row sum": {"transition": ((0.5, 0.5), (0.5, 0.25))},
    "transition zero row": {"transition": ((0.5, 0.5), (0.0, 0.0))},
    "variance zero": {"variances": ((1.0,), (0.0,))},
    "variance negative": {"variances": ((-1.0,), (1.0,))},
    "variance NaN": {"variances": ((math.nan,), (1.0,))},
    "variance +inf": {"variances": ((math.inf,), (1.0,))},
    "mean NaN": {"means": ((math.nan,), (1.0,))},
    "mean -inf": {"means": ((-math.inf,), (1.0,))},
}


@pytest.mark.parametrize("entry_point", ["filter", "emission"])
@pytest.mark.parametrize("name", sorted(BAD_PARAMETERS))
def test_malformed_parameters_refuse_as_schema_mismatch(entry_point: str, name: str) -> None:
    params = dataclasses.replace(parameters(INIT2, TRANS2), **BAD_PARAMETERS[name])  # type: ignore[arg-type]
    k = 0 if name == "n_states not positive" else 2
    with pytest.raises(e.SchemaMismatch):
        if entry_point == "filter":
            hmm.filter_regime(log_rows(rows2(2)), params, settings(k), state=None)
        else:
            hmm.emission_log_likelihoods(((0.0,),), params, settings(k))


@pytest.mark.parametrize(
    "table",
    [
        (),
        ((0.0,),),
        ((0.0, 0.0), (0.0,)),
        ((0.0, 0.0, 0.0),),
        ((0.0, math.nan),),
        ((0.0, math.inf),),
    ],
    ids=["empty", "narrow", "ragged", "wide", "nan", "plus-inf"],
)
def test_malformed_log_likelihood_tables_refuse_as_schema_mismatch(
    table: tuple[tuple[float, ...], ...],
) -> None:
    with pytest.raises(e.SchemaMismatch):
        run(table, parameters(INIT2, TRANS2))


@pytest.mark.parametrize(
    "observations",
    [(), ((0.0, 1.0),), ((0.0,), (0.0, 1.0)), ((math.nan,),), ((math.inf,),), ((-math.inf,),)],
    ids=["empty", "wide", "ragged", "nan", "plus-inf", "minus-inf"],
)
def test_malformed_observations_refuse_as_schema_mismatch(
    observations: tuple[tuple[float, ...], ...],
) -> None:
    with pytest.raises(e.SchemaMismatch):
        hmm.emission_log_likelihoods(observations, parameters(INIT2, TRANS2), settings(2))


def test_validation_precedes_computation() -> None:
    # Row 0 alone would be zero evidence; the NaN in row 1 must refuse first.
    with pytest.raises(e.SchemaMismatch):
        run(((NEG_INF, NEG_INF), (math.nan, 0.0)), parameters(INIT2, TRANS2))


@pytest.mark.parametrize(
    "log_filtered",
    [
        (0.0,),
        (0.0, NEG_INF, NEG_INF),
        (math.nan, 0.0),
        (math.inf, 0.0),
        (NEG_INF, NEG_INF),
        (-0.5, -0.5),
    ],
    ids=["short", "long", "nan", "plus-inf", "all-unreachable", "unnormalized"],
)
def test_malformed_carried_state_refuses_as_schema_mismatch(
    log_filtered: tuple[float, ...],
) -> None:
    params = parameters(INIT2, TRANS2)
    state = c.RegimeFilterState(c.regime_hmm_parameters_sha256(params), log_filtered)
    with pytest.raises(e.SchemaMismatch):
        run(log_rows(rows2(2)), params, state=state)


@pytest.mark.parametrize(
    ("rows", "state_vector"),
    [
        (((NEG_INF, NEG_INF),), None),
        (((0.0, NEG_INF),), (NEG_INF, 0.0)),
    ],
    ids=["row-without-support", "reachable-states-without-support"],
)
def test_zero_evidence_observation_refuses_as_degenerate_model(
    rows: tuple[tuple[float, ...], ...], state_vector: tuple[float, ...] | None
) -> None:
    params = parameters((F(1, 2), F(1, 2)), ((F(1, 2), F(1, 2)), (F(0), F(1))))
    state = None
    if state_vector is not None:
        state = c.RegimeFilterState(c.regime_hmm_parameters_sha256(params), state_vector)
    with pytest.raises(e.DegenerateModel, match="row 0"):
        run(rows, params, state=state)


# The single module constant is the refusal-only stochastic log-row-sum tolerance (<= 1e-12).
INSIDE = 2.0**-40  # log1p(INSIDE) ~ 9.1e-13
OUTSIDE = 2.0**-38  # log1p(OUTSIDE) ~ 3.6e-12


@pytest.mark.parametrize("field", ["initial", "transition"])
def test_stochastic_tolerance_is_tested_on_both_sides(field: str) -> None:
    def with_excess(excess: float) -> c.RegimeHmmParameters:
        if field == "initial":
            return parameters((0.5, 0.5 + excess), TRANS2)
        return parameters(INIT2, ((0.5, 0.5 + excess), TRANS2[1]))

    run(log_rows(rows2(2)), with_excess(INSIDE))
    with pytest.raises(e.SchemaMismatch):
        run(log_rows(rows2(2)), with_excess(OUTSIDE))


def test_supplied_values_are_not_renormalized_floored_or_clipped() -> None:
    # Initial mass 1 + 2**-40 is used as given: y_0 is uninformative, so its evidence is that mass.
    result = run(((0.0, 0.0),), parameters((0.5, 0.5 + INSIDE), TRANS2))
    assert abs(result.log_evidence[0] - math.log1p(INSIDE)) <= 1e-15
    assert result.log_evidence[0] > 0.5 * INSIDE
    # A tiny transition probability propagates; a structural zero stays exactly zero.
    tiny = run(((0.0, 0.0), (0.0, 0.0)), parameters((1.0, 0.0), ((1.0, 1e-300), (0.0, 1.0))))
    assert tiny.probabilities[0] == (1.0, 0.0)
    assert tiny.probabilities[1][1] == pytest.approx(1e-300, rel=1e-12)
    # A huge finite log-likelihood is used as is (no floor), so its posterior underflows to 0.0.
    huge = run(((0.0, -1e300),), parameters(INIT2, TRANS2))
    assert huge.probabilities[0] == (1.0, 0.0)
    assert huge.log_evidence[0] == pytest.approx(math.log(0.6), rel=1e-15)
    # A tiny positive variance is used as is (no variance floor in the kernel).
    params = parameters(INIT2, TRANS2, variances=((1e-300,), (1.0,)))
    table = hmm.emission_log_likelihoods(((0.0,), (1.0,)), params, settings(2))
    assert table[0][0] == pytest.approx(closed_form((0.0,), (0.0,), (1e-300,)), rel=1e-14)
    assert table[1][0] == pytest.approx(closed_form((1.0,), (0.0,), (1e-300,)), rel=1e-15)


# --- containment, immutability and determinism ----------------------------------------------

FORBIDDEN = (
    "regime_hmm_fit",
    "liq.features.regime",
    "scipy",
    "sklearn",
    "statsmodels",
    "hmmlearn",
    "pomegranate",
)


def _imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or ""))
    return found


def test_kernel_imports_only_stdlib_numpy_and_mst_contracts() -> None:
    path = Path(hmm.__file__)
    imports = _imports(path)
    assert imports
    for level, module in imports:
        if level:
            assert level == 1 and module in {"contracts", "errors"}, module
        else:
            top = module.split(".")[0]
            assert top in sys.stdlib_module_names or top in {"numpy", "__future__"}, module
        assert not any(module == f or module.startswith(f + ".") for f in FORBIDDEN), module
    names = {
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Name | ast.Attribute)
    }
    assert not names & {"fit_regime_hmm", "regime_hmm_fit"}


def test_parameter_arrays_are_read_only_and_filtering_is_deterministic() -> None:
    params = parameters(INIT3, TRANS3)
    digest = c.regime_hmm_parameters_sha256(params)
    log_initial, log_transition = hmm.log_parameters(params, settings(3))
    for array in (log_initial, log_transition):
        assert array.dtype == np.float64
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0] = 0.0
    assert log_initial[2] == NEG_INF and log_transition[0, 2] == NEG_INF
    rows = log_rows(rows3(20))
    first, second = run(rows, params), run(rows, params)
    assert c.regime_hmm_parameters_sha256(params) == digest
    assert bits(first.probabilities) == bits(second.probabilities)
    assert bits(first.log_evidence) == bits(second.log_evidence)
    assert first.state == second.state
    assert all(type(v) is float for row in first.probabilities for v in row)
