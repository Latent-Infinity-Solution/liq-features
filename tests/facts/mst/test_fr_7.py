"""UNIT tests for FR-7: frequency-merge vocabulary learning under budget K.

Source-free: integer atom indices, typed-state atoms, neutral UNIT scalars and neutral UTC
timestamps only. No OHLCV, price, volume or bar-shaped series. Setting values are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import vocabulary as v

T0 = datetime(2000, 1, 3, 14, 30, tzinfo=UTC)  # UNIT neutral timestamp
NEUTRAL_SHA = "0" * 64  # UNIT neutral digest
WINDOW = c.FitWindow(T0, T0 + timedelta(days=7))  # UNIT
FIELDS = (c.FieldId.BODY, c.FieldId.UPPER_WICK, c.FieldId.LOWER_WICK, c.FieldId.VOLUME)
TIE_RULE = "lexicographic_token_ids"  # TEST-ONLY binding of the registered tie rule
ADJACENCY = "slot_order_contiguous"  # TEST-ONLY binding of the registered adjacency rule


def _alphabet(field_id: c.FieldId) -> c.FieldAlphabet:
    if field_id is c.FieldId.BODY:  # UNIT neutral scalars: one of each atom kind
        entries: tuple[c.AlphabetEntry, ...] = (
            c.OrdinaryBin(0, 0.0, 1.0, 0.5),
            c.PointMassAtom(1, 0.0),
            c.StateAtom(2, c.AtomState.MISSING),
        )
    else:
        entries = (
            c.StateAtom(0, c.AtomState.MISSING),
            c.StateAtom(1, c.AtomState.WARM_UP),
            c.StateAtom(2, c.AtomState.UNAVAILABLE),
        )
    return c.FieldAlphabet(field_id, entries, (0, 0), (), False)


ALPHABETS = tuple(_alphabet(field_id) for field_id in FIELDS)
ATOMS = tuple(c.Atom(a.field_id, entry.index) for a in ALPHABETS for entry in a.entries)
BASE = c.RESERVED_TOKEN_COUNT + len(ATOMS)  # reserved range + every atom


def _bar(*indices: int, ordinal: int = 0) -> c.BarAtoms:
    start = T0 + timedelta(minutes=5 * ordinal)
    context = c.BarContext(
        symbol="UNIT",
        calendar_id="UNIT-CAL",
        bar_start=start,
        bar_end=start + timedelta(minutes=5),
        available_at=start + timedelta(minutes=5),
        session_date=date(2000, 1, 3),
        previous_session_date=date(1999, 12, 31),  # UNIT
        session_minute=5 * abs(ordinal),
        session_first=ordinal == 0,
        session_last=False,
        early_close=False,
    )
    slots = tuple(c.Atom(f, i) for f, i in zip(FIELDS, indices, strict=True))
    return c.BarAtoms(context, None, False, slots)


# UNIT integer atom sequences: three bars of (0,0,0,0) and one of (0,0,1,1).
CORPUS = tuple(
    _bar(*indices, ordinal=n)
    for n, indices in enumerate(((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 1), (0, 0, 0, 0)))
)
A0, B0, C0, C1, D0, D1 = (
    c.Atom(FIELDS[0], 0),
    c.Atom(FIELDS[1], 0),
    c.Atom(FIELDS[2], 0),
    c.Atom(FIELDS[2], 1),
    c.Atom(FIELDS[3], 0),
    c.Atom(FIELDS[3], 1),
)


def _binding(limits: c.ResourceLimits | None = None, /, **vocabulary: object) -> c.ConfigBinding:
    settings = c.VocabularySettings(
        k=BASE + 3,
        frequency_objective=c.MergeObjective.FREQUENCY_MERGE,
        merge_tie_rule=TIE_RULE,
        merge_budget=100,
        candidate_exhaustion_policy=c.ExhaustionPolicy.REPORT_ACHIEVED_SIZE,
        adjacency_rule=ADJACENCY,
    )  # TEST-ONLY
    config = dataclasses.replace(
        c.unbound_config(),
        vocabulary=dataclasses.replace(settings, **vocabulary),
        resource_limits=limits or c.ResourceLimits(1, 1, 1000, 1000),  # TEST-ONLY
    )
    receipts = c.ExternalReceipts(
        c.config_sha256(config), NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA
    )
    return c.ConfigBinding(config, receipts)


class _Untouched[T](tuple[T, ...]):
    """UNIT sentinel: any inspection proves computation began before the refusal."""

    def __iter__(self) -> Iterator[T]:
        raise AssertionError("input inspected before refusal")

    def __len__(self) -> int:
        raise AssertionError("input inspected before refusal")


def _fit(
    binding: c.ConfigBinding,
    bars: tuple[c.BarAtoms, ...] = CORPUS,
    alphabets: tuple[c.FieldAlphabet, ...] = ALPHABETS,
) -> c.Vocabulary:
    return v.fit_vocabulary(bars, alphabets, binding, fit_window=WINDOW)


def _refusal(
    binding: c.ConfigBinding,
    bars: tuple[c.BarAtoms, ...] | None = None,
    alphabets: tuple[c.FieldAlphabet, ...] | None = None,
) -> e.MarketStateCodecError:
    with pytest.raises(e.MarketStateCodecError) as caught:
        _fit(
            binding,
            _Untouched[c.BarAtoms]() if bars is None else bars,
            _Untouched[c.FieldAlphabet]() if alphabets is None else alphabets,
        )
    return caught.value


def _learned(vocabulary: c.Vocabulary) -> list[c.VocabularyEntry]:
    return [entry for entry in vocabulary.entries if entry.tier is not c.Tier.ATOM]


# --- signature ----------------------------------------------------------------------------


def test_entry_point_matches_the_contract_signature() -> None:
    assert inspect.signature(v.fit_vocabulary, eval_str=True) == inspect.signature(
        c.fit_vocabulary, eval_str=True
    )


# --- refusal before fit -------------------------------------------------------------------


def test_refuses_unbound_receipts_before_fit() -> None:
    binding = dataclasses.replace(_binding(), receipts=c.unbound_receipts())
    error = _refusal(binding)
    assert isinstance(error, e.UnboundSetting)
    assert error.settings[0] == "external_receipts.bound_config_sha256"


def test_refuses_mismatched_config_identity_before_fit() -> None:
    binding = _binding()
    receipts = dataclasses.replace(binding.receipts, bound_config_sha256=NEUTRAL_SHA)
    assert isinstance(_refusal(dataclasses.replace(binding, receipts=receipts)), e.ConfigMismatch)


def test_refuses_a_config_changed_after_binding() -> None:
    binding = _binding()
    changed = dataclasses.replace(
        binding.config, vocabulary=dataclasses.replace(binding.config.vocabulary, k=BASE + 4)
    )  # TEST-ONLY
    error = _refusal(dataclasses.replace(binding, config=changed))
    assert isinstance(error, e.ConfigMismatch)


@pytest.mark.parametrize(
    "setting",
    [
        "k",
        "frequency_objective",
        "merge_tie_rule",
        "merge_budget",
        "candidate_exhaustion_policy",
        "adjacency_rule",
    ],
)
def test_refuses_each_unbound_vocabulary_setting_before_fit(setting: str) -> None:
    error = _refusal(_binding(**{setting: c.UNBOUND}))
    assert isinstance(error, e.UnboundSetting)
    assert error.settings == (f"vocabulary.{setting}",)


def test_refuses_unbound_resource_limits_before_fit() -> None:
    limits = c.ResourceLimits(1, 1, c.UNBOUND, 1000)  # TEST-ONLY
    error = _refusal(_binding(limits))
    assert isinstance(error, e.UnboundSetting)
    assert error.settings == ("resource_limits.max_rows_inspected",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"frequency_objective": c.MergeObjective.CORPUS_LIKELIHOOD_PRUNING},
        {"merge_tie_rule": "UNIT-unregistered"},
    ],
)
def test_refuses_unsupported_objective_or_tie_rule_before_fit(overrides: dict[str, object]) -> None:
    assert isinstance(_refusal(_binding(**overrides)), e.UnsupportedSetting)


def test_refuses_k_below_the_reserved_range_plus_atoms_instead_of_truncating() -> None:
    error = _refusal(_binding(k=BASE - 1), alphabets=ALPHABETS)  # TEST-ONLY
    assert isinstance(error, e.AtomBudgetExceeded)


# --- size budget, retained atoms and entry records ---------------------------------------


def test_fills_exactly_k_and_retains_every_atom_and_the_reserved_range() -> None:
    vocabulary = _fit(_binding())
    assert (vocabulary.requested_k, vocabulary.achieved_size) == (BASE + 3, BASE + 3)
    assert vocabulary.exhausted is False
    ids = [entry.token_id for entry in vocabulary.entries]
    assert ids == list(range(c.RESERVED_TOKEN_COUNT, BASE + 3))  # no learned ID in specials
    atom_entries = [entry for entry in vocabulary.entries if entry.tier is c.Tier.ATOM]
    assert [entry.atoms for entry in atom_entries] == [(atom,) for atom in ATOMS]
    occurrences = {A0: 4, B0: 4, C0: 3, C1: 1, D0: 3, D1: 1}
    assert [entry.fit_count for entry in atom_entries] == [occurrences.get(a, 0) for a in ATOMS]
    assert {(entry.rank, entry.score) for entry in atom_entries} == {(0, None)}


def test_learns_the_most_frequent_within_bar_pair_first_with_rank_score_count_and_tier() -> None:
    assert _learned(_fit(_binding())) == [
        c.VocabularyEntry(BASE, (A0, B0), c.Tier.PARTIAL_STATE, 4, 1, 4.0),
        # (A0 B0 C0) ties (C0 D0) at 3; the lexicographically smaller token-id tuple wins.
        c.VocabularyEntry(BASE + 1, (A0, B0, C0), c.Tier.PARTIAL_STATE, 3, 2, 3.0),
        c.VocabularyEntry(BASE + 2, (A0, B0, C0, D0), c.Tier.WHOLE_STATE, 3, 3, 3.0),
    ]


def test_reports_candidate_exhaustion_with_the_achieved_size_rather_than_padding() -> None:
    vocabulary = _fit(_binding(k=BASE + 10))  # TEST-ONLY
    assert (vocabulary.requested_k, vocabulary.achieved_size) == (BASE + 10, BASE + 5)
    assert vocabulary.exhausted is True
    assert len(vocabulary.entries) == len(ATOMS) + 5
    assert [entry.atoms for entry in _learned(vocabulary)][3:] == [
        (A0, B0, C1),
        (A0, B0, C1, D1),
    ]


def test_k_equal_to_the_mandatory_base_learns_nothing_and_is_not_exhausted() -> None:
    vocabulary = _fit(_binding(k=BASE))  # TEST-ONLY
    assert (vocabulary.achieved_size, vocabulary.exhausted, _learned(vocabulary)) == (
        BASE,
        False,
        [],
    )


def test_refuses_candidate_exhaustion_under_the_refuse_policy() -> None:
    binding = _binding(
        k=BASE + 10, candidate_exhaustion_policy=c.ExhaustionPolicy.REFUSE
    )  # TEST-ONLY
    assert isinstance(_refusal(binding, CORPUS, ALPHABETS), e.CandidateExhausted)


def test_merge_budget_reached_before_k_refuses_rather_than_truncating() -> None:
    assert len(_learned(_fit(_binding(merge_budget=3)))) == 3  # TEST-ONLY: budget suffices
    error = _refusal(_binding(merge_budget=2), CORPUS, ALPHABETS)  # TEST-ONLY
    assert isinstance(error, e.ResourceLimitExceeded)


def test_candidate_exhaustion_takes_precedence_over_a_spent_merge_budget() -> None:
    vocabulary = _fit(_binding(k=BASE + 10, merge_budget=5))  # TEST-ONLY
    assert (vocabulary.achieved_size, vocabulary.exhausted) == (BASE + 5, True)


# --- determinism ---------------------------------------------------------------------------


def test_repeated_fit_is_identical_and_independent_of_bar_order() -> None:
    binding = _binding(k=BASE + 10)  # TEST-ONLY
    first = _fit(binding)
    assert _fit(binding) == first
    assert _fit(binding, tuple(reversed(CORPUS))) == first


# --- input boundaries ----------------------------------------------------------------------


@pytest.mark.parametrize("ordinal", [-1, 7 * 24 * 12])
def test_refuses_bars_outside_the_fit_window(ordinal: int) -> None:
    bars = (*CORPUS, _bar(0, 0, 0, 0, ordinal=ordinal))
    assert isinstance(_refusal(_binding(), bars, ALPHABETS), e.FitWindowViolation)


def test_refuses_atoms_absent_from_the_alphabets_and_duplicate_alphabets() -> None:
    unknown = (*CORPUS, _bar(0, 0, 0, 3, ordinal=9))
    assert isinstance(_refusal(_binding(), unknown, ALPHABETS), e.SchemaMismatch)
    duplicated = (*ALPHABETS, ALPHABETS[0])
    assert isinstance(_refusal(_binding(), CORPUS, duplicated), e.SchemaMismatch)


def test_enforces_bound_row_and_candidate_limits() -> None:
    rows = c.ResourceLimits(1, 1, len(CORPUS) - 1, 1000)  # TEST-ONLY
    assert isinstance(_refusal(_binding(rows), CORPUS, ALPHABETS), e.ResourceLimitExceeded)
    candidates = c.ResourceLimits(1, 1, 1000, 3)  # TEST-ONLY: first round has 5 candidates
    error = _refusal(_binding(candidates), CORPUS, ALPHABETS)
    assert isinstance(error, e.ResourceLimitExceeded)
