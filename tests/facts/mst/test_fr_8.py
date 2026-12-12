"""UNIT tests for FR-8: merge boundaries during vocabulary learning.

Source-free: integer atom indices, typed-state atoms and neutral UTC timestamps only. No OHLCV,
price, volume or bar-shaped series. Setting values are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import vocabulary as v

T0 = datetime(2000, 1, 3, 14, 30, tzinfo=UTC)  # UNIT neutral timestamp
NEUTRAL_SHA = "0" * 64  # UNIT neutral digest
WINDOW = c.FitWindow(T0, T0 + timedelta(days=7))  # UNIT
FIELDS = (c.FieldId.BODY, c.FieldId.UPPER_WICK, c.FieldId.LOWER_WICK, c.FieldId.VOLUME)
STATES = (c.AtomState.MISSING, c.AtomState.WARM_UP, c.AtomState.UNAVAILABLE)
ALPHABETS = tuple(
    c.FieldAlphabet(f, tuple(c.StateAtom(i, s) for i, s in enumerate(STATES)), (0, 0), (), False)
    for f in FIELDS
)
ATOM_COUNT = len(FIELDS) * len(STATES)


def _bar(
    *indices: int | None,
    session: int = 0,
    ordinal: int = 0,
    halt: c.HaltTransition | None = None,
    regime_change: bool = False,
    last: bool = False,
) -> c.BarAtoms:
    """UNIT bar; ``None`` marks an escaped slot (UNIT integer code 7)."""
    start = T0 + timedelta(days=session, minutes=5 * ordinal)
    context = c.BarContext(
        symbol="UNIT",
        calendar_id="UNIT-CAL",
        bar_start=start,
        bar_end=start + timedelta(minutes=5),
        available_at=start + timedelta(minutes=5),
        session_date=date(2000, 1, 3) + timedelta(days=session),
        previous_session_date=date(1999, 12, 31),  # UNIT
        session_minute=5 * ordinal,
        session_first=ordinal == 0,
        session_last=last,
        early_close=last,
    )
    slots = tuple(
        c.EscapedValue(f, 7) if i is None else c.Atom(f, i)
        for f, i in zip(FIELDS, indices, strict=True)
    )
    return c.BarAtoms(context, halt, regime_change, slots)


def _binding(**vocabulary: object) -> c.ConfigBinding:
    settings = c.VocabularySettings(
        k=c.RESERVED_TOKEN_COUNT + ATOM_COUNT + 50,
        frequency_objective=c.MergeObjective.FREQUENCY_MERGE,
        merge_tie_rule="lexicographic_token_ids",
        merge_budget=100,
        candidate_exhaustion_policy=c.ExhaustionPolicy.REPORT_ACHIEVED_SIZE,
        adjacency_rule="slot_order_contiguous",
    )  # TEST-ONLY
    config = dataclasses.replace(
        c.unbound_config(),
        vocabulary=dataclasses.replace(settings, **vocabulary),
        resource_limits=c.ResourceLimits(1, 1, 1000, 1000),  # TEST-ONLY
    )
    receipts = c.ExternalReceipts(
        c.config_sha256(config), NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA
    )
    return c.ConfigBinding(config, receipts)


def _learned(bars: tuple[c.BarAtoms, ...], **vocabulary: object) -> list[c.VocabularyEntry]:
    fitted = v.fit_vocabulary(bars, ALPHABETS, _binding(**vocabulary), fit_window=WINDOW)
    return [entry for entry in fitted.entries if entry.tier is not c.Tier.ATOM]


def _within_one_bar(atoms: tuple[c.Atom, ...], bars: tuple[c.BarAtoms, ...]) -> bool:
    n = len(atoms)
    return any(bar.slots[i : i + n] == atoms for bar in bars for i in range(len(bar.slots) - n + 1))


# UNIT: the trailing VOLUME atom of each bar is always followed by BODY 0 in the next bar,
# across two sessions, so a cross-bar pair would be the most frequent if bars were joined.
CROSS_BAR = tuple(
    _bar(0, i, i, 2, session=s, ordinal=i, last=i == 2) for s in (0, 1) for i in range(3)
)
# UNIT: BODY 0 and LOWER_WICK 0 co-occur in every bar but are never slot-order neighbours.
NON_ADJACENT = tuple(_bar(0, i, 0, i, ordinal=n) for n, i in enumerate((0, 1, 2, 0, 1, 2)))


@pytest.mark.parametrize("bars", [CROSS_BAR, NON_ADJACENT], ids=["cross_bar", "non_adjacent"])
def test_every_learned_entry_is_a_contiguous_run_of_one_bar(bars: tuple[c.BarAtoms, ...]) -> None:
    learned = _learned(bars)
    assert learned
    for entry in learned:
        assert _within_one_bar(entry.atoms, bars), entry.atoms


def test_escaped_values_split_merge_runs_and_never_merge() -> None:
    bars = tuple(_bar(0, None, 0, 0, ordinal=n) for n in range(3))
    learned = _learned(bars)
    lower, volume = c.Atom(FIELDS[2], 0), c.Atom(FIELDS[3], 0)
    assert [(entry.atoms, entry.tier, entry.fit_count) for entry in learned] == [
        ((lower, volume), c.Tier.PARTIAL_STATE, 3)
    ]
    fitted = v.fit_vocabulary(bars, ALPHABETS, _binding(), fit_window=WINDOW)
    escaped_field = [
        entry.fit_count
        for entry in fitted.entries
        if entry.tier is c.Tier.ATOM and entry.atoms[0].field_id is FIELDS[1]
    ]
    assert escaped_field == [0, 0, 0]  # an escape is not an atom occurrence


def test_control_and_boundary_markers_never_enter_or_change_learned_entries() -> None:
    plain = tuple(_bar(0, 1, 1, 0, ordinal=n) for n in range(4))
    marked = (
        _bar(0, 1, 1, 0, ordinal=0, halt=c.HaltTransition.HALT),
        _bar(0, 1, 1, 0, ordinal=1, halt=c.HaltTransition.RESUME),
        _bar(0, 1, 1, 0, ordinal=2, regime_change=True),
        _bar(0, 1, 1, 0, ordinal=3, last=True),
    )
    learned = _learned(marked)
    assert learned == _learned(plain)
    first_learned_id = c.RESERVED_TOKEN_COUNT + ATOM_COUNT
    for entry in learned:
        assert entry.token_id >= first_learned_id
        assert all(type(atom) is c.Atom for atom in entry.atoms)


def test_adjacency_rule_refuses_unbound_and_unsupported_names_before_fit() -> None:
    bars = (_bar(0, 0, 0, 0),)
    with pytest.raises(e.UnboundSetting) as caught:
        _learned(bars, adjacency_rule=c.UNBOUND)
    assert caught.value.settings == ("vocabulary.adjacency_rule",)
    with pytest.raises(e.UnsupportedSetting):
        _learned(bars, adjacency_rule="unordered_within_bar")  # TEST-ONLY unregistered
