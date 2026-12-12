"""UNIT tests for FR-9 three-tier encoding without unknown tokens.

Source-free: bars are integer atom/escape-code sequences over neutral UNIT alphabets and
vocabularies; expected tokens and tiers are derived by hand. All settings are TEST-ONLY.
"""

from __future__ import annotations

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer.decode import decode
from liq.features.market_state_tokenizer.framing import encode

from .unit_builders.fr_22 import BODY, IG, MOM, OG, S, a, artifact, bar, context, session_bars

TOD1 = c.TIME_OF_DAY_BASE + 1
RULES = (c.SegmentationRule.LONGEST_MATCH, c.SegmentationRule.RANK_ORDERED_MERGE_REPLAY)


def _bar_tokens(art: c.MstArtifact, item: c.BarAtoms) -> tuple[list[int], c.Tier]:
    (sequence,) = encode((item,), art)
    (span,) = sequence.bars
    return list(sequence.token_ids[span.start : span.end]), span.tier


LATER = bar(context(35), a(IG, 1), a(BODY, 0), a(MOM, 1))  # UNIT


@pytest.mark.parametrize("rule", RULES)
def test_atom_tier_when_no_learned_entry_applies(rule: c.SegmentationRule) -> None:
    assert _bar_tokens(artifact(rule=rule), LATER) == (
        [TOD1, 513, 515, 519, S.END_OF_BAR],
        c.Tier.ATOM,
    )


@pytest.mark.parametrize("rule", RULES)
def test_partial_state_tier_uses_a_multi_atom_piece(rule: c.SegmentationRule) -> None:
    art = artifact(rule=rule, learned=[((a(BODY, 0), a(MOM, 1)), 1)])  # token 520
    assert _bar_tokens(art, LATER) == ([TOD1, 513, 520, S.END_OF_BAR], c.Tier.PARTIAL_STATE)


@pytest.mark.parametrize("rule", RULES)
def test_whole_state_tier_when_one_learned_token_covers_every_slot(
    rule: c.SegmentationRule,
) -> None:
    learned = [((a(IG, 1), a(BODY, 0)), 1), ((a(IG, 1), a(BODY, 0), a(MOM, 1)), 2)]  # 520, 521
    art = artifact(rule=rule, learned=learned)
    assert _bar_tokens(art, LATER) == ([TOD1, 521, S.END_OF_BAR], c.Tier.WHOLE_STATE)


def test_escape_fallback_with_sign_digits_and_termination() -> None:
    item = bar(context(35), c.EscapedValue(IG, -12), a(BODY, 1), a(MOM, 0))
    assert _bar_tokens(artifact(), item) == (
        [TOD1, S.ESC, S.ESC_NEG, 33, 34, S.ESC_END, 516, 518, S.END_OF_BAR],
        c.Tier.ATOM,
    )


@pytest.mark.parametrize(
    ("code", "digits"),
    [(0, [32]), (7, [39]), (105, [33, 32, 37]), (-9, [S.ESC_NEG, 41])],
)
def test_escape_digits_are_base_ten_most_significant_first(code: int, digits: list[int]) -> None:
    item = bar(context(35), a(IG, 0), c.EscapedValue(BODY, code), a(MOM, 0))
    tokens, _ = _bar_tokens(artifact(), item)
    assert tokens == [TOD1, 512, S.ESC, *digits, S.ESC_END, 518, S.END_OF_BAR]


@pytest.mark.parametrize("rule", RULES)
def test_escapes_never_merge_with_state_pieces(rule: c.SegmentationRule) -> None:
    learned = [((a(IG, 1), a(BODY, 0)), 1), ((a(BODY, 0), a(MOM, 1)), 2)]  # 520, 521
    art = artifact(rule=rule, learned=learned)
    item = bar(context(35), a(IG, 1), c.EscapedValue(BODY, 3), a(MOM, 1))
    assert _bar_tokens(art, item) == (
        [TOD1, 513, S.ESC, 35, S.ESC_END, 519, S.END_OF_BAR],
        c.Tier.ATOM,
    )
    item = bar(context(35), c.EscapedValue(IG, 3), a(BODY, 0), a(MOM, 1))
    assert _bar_tokens(art, item) == (
        [TOD1, S.ESC, 35, S.ESC_END, 521, S.END_OF_BAR],
        c.Tier.PARTIAL_STATE,
    )


def test_typed_states_encode_as_their_own_atoms() -> None:
    tokens, tier = _bar_tokens(artifact(), bar(context(35), a(IG, 0), a(BODY, 1), a(MOM, 1)))
    assert tokens[-2] == 519  # MOM StateAtom(WARM_UP), never an escape
    assert tier is c.Tier.ATOM


def test_no_unknown_token_and_every_span_decodes_to_its_atom_set() -> None:
    art = artifact(learned=[((a(BODY, 0), a(MOM, 1)), 1)])
    bars = (
        *session_bars(),
        bar(context(5, symbol="UNIT-X"), c.EscapedValue(IG, 99), a(BODY, 0), a(MOM, 1)),
    )
    vocabulary_ids = {entry.token_id for entry in art.vocabulary.entries}
    for sequence in encode(bars, art):
        assert all(t < c.RESERVED_TOKEN_COUNT or t in vocabulary_ids for t in sequence.token_ids)
        for span, item in zip(
            sequence.bars, (b for b in bars if b.context.symbol == sequence.symbol), strict=True
        ):
            (decoded,) = decode(sequence.token_ids[span.start : span.end], art, source=None)
            expected = [
                (slot.field_id, slot.index) if isinstance(slot, c.Atom) else (slot.field_id, "esc")
                for slot in item.slots
            ]
            observed = [(value.field_id, _atom_index(art, value)) for value in decoded.values]
            assert observed == expected
            assert decoded.tier is span.tier


def _atom_index(art: c.MstArtifact, value: c.DecodedValue) -> int | str:
    """Recover which alphabet entry a decoded value denotes (UNIT oracle over neutral bins)."""
    if value.kind is c.AtomKind.ESCAPE:
        return "esc"
    (alphabet,) = (x for x in art.alphabets if x.field_id is value.field_id)
    for entry in alphabet.entries:
        if isinstance(entry, c.StateAtom) and value.state is entry.state:
            return entry.index
        point = isinstance(entry, c.PointMassAtom) and value.kind is c.AtomKind.POINT_MASS
        if point and value.representative == entry.value:
            return entry.index
        ordinary = isinstance(entry, c.OrdinaryBin) and value.kind is c.AtomKind.ORDINARY
        if ordinary and (value.lower, value.upper) == (entry.lower, entry.upper):
            return entry.index
    raise AssertionError(value)


@pytest.mark.parametrize(
    "item",
    [
        bar(context(35), a(BODY, 0), a(IG, 1), a(MOM, 1)),  # slots out of order
        bar(context(35), a(IG, 1), a(BODY, 0)),  # momentum slot missing
        bar(context(35), a(OG, 0), a(BODY, 0), a(MOM, 1)),  # overnight gap on a later bar
        bar(context(0, first=True), a(IG, 0), a(BODY, 0), a(MOM, 1)),  # intraday gap at open
        bar(context(35), a(IG, 1), a(BODY, 0), a(MOM, 1), a(MOM, 1)),  # repeated slot
        bar(context(35), a(IG, 2), a(BODY, 0), a(MOM, 1)),  # atom not in the alphabet
        bar(context(35), a(IG, 1), a(BODY, 0), c.EscapedValue(MOM, 1)),  # no escape support
        bar(context(35), a(IG, 1), c.EscapedValue(IG, 1), a(MOM, 1)),  # escape for wrong field
    ],
)
@pytest.mark.parametrize("rule", RULES)
def test_encode_refuses_bars_whose_slots_break_the_grammar(
    item: c.BarAtoms, rule: c.SegmentationRule
) -> None:
    with pytest.raises(e.SchemaMismatch):
        encode((item,), artifact(rule=rule))
