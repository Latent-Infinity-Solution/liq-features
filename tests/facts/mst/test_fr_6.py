"""UNIT tests for the FR-6 reserved-token emission schedule (with RI-12 and FR-20 framing).

Source-free: bars are integer atom sequences over neutral UNIT alphabets; expected token
strings are derived by hand from the FR-6 schedule. All settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer.framing import encode

from .unit_builders.fr_22 import (
    BODY,
    IG,
    MOM,
    OG,
    SESSION_TOKENS,
    S,
    a,
    artifact,
    bar,
    context,
    session_bars,
)


def test_session_sequence_follows_the_declared_header_and_control_schedule() -> None:
    (sequence,) = encode(session_bars(), artifact())
    assert list(sequence.token_ids) == SESSION_TOKENS
    assert (sequence.symbol, sequence.session_date, sequence.tokenizer_id) == (
        "UNIT",
        date(2000, 1, 3),
        "UNIT-TOKENIZER",
    )


def test_header_end_and_per_bar_controls_each_appear_exactly_as_scheduled() -> None:
    (sequence,) = encode(session_bars(), artifact())
    tokens = list(sequence.token_ids)
    for once in (S.SEQ_START, S.ASSET_US_EQUITY, S.TIMEFRAME_5M, S.SEQ_END):
        assert tokens.count(once) == 1
    assert tokens[0] == S.SEQ_START and tokens[-1] == S.SEQ_END
    assert tokens.count(S.END_OF_BAR) == 3
    time_of_day = [t for t in tokens if c.TIME_OF_DAY_BASE <= t < c.RESERVED_TOKEN_COUNT]
    assert time_of_day == [c.TIME_OF_DAY_BASE + 0, c.TIME_OF_DAY_BASE + 1, c.TIME_OF_DAY_BASE + 2]
    for never in (S.PAD, S.OVERNIGHT_GAP_RETIRED, S.SYMBOL_IDENTITY, S.ESC, S.REGIME_CHANGE):
        assert never not in tokens


def test_day_of_week_comes_from_the_session_date() -> None:
    sunday = date(2000, 1, 9)  # UNIT neutral
    bars = (bar(context(0, day=sunday), a(IG, 0), a(BODY, 0), a(MOM, 0)),)
    (sequence,) = encode(bars, artifact())
    assert sequence.token_ids[3] == c.DAY_OF_WEEK_BASE + 6


def test_time_of_day_bucket_uses_the_bound_granularity() -> None:
    bars = tuple(
        bar(context(minute), a(IG, 0), a(BODY, 0), a(MOM, 0)) for minute in (0, 25, 30, 115)
    )
    (sequence,) = encode(bars, artifact(bucket=5))
    starts = [sequence.token_ids[span.start] - c.TIME_OF_DAY_BASE for span in sequence.bars]
    assert starts == [0, 5, 6, 23]
    (sequence,) = encode(bars, artifact())  # BUCKET=30
    starts = [sequence.token_ids[span.start] - c.TIME_OF_DAY_BASE for span in sequence.bars]
    assert starts == [0, 0, 1, 3]


def test_regime_change_is_a_control_only_under_control_token_placement() -> None:
    (sequence,) = encode(session_bars(), artifact(placement=c.RegimePlacement.CONTROL_TOKEN))
    last = sequence.token_ids[sequence.bars[2].start : sequence.bars[2].end]
    assert list(last) == [
        c.TIME_OF_DAY_BASE + 2,
        S.SESSION_CLOSE,
        S.EARLY_CLOSE,
        S.REGIME_CHANGE,
        512,
        517,
        518,
        S.END_OF_BAR,
    ]
    assert list(sequence.token_ids).count(S.REGIME_CHANGE) == 1


def test_resume_and_session_close_without_early_close() -> None:
    bars = (
        bar(context(5), a(IG, 0), a(BODY, 0), a(MOM, 0), halt=c.HaltTransition.RESUME),
        bar(context(10, last=True), a(IG, 1), a(BODY, 1), a(MOM, 1)),
    )
    (sequence,) = encode(bars, artifact())
    assert list(sequence.token_ids[4:]) == [
        *[c.TIME_OF_DAY_BASE, S.RESUME, 512, 515, 518, S.END_OF_BAR],
        *[c.TIME_OF_DAY_BASE, S.SESSION_CLOSE, 513, 516, 519, S.END_OF_BAR],
        S.SEQ_END,
    ]


def test_early_close_flag_is_marked_only_on_the_session_close_bar() -> None:
    bars = (
        bar(context(5, early=True), a(IG, 0), a(BODY, 0), a(MOM, 0)),
        bar(context(10, last=True, early=True), a(IG, 1), a(BODY, 1), a(MOM, 1)),
    )
    (sequence,) = encode(bars, artifact())
    tokens = list(sequence.token_ids)
    assert tokens.count(S.EARLY_CLOSE) == 1
    assert tokens.index(S.EARLY_CLOSE) == tokens.index(S.SESSION_CLOSE) + 1


def test_one_sequence_per_symbol_session_with_identity_only_in_metadata() -> None:
    first = session_bars(symbol="UNIT-A")
    second = session_bars(symbol="UNIT-B")
    next_day = tuple(
        dataclasses.replace(
            item,
            context=dataclasses.replace(
                item.context,
                session_date=date(2000, 1, 4),
                bar_start=item.context.bar_start + timedelta(days=1),
                bar_end=item.context.bar_end + timedelta(days=1),
                available_at=item.context.available_at + timedelta(days=1),
            ),
        )
        for item in first
    )
    sequences = encode((*first, *second, *next_day), artifact())
    assert [(s.symbol, s.session_date) for s in sequences] == [
        ("UNIT-A", date(2000, 1, 3)),
        ("UNIT-B", date(2000, 1, 3)),
        ("UNIT-A", date(2000, 1, 4)),
    ]
    assert sequences[0].token_ids == sequences[1].token_ids  # no symbol token (RI-12)
    assert sequences[2].token_ids[3] == c.DAY_OF_WEEK_BASE + 1


def test_tokens_come_only_from_the_reserved_layout_and_artifact_vocabulary() -> None:
    art = artifact()
    allowed = {int(t) for t in S} | set(range(c.ESCAPE_DIGIT_BASE, c.RESERVED_TOKEN_COUNT))
    allowed |= {entry.token_id for entry in art.vocabulary.entries}
    bars = (bar(context(5, symbol="UNIT-X"), c.EscapedValue(IG, 31415), a(BODY, 2), a(MOM, 1)),)
    for sequence in encode((*session_bars(), *bars), art):
        assert set(sequence.token_ids) <= allowed
        # FR-20: only token IDs and offsets are emitted; the escape carries an integer code.
        assert {f.name for f in dataclasses.fields(sequence)} == {
            "symbol",
            "session_date",
            "tokenizer_id",
            "token_ids",
            "bars",
        }


def test_empty_input_encodes_no_sequence() -> None:
    assert encode((), artifact()) == ()


def test_encode_refuses_a_calendar_mismatch_before_work() -> None:
    bars = (*session_bars(), bar(context(70, calendar_id="UNIT-OTHER"), a(IG, 0)))
    with pytest.raises(e.CalendarMismatch):
        encode(bars, artifact())


@pytest.mark.parametrize(
    ("art", "error"),
    [
        (artifact(identity=True), e.UnsupportedSetting),  # no identity value token is registered
        (artifact(identity=c.UNBOUND), e.UnboundSetting),
        (artifact(bucket=c.UNBOUND), e.UnboundSetting),
        (artifact(calendar=c.UNBOUND), e.UnboundSetting),
    ],
)
def test_encode_refuses_unbound_or_unsupported_framing(
    art: c.MstArtifact, error: type[Exception]
) -> None:
    with pytest.raises(error):
        encode(session_bars(), art)


def test_encode_refuses_a_learned_entry_in_the_reserved_range() -> None:
    art = artifact()
    learned = c.VocabularyEntry(
        S.END_OF_BAR, (a(BODY, 0), a(MOM, 1)), c.Tier.PARTIAL_STATE, 1, 1, None
    )
    vocab = dataclasses.replace(art.vocabulary, entries=(learned, *art.vocabulary.entries))
    with pytest.raises(e.ArtifactIncompatible):
        encode(session_bars(), dataclasses.replace(art, vocabulary=vocab))


def _shifted(ctx: c.BarContext, minutes: int) -> c.BarContext:
    """The same UNIT context with its UTC clock moved by ``minutes``."""
    step = timedelta(minutes=minutes)
    return dataclasses.replace(
        ctx,
        bar_start=ctx.bar_start + step,
        bar_end=ctx.bar_end + step,
        available_at=ctx.available_at + step,
    )


@pytest.mark.parametrize(
    "bars",
    [
        # session-open marker only on the first bar of its sequence: the session-first bar sits
        # at minute 0 (BarContext requires it) behind an earlier-starting bar of the session
        (
            bar(_shifted(context(0), -5), a(IG, 0), a(BODY, 0), a(MOM, 0)),
            bar(context(0, first=True), a(OG, 0), a(BODY, 0), a(MOM, 0)),
        ),
        # nothing follows the session-close bar
        (
            bar(context(0, last=True), a(IG, 0), a(BODY, 0), a(MOM, 0)),
            bar(context(5), a(IG, 0), a(BODY, 0), a(MOM, 0)),
        ),
        # session minute beyond the time-of-day capacity
        (bar(context(24 * 60), a(IG, 0), a(BODY, 0), a(MOM, 0)),),
    ],
)
def test_encode_refuses_bars_that_break_the_schedule(bars: tuple[c.BarAtoms, ...]) -> None:
    with pytest.raises(e.SchemaMismatch):
        encode(bars, artifact())
