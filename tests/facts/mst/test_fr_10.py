"""UNIT tests for FR-10 deterministic segmentation and bar-to-token-span alignment.

Source-free: integer atom sequences over neutral UNIT vocabularies; the expected
segmentations are derived by hand from each registered rule. All settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
from typing import cast

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer.framing import encode

from .unit_builders.fr_22 import (
    BODY,
    IG,
    MOM,
    Learned,
    S,
    a,
    artifact,
    bar,
    context,
    session_bars,
)

TOD1 = c.TIME_OF_DAY_BASE + 1
LONGEST = c.SegmentationRule.LONGEST_MATCH
REPLAY = c.SegmentationRule.RANK_ORDERED_MERGE_REPLAY
LATER = bar(context(35), a(IG, 1), a(BODY, 0), a(MOM, 1))  # UNIT


def _state_tokens(rule: c.SegmentationRule, learned: Learned) -> list[int]:
    (sequence,) = encode((LATER,), artifact(rule=rule, learned=learned))
    (span,) = sequence.bars
    return list(sequence.token_ids[span.start + 1 : span.end - 1])


def test_rules_differ_when_rank_order_and_length_disagree() -> None:
    learned = [((a(IG, 1), a(BODY, 0)), 2), ((a(BODY, 0), a(MOM, 1)), 1)]  # 520, 521
    assert _state_tokens(REPLAY, learned) == [513, 521]  # lower rank merges first
    assert _state_tokens(LONGEST, learned) == [520, 519]  # longest match from the left


def test_replay_applies_each_merge_once_in_rank_order() -> None:
    # The three-atom entry ranks before the pair it would extend, so replay never reaches it.
    learned = [((a(IG, 1), a(BODY, 0), a(MOM, 1)), 1), ((a(BODY, 0), a(MOM, 1)), 2)]  # 520, 521
    assert _state_tokens(REPLAY, learned) == [513, 521]
    assert _state_tokens(LONGEST, learned) == [520]


def test_replay_breaks_equal_ranks_by_token_id() -> None:
    learned = [((a(BODY, 0), a(MOM, 1)), 1), ((a(IG, 1), a(BODY, 0)), 1)]  # equal rank: id breaks
    assert _state_tokens(REPLAY, learned) == [513, 520]


def test_same_artifact_and_input_give_identical_tokens_and_spans() -> None:
    learned = [((a(BODY, 0), a(MOM, 1)), 1)]
    for rule in (LONGEST, REPLAY):
        art = artifact(rule=rule, learned=learned)
        first = encode(session_bars(), art)
        assert encode(session_bars(), art) == first
        assert encode(session_bars(), dataclasses.replace(art)) == first


def test_spans_are_contiguous_half_open_offsets_covering_controls_state_and_end() -> None:
    (sequence,) = encode(session_bars(), artifact())
    assert [(s.start, s.end, s.tier) for s in sequence.bars] == [
        (4, 10, c.Tier.ATOM),
        (10, 16, c.Tier.ATOM),
        (16, 23, c.Tier.ATOM),
    ]
    assert [s.bar_start for s in sequence.bars] == [b.context.bar_start for b in session_bars()]
    for span in sequence.bars:
        tokens = sequence.token_ids[span.start : span.end]
        assert c.TIME_OF_DAY_BASE <= tokens[0] < c.RESERVED_TOKEN_COUNT
        assert tokens[-1] == S.END_OF_BAR
    assert sequence.bars[-1].end == len(sequence.token_ids) - 1  # only SEQ_END follows


def test_spans_report_each_bar_tier() -> None:
    learned = [((a(BODY, 0), a(MOM, 1)), 1), ((a(IG, 0), a(BODY, 2), a(MOM, 0)), 2)]
    (sequence,) = encode(session_bars(), artifact(learned=learned))
    assert [s.tier for s in sequence.bars] == [
        c.Tier.ATOM,
        c.Tier.PARTIAL_STATE,
        c.Tier.WHOLE_STATE,
    ]


def test_encode_refuses_a_session_clock_that_runs_backwards() -> None:
    first = bar(context(60), a(IG, 1), a(BODY, 0), a(MOM, 1))
    later = bar(dataclasses.replace(context(65), session_minute=0), a(IG, 1), a(BODY, 0), a(MOM, 1))
    with pytest.raises(e.SchemaMismatch):  # bar_start advances but time-of-day goes back
        encode((first, later), artifact())


def test_off_origin_session_first_bar_is_refused_before_it_reaches_encode() -> None:
    # A mid-session bar cannot claim SESSION_OPEN or the overnight-gap plan: BarContext refuses
    # it at construction. Off-origin SESSION_OPEN token strings are refused in test_fr_22.
    with pytest.raises(e.SchemaMismatch):
        context(40 * 30, first=True)  # bucket 40


@pytest.mark.parametrize("order", [(1, 0, 2), (1, 1, 2)])
def test_encode_refuses_unordered_or_duplicate_bars(order: tuple[int, int, int]) -> None:
    bars = session_bars()
    with pytest.raises(e.SchemaMismatch):
        encode(tuple(bars[i] for i in order), artifact())


@pytest.mark.parametrize(
    ("rule", "error"),
    [
        (c.UNBOUND, e.UnboundSetting),
        (cast(c.SegmentationRule, "UNIT-UNREGISTERED"), e.UnsupportedSetting),
    ],
)
def test_encode_refuses_unbound_or_unregistered_segmentation_rule(
    rule: c.Bindable[c.SegmentationRule], error: type[Exception]
) -> None:
    with pytest.raises(error):
        encode(session_bars(), artifact(rule=rule))
