"""UNIT tests for the FR-22 bar grammar, plus the neutral artifact builders the other
grammar fact tests share.

Source-free: alphabets hold neutral scalars, bars are integer atom sequences, and token
strings are grammar strings. Every setting value is TEST-ONLY. No OHLCV, price, volume or
bar-shaped series appears.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Sequence

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import decode as decode_module
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import framing, grammar
from liq.features.market_state_tokenizer.artifact import (
    declared_calendar_profiles,
    require_compatible,
)
from liq.features.market_state_tokenizer.grammar import GRAMMAR_VERSION

from .unit_builders.fr_22 import (
    ALPHABETS,
    BODY,
    BUCKET,
    CALENDAR,
    ESCAPE_BAR,
    FIRST_BAR,
    HEADER,
    IG,
    LATER_BAR,
    MOM,
    NEUTRAL_SHA,
    OG,
    RULES,
    SESSION_TOKENS,
    S,
    a,
    artifact,
    bar,
    config,
    context,
    session_bars,
)


def binding(cfg: c.MstConfig) -> c.ConfigBinding:
    receipts = c.ExternalReceipts(
        c.config_sha256(cfg), NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA
    )
    return c.ConfigBinding(cfg, receipts)


def verdict(tokens: Sequence[int], art: c.MstArtifact, unit: c.GrammarUnit) -> c.GrammarVerdict:
    return grammar.validate_tokens(tokens, art, unit=unit)


# --- signatures of record -------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (grammar, "build_grammar"),
        (grammar, "validate_tokens"),
        (framing, "encode"),
        (decode_module, "decode"),
    ],
)
def test_entry_points_match_the_contract_signature(module: object, name: str) -> None:
    implementation = getattr(module, name)
    assert inspect.signature(implementation, eval_str=True) == inspect.signature(
        getattr(c, name), eval_str=True
    )


# --- build_grammar -----------------------------------------------------------------------


def test_build_grammar_derives_slot_rules_typed_states_escapability_and_schedule() -> None:
    cfg = config(placement=c.RegimePlacement.CONTROL_TOKEN)
    built = grammar.build_grammar(ALPHABETS, binding(cfg))
    assert built == c.BarGrammar(
        GRAMMAR_VERSION, RULES, BUCKET, False, c.RegimePlacement.CONTROL_TOKEN
    )


def test_build_grammar_matches_alphabets_by_field_not_by_order() -> None:
    cfg = config()
    assert grammar.build_grammar(tuple(reversed(ALPHABETS)), binding(cfg)).field_rules == RULES


def test_build_grammar_refuses_unbound_or_mismatched_settings_before_work() -> None:
    garbage: tuple[c.FieldAlphabet, ...] = ()  # would fail later; refusal must come first
    with pytest.raises(e.UnboundSetting) as caught:
        grammar.build_grammar(garbage, binding(config(bucket=c.UNBOUND)))
    assert caught.value.settings == ("framing.time_bucket_minutes",)
    cfg = config()
    mismatched = c.ConfigBinding(cfg, binding(config(bucket=60)).receipts)
    with pytest.raises(e.ConfigMismatch):
        grammar.build_grammar(garbage, mismatched)
    with pytest.raises(e.UnboundSetting):
        grammar.build_grammar(garbage, c.ConfigBinding(cfg, c.unbound_receipts()))


@pytest.mark.parametrize(
    "cfg",
    [config(identity=True), config(bucket=0)],  # RI-12: no symbol identity token is registered
)
def test_build_grammar_refuses_unsupported_framing(cfg: c.MstConfig) -> None:
    with pytest.raises(e.UnsupportedSetting):
        grammar.build_grammar(ALPHABETS, binding(cfg))


def _replace_alphabet(
    field: c.FieldId, entries: tuple[c.AlphabetEntry, ...]
) -> tuple[c.FieldAlphabet, ...]:
    return tuple(
        dataclasses.replace(alphabet, entries=entries) if alphabet.field_id is field else alphabet
        for alphabet in ALPHABETS
    )


@pytest.mark.parametrize(
    "alphabets",
    [
        ALPHABETS[:3],  # missing a configured field
        (*ALPHABETS, ALPHABETS[0]),  # duplicate field
        (*ALPHABETS, dataclasses.replace(ALPHABETS[0], field_id=c.FieldId.REGIME)),  # extra field
        _replace_alphabet(MOM, (c.PointMassAtom(0, 0.5),)),  # declared WARM_UP has no atom
        _replace_alphabet(BODY, (c.StateAtom(0, c.AtomState.MISSING),)),  # undeclared state
        _replace_alphabet(
            MOM, (c.StateAtom(0, c.AtomState.WARM_UP), c.StateAtom(1, c.AtomState.WARM_UP))
        ),  # duplicate state atom
        _replace_alphabet(BODY, (c.PointMassAtom(1, 0.0),)),  # entries[i].index != i
        _replace_alphabet(OG, ()),  # empty alphabet can never fill its slot
    ],
)
def test_build_grammar_refuses_alphabets_inconsistent_with_the_registry(
    alphabets: tuple[c.FieldAlphabet, ...],
) -> None:
    with pytest.raises(e.SchemaMismatch):
        grammar.build_grammar(alphabets, binding(config()))


# --- validate_tokens: BAR -----------------------------------------------------------------


@pytest.mark.parametrize("tokens", [LATER_BAR, FIRST_BAR, ESCAPE_BAR])
def test_valid_bars_and_every_proper_prefix(tokens: list[int]) -> None:
    art = artifact()
    assert verdict(tokens, art, c.GrammarUnit.BAR) == c.GrammarVerdict(
        c.GrammarStatus.VALID, None, None
    )
    for end in range(len(tokens)):
        result = verdict(tokens[:end], art, c.GrammarUnit.BAR)
        assert result.status is c.GrammarStatus.INCOMPLETE_PREFIX, end
        assert result.reason
        assert result.position is None


TOD1 = c.TIME_OF_DAY_BASE + 1


@pytest.mark.parametrize(
    ("tokens", "position"),
    [
        ([S.END_OF_BAR], 0),  # no time-of-day token
        ([S.PAD], 0),  # padding is never part of a unit
        ([c.TIME_OF_DAY_BASE + 48], 0),  # bucket 48 * 30 min is past the day
        ([c.TIME_OF_DAY_BASE + c.TIME_OF_DAY_CAPACITY], 0),  # beyond the time-of-day block
        ([TOD1, S.SESSION_CLOSE, S.SESSION_OPEN], 2),  # controls out of order
        ([TOD1, S.HALT, S.RESUME], 2),  # halt and resume are exclusive
        ([TOD1, S.HALT, S.HALT], 2),  # repeated control
        ([TOD1, S.EARLY_CLOSE], 1),  # early close only on the session-close bar
        ([TOD1, S.REGIME_CHANGE], 1),  # regime control needs CONTROL_TOKEN placement
        ([c.TIME_OF_DAY_BASE, S.SESSION_OPEN, 513], 2),  # session-first bar has no intraday gap
        ([TOD1, 514], 1),  # later bar has no overnight gap
        ([TOD1, 513, 515, S.END_OF_BAR], 3),  # end of bar before the momentum slot
        ([TOD1, 513, 515, 519, 519], 4),  # slot repeated instead of end of bar
        ([*LATER_BAR, TOD1], 5),  # token after the bar
        ([TOD1, 513, 515, S.ESC], 3),  # momentum has no escape support
        ([TOD1, S.ESC, S.ESC_NEG, 32], 3),  # negative zero
        ([TOD1, S.ESC, 32, 33], 3),  # leading zero
        ([TOD1, S.ESC, S.ESC_END], 2),  # escape without digits
        ([TOD1, S.ESC, S.ESC_NEG, S.ESC_NEG], 3),  # sign twice
        ([TOD1, S.ESC, 33, 515], 3),  # escape not terminated
        ([TOD1, 33], 1),  # digit outside an escape
        ([TOD1, 999], 1),  # unknown token id
        ([TOD1, -1], 1),  # unknown token id
        ([TOD1, S.PAD], 1),
        ([TOD1, S.OVERNIGHT_GAP_RETIRED], 1),  # retained, never valid
        ([TOD1, S.SYMBOL_IDENTITY], 1),  # identity off (RI-12)
        ([TOD1, c.DAY_OF_WEEK_BASE], 1),  # header control inside a bar
        ([TOD1, TOD1], 1),  # second time-of-day token
        ([TOD1, S.SEQ_END], 1),
    ],
)
def test_invalid_bars_report_reason_and_offending_position(
    tokens: list[int], position: int
) -> None:
    result = verdict(tokens, artifact(), c.GrammarUnit.BAR)
    assert result.status is c.GrammarStatus.INVALID
    assert result.reason
    assert result.position == position


def test_control_token_placement_admits_the_regime_change_control() -> None:
    art = artifact(placement=c.RegimePlacement.CONTROL_TOKEN)
    tokens = [TOD1, S.HALT, S.REGIME_CHANGE, 513, 515, 519, S.END_OF_BAR]
    assert verdict(tokens, art, c.GrammarUnit.BAR).status is c.GrammarStatus.VALID


def test_learned_tokens_must_cover_the_next_slots_in_order() -> None:
    art = artifact(learned=[((a(BODY, 0), a(MOM, 1)), 0)])  # token 520
    assert verdict([TOD1, 513, 520, S.END_OF_BAR], art, c.GrammarUnit.BAR).status is (
        c.GrammarStatus.VALID
    )
    misplaced = verdict([TOD1, 520], art, c.GrammarUnit.BAR)
    assert (misplaced.status, misplaced.position) == (c.GrammarStatus.INVALID, 1)
    first_bar = verdict(
        [c.TIME_OF_DAY_BASE, S.SESSION_OPEN, 514, 520, S.END_OF_BAR], art, c.GrammarUnit.BAR
    )
    assert first_bar.status is c.GrammarStatus.VALID


# --- validate_tokens: SEQUENCE -------------------------------------------------------------


def test_valid_sequence_and_every_proper_prefix() -> None:
    art = artifact()
    assert verdict(SESSION_TOKENS, art, c.GrammarUnit.SEQUENCE).status is c.GrammarStatus.VALID
    for end in range(len(SESSION_TOKENS)):
        result = verdict(SESSION_TOKENS[:end], art, c.GrammarUnit.SEQUENCE)
        assert result.status is c.GrammarStatus.INCOMPLETE_PREFIX, end
    whole_sequence_as_bar = verdict(SESSION_TOKENS, art, c.GrammarUnit.BAR)
    assert (whole_sequence_as_bar.status, whole_sequence_as_bar.position) == (
        c.GrammarStatus.INVALID,
        0,
    )


OPEN_BAR = FIRST_BAR
CLOSE_BAR = [c.TIME_OF_DAY_BASE + 2, S.SESSION_CLOSE, 512, 517, 518, S.END_OF_BAR]


@pytest.mark.parametrize(
    ("tokens", "position"),
    [
        ([S.SEQ_END], 0),
        ([S.SEQ_START, S.TIMEFRAME_5M], 1),
        ([S.SEQ_START, S.ASSET_US_EQUITY, S.ASSET_US_EQUITY], 2),
        ([S.SEQ_START, S.ASSET_US_EQUITY, S.TIMEFRAME_5M, c.DAY_OF_WEEK_BASE + 7], 3),
        ([S.SEQ_START, S.ASSET_US_EQUITY, S.TIMEFRAME_5M, S.SYMBOL_IDENTITY], 3),
        ([*HEADER, S.SEQ_END], 4),  # a sequence holds at least one bar
        ([*HEADER, c.TIME_OF_DAY_BASE, 513, 515, 519, S.END_OF_BAR, *OPEN_BAR, S.SEQ_END], 10),
        # ^ session open after the first bar (both bars in bucket 0, so only that rule applies)
        ([*HEADER, *CLOSE_BAR, *LATER_BAR, S.SEQ_END], 10),  # bar after the session-close bar
        ([*HEADER, *LATER_BAR, S.SEQ_END, S.SEQ_END], 10),  # token after the end
        ([*HEADER, *LATER_BAR, S.SEQ_START], 9),
    ],
)
def test_invalid_sequences_report_reason_and_offending_position(
    tokens: list[int], position: int
) -> None:
    result = verdict(tokens, artifact(), c.GrammarUnit.SEQUENCE)
    assert result.status is c.GrammarStatus.INVALID
    assert result.reason
    assert result.position == position


# --- session-clock consistency ---------------------------------------------------------------


def _later(bucket: int) -> list[int]:
    """UNIT non-session-first bar string at ``bucket``."""
    return [c.TIME_OF_DAY_BASE + bucket, 513, 515, 519, S.END_OF_BAR]


@pytest.mark.parametrize("bucket", [1, 40])
def test_session_open_only_at_the_session_origin_bucket(bucket: int) -> None:
    # A mid-session SESSION_OPEN would give the bar the overnight-gap slot plan.
    opening = [c.TIME_OF_DAY_BASE + bucket, S.SESSION_OPEN, 514, 516, 518, S.END_OF_BAR]
    art = artifact()
    as_bar = verdict(opening, art, c.GrammarUnit.BAR)
    assert (as_bar.status, as_bar.position) == (c.GrammarStatus.INVALID, 1)
    as_sequence = verdict([*HEADER, *opening, S.SEQ_END], art, c.GrammarUnit.SEQUENCE)
    assert (as_sequence.status, as_sequence.position) == (c.GrammarStatus.INVALID, 5)


def test_time_of_day_never_decreases_across_a_sequence() -> None:
    tokens = [*HEADER, *_later(2), *_later(1), S.SEQ_END]
    result = verdict(tokens, artifact(), c.GrammarUnit.SEQUENCE)
    assert (result.status, result.position) == (c.GrammarStatus.INVALID, 9)
    prefix = verdict(tokens[:10], artifact(), c.GrammarUnit.SEQUENCE)  # never "incomplete"
    assert (prefix.status, prefix.position) == (c.GrammarStatus.INVALID, 9)


@pytest.mark.parametrize(("minutes", "fits"), [(5, 1), (7, 2), (10, 2), (30, 6)])
def test_no_more_bars_share_a_bucket_than_fit_in_it(minutes: int, fits: int) -> None:
    art = artifact(bucket=minutes)  # TEST-ONLY granularities; five-minute bars fit ceil(m/5)
    full = [*HEADER, *(_later(1) * fits)]
    unit = c.GrammarUnit.SEQUENCE
    assert verdict([*full, S.SEQ_END], art, unit).status is c.GrammarStatus.VALID
    assert verdict([*full, *_later(2), S.SEQ_END], art, unit).status is c.GrammarStatus.VALID
    over = verdict([*full, *_later(1), S.SEQ_END], art, unit)
    assert (over.status, over.position) == (c.GrammarStatus.INVALID, len(full))


# --- artifact identity and settings ---------------------------------------------------------


@pytest.mark.parametrize(
    "replace",
    [
        {"time_bucket_minutes": 60},
        {"regime_placement": c.RegimePlacement.CONTROL_TOKEN},
        {"version": "mst-bar-grammar/0"},
        {"field_rules": RULES[::-1]},
    ],
)
def test_artifact_grammar_must_match_its_configuration(replace: dict[str, object]) -> None:
    art = artifact()
    art = dataclasses.replace(art, grammar=dataclasses.replace(art.grammar, **replace))  # type: ignore[arg-type]
    with pytest.raises(e.ArtifactIncompatible):
        verdict(LATER_BAR, art, c.GrammarUnit.BAR)


def _with_entries(art: c.MstArtifact, entries: tuple[c.VocabularyEntry, ...]) -> c.MstArtifact:
    return dataclasses.replace(art, vocabulary=dataclasses.replace(art.vocabulary, entries=entries))


def test_artifact_vocabulary_must_keep_specials_reserved_and_atoms_complete() -> None:
    art = artifact()
    entries = art.vocabulary.entries
    learned = c.VocabularyEntry(520, (a(BODY, 0), a(MOM, 1)), c.Tier.PARTIAL_STATE, 1, 0, None)
    broken = [
        (*entries, dataclasses.replace(learned, token_id=S.END_OF_BAR)),  # special never learned
        (*entries, dataclasses.replace(learned, token_id=c.TIME_OF_DAY_BASE)),  # reserved range
        (*entries, dataclasses.replace(learned, token_id=512)),  # duplicate token id
        (*entries, dataclasses.replace(learned, atoms=(a(BODY, 0),))),  # duplicate atoms
        (*entries, dataclasses.replace(learned, atoms=())),  # empty entry
        (*entries, dataclasses.replace(learned, atoms=(a(BODY, 0), a(MOM, 2)))),  # no such atom
        (*entries, dataclasses.replace(learned, atoms=(a(BODY, 0), a(c.FieldId.REGIME, 0)))),
        entries[1:],  # atom IG0 not retained
    ]
    for vocab_entries in broken:
        with pytest.raises(e.ArtifactIncompatible):
            verdict(LATER_BAR, _with_entries(art, vocab_entries), c.GrammarUnit.BAR)


@pytest.mark.parametrize(
    ("art", "error"),
    [
        (artifact(bucket=c.UNBOUND), e.UnboundSetting),
        (artifact(rule=c.UNBOUND), e.UnboundSetting),
        (artifact(calendar=c.UNBOUND), e.UnboundSetting),
    ],
)
def test_validation_refuses_unbound_artifact_settings(
    art: c.MstArtifact, error: type[Exception]
) -> None:
    with pytest.raises(error):
        verdict(LATER_BAR, art, c.GrammarUnit.BAR)


UNDECLARED_REGULAR = c.CalendarProfile(  # UNIT: an undeclared regular-session 5-minute profile
    "UNIT-CAL", c.CalendarKind.REGULAR_SESSION, "UTC", 5, "UNIT", frozenset(), False, 385
)
CANDIDATE_PROFILES = (
    *declared_calendar_profiles(),
    UNDECLARED_REGULAR,
    dataclasses.replace(CALENDAR, metadata_only=True),
    dataclasses.replace(CALENDAR, kind=c.CalendarKind.TWENTY_FOUR_SEVEN),
    dataclasses.replace(CALENDAR, bar_minutes=1),
)


def _refusal(call: Callable[[], object]) -> type[Exception] | None:
    try:
        call()
    except e.MarketStateCodecError as error:
        return type(error)
    return None


@pytest.mark.parametrize("profile", CANDIDATE_PROFILES, ids=lambda p: p.profile_id)
def test_codec_refuses_exactly_the_profiles_artifact_refuses(profile: c.CalendarProfile) -> None:
    art = artifact(calendar=profile)
    item = bar(context(35, calendar_id=profile.profile_id), a(IG, 1), a(BODY, 0), a(MOM, 1))
    expected = _refusal(
        lambda: require_compatible(art, calendar=profile, config_sha256=c.config_sha256(art.config))
    )
    assert _refusal(lambda: verdict(LATER_BAR, art, c.GrammarUnit.BAR)) is expected
    assert _refusal(lambda: framing.encode((item,), art)) is expected
    assert _refusal(lambda: decode_module.decode(LATER_BAR, art, source=None)) is expected
    if expected is None:  # every encodable declared profile has registered header tokens
        assert verdict(LATER_BAR, art, c.GrammarUnit.BAR).status is c.GrammarStatus.VALID


def test_validation_refuses_unbound_resource_limits() -> None:
    art = artifact()
    unbound = c.ResourceLimits(c.UNBOUND, c.UNBOUND, c.UNBOUND, c.UNBOUND)
    art = dataclasses.replace(art, config=dataclasses.replace(art.config, resource_limits=unbound))
    with pytest.raises(e.UnboundSetting) as caught:
        verdict(LATER_BAR, art, c.GrammarUnit.BAR)
    assert caught.value.settings[0] == "resource_limits.max_wall_seconds"


def test_encoder_output_is_valid_under_the_grammar() -> None:
    art = artifact(learned=[((a(BODY, 0), a(MOM, 1)), 0)])
    for sequence in framing.encode(session_bars(), art):
        assert verdict(sequence.token_ids, art, c.GrammarUnit.SEQUENCE).status is (
            c.GrammarStatus.VALID
        )
        for span in sequence.bars:
            tokens = sequence.token_ids[span.start : span.end]
            assert verdict(tokens, art, c.GrammarUnit.BAR).status is c.GrammarStatus.VALID


# --- session-minute domain -----------------------------------------------------------------


def _bounded(bound: int | None) -> c.CalendarProfile:
    """A UNIT regular-session profile whose session-minute domain ends at ``bound``."""
    return dataclasses.replace(CALENDAR, profile_id="UNIT-BOUNDED", max_session_minute=bound)


def _refuses_the_domain(call: Callable[[], object], profile_id: str) -> None:
    with pytest.raises(e.MarketStateCodecError) as caught:
        call()
    assert type(caught.value) is e.UnsupportedSetting
    assert "framing.time_bucket_minutes" in str(caught.value)
    assert profile_id in str(caught.value)


@pytest.mark.parametrize("entry_point", ["build_grammar", "validate_tokens"])
def test_one_minute_buckets_cannot_index_the_us_equity_session(entry_point: str) -> None:
    # TEST-ONLY b = 1: the last regular bar, at minute 385, would need bucket 385 >= 288.
    calls = {
        "build_grammar": lambda: grammar.build_grammar(ALPHABETS, binding(config(bucket=1))),
        "validate_tokens": lambda: verdict(LATER_BAR, artifact(bucket=1), c.GrammarUnit.BAR),
    }
    _refuses_the_domain(calls[entry_point], CALENDAR.profile_id)


def test_a_bucket_that_reaches_the_time_of_day_capacity_is_refused() -> None:
    profile = _bounded(c.TIME_OF_DAY_CAPACITY * BUCKET)  # UNIT: max // b == 288
    cfg = config(calendar=profile)
    _refuses_the_domain(lambda: grammar.build_grammar(ALPHABETS, binding(cfg)), profile.profile_id)


def test_a_bucket_one_below_the_time_of_day_capacity_is_accepted() -> None:
    profile = _bounded(c.TIME_OF_DAY_CAPACITY * BUCKET - 1)  # UNIT: max // b == 287
    built = grammar.build_grammar(ALPHABETS, binding(config(calendar=profile)))
    assert built.time_bucket_minutes == BUCKET


def test_a_calendar_without_a_session_minute_bound_is_refused() -> None:
    profile = _bounded(None)
    cfg = config(calendar=profile)
    _refuses_the_domain(lambda: grammar.build_grammar(ALPHABETS, binding(cfg)), profile.profile_id)


def test_two_minute_buckets_fit_the_us_equity_session() -> None:
    # TEST-ONLY b = 2: 385 // 2 == 192 fits.
    assert grammar.build_grammar(ALPHABETS, binding(config(bucket=2))).time_bucket_minutes == 2
    result = verdict(LATER_BAR, artifact(bucket=2), c.GrammarUnit.BAR)
    assert result.status is c.GrammarStatus.VALID


def test_build_grammar_refuses_an_unbound_calendar_before_work() -> None:
    cfg = config(calendar=c.UNBOUND, bucket=0)  # bucket 0 would refuse later; UNBOUND is first
    with pytest.raises(e.MarketStateCodecError) as caught:
        grammar.build_grammar(ALPHABETS, binding(cfg))
    assert isinstance(caught.value, e.UnboundSetting)
    assert caught.value.settings == ("calendar",)
