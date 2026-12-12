"""Sequence framing and deterministic bar segmentation (FR-6/FR-9/FR-10).

One sequence per (symbol, session date) in first-appearance order; the symbol is metadata
only (RI-12). Within a bar, escaped slots split the atoms into runs and each run is segmented
by the bound rule:

* ``LONGEST_MATCH``: from the left, the longest vocabulary entry matching the next atoms.
* ``RANK_ORDERED_MERGE_REPLAY``: from single atoms, repeatedly merge the adjacent pair whose
  joined atoms are the lowest-(rank, token) entry not ranked below the last merge applied,
  leftmost first; this replays each merge once, in rank order, left to right.

Every encoding is re-parsed with the bar grammar, which also yields each bar's span and tier.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from itertools import pairwise

from .contracts import (
    DAY_OF_WEEK_BASE,
    ESCAPE_DIGIT_BASE,
    TIME_OF_DAY_BASE,
    Atom,
    BarAtoms,
    BarSpan,
    EncodedSequence,
    EscapedValue,
    GrammarStatus,
    GrammarUnit,
    HaltTransition,
    MstArtifact,
    RegimePlacement,
    SegmentationRule,
    SpecialToken,
    require_bound,
)
from .errors import CalendarMismatch, SchemaMismatch, UnsupportedSetting
from .grammar import CodecTables, parse, prepare


def encode(bars: Sequence[BarAtoms], artifact: MstArtifact) -> tuple[EncodedSequence, ...]:
    """Frame and segment bars deterministically with spans and tiers (FR-6/FR-9/FR-10).

    Refuses bars whose calendar_id differs from the artifact calendar (CalendarMismatch).
    """
    tables = prepare(artifact)
    rule = require_bound(artifact.config.framing.segmentation_rule, "framing.segmentation_rule")
    longest = rule == SegmentationRule.LONGEST_MATCH
    if not longest and rule != SegmentationRule.RANK_ORDERED_MERGE_REPLAY:
        raise UnsupportedSetting(f"framing.segmentation_rule={rule}")
    calendar_id = require_bound(artifact.config.calendar, "calendar").profile_id
    groups: dict[tuple[str, date], list[BarAtoms]] = {}
    for bar in bars:
        if bar.context.calendar_id != calendar_id:
            raise CalendarMismatch(f"bar calendar {bar.context.calendar_id} is not {calendar_id}")
        groups.setdefault((bar.context.symbol, bar.context.session_date), []).append(bar)
    return tuple(
        _encode_sequence(symbol, day, group, tables, artifact.tokenizer_id, longest)
        for (symbol, day), group in groups.items()
    )


def _encode_sequence(
    symbol: str,
    day: date,
    group: list[BarAtoms],
    tables: CodecTables,
    tokenizer_id: str,
    longest: bool,
) -> EncodedSequence:
    for earlier, later in pairwise(group):
        if not earlier.context.bar_start < later.context.bar_start:
            raise SchemaMismatch(f"{symbol} {day}: bars must be unique and in time order")
    tokens: list[int] = [*tables.header, DAY_OF_WEEK_BASE + day.weekday()]
    for bar in group:
        tokens.extend(_bar_tokens(bar, tables, longest))
    tokens.append(SpecialToken.SEQ_END)
    parsed, verdict = parse(tokens, tables, GrammarUnit.SEQUENCE)
    if verdict.status is not GrammarStatus.VALID:
        raise SchemaMismatch(f"{symbol} {day}: bars break the bar grammar: {verdict.reason}")
    spans = tuple(
        BarSpan(bar.context.bar_start, item.start, item.end, item.tier)
        for bar, item in zip(group, parsed, strict=True)
    )
    return EncodedSequence(symbol, day, tokenizer_id, tuple(map(int, tokens)), spans)


def _bar_tokens(bar: BarAtoms, tables: CodecTables, longest: bool) -> list[int]:
    context = bar.context
    plan = tables.plan(context.session_first)
    if tuple(slot.field_id for slot in bar.slots) != tuple(rule.field_id for rule in plan):
        raise SchemaMismatch(f"bar {context.bar_start.isoformat()} does not fill its slot plan")
    controls = (
        (SpecialToken.SESSION_OPEN, context.session_first),
        (SpecialToken.SESSION_CLOSE, context.session_last),
        (SpecialToken.EARLY_CLOSE, context.session_last and context.early_close),
        (SpecialToken.HALT, bar.halt_transition == HaltTransition.HALT),
        (SpecialToken.RESUME, bar.halt_transition == HaltTransition.RESUME),
        (
            SpecialToken.REGIME_CHANGE,
            bar.regime_change and tables.placement == RegimePlacement.CONTROL_TOKEN,
        ),
    )
    tokens = [TIME_OF_DAY_BASE + context.session_minute // tables.time_bucket_minutes]
    tokens += [token for token, applies in controls if applies]
    run: list[Atom] = []
    for slot in bar.slots:
        if isinstance(slot, EscapedValue):
            tokens += _segment(run, tables, longest) + _escape(slot.code)
            run = []
        else:
            run.append(slot)
    return [*tokens, *_segment(run, tables, longest), SpecialToken.END_OF_BAR]


def _escape(code: int) -> list[int]:
    sign = [SpecialToken.ESC_NEG] if code < 0 else []
    digits = [ESCAPE_DIGIT_BASE + int(d) for d in str(abs(code))]
    return [SpecialToken.ESC, *sign, *digits, SpecialToken.ESC_END]


def _segment(run: list[Atom], tables: CodecTables, longest: bool) -> list[int]:
    for atom in run:
        if (atom,) not in tables.by_atoms:
            raise SchemaMismatch(f"{atom.field_id}[{atom.index}] is not in the artifact alphabet")
    pieces = _longest_match(run, tables) if longest else _merge_replay(run, tables)
    return [tables.by_atoms[piece] for piece in pieces]


def _longest_match(run: list[Atom], tables: CodecTables) -> list[tuple[Atom, ...]]:
    pieces: list[tuple[Atom, ...]] = []
    start = 0
    while start < len(run):
        end = next(
            end for end in range(len(run), start, -1) if tuple(run[start:end]) in tables.by_atoms
        )
        pieces.append(tuple(run[start:end]))
        start = end
    return pieces


def _merge_replay(run: list[Atom], tables: CodecTables) -> list[tuple[Atom, ...]]:
    pieces: list[tuple[Atom, ...]] = [(atom,) for atom in run]
    last: tuple[int, int] | None = None
    while True:
        candidates = [
            (key, i)
            for i in range(len(pieces) - 1)
            if (key := tables.merge_keys.get(pieces[i] + pieces[i + 1])) is not None
            and (last is None or key >= last)
        ]
        if not candidates:
            return pieces
        last, i = min(candidates)
        pieces[i : i + 2] = [pieces[i] + pieces[i + 1]]
