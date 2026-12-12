"""Bar grammar derivation and token-sequence validation (FR-6/FR-22).

A sequence is ``SEQ_START ASSET TIMEFRAME DAY_OF_WEEK bar+ SEQ_END`` and a bar is::

    TIME_OF_DAY [SESSION_OPEN] [SESSION_CLOSE] [EARLY_CLOSE] [HALT|RESUME] [REGIME_CHANGE]
    state-piece+ END_OF_BAR

Controls come first, in that order, so the bar's slot plan is fixed before its state: a bar
with SESSION_OPEN covers the session-first fields, any other bar the non-session-first fields.
State pieces are vocabulary tokens covering the next slots in order, or one numeric escape
``ESC [ESC_NEG] digit+ ESC_END`` for the next slot (canonical digits: no leading zero, no -0).
EARLY_CLOSE needs SESSION_CLOSE in the same bar, REGIME_CHANGE needs CONTROL_TOKEN placement,
SESSION_OPEN is allowed only on a sequence's first bar and nothing follows a SESSION_CLOSE bar.

The session clock must be consistent: SESSION_OPEN only at time-of-day bucket 0 (the session
origin), and across a sequence the bucket never decreases and holds at most
ceil(time_bucket_minutes / bar_minutes) bars, the most non-overlapping bars that fit in it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from .artifact import require_compatible, us_equity_regular_session
from .contracts import (
    DAY_OF_WEEK_BASE,
    ESCAPE_DIGIT_BASE,
    RESERVED_TOKEN_COUNT,
    TIME_OF_DAY_BASE,
    TIME_OF_DAY_CAPACITY,
    Atom,
    BarGrammar,
    ConfigBinding,
    EscapedValue,
    FieldAlphabet,
    FieldId,
    FieldRule,
    FieldSpec,
    GrammarStatus,
    GrammarUnit,
    GrammarVerdict,
    MstArtifact,
    MstConfig,
    OrdinaryBin,
    PresencePredicate,
    RegimePlacement,
    SpecialToken,
    StateAtom,
    Tier,
    config_sha256,
    require_bound,
    require_settings,
    unbound_settings,
)
from .errors import ArtifactIncompatible, SchemaMismatch, UnboundSetting, UnsupportedSetting

GRAMMAR_VERSION: Final = "mst-bar-grammar/1"

# Header tokens of every encodable declared profile; a test pins this to ARTIFACT's list.
_HEADER: Final = {
    us_equity_regular_session(): (
        SpecialToken.SEQ_START,
        SpecialToken.ASSET_US_EQUITY,
        SpecialToken.TIMEFRAME_5M,
    )
}
_CONTROL_RANK: Final = {
    SpecialToken.SESSION_OPEN: 1,
    SpecialToken.SESSION_CLOSE: 2,
    SpecialToken.EARLY_CLOSE: 3,
    SpecialToken.HALT: 4,
    SpecialToken.RESUME: 4,
    SpecialToken.REGIME_CHANGE: 5,
}


def build_grammar(alphabets: Sequence[FieldAlphabet], binding: ConfigBinding) -> BarGrammar:
    """Derive the bar grammar from the registry, alphabets and framing (FR-22).

    Refuses (UnsupportedSetting) a calendar with no ``max_session_minute``, and a time bucket
    for which ``max_session_minute // time_bucket_minutes`` reaches TIME_OF_DAY_CAPACITY."""
    require_settings(binding, "calendar", "field_atom", "framing")
    return derive_grammar(binding.config, alphabets)


def validate_tokens(
    token_ids: Sequence[int], artifact: MstArtifact, *, unit: GrammarUnit
) -> GrammarVerdict:
    """Classify tokens as a valid unit, an incomplete prefix or invalid with a reason."""
    return parse(token_ids, prepare(artifact), unit)[1]


def derive_grammar(config: MstConfig, alphabets: Sequence[FieldAlphabet]) -> BarGrammar:
    framing = config.framing
    minutes = require_bound(framing.time_bucket_minutes, "framing.time_bucket_minutes")
    if require_bound(framing.emit_symbol_identity, "framing.emit_symbol_identity"):
        raise UnsupportedSetting("framing.emit_symbol_identity: no identity token is registered")
    if minutes < 1:
        raise UnsupportedSetting(f"framing.time_bucket_minutes={minutes}")
    calendar = require_bound(config.calendar, "calendar")
    bound = calendar.max_session_minute
    if bound is None or bound // minutes >= TIME_OF_DAY_CAPACITY:
        raise UnsupportedSetting(
            f"framing.time_bucket_minutes={minutes} cannot index calendar "
            f"{calendar.profile_id} (max_session_minute={bound})"
        )
    fields = require_bound(config.field_atom.fields, "field_atom.fields")
    by_field = {alphabet.field_id: alphabet for alphabet in alphabets}
    if len(by_field) != len(alphabets) or set(by_field) != {spec.field_id for spec in fields}:
        raise SchemaMismatch("alphabets must hold exactly one alphabet per configured field")
    placement = require_bound(config.field_atom.regime_placement, "field_atom.regime_placement")
    rules = tuple(_field_rule(spec, by_field[spec.field_id]) for spec in fields)
    return BarGrammar(GRAMMAR_VERSION, rules, minutes, False, placement)


def _field_rule(spec: FieldSpec, alphabet: FieldAlphabet) -> FieldRule:
    entries = alphabet.entries
    if not entries or any(entry.index != i for i, entry in enumerate(entries)):
        raise SchemaMismatch(f"{spec.field_id}: alphabet entries must be non-empty and in order")
    states = [entry.state for entry in entries if isinstance(entry, StateAtom)]
    if len(set(states)) != len(states) or set(states) != spec.typed_states:
        raise SchemaMismatch(f"{spec.field_id}: state atoms must equal the declared typed states")
    escapable = any(isinstance(entry, OrdinaryBin) for entry in entries)
    return FieldRule(spec.field_id, spec.presence, spec.typed_states, escapable)


@dataclass(frozen=True, slots=True)
class CodecTables:
    """Artifact lookups shared by encode, validate and decode, built after every refusal."""

    alphabets: dict[FieldId, FieldAlphabet]
    later_plan: tuple[FieldRule, ...]
    first_plan: tuple[FieldRule, ...]
    by_token: dict[int, tuple[Atom, ...]]
    by_atoms: dict[tuple[Atom, ...], int]
    merge_keys: dict[tuple[Atom, ...], tuple[int, int]]  # multi-atom entries: (rank, token)
    header: tuple[SpecialToken, ...]
    time_bucket_minutes: int
    day_minutes: int
    bars_per_bucket: int
    placement: RegimePlacement

    def plan(self, session_first: bool) -> tuple[FieldRule, ...]:
        return self.first_plan if session_first else self.later_plan


def prepare(artifact: MstArtifact, *sections: str) -> CodecTables:
    """Refuse unbound, unsupported or inconsistent artifact settings, then index the artifact.

    shortcut: tables are rebuilt on every call; cache per artifact once rollout loops need it.
    """
    config = artifact.config
    names = ("calendar", "field_atom", "framing", *sections, "resource_limits")
    missing = tuple(
        path for name in names for path in unbound_settings(getattr(config, name), name)
    )
    if missing:
        raise UnboundSetting(missing)
    calendar = require_bound(config.calendar, "calendar")
    # Refuse exactly what ARTIFACT refuses: undeclared or metadata-only profiles.
    require_compatible(artifact, calendar=calendar, config_sha256=config_sha256(config))
    grammar = derive_grammar(config, artifact.alphabets)
    if grammar != artifact.grammar:
        raise ArtifactIncompatible("artifact grammar does not match its configuration")
    alphabets = {alphabet.field_id: alphabet for alphabet in artifact.alphabets}
    by_token: dict[int, tuple[Atom, ...]] = {}
    by_atoms: dict[tuple[Atom, ...], int] = {}
    merge_keys: dict[tuple[Atom, ...], tuple[int, int]] = {}
    for entry in artifact.vocabulary.entries:
        token, atoms = entry.token_id, entry.atoms
        if token < RESERVED_TOKEN_COUNT or token in by_token or atoms in by_atoms or not atoms:
            raise ArtifactIncompatible(f"vocabulary token {token} is reserved, repeated or empty")
        if not all(
            atom.field_id in alphabets and 0 <= atom.index < len(alphabets[atom.field_id].entries)
            for atom in atoms
        ):
            raise ArtifactIncompatible(f"vocabulary token {token} names an unknown atom")
        by_token[token] = atoms
        by_atoms[atoms] = token
        if len(atoms) > 1:
            merge_keys[atoms] = (entry.rank, token)
    for alphabet in artifact.alphabets:
        for item in alphabet.entries:
            if (Atom(alphabet.field_id, item.index),) not in by_atoms:
                raise ArtifactIncompatible(
                    f"vocabulary drops atom {alphabet.field_id}[{item.index}]"
                )
    rules = grammar.field_rules
    return CodecTables(
        alphabets=alphabets,
        later_plan=tuple(r for r in rules if r.presence != PresencePredicate.SESSION_FIRST_ONLY),
        first_plan=tuple(r for r in rules if r.presence != PresencePredicate.NON_SESSION_FIRST),
        by_token=by_token,
        by_atoms=by_atoms,
        merge_keys=merge_keys,
        header=_HEADER[calendar],
        time_bucket_minutes=grammar.time_bucket_minutes,
        day_minutes=TIME_OF_DAY_CAPACITY * calendar.bar_minutes,
        bars_per_bucket=-(-grammar.time_bucket_minutes // calendar.bar_minutes),
        placement=grammar.regime_placement,
    )


# --- parser ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ParsedBar:
    start: int
    end: int
    time_bucket: int
    controls: tuple[SpecialToken, ...]
    slots: tuple[Atom | EscapedValue, ...]
    tier: Tier


class _Reject(Exception):
    def __init__(self, reason: str, position: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.position = position


class _Exhausted(Exception):
    """The tokens end inside a unit."""


class _Cursor:
    __slots__ = ("position", "tokens")

    def __init__(self, tokens: Sequence[int]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> int:
        if self.position >= len(self.tokens):
            raise _Exhausted
        return self.tokens[self.position]

    def take(self) -> int:
        token = self.peek()
        self.position += 1
        return token


def parse(
    tokens: Sequence[int], tables: CodecTables, unit: GrammarUnit
) -> tuple[tuple[ParsedBar, ...], GrammarVerdict]:
    """Parse one unit; the verdict is INVALID at the first token no valid unit can contain."""
    cursor = _Cursor(tokens)
    bars: list[ParsedBar] = []
    try:
        if unit == GrammarUnit.SEQUENCE:
            for expected in tables.header:
                position = cursor.position
                if cursor.take() != expected:
                    raise _Reject(f"expected {expected.name}", position)
            position = cursor.position
            if not 0 <= cursor.take() - DAY_OF_WEEK_BASE < 7:
                raise _Reject("expected a day-of-week token", position)
            floor = run = 0  # lowest admissible next bucket; bars in the current bucket
            while not bars or cursor.peek() != SpecialToken.SEQ_END:
                if bars and SpecialToken.SESSION_CLOSE in bars[-1].controls:
                    raise _Reject("only SEQ_END may follow the session-close bar", cursor.position)
                bar = _parse_bar(cursor, tables, first=not bars, floor=floor)
                run = run + 1 if bars and bar.time_bucket == bars[-1].time_bucket else 1
                floor = bar.time_bucket + 1 if run == tables.bars_per_bucket else bar.time_bucket
                bars.append(bar)
            cursor.take()
        else:
            bars.append(_parse_bar(cursor, tables, first=True, floor=0))
        if cursor.position < len(tokens):
            raise _Reject(f"token after the end of the {unit.value}", cursor.position)
    except _Reject as rejected:
        return tuple(bars), GrammarVerdict(
            GrammarStatus.INVALID, rejected.reason, rejected.position
        )
    except _Exhausted:
        return tuple(bars), GrammarVerdict(
            GrammarStatus.INCOMPLETE_PREFIX, f"tokens end inside the {unit.value}", None
        )
    return tuple(bars), GrammarVerdict(GrammarStatus.VALID, None, None)


def _parse_bar(cursor: _Cursor, tables: CodecTables, *, first: bool, floor: int) -> ParsedBar:
    start = cursor.position
    bucket = cursor.take() - TIME_OF_DAY_BASE
    if not 0 <= bucket < TIME_OF_DAY_CAPACITY or bucket * tables.time_bucket_minutes >= (
        tables.day_minutes
    ):
        raise _Reject("expected a time-of-day token", start)
    if bucket < floor:
        raise _Reject("time-of-day does not advance from the previous bar", start)
    controls: list[SpecialToken] = []
    rank = 0
    while cursor.peek() in _CONTROL_RANK:
        position = cursor.position
        control = SpecialToken(cursor.take())
        if _CONTROL_RANK[control] <= rank:
            raise _Reject(f"{control.name} is repeated or out of order", position)
        if control is SpecialToken.SESSION_OPEN and not first:
            raise _Reject("SESSION_OPEN after the first bar", position)
        if control is SpecialToken.SESSION_OPEN and bucket != 0:
            raise _Reject("SESSION_OPEN away from the session-origin bucket", position)
        if control is SpecialToken.EARLY_CLOSE and SpecialToken.SESSION_CLOSE not in controls:
            raise _Reject("EARLY_CLOSE without SESSION_CLOSE", position)
        if control is SpecialToken.REGIME_CHANGE and tables.placement != (
            RegimePlacement.CONTROL_TOKEN
        ):
            raise _Reject("REGIME_CHANGE needs control-token placement", position)
        rank = _CONTROL_RANK[control]
        controls.append(control)
    plan = tables.plan(SpecialToken.SESSION_OPEN in controls)
    slots: list[Atom | EscapedValue] = []
    pieces: list[int] = []
    while len(slots) < len(plan):
        position = cursor.position
        token = cursor.take()
        rule = plan[len(slots)]
        if token == SpecialToken.ESC:
            if not rule.escapable:
                raise _Reject(f"{rule.field_id} has no escape support", position)
            slots.append(EscapedValue(rule.field_id, _parse_escape(cursor)))
            continue
        if token == SpecialToken.END_OF_BAR:
            raise _Reject(f"END_OF_BAR before the {rule.field_id} slot", position)
        atoms = tables.by_token.get(token)
        if atoms is None:
            raise _Reject(f"token {token} is not a state piece", position)
        expected = tuple(r.field_id for r in plan[len(slots) : len(slots) + len(atoms)])
        if tuple(atom.field_id for atom in atoms) != expected:
            raise _Reject(f"token {token} does not cover the next slots", position)
        slots.extend(atoms)
        pieces.append(len(atoms))
    position = cursor.position
    if cursor.take() != SpecialToken.END_OF_BAR:
        raise _Reject("expected END_OF_BAR", position)
    tier = Tier.ATOM
    if any(size > 1 for size in pieces):
        tier = Tier.WHOLE_STATE if pieces == [len(plan)] else Tier.PARTIAL_STATE
    return ParsedBar(start, cursor.position, bucket, tuple(controls), tuple(slots), tier)


def _parse_escape(cursor: _Cursor) -> int:
    negative = cursor.peek() == SpecialToken.ESC_NEG
    if negative:
        cursor.take()
    digits = ""
    while cursor.peek() != SpecialToken.ESC_END:
        position = cursor.position
        digit = cursor.take() - ESCAPE_DIGIT_BASE
        if not 0 <= digit <= 9:
            raise _Reject("expected an escape digit or ESC_END", position)
        if digits == "0" or (negative and not digits and digit == 0):
            raise _Reject("escape digits are not canonical", position)
        digits += str(digit)
    if not digits:
        raise _Reject("escape has no digits", cursor.position)
    cursor.take()
    return -int(digits) if negative else int(digits)
