"""UNIT builders shared with other FR test modules, moved verbatim from ``test_fr_22``."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer.artifact import us_equity_regular_session
from liq.features.market_state_tokenizer.grammar import GRAMMAR_VERSION

S = c.SpecialToken
IG, OG, BODY, MOM = (
    c.FieldId.INTRADAY_GAP,
    c.FieldId.OVERNIGHT_GAP,
    c.FieldId.BODY,
    c.FieldId.MOMENTUM,
)
DAY = date(2000, 1, 3)  # UNIT neutral Monday
NEUTRAL_SHA = "0" * 64  # UNIT neutral digest
BUCKET = 30  # TEST-ONLY time-bucket granularity
PRECISION = Decimal("0.25")  # TEST-ONLY escape precision
CALENDAR = us_equity_regular_session()  # the declared encodable profile (calendar metadata only)

# UNIT neutral alphabets in slot order. Atom token IDs follow in this order from 512:
# IG 0,1 -> 512,513; OG 0 -> 514; BODY 0,1,2 -> 515,516,517; MOM 0,1 -> 518,519.
ALPHABETS = (
    c.FieldAlphabet(
        IG,
        (c.OrdinaryBin(0, -1.0, 0.0, -0.25), c.OrdinaryBin(1, 0.0, 1.0, 0.75)),
        (0, 0),
        (),
        False,
    ),
    c.FieldAlphabet(OG, (c.OrdinaryBin(0, -1.0, 1.0, 0.5),), (0, 0), (), False),
    c.FieldAlphabet(
        BODY,
        (
            c.OrdinaryBin(0, -1.0, 0.0, -0.75),
            c.PointMassAtom(1, 0.0),
            c.OrdinaryBin(2, 0.0, 1.0, 0.25),
        ),
        (0, 0),
        (),
        False,
    ),
    c.FieldAlphabet(
        MOM, (c.PointMassAtom(0, 0.5), c.StateAtom(1, c.AtomState.WARM_UP)), (0, 0), (), False
    ),
)
PRESENCE = {
    IG: c.PresencePredicate.NON_SESSION_FIRST,
    OG: c.PresencePredicate.SESSION_FIRST_ONLY,
    BODY: c.PresencePredicate.EVERY_BAR,
    MOM: c.PresencePredicate.EVERY_BAR,
}
STATES = {
    IG: frozenset(),
    OG: frozenset(),
    BODY: frozenset(),
    MOM: frozenset({c.AtomState.WARM_UP}),
}
RULES = (
    c.FieldRule(IG, c.PresencePredicate.NON_SESSION_FIRST, frozenset(), True),
    c.FieldRule(OG, c.PresencePredicate.SESSION_FIRST_ONLY, frozenset(), True),
    c.FieldRule(BODY, c.PresencePredicate.EVERY_BAR, frozenset(), True),
    c.FieldRule(MOM, c.PresencePredicate.EVERY_BAR, frozenset({c.AtomState.WARM_UP}), False),
)


def a(field: c.FieldId, index: int) -> c.Atom:
    return c.Atom(field, index)


def field_spec(field: c.FieldId, escape_precision: c.Bindable[Decimal]) -> c.FieldSpec:
    atom = c.AtomSettings(  # TEST-ONLY values
        Decimal("0.001"),
        c.RoundingRule.HALF_EVEN,
        c.EdgeInclusivity.LEFT_CLOSED,
        Decimal("0.5"),
        Decimal("0.01"),
        2,
        1,
        1,
        escape_precision,
    )
    primitive = field is not MOM
    return c.FieldSpec(
        field_id=field,
        category=c.FieldCategory.PRIMITIVE if primitive else c.FieldCategory.MOMENTUM,
        membership=c.SchemaMembership.PRIMITIVE if primitive else c.SchemaMembership.CONDITIONING,
        inputs=(c.InputSeries.CLOSE,),
        prerequisites=frozenset(),
        formula="UNIT",
        units="dimensionless",
        scaling=(c.ScalingTerm("UNIT", 0, 0, None),),
        normalizer=c.Normalizer.NONE,
        information_cutoff="UNIT",
        information_horizon="UNIT",
        representation=c.Representation.LEVEL,
        representation_rationale="UNIT",
        lookback="UNIT",
        parameters=(),
        presence=PRESENCE[field],
        typed_states=STATES[field],
        zero_denominator_state=None,
        warm_up="UNIT",
        inverse=None,
        reproduced_from=(),
        carried_state=(),
        atom=atom,
    )


def config(
    *,
    bucket: c.Bindable[int] = BUCKET,
    identity: c.Bindable[bool] = False,
    rule: c.Bindable[c.SegmentationRule] = c.SegmentationRule.LONGEST_MATCH,
    placement: c.RegimePlacement = c.RegimePlacement.IN_STATE,
    decode_rule: c.Bindable[c.DecodeRule] = c.DecodeRule.REFERENCE_UNIFORM,
    escape_precision: c.Bindable[Decimal] = PRECISION,
    calendar: c.Bindable[c.CalendarProfile] = CALENDAR,
) -> c.MstConfig:
    """A fully bound TEST-ONLY configuration over the four UNIT fields."""
    scale = c.ScaleSettings("UNIT", 2, "UNIT", "UNIT", "UNIT")
    return c.MstConfig(
        purpose=c.Purpose.DEV_SMOKE_ONLY,
        reference_id="UNIT",
        calendar=calendar,
        field_atom=c.FieldAtomSettings(
            dtype=c.NumericDtype.FLOAT64,
            intraday_scale=scale,
            overnight_scale=scale,
            mid_scale=None,
            volume_baseline=c.VolumeBaselineSettings(2, 1, "UNIT"),
            causal_state_initialization="UNIT",
            regime_source=c.RegimeSource.NONE,
            regime_placement=placement,
            disabled_categories=frozenset(),
            fields=tuple(field_spec(f, escape_precision) for f in (IG, OG, BODY, MOM)),
        ),
        vocabulary=c.VocabularySettings(
            530, c.MergeObjective.FREQUENCY_MERGE, "UNIT", 2, c.ExhaustionPolicy.REFUSE, "UNIT"
        ),
        framing=c.FramingSettings(bucket, identity, rule),
        decode=c.DecodeSettings(decode_rule, False, None),
        state=c.StateSettings(frozenset(), 2),
        resource_limits=c.ResourceLimits(1, 1, 1, 1),
    )


Learned = Sequence[tuple[tuple[c.Atom, ...], int]]


def vocabulary(*learned: tuple[tuple[c.Atom, ...], int]) -> c.Vocabulary:
    """Every UNIT atom from 512, then ``learned`` (atoms, rank) entries from 520 in order."""
    atoms = [
        a(alphabet.field_id, entry.index) for alphabet in ALPHABETS for entry in alphabet.entries
    ]
    entries = [
        c.VocabularyEntry(c.RESERVED_TOKEN_COUNT + i, (atom,), c.Tier.ATOM, 1, 0, None)
        for i, atom in enumerate(atoms)
    ]
    for pieces, rank in learned:
        tier = c.Tier.WHOLE_STATE if len(pieces) == 3 else c.Tier.PARTIAL_STATE
        entries.append(
            c.VocabularyEntry(c.RESERVED_TOKEN_COUNT + len(entries), pieces, tier, 1, rank, None)
        )
    size = c.RESERVED_TOKEN_COUNT + len(entries)
    return c.Vocabulary(size, size, False, tuple(entries))


def artifact(
    *,
    learned: Learned = (),
    bucket: c.Bindable[int] = BUCKET,
    identity: c.Bindable[bool] = False,
    rule: c.Bindable[c.SegmentationRule] = c.SegmentationRule.LONGEST_MATCH,
    placement: c.RegimePlacement = c.RegimePlacement.IN_STATE,
    decode_rule: c.Bindable[c.DecodeRule] = c.DecodeRule.REFERENCE_UNIFORM,
    escape_precision: c.Bindable[Decimal] = PRECISION,
    calendar: c.Bindable[c.CalendarProfile] = CALENDAR,
) -> c.MstArtifact:
    """A neutral artifact with a hand-written grammar (independent of build_grammar)."""
    cfg = config(
        bucket=bucket,
        identity=identity,
        rule=rule,
        placement=placement,
        decode_rule=decode_rule,
        escape_precision=escape_precision,
        calendar=calendar,
    )
    minutes = bucket if isinstance(bucket, int) else BUCKET  # refusal precedes any comparison
    bar_grammar = c.BarGrammar(GRAMMAR_VERSION, RULES, minutes, False, placement)
    t0 = datetime.combine(DAY, time(0), UTC)
    return c.MstArtifact(
        artifact_version="UNIT",
        tokenizer_id="UNIT-TOKENIZER",
        config=cfg,
        corpus_manifest_sha256=NEUTRAL_SHA,
        fit_window=c.FitWindow(t0, t0 + timedelta(days=1)),
        price_basis=c.PriceBasis.UNVERIFIED_RAW,
        alphabets=ALPHABETS,
        fitted_parameters=(),
        vocabulary=vocabulary(*learned),
        grammar=bar_grammar,
        state_schema_version="UNIT",
        provenance=c.ArtifactProvenance((), (), (), NEUTRAL_SHA, "UNIT"),
    )


def context(
    minute: int,
    *,
    first: bool = False,
    last: bool = False,
    early: bool = False,
    symbol: str = "UNIT",
    day: date = DAY,
    calendar_id: str = CALENDAR.profile_id,
) -> c.BarContext:
    start = datetime.combine(day, time(0), UTC) + timedelta(minutes=minute)
    return c.BarContext(
        symbol=symbol,
        calendar_id=calendar_id,
        bar_start=start,
        bar_end=start + timedelta(minutes=5),
        available_at=start + timedelta(minutes=5),
        session_date=day,
        previous_session_date=date(1999, 12, 31),  # UNIT
        session_minute=minute,
        session_first=first,
        session_last=last,
        early_close=early,
    )


def bar(
    ctx: c.BarContext,
    *slots: c.Atom | c.EscapedValue,
    halt: c.HaltTransition | None = None,
    regime: bool = False,
) -> c.BarAtoms:
    return c.BarAtoms(ctx, halt, regime, slots)


def session_bars(symbol: str = "UNIT") -> tuple[c.BarAtoms, ...]:
    """UNIT three-bar session: an opening bar, a halt bar and an early-close final bar."""
    return (
        bar(context(0, first=True, symbol=symbol), a(OG, 0), a(BODY, 1), a(MOM, 0)),
        bar(
            context(35, symbol=symbol), a(IG, 1), a(BODY, 0), a(MOM, 1), halt=c.HaltTransition.HALT
        ),
        bar(
            context(60, last=True, early=True, symbol=symbol),
            a(IG, 0),
            a(BODY, 2),
            a(MOM, 0),
            regime=True,
        ),
    )


# Hand-derived UNIT token string for session_bars() under IN_STATE placement and BUCKET=30.
HEADER = [S.SEQ_START, S.ASSET_US_EQUITY, S.TIMEFRAME_5M, c.DAY_OF_WEEK_BASE + 0]
SESSION_TOKENS = [
    *HEADER,
    *[c.TIME_OF_DAY_BASE + 0, S.SESSION_OPEN, 514, 516, 518, S.END_OF_BAR],
    *[c.TIME_OF_DAY_BASE + 1, S.HALT, 513, 515, 519, S.END_OF_BAR],
    *[c.TIME_OF_DAY_BASE + 2, S.SESSION_CLOSE, S.EARLY_CLOSE, 512, 517, 518, S.END_OF_BAR],
    S.SEQ_END,
]
LATER_BAR = [c.TIME_OF_DAY_BASE + 1, 513, 515, 519, S.END_OF_BAR]  # UNIT
FIRST_BAR = [c.TIME_OF_DAY_BASE + 0, S.SESSION_OPEN, 514, 516, 518, S.END_OF_BAR]  # UNIT
ESCAPE_BAR = [c.TIME_OF_DAY_BASE + 1, S.ESC, S.ESC_NEG, 33, 34, S.ESC_END, 516, 518, S.END_OF_BAR]
