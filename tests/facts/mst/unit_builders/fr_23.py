"""UNIT builders shared with other FR test modules, moved verbatim from ``test_fr_23``."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer.artifact import us_equity_regular_session
from liq.features.market_state_tokenizer.fields import reference_field_specs
from liq.features.market_state_tokenizer.grammar import build_grammar

T0 = datetime(2000, 1, 3, 14, 30, tzinfo=UTC)  # UNIT neutral timestamp
NEUTRAL_SHA = "0" * 64  # UNIT neutral digest
CANON = Decimal("1E-9")  # TEST-ONLY comparison precision
STEP = Decimal("0.001")  # TEST-ONLY residual precision (a power of ten)
STATE_SCHEMA = c.STATE_SCHEMA_VERSION  # carried state uses the contract schema
NEUTRAL = {"gap": 0.5, "body": -0.25, "upper": 0.125, "lower": 0.375, "volume": 0.75}  # UNIT
PRIMITIVES = (
    c.FieldId.INTRADAY_GAP,
    c.FieldId.OVERNIGHT_GAP,
    c.FieldId.BODY,
    c.FieldId.UPPER_WICK,
    c.FieldId.LOWER_WICK,
    c.FieldId.VOLUME,
    c.FieldId.BAR_VWAP_OFFSET,
)
UNAVAILABLE = c.AtomState.UNAVAILABLE


# --- shared UNIT builders -----------------------------------------------------------------


def value(number: float) -> c.FieldValue:
    return c.FieldValue(c.AtomState.VALUE, number)


def typed(status: c.AtomState) -> c.FieldValue:
    return c.FieldValue(status, None)


def context(*, session_first: bool = False, offset: int = 0) -> c.BarContext:
    start = T0 + timedelta(minutes=5 * offset)
    return c.BarContext(
        symbol="UNIT",
        calendar_id="UNIT-CAL",
        bar_start=start,
        bar_end=start + timedelta(minutes=5),
        available_at=start + timedelta(minutes=5),
        session_date=date(2000, 1, 3),
        previous_session_date=date(1999, 12, 31),  # UNIT: the session clock's prior session
        session_minute=5 * offset,
        session_first=session_first,
        session_last=False,
        early_close=False,
    )


def record(
    *,
    session_first: bool = False,
    offset: int = 0,
    vwap: c.FieldValue | None = None,
    halt: c.HaltTransition | None = None,
    **overrides: c.FieldValue,
) -> c.PrimitiveRecord:
    parts = {name: value(item) for name, item in NEUTRAL.items()} | overrides
    return c.PrimitiveRecord(
        context=context(session_first=session_first, offset=offset),
        intraday_gap=None if session_first else parts["gap"],
        overnight_gap=parts["gap"] if session_first else None,
        body=parts["body"],
        upper_wick=parts["upper"],
        lower_wick=parts["lower"],
        volume=parts["volume"],
        bar_vwap_offset=vwap,
        relative_spread=None,
        top_of_book_imbalance=None,
        mid_change=None,
        halt_transition=halt,
    )


def field_spec(
    field_id: c.FieldId,
    atom: c.AtomSettings,
    membership: c.SchemaMembership = c.SchemaMembership.PRIMITIVE,
) -> c.FieldSpec:
    primitive = membership is c.SchemaMembership.PRIMITIVE
    return c.FieldSpec(
        field_id=field_id,
        category=c.FieldCategory.PRIMITIVE if primitive else c.FieldCategory(field_id.value),
        membership=membership,
        inputs=(c.InputSeries.OPEN, c.InputSeries.CLOSE),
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
        presence=c.PresencePredicate.EVERY_BAR,
        typed_states=frozenset({c.AtomState.NO_TRADE}),
        zero_denominator_state=None,
        warm_up="UNIT",
        inverse="UNIT" if primitive else None,
        reproduced_from=(),
        carried_state=(),
        atom=atom,
    )


def bound_config(rounding: c.RoundingRule = c.RoundingRule.HALF_EVEN) -> c.MstConfig:
    """Every setting bound to a TEST-ONLY value."""
    scale = c.ScaleSettings("unit", 1, "unit", "unit", "unit")
    atom = c.AtomSettings(
        CANON,
        rounding,
        c.EdgeInclusivity.LEFT_CLOSED,
        Decimal("0.5"),
        Decimal("0.5"),
        1,
        1,
        1,
        CANON,
    )
    fields = (
        *(field_spec(field_id, atom) for field_id in PRIMITIVES),
        field_spec(c.FieldId.MOMENTUM, atom, c.SchemaMembership.CONDITIONING),
    )
    return c.MstConfig(
        purpose=c.Purpose.DEV_SMOKE_ONLY,
        reference_id="UNIT",
        calendar=c.CalendarProfile(
            "UNIT-CAL", c.CalendarKind.REGULAR_SESSION, "UTC", 5, "UNIT", frozenset(), False, 385
        ),
        field_atom=c.FieldAtomSettings(
            dtype=c.NumericDtype.FLOAT64,
            intraday_scale=scale,
            overnight_scale=scale,
            mid_scale=None,
            volume_baseline=c.VolumeBaselineSettings(1, 1, "unit"),
            causal_state_initialization="unit",
            regime_source=c.RegimeSource.NONE,
            regime_placement=c.RegimePlacement.IN_STATE,
            disabled_categories=frozenset(),
            fields=fields,
        ),
        vocabulary=c.VocabularySettings(
            c.RESERVED_TOKEN_COUNT,
            c.MergeObjective.FREQUENCY_MERGE,
            "unit",
            1,
            c.ExhaustionPolicy.REFUSE,
            "unit",
        ),
        framing=c.FramingSettings(5, False, c.SegmentationRule.LONGEST_MATCH),
        decode=c.DecodeSettings(c.DecodeRule.REFERENCE_UNIFORM, True, STEP),
        state=c.StateSettings(frozenset(), 1),
        resource_limits=c.ResourceLimits(1, 1, 1, 1),
    )


def with_section(config: c.MstConfig, section: str, **changes: object) -> c.MstConfig:
    return dataclasses.replace(
        config, **{section: dataclasses.replace(getattr(config, section), **changes)}
    )


def binding(config: c.MstConfig) -> c.ConfigBinding:
    receipts = c.ExternalReceipts(
        c.config_sha256(config), NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA
    )
    return c.ConfigBinding(config, receipts)


def artifact(config: c.MstConfig, *, state_schema_version: str = STATE_SCHEMA) -> c.MstArtifact:
    return c.MstArtifact(
        artifact_version="UNIT",
        tokenizer_id="UNIT",
        config=config,
        corpus_manifest_sha256=NEUTRAL_SHA,
        fit_window=c.FitWindow(T0, T0 + timedelta(days=1)),
        price_basis=c.PriceBasis.RELATIVE_ANCHOR,
        alphabets=(),
        fitted_parameters=(),
        vocabulary=c.Vocabulary(c.RESERVED_TOKEN_COUNT, c.RESERVED_TOKEN_COUNT, False, ()),
        grammar=c.BarGrammar("UNIT", (), 5, False, c.RegimePlacement.IN_STATE),
        state_schema_version=state_schema_version,
        provenance=c.ArtifactProvenance((), (), (), NEUTRAL_SHA, "UNIT"),
    )


def carried(
    bound: c.MstArtifact, entries: tuple[c.StateEntry, ...], through: datetime | None = T0
) -> c.CarriedState:
    return c.CarriedState(
        schema_version=bound.state_schema_version,
        symbol="UNIT",
        field_atom_sha256=c.section_sha256(bound.config, "field_atom"),
        calendar_sha256=c.section_sha256(bound.config, "calendar"),
        session_carry_sha256=c.section_sha256(bound.config, "state.session_carry"),
        through=through,
        entries=entries,
    )


# The two configuration identities that bind carried state beside field_atom: the section to
# change, a TEST-ONLY change to it, and the CarriedState digest that must then refuse.
IDENTITY_CHANGES = [
    pytest.param("calendar", {"profile_id": "UNIT-CAL-2"}, "calendar_sha256", id="calendar"),
    pytest.param(
        "state",
        {"session_carry": frozenset({c.StateComponent.EMA})},
        "session_carry_sha256",
        id="session_carry",
    ),
]


def sample_entries() -> tuple[c.StateEntry, ...]:
    """UNIT carried state: separate scales, slot support and unavailable histories."""
    return (
        c.StateEntry(c.StateComponent.INTRADAY_SCALE, "", c.AtomState.VALUE, (0.1,), 1),
        c.StateEntry(c.StateComponent.OVERNIGHT_SCALE, "", c.AtomState.UNINITIALIZED, (), 0),
        c.StateEntry(
            c.StateComponent.SLOT_VOLUME_BASELINE, "slot-0", c.AtomState.WARM_UP, (0.1, 0.2), 2
        ),
        c.StateEntry(c.StateComponent.DAILY_CLOSES, "", UNAVAILABLE, (), 0),
        c.StateEntry(c.StateComponent.REGIME_FILTER, "", UNAVAILABLE, (), 0),
    )


PROFILE = us_equity_regular_session()
CODEC_FIELDS = (*PRIMITIVES[:-1], c.FieldId.REGIME)  # the required primitives plus regime
TODAY, PRIOR = date(2000, 1, 3), date(1999, 12, 31)  # UNIT Monday session and the one before
VALUE = c.AtomState.VALUE


def codec_config(resample_cap: int = 1) -> c.MstConfig:
    """A configuration FIELD and GRAMMAR can compute; every value is TEST-ONLY."""
    atom = c.AtomSettings(
        CANON,
        c.RoundingRule.HALF_EVEN,
        c.EdgeInclusivity.LEFT_CLOSED,
        Decimal("0.5"),
        Decimal("0.25"),
        1,
        1,
        8,
        STEP,
    )
    specs = {spec.field_id: spec for spec in reference_field_specs()}
    scale = c.ScaleSettings("rolling_rms", 1, "typed_until_lookback", "carry", "typed_undefined")
    enabled = {c.FieldCategory.PRIMITIVE, c.FieldCategory.REGIME}
    return dataclasses.replace(
        bound_config(),
        calendar=PROFILE,
        field_atom=c.FieldAtomSettings(
            dtype=c.NumericDtype.FLOAT64,
            intraday_scale=scale,
            overnight_scale=scale,
            mid_scale=None,
            volume_baseline=c.VolumeBaselineSettings(1, 1, "observed_slots_only"),
            causal_state_initialization="typed_uninitialized",
            regime_source=c.RegimeSource.NONE,
            regime_placement=c.RegimePlacement.IN_STATE,
            disabled_categories=frozenset(c.FieldCategory) - enabled,
            fields=tuple(dataclasses.replace(specs[f], atom=atom) for f in CODEC_FIELDS),
        ),
        state=c.StateSettings(frozenset(), resample_cap),
    )


def codec_alphabets() -> tuple[c.FieldAlphabet, ...]:
    """UNIT alphabets: one ordinary bin [-1, 1) per primitive plus every declared typed state."""
    out = []
    for spec in c.require_bound(codec_config().field_atom.fields, "fields"):
        entries: list[c.OrdinaryBin | c.StateAtom] = []
        if spec.membership is c.SchemaMembership.PRIMITIVE:
            entries.append(c.OrdinaryBin(0, -1.0, 1.0, 0.0))
        states = sorted(spec.typed_states)
        entries += [c.StateAtom(len(entries) + i, status) for i, status in enumerate(states)]
        out.append(c.FieldAlphabet(spec.field_id, tuple(entries), (0, 0), (), False))
    return tuple(out)


def codec_tokens() -> dict[tuple[c.FieldId, int], int]:
    """UNIT vocabulary: one ATOM-tier token per atom, numbered from the reserved range."""
    atoms = [(a.field_id, entry.index) for a in codec_alphabets() for entry in a.entries]
    return {atom: c.RESERVED_TOKEN_COUNT + i for i, atom in enumerate(atoms)}


def atom_token(field_id: c.FieldId, status: c.AtomState | None = None) -> int:
    """Token of the [-1, 1) bin, or of the typed-state atom ``status``."""
    (alphabet,) = (a for a in codec_alphabets() if a.field_id is field_id)
    (index,) = (
        entry.index
        for entry in alphabet.entries
        if (entry.state is status if isinstance(entry, c.StateAtom) else status is None)
    )
    return codec_tokens()[(field_id, index)]


def codec_artifact(config: c.MstConfig) -> c.MstArtifact:
    alphabets = codec_alphabets()
    entries = tuple(
        c.VocabularyEntry(token, (c.Atom(field_id, index),), c.Tier.ATOM, 0, token, None)
        for (field_id, index), token in codec_tokens().items()
    )
    size = c.RESERVED_TOKEN_COUNT + len(entries)
    return dataclasses.replace(
        artifact(config),
        alphabets=alphabets,
        vocabulary=c.Vocabulary(size, size, False, entries),
        grammar=build_grammar(alphabets, binding(config)),
    )


def codec_context(*, session_first: bool = False, **flags: bool) -> c.BarContext:
    """The session-open bar (minute 0) or the next bar (minute 5) of the UNIT session."""
    base = context(session_first=session_first, offset=0 if session_first else 1)
    return dataclasses.replace(base, calendar_id=PROFILE.profile_id, **flags)


def codec_record(
    *, session_first: bool = False, halt: c.HaltTransition | None = None
) -> c.PrimitiveRecord:
    rec = record(session_first=session_first, halt=halt)
    return dataclasses.replace(rec, context=codec_context(session_first=session_first))


def codec_state(
    config: c.MstConfig, *, session_first: bool = False, stale_close: bool = False
) -> c.CarriedState:
    """UNIT carried state just before the codec bar, in FIELD's documented entry layout.

    Neutral anchor 1.0, sigma_in 0.5, sigma_on 0.25 and slot baseline 1.0. ``stale_close``
    leaves the previous close in the prior session, so a later bar has no previous close.
    """
    minute = codec_context(session_first=session_first).session_minute
    close_session = PRIOR if session_first or stale_close else TODAY
    entries = (
        c.StateEntry(c.StateComponent.PREVIOUS_CLOSE, close_session.isoformat(), VALUE, (1.0,), 1),
        c.StateEntry(c.StateComponent.PREVIOUS_SESSION_CLOSE, PRIOR.isoformat(), VALUE, (1.0,), 1),
        c.StateEntry(c.StateComponent.INTRADAY_SCALE, "", VALUE, (0.5,), 1),
        c.StateEntry(c.StateComponent.OVERNIGHT_SCALE, "", VALUE, (0.25,), 1),
        c.StateEntry(
            c.StateComponent.SLOT_VOLUME_BASELINE, f"{minute}@{PRIOR.isoformat()}", VALUE, (1.0,), 1
        ),
    )
    through = (
        datetime(1999, 12, 31, 21, 0, tzinfo=UTC) if session_first else codec_context().bar_start
    )
    return c.CarriedState(
        c.STATE_SCHEMA_VERSION,
        "UNIT",
        c.section_sha256(config, "field_atom"),
        c.section_sha256(config, "calendar"),
        c.section_sha256(config, "state.session_carry"),
        through,
        entries,
    )


CODEC_CASES = [
    pytest.param(False, None, id="later"),
    pytest.param(True, None, id="session-first"),
    pytest.param(False, c.HaltTransition.HALT, id="halt"),
    pytest.param(True, c.HaltTransition.RESUME, id="resume-at-open"),
]
