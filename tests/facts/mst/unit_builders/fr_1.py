"""UNIT builders shared with other FR test modules, moved verbatim from ``test_fr_1``."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import fields

T0 = datetime(2000, 1, 3, 15, 0, tzinfo=UTC)  # UNIT neutral timestamp
SESSION = date(2000, 1, 3)  # UNIT neutral session
PRIOR = date(1999, 12, 31)  # UNIT neutral earlier sessions, newest first
EARLIER = date(1999, 12, 30)
EARLIEST = date(1999, 12, 29)
# UNIT session clock: each neutral session's previous session (a calendar claim nowhere)
CLOCK_PREVIOUS = {SESSION: PRIOR, PRIOR: EARLIER, EARLIER: EARLIEST}
NO_BARS = date(2000, 1, 4)  # UNIT: a clock session after SESSION that had no bars
LATER = date(2000, 1, 5)  # UNIT: a clock session after NO_BARS
MINUTE = 5  # UNIT session slot
LOOKBACK = 2  # TEST-ONLY scale lookback
NEUTRAL_SHA = "0" * 64  # UNIT neutral digest
STATE_SCHEMA = "mst-carried-state/1"
CALENDAR = c.CalendarProfile(
    "UNIT-CAL", c.CalendarKind.REGULAR_SESSION, "UTC", 5, "UNIT-CLOCK", frozenset(), False, 385
)  # UNIT

F = c.FieldId
S = c.AtomState
REQUIRED_PRIMITIVES = (
    F.INTRADAY_GAP,
    F.OVERNIGHT_GAP,
    F.BODY,
    F.UPPER_WICK,
    F.LOWER_WICK,
    F.VOLUME,
)
_SCALED_STATES = frozenset({S.WARM_UP, S.UNINITIALIZED, S.UNDEFINED})
_GAP_STATES = _SCALED_STATES | {S.UNAVAILABLE}
_SIGMA_IN = ("sigma_in_prior", 0, 0, None)

# UNIT test-owned FR-2 declarations: (category, presence, normalizer, scaling, typed states)
_DECLARATIONS: dict[c.FieldId, tuple] = {
    F.INTRADAY_GAP: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.NON_SESSION_FIRST,
        c.Normalizer.INTRADAY_SCALE,
        (("O_t", 1, 0, 0), ("C_prior", -1, 0, 0), _SIGMA_IN),
        _GAP_STATES,
    ),
    F.OVERNIGHT_GAP: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.SESSION_FIRST_ONLY,
        c.Normalizer.OVERNIGHT_SCALE,
        (("O_t", 1, 0, 0), ("C_prior_session", -1, 0, 0), ("sigma_on", 0, 0, None)),
        _GAP_STATES,
    ),
    F.BODY: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.INTRADAY_SCALE,
        (("C_t", 1, 0, 0), ("O_t", -1, 0, 0), _SIGMA_IN),
        _SCALED_STATES,
    ),
    F.UPPER_WICK: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.INTRADAY_SCALE,
        (("H_t", 1, 0, 0), ("max_O_C", -1, 0, 0), _SIGMA_IN),
        _SCALED_STATES,
    ),
    F.LOWER_WICK: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.INTRADAY_SCALE,
        (("min_O_C", 1, 0, 0), ("L_t", -1, 0, 0), _SIGMA_IN),
        _SCALED_STATES,
    ),
    F.VOLUME: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.SLOT_VOLUME_BASELINE,
        (("V_t", 0, 1, 0), ("B_t", 0, -1, 0)),
        _SCALED_STATES | {S.NO_TRADE},
    ),
    F.BAR_VWAP_OFFSET: (
        c.FieldCategory.PRIMITIVE,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.INTRADAY_SCALE,
        (("VWAP_t", 1, 0, 0), ("C_t", -1, 0, 0), _SIGMA_IN),
        _SCALED_STATES | {S.MISSING, S.INVALID},
    ),
    F.RELATIVE_SPREAD: (
        c.FieldCategory.MICROSTRUCTURE,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.NONE,
        (("ask_t", 1, 0, 0), ("bid_t", -1, 0, 0)),
        frozenset({S.MISSING, S.INVALID, S.UNDEFINED}),
    ),
    F.MOMENTUM: (
        c.FieldCategory.MOMENTUM,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.NONE,
        (("avg_gain", 1, 0, None), ("avg_loss", -1, 0, None)),
        frozenset({S.WARM_UP, S.UNDEFINED}),
    ),
    F.HIGHER_TIMEFRAME_CONTEXT: (
        c.FieldCategory.HIGHER_TIMEFRAME_CONTEXT,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.NONE,
        (("C_prior_session", 1, 0, 0), ("sma_closes", -1, 0, 0)),
        frozenset({S.UNAVAILABLE, S.WARM_UP, S.UNDEFINED}),
    ),
    F.REGIME: (
        c.FieldCategory.REGIME,
        c.PresencePredicate.EVERY_BAR,
        c.Normalizer.NONE,
        (("regime_state", 0, 0, None),),
        frozenset({S.UNAVAILABLE}),
    ),
}


# FR-2 fixed standard indicator values for the test-owned conditioning declarations
_FR2_PARAMETERS: dict[c.FieldId, tuple[tuple[str, Decimal], ...]] = {
    F.MOMENTUM: (("rsi_period", Decimal(14)),),
    F.HIGHER_TIMEFRAME_CONTEXT: (("sma_sessions", Decimal(50)),),
}


def atom_settings(**overrides: object) -> c.AtomSettings:
    values: dict[str, object] = {
        "comparison_precision": Decimal("1E-6"),
        "rounding_rule": c.RoundingRule.HALF_EVEN,
        "tie_equality": c.EdgeInclusivity.LEFT_CLOSED,
        "point_mass_share_threshold": Decimal("0.25"),
        "tail_quantile": Decimal("0.1"),
        "atom_budget_ordinary": 4,
        "atom_budget_point_mass": 2,
        "atom_budget_typed_state": 8,
        "escape_precision": Decimal("1E-3"),
    }  # TEST-ONLY
    values.update(overrides)
    return c.AtomSettings(**values)


def spec(field_id: c.FieldId, **overrides: object) -> c.FieldSpec:
    """A test-owned declaration that satisfies FR-1/FR-2/FR-20 for ``field_id``."""
    category, presence, normalizer, scaling, states = _DECLARATIONS[field_id]
    primitive = category in (c.FieldCategory.PRIMITIVE, c.FieldCategory.MICROSTRUCTURE)
    has_denominator = normalizer is not c.Normalizer.NONE or any(
        term[1] < 0 or term[2] < 0 for term in scaling
    )
    values: dict[str, object] = {
        "field_id": field_id,
        "category": category,
        "membership": c.SchemaMembership.PRIMITIVE
        if primitive
        else c.SchemaMembership.CONDITIONING,
        "inputs": (c.InputSeries.CLOSE,),
        "prerequisites": frozenset(),
        "formula": f"UNIT formula of {field_id.value}",
        "units": "dimensionless",
        "scaling": tuple(c.ScalingTerm(*term) for term in scaling),
        "normalizer": normalizer,
        "information_cutoff": "UNIT cutoff",
        "information_horizon": "UNIT horizon",
        "representation": c.Representation.LEVEL,
        "representation_rationale": "UNIT rationale",
        "lookback": "UNIT lookback",
        "parameters": _FR2_PARAMETERS.get(field_id, ()),
        "presence": presence,
        "typed_states": states,
        "zero_denominator_state": S.UNDEFINED if has_denominator else None,
        "warm_up": "UNIT warm-up",
        "inverse": "UNIT inverse" if primitive else None,
        "reproduced_from": () if primitive else (F.BODY,),
        "carried_state": (),
        "atom": atom_settings(),
    }
    values.update(overrides)
    return c.FieldSpec(**values)


def scale(**overrides: object) -> c.ScaleSettings:
    values: dict[str, object] = {
        "estimator": "rolling_rms",
        "lookback": LOOKBACK,
        "initialization": "typed_until_lookback",
        "session_boundary_rule": "carry",
        "zero_handling": "typed_undefined",
    }  # TEST-ONLY
    values.update(overrides)
    return c.ScaleSettings(**values)


def config(
    specs: tuple[c.FieldSpec, ...] | None = None,
    *,
    disabled: frozenset[c.FieldCategory] | None = None,
    **field_atom: object,
) -> c.MstConfig:
    """A fully bound TEST-ONLY configuration; unlisted categories are explicitly disabled."""
    specs = tuple(spec(f) for f in REQUIRED_PRIMITIVES) if specs is None else specs
    if disabled is None:
        enabled = {item.category for item in specs}
        disabled = frozenset(cat for cat in c.FieldCategory if cat not in enabled)
    values: dict[str, object] = {
        "dtype": c.NumericDtype.FLOAT64,
        "intraday_scale": scale(),
        "overnight_scale": scale(),
        "mid_scale": None,
        "volume_baseline": c.VolumeBaselineSettings(2, 1, "observed_slots_only"),
        "causal_state_initialization": "typed_uninitialized",
        "regime_source": c.RegimeSource.NONE,
        "regime_placement": c.RegimePlacement.IN_STATE,
        "disabled_categories": disabled,
        "fields": specs,
    }  # TEST-ONLY
    values.update(field_atom)
    return dataclasses.replace(
        c.unbound_config(),
        calendar=CALENDAR,
        field_atom=c.FieldAtomSettings(**values),
        resource_limits=c.ResourceLimits(1, 1, 1, 1),  # TEST-ONLY
    )


def bind(cfg: c.MstConfig) -> c.ConfigBinding:
    receipts = c.ExternalReceipts(
        c.config_sha256(cfg), NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA
    )
    return c.ConfigBinding(cfg, receipts)


def context(
    *,
    first: bool = False,
    last: bool = False,
    session: date = SESSION,
    previous: date | None = None,
    minute: int | None = None,
    start: datetime = T0,
    symbol: str = "UNIT",
    calendar: str = "UNIT-CAL",
) -> c.BarContext:
    """A UNIT context; a session-first bar is the session-origin bar (minute 0) by default.

    ``previous`` defaults to the UNIT clock's previous session (``CLOCK_PREVIOUS``)."""
    slot = (0 if first else MINUTE) if minute is None else minute
    before = CLOCK_PREVIOUS[session] if previous is None else previous
    end = start + timedelta(minutes=5)
    return c.BarContext(
        symbol, calendar, start, end, end, session, before, slot, first, last, False
    )


def bar(
    o: float = 1.0,
    h: float = 1.0,
    lo: float = 1.0,
    cl: float = 1.0,
    v: float = 1.0,
    *,
    vwap: float | None = None,
    halt: c.HaltTransition | None = None,
    **ctx: object,
) -> c.ObservedBar:
    """One neutral UNIT bar record (never a series)."""
    return c.ObservedBar(
        context(**ctx),  # ty: ignore[invalid-argument-type]
        o,
        h,
        lo,
        cl,
        v,
        vwap,
        halt,
        c.PriceBasis.UNVERIFIED_RAW,
        Decimal("1E-4"),
        "UNIT",
    )


def _close_entry(component: c.StateComponent, close: tuple[float, date] | None) -> c.StateEntry:
    if close is None:
        return c.StateEntry(component, "", S.UNINITIALIZED, (), 0)
    return c.StateEntry(component, close[1].isoformat(), S.VALUE, (close[0],), 1)


def _window_entry(component: c.StateComponent, window: tuple[float, ...]) -> c.StateEntry:
    count = len(window)
    status = S.UNINITIALIZED if not count else S.WARM_UP if count < LOOKBACK else S.VALUE
    return c.StateEntry(component, "", status, window, count)


def state(
    cfg: c.MstConfig,
    *,
    previous_close: tuple[float, date] | None = None,
    session_close: tuple[float, date] | None = None,
    intraday: tuple[float, ...] = (),
    overnight: tuple[float, ...] = (),
    slots: Mapping[tuple[int, date], float] | None = None,
    through: datetime | None = None,
    symbol: str = "UNIT",
    schema: str = STATE_SCHEMA,
    sha: str | None = None,
) -> c.CarriedState:
    """Explicit neutral UNIT carried state in the documented ``mst-carried-state/1`` layout."""
    component = c.StateComponent
    entries = [
        _close_entry(component.PREVIOUS_CLOSE, previous_close),
        _close_entry(component.PREVIOUS_SESSION_CLOSE, session_close),
        _window_entry(component.INTRADAY_SCALE, intraday),
        _window_entry(component.OVERNIGHT_SCALE, overnight),
    ]
    for (minute, session), volume in (slots or {}).items():
        key = f"{minute}@{session.isoformat()}"
        entries.append(c.StateEntry(component.SLOT_VOLUME_BASELINE, key, S.VALUE, (volume,), 1))
    digest = c.section_sha256(cfg, "field_atom") if sha is None else sha
    calendar, carry = (
        c.section_sha256(cfg, "calendar"),
        c.section_sha256(cfg, "state.session_carry"),
    )
    return c.CarriedState(schema, symbol, digest, calendar, carry, through, tuple(entries))


def compute(
    cfg: c.MstConfig, item: c.ObservedBar, carried: c.CarriedState | None = None
) -> c.FieldComputation:
    return fields.compute_fields((item,), bind(cfg), state=carried, daily_context=())


def value(number: float) -> c.FieldValue:
    return c.FieldValue(S.VALUE, number)


def typed(status: c.AtomState) -> c.FieldValue:
    return c.FieldValue(status, None)


def reference() -> tuple[c.FieldSpec, ...]:
    return fields.reference_field_specs()
