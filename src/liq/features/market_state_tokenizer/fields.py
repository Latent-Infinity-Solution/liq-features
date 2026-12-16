"""Scale-free field registry, primitive arithmetic and causal carried state (FR-1/2/3/20/23).

Every research choice is a required binding; this module holds no default for any of them. It
registers only the option *names* it can compute and refuses every other name or value with
:class:`UnsupportedSetting` rather than coercing it:

* ``ScaleSettings.estimator = "rolling_rms"``: root mean square of the last ``lookback``
  eligible log returns. sigma_in consumes same-session close-to-close returns only; sigma_on
  consumes earlier overnight gaps ``log(O_first / C_prior_session)`` only.
  The intraday estimator ``rolling_rms_fsum`` sums the squared returns with ``math.fsum``.
* ``ScaleSettings.initialization = "typed_until_lookback"``: UNINITIALIZED with no eligible
  return and WARM_UP below ``lookback``; never seeded.
* ``ScaleSettings.session_boundary_rule = "carry"``: the window persists across sessions.
* ``ScaleSettings.zero_handling = "typed_undefined"``: a zero scale yields UNDEFINED.
* ``VolumeBaselineSettings.early_close_rule = "observed_slots_only"``: B_t is the median of the
  slot's observed volumes over the prior ``sessions`` observed sessions, VALUE only with at
  least ``min_eligible_slots`` of them.
* ``FieldAtomSettings.causal_state_initialization = "typed_uninitialized"``: a symbol without
  carried state starts every component UNINITIALIZED.
* ``FieldAtomSettings.volatility_state_min_prior_bars``: any int >= 0 (c5 below).
* ``FieldAtomSettings.cross_gap_differences = "span"``, ``"skip"`` or ``"skip_primitives"``
  (c6 below).

Every category except microstructure (DS-2) is computable. Higher-timeframe context and regime
stay typed UNAVAILABLE: no positive daily close or regime source is admitted. The FR-2
indicators use their standard definitions with the registry's fixed periods: Wilder ATR, RSI
(100 * (G / (G + L))) and ADX (DX = 100 * (|S+ - S-| / (S+ + S-)) from the smoothed +DM/-DM,
whose shared smoothed true range cancels; both ratio first, so they never exceed 100), an
SMA-seeded EMA, population-sigma %B, the session-to-date traded VWAP and the prior
completed session's mean ATR. ``state.session_carry`` may name only EMA, ATR, RSI, ADX and
BOLLINGER; a state not in it restarts at the first bar of each new session.

Residual definitional conventions, each with its stated alternatives:

* Premise: +DM and -DM never exceed the true range, so a zero smoothed true range implies zero
  smoothed +/-DM; the only undefined DX is S+ + S- = 0.
* c1: an undefined DX is skipped, so the ADX average is unchanged (alternatives: DX = 0, or an
  UNDEFINED field). It matters only with no directional movement since the DM seed.
* c2: the prior-session mean ATR counts VALUE ATR bars only.
* c3: windows count observed bars and span excluded or missing bars, as the intraday gap spans
  them.
* c6: under ``cross_gap_differences = "span"`` one-bar differences follow c3. ``"skip"`` takes
  none across an excluded or missing bar: when the previous observed bar of the same session
  did not end at this bar's ``bar_start`` (the carried ``through``; a state without one proves
  no adjacency), that prior close is not served, so the intraday gap is UNAVAILABLE and its
  inversion refuses, and sigma_in appends no return; the ATR true range is H - L; RSI takes no
  gain/loss step and ADX no +/-DM step. A skipped RSI or ADX step leaves the state unchanged
  rather than stepping on a zero change, which would invent an observation, decay both
  averages and pull ADX toward the current DX; a warm-up window gains no entry. ATR still
  steps because H - L is observed within the bar. ADX keeps no true range (it cancels in DX),
  and its ``"bar"`` entry moves to this bar so the next adjacent bar steps from it. EMA,
  Bollinger, session VWAP and the session mean ATR are unchanged. The first observed bar of a
  session, session-first or not, has no same-session previous bar: its carried steps span the
  session close as under ``"span"`` (alternative: also skip them when the session-first bar
  is missing).
  ``"skip_primitives"`` applies only the prior-close part: the intraday gap is UNAVAILABLE and
  sigma_in appends no return across a missing bar, while ATR, RSI and ADX span it as under
  ``"span"``. A spanning indicator step approximates the steps it missed, and skipping it
  discards that change.
* c4: a no-trade bar without a source VWAP ends session-to-date VWAP coverage (fail-closed),
  although it would not change the true session VWAP.
* c5: with ``volatility_state_min_prior_bars`` 0, the prior-session mean ATR counts only with
  contiguous bar coverage from the session-first to the session-last bar, so one missing bar
  leaves the next session's volatility_state UNAVAILABLE. With n >= 1 it is the mean of the
  session's VALUE ATR bars, counted with at least n of them, whatever the gaps and whether its
  first or last bar was observed. Either way the session is finished once a bar of a later
  session arrives, and only the clock's previous session counts.

Carried state ``mst-carried-state/1``. Prices are in the input bars' own units; FR-20 keeps any
anchor out of every field. Seeded windows are WARM_UP until full, then VALUE. ISO dates are
strict ASCII ``YYYY-MM-DD`` calendar dates. Any carried entry outside this layout (component,
key, status, arity, finiteness, value domain, per-entry identities) is refused before any of it
is read, as is a repeated (component, key), more than one running@/prior@/SESSION_VWAP entry,
a prior@ not before its running@, or any entry dated after the bar's session or strictly
between the context's ``previous_session_date`` and the bar's session. The state binds the
field_atom, calendar and ``state.session_carry`` digests; another digest is ConfigMismatch.
A calendar without ``max_session_minute`` is unsupported, and a bar context past it is
refused.

* PREVIOUS_CLOSE / PREVIOUS_SESSION_CLOSE: key ``""`` with no value (UNINITIALIZED), or key =
  ISO session date with ``(close,)``, close > 0 (VALUE). The previous-session close is served
  only when keyed the context's ``previous_session_date``.
* INTRADAY_SCALE / OVERNIGHT_SCALE: key ``""``, values = the return window, oldest first:
  UNINITIALIZED when empty, WARM_UP below the lookback, VALUE at exactly the lookback.
* SLOT_VOLUME_BASELINE: key ``"<session_minute>@<ISO session date>"``, the minute in canonical
  form from 0 to the calendar's ``max_session_minute``; values = ``(volume,)``, volume >= 0.
* ATR / EMA: key ``""``, the observations (true ranges / closes), then ``(average,)``.
* RSI: key ``""``, ``(gain, loss)`` pairs, then ``(average gain, average loss)``.
* ADX: ``"bar"`` = ``(high, low)`` of the last bar; ``"dm"`` = ``(+DM, -DM)`` pairs, then their
  Wilder sums; ``"dx"`` = DX values, then ``(adx,)``.
* BOLLINGER: key ``""``, the last ``period`` closes.
* SESSION_VWAP: key = ISO session, ``(sum vwap * volume, sum volume, last session_minute)``,
  UNAVAILABLE once session-to-date coverage breaks.
* PRIOR_SESSION_ATR_MEAN: ``"running@<ISO>"`` = ``(sum atr, count, last session_minute,
  closed)``, ``closed`` 1 when the last accumulated bar is session-last; with
  ``volatility_state_min_prior_bars`` 0 it turns UNAVAILABLE at the first coverage gap, with
  n >= 1 it accumulates across gaps. ``"prior@<ISO>"`` = ``(mean,)`` of the last finished
  session, VALUE when it was fully covered (0) or had at least n VALUE ATR bars (n >= 1), and
  counted only when keyed the context's ``previous_session_date``.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
import threading
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import NamedTuple

from .contracts import (
    STATE_SCHEMA_VERSION,
    UNBOUND,
    AtomSettings,
    AtomState,
    BarContext,
    BarFields,
    BarPriors,
    CarriedState,
    ConfigBinding,
    DailyContextObservation,
    DataPrerequisite,
    EdgeInclusivity,
    Exclusion,
    ExclusionReason,
    FieldAtomSettings,
    FieldCategory,
    FieldComputation,
    FieldId,
    FieldSpec,
    FieldValue,
    InputSeries,
    MstConfig,
    Normalizer,
    NumericDtype,
    ObservedBar,
    PresencePredicate,
    PrimitiveRecord,
    RegimeSource,
    Representation,
    RoundingRule,
    ScalingTerm,
    SchemaMembership,
    StateComponent,
    StateEntry,
    Unbound,
    require_bound,
    require_settings,
    section_sha256,
)
from .errors import (
    CalendarMismatch,
    ConfigMismatch,
    RegistryViolation,
    SchemaMismatch,
    UnsupportedSetting,
)

F, S, N, P, K = FieldId, AtomState, Normalizer, InputSeries, StateComponent
CAT = FieldCategory

REQUIRED_PRIMITIVES = (
    F.INTRADAY_GAP,
    F.OVERNIGHT_GAP,
    F.BODY,
    F.UPPER_WICK,
    F.LOWER_WICK,
    F.VOLUME,
)

# --- Reference registry (FR-1/FR-2, RI-3) ---------------------------------------------------

_UNBOUND_ATOM = AtomSettings(*(UNBOUND,) * len(dataclasses.fields(AtomSettings)))
_SCALED = frozenset({S.WARM_UP, S.UNINITIALIZED, S.UNDEFINED})
_INDICATOR = _SCALED | {S.UNAVAILABLE}
_PRICE_PRIMITIVES = (F.INTRADAY_GAP, F.OVERNIGHT_GAP, F.BODY, F.UPPER_WICK, F.LOWER_WICK)


def _log(numerator: str, denominator: str, price: int, volume: int) -> tuple[ScalingTerm, ...]:
    return ScalingTerm(numerator, price, volume, 0), ScalingTerm(denominator, -price, -volume, 0)


def _ratio(numerator: str, denominator: str) -> tuple[ScalingTerm, ...]:
    return ScalingTerm(numerator, 1, 0, None), ScalingTerm(denominator, -1, 0, None)


def _spec(field_id: FieldId, category: FieldCategory, **properties: object) -> FieldSpec:
    primitive = category in (CAT.PRIMITIVE, CAT.MICROSTRUCTURE)
    membership = SchemaMembership.PRIMITIVE if primitive else SchemaMembership.CONDITIONING
    values: dict[str, object] = {
        "prerequisites": frozenset(),
        "parameters": (),
        "presence": PresencePredicate.EVERY_BAR,
        "inverse": None,
        "reproduced_from": (),
        "zero_denominator_state": S.UNDEFINED,
        **properties,
    }
    return FieldSpec(
        field_id=field_id,
        category=category,
        membership=membership,
        atom=_UNBOUND_ATOM,
        **values,  # ty: ignore[invalid-argument-type]
    )


def _price_primitive(
    field_id: FieldId, numerator: str, denominator: str, inverse: str, **properties: object
) -> FieldSpec:
    """A price primitive ``log(numerator / denominator) / sigma_in[t-1]``."""
    values: dict[str, object] = {
        "formula": f"log({numerator} / {denominator}) / sigma_in[t-1]",
        "units": "dimensionless log price ratio in sigma_in units",
        "scaling": (*_log(numerator, denominator, 1, 0), ScalingTerm("sigma_in[t-1]", 0, 0, None)),
        "normalizer": N.INTRADAY_SCALE,
        "information_cutoff": "bar t; sigma_in uses same-session returns through bar t-1 only",
        "information_horizon": "bar t plus the sigma_in return window",
        "representation": Representation.DELTA,
        "representation_rationale": "within-bar log change; inverts to the observed candle",
        "lookback": "field_atom.intraday_scale.lookback eligible returns",
        "typed_states": _SCALED,
        "warm_up": "UNINITIALIZED, then WARM_UP, until sigma_in holds lookback returns",
        "inverse": inverse,
        "carried_state": (K.INTRADAY_SCALE,),
        **properties,
    }
    return _spec(field_id, CAT.PRIMITIVE, **values)


def _indicator(field_id: FieldId, **properties: object) -> FieldSpec:
    values: dict[str, object] = {
        "inputs": (P.HIGH, P.LOW, P.CLOSE),
        "normalizer": N.NONE,
        "information_cutoff": "bars through t of the admitted session clock",
        "representation": Representation.LEVEL,
        "representation_rationale": "level of a causal indicator state; ER-9 tests deltas",
        "typed_states": _INDICATOR,
        "warm_up": "WARM_UP until the indicator window fills; UNAVAILABLE without its inputs",
        "reproduced_from": _PRICE_PRIMITIVES,
        **properties,
    }
    return _spec(field_id, CAT(field_id.value), **values)


def reference_field_specs() -> tuple[FieldSpec, ...]:
    """Declare every FR-2 field with UNBOUND atom settings."""
    d = Decimal
    return (
        _price_primitive(
            F.INTRADAY_GAP,
            "O_t",
            "C[t-1]",
            "O_t = C[t-1] * exp(value * sigma_in[t-1])",
            inputs=(P.OPEN, P.CLOSE),
            representation_rationale="open versus the prior observed close; reconstructs opens",
            presence=PresencePredicate.NON_SESSION_FIRST,
            information_cutoff="bar t open and the prior observed close of the same session; "
            "sigma_in through bar t-1",
            typed_states=_INDICATOR,
            warm_up="UNAVAILABLE without a same-session prior close; UNINITIALIZED, then "
            "WARM_UP, until sigma_in holds lookback returns",
            carried_state=(K.PREVIOUS_CLOSE, K.INTRADAY_SCALE),
        ),
        _spec(
            F.OVERNIGHT_GAP,
            CAT.PRIMITIVE,
            inputs=(P.OPEN, P.CLOSE),
            formula="log(O_t / C_prior_session) / sigma_on",
            units="dimensionless log price ratio in sigma_on units",
            scaling=(
                *_log("O_t", "C_prior_session", 1, 0),
                ScalingTerm("sigma_on", 0, 0, None),
            ),
            normalizer=N.OVERNIGHT_SCALE,
            information_cutoff="session-first open, the prior completed-session close and "
            "sigma_on from earlier overnight gaps only",
            information_horizon="prior completed session plus the sigma_on gap window",
            representation=Representation.DELTA,
            representation_rationale="overnight log change; reconstructs the session open",
            lookback="field_atom.overnight_scale.lookback earlier overnight gaps",
            presence=PresencePredicate.SESSION_FIRST_ONLY,
            typed_states=_INDICATOR,
            warm_up="UNAVAILABLE without a completed prior-session close; UNINITIALIZED, then "
            "WARM_UP, until sigma_on holds lookback gaps",
            inverse="O_t = C_prior_session * exp(value * sigma_on)",
            carried_state=(K.PREVIOUS_SESSION_CLOSE, K.OVERNIGHT_SCALE),
        ),
        _price_primitive(
            F.BODY,
            "C_t",
            "O_t",
            "C_t = O_t * exp(value * sigma_in[t-1])",
            inputs=(P.OPEN, P.CLOSE),
        ),
        _price_primitive(
            F.UPPER_WICK,
            "H_t",
            "max(O_t, C_t)",
            "H_t = max(O_t, C_t) * exp(value * sigma_in[t-1])",
            inputs=(P.OPEN, P.HIGH, P.CLOSE),
            representation=Representation.LEVEL,
            representation_rationale="non-negative excursion above the body",
        ),
        _price_primitive(
            F.LOWER_WICK,
            "min(O_t, C_t)",
            "L_t",
            "L_t = min(O_t, C_t) / exp(value * sigma_in[t-1])",
            inputs=(P.OPEN, P.LOW, P.CLOSE),
            representation=Representation.LEVEL,
            representation_rationale="non-negative excursion below the body",
        ),
        _spec(
            F.VOLUME,
            CAT.PRIMITIVE,
            inputs=(P.VOLUME,),
            prerequisites=frozenset({DataPrerequisite.CONSOLIDATED_VOLUME}),
            formula="log(V_t / B_t); B_t = median slot volume over the prior sessions",
            units="dimensionless log volume ratio",
            scaling=_log("V_t", "B_t", 0, 1),
            normalizer=N.SLOT_VOLUME_BASELINE,
            information_cutoff="bar t volume and same-slot volumes of prior completed sessions",
            information_horizon="field_atom.volume_baseline.sessions prior sessions",
            representation=Representation.LEVEL,
            representation_rationale="activity relative to the same time-of-day slot",
            lookback="field_atom.volume_baseline.sessions",
            typed_states=_SCALED | {S.NO_TRADE},
            warm_up="UNINITIALIZED, then WARM_UP, until min_eligible_slots prior-session slots",
            inverse="V_t = B_t * exp(value)",
            carried_state=(K.SLOT_VOLUME_BASELINE,),
        ),
        _price_primitive(
            F.BAR_VWAP_OFFSET,
            "VWAP_t",
            "C_t",
            "VWAP_t = C_t * exp(value * sigma_in[t-1])",
            inputs=(P.BAR_VWAP, P.CLOSE),
            prerequisites=frozenset({DataPrerequisite.BAR_VWAP_OR_NOTIONAL}),
            typed_states=_SCALED | {S.MISSING, S.INVALID},
            representation=Representation.LEVEL,
            representation_rationale="source VWAP position within the bar; never a proxy",
        ),
        _spec(
            F.RELATIVE_SPREAD,
            CAT.MICROSTRUCTURE,
            inputs=(P.BID, P.ASK),
            prerequisites=frozenset({DataPrerequisite.QUOTES}),
            formula="log(ask_t / bid_t)",
            units="dimensionless log price ratio",
            scaling=_log("ask_t", "bid_t", 1, 0),
            normalizer=N.NONE,
            information_cutoff="quote at bar t",
            information_horizon="bar t",
            representation=Representation.LEVEL,
            representation_rationale="spread relative to price level; no tick count",
            lookback="none",
            typed_states=frozenset({S.MISSING, S.INVALID, S.UNDEFINED}),
            warm_up="none; crossed or locked quotes are INVALID",
            inverse="ask_t = bid_t * exp(value)",
            carried_state=(),
        ),
        _spec(
            F.TOP_OF_BOOK_IMBALANCE,
            CAT.MICROSTRUCTURE,
            inputs=(P.BID_SIZE, P.ASK_SIZE),
            prerequisites=frozenset({DataPrerequisite.QUOTES}),
            formula="(bid_size_t - ask_size_t) / (bid_size_t + ask_size_t)",
            units="dimensionless, bounded [-1, 1]",
            scaling=(
                ScalingTerm("bid_size_t - ask_size_t", 0, 1, None),
                ScalingTerm("bid_size_t + ask_size_t", 0, -1, None),
            ),
            normalizer=N.NONE,
            information_cutoff="quote at bar t",
            information_horizon="bar t",
            representation=Representation.LEVEL,
            representation_rationale="bounded depth asymmetry",
            lookback="none",
            typed_states=frozenset({S.MISSING, S.UNDEFINED}),
            warm_up="none; both sizes zero is UNDEFINED",
            inverse="bid_size_t / ask_size_t = (1 + value) / (1 - value)",
            carried_state=(),
        ),
        _spec(
            F.MID_CHANGE,
            CAT.MICROSTRUCTURE,
            inputs=(P.BID, P.ASK),
            prerequisites=frozenset({DataPrerequisite.QUOTES}),
            formula="log(M_t / M[t-1]) / sigma_mid[t-1]",
            units="dimensionless log price ratio in sigma_mid units",
            scaling=(*_log("M_t", "M[t-1]", 1, 0), ScalingTerm("sigma_mid[t-1]", 0, 0, None)),
            normalizer=N.MID_SCALE,
            information_cutoff="quotes through bar t; sigma_mid through bar t-1",
            information_horizon="bar t plus the sigma_mid window",
            representation=Representation.DELTA,
            representation_rationale="mid-price change standardized by its own causal scale",
            lookback="field_atom.mid_scale.lookback",
            typed_states=_SCALED | {S.MISSING, S.INVALID},
            warm_up="UNINITIALIZED, then WARM_UP, until sigma_mid holds lookback changes",
            inverse="M_t = M[t-1] * exp(value * sigma_mid[t-1])",
            carried_state=(K.MID_SCALE,),
        ),
        _indicator(
            F.VOLATILITY_LEVEL,
            inputs=(P.OPEN, P.CLOSE),
            formula="log(sigma_in_t)",
            units="dimensionless log of a dimensionless scale",
            scaling=(ScalingTerm("sigma_in_t", 0, 0, 0),),
            information_horizon="the sigma_in return window",
            lookback="field_atom.intraday_scale.lookback",
            typed_states=_SCALED,
            carried_state=(K.INTRADAY_SCALE,),
        ),
        _indicator(
            F.VOLATILITY_STATE,
            formula="ATR(14)_t / mean ATR(14) over the prior completed regular session",
            units="price / price",
            scaling=_ratio("ATR14_t", "mean_ATR14_prior_session"),
            information_horizon="prior completed session plus the current ATR state",
            lookback="prior completed session",
            parameters=(("atr_period", d(14)),),
            carried_state=(K.ATR, K.PRIOR_SESSION_ATR_MEAN),
        ),
        _indicator(
            F.TREND_DIRECTION,
            formula="(C_t - EMA(20)_t) / ATR(14)_t",
            units="price / price",
            scaling=_ratio("C_t - EMA20_t", "ATR14_t"),
            normalizer=N.ATR,
            information_horizon="EMA(20) effective span",
            lookback="EMA(20), ATR(14)",
            parameters=(("ema_period", d(20)), ("atr_period", d(14))),
            carried_state=(K.EMA, K.ATR),
        ),
        _indicator(
            F.TREND_STRENGTH,
            formula="ADX(14)",
            units="bounded 0-100",
            scaling=_ratio("smoothed_directional_movement", "ATR14_t"),
            information_horizon="Wilder-smoothed, at least 28 bars",
            lookback="28 bars",
            parameters=(("adx_period", d(14)),),
            carried_state=(K.ADX,),
        ),
        _indicator(
            F.MOMENTUM,
            inputs=(P.CLOSE,),
            formula="RSI(14)",
            units="bounded 0-100",
            scaling=_ratio("average_gain", "average_loss"),
            information_horizon="Wilder-smoothed, at least 14 bars",
            lookback="14 bars",
            parameters=(("rsi_period", d(14)),),
            carried_state=(K.RSI,),
        ),
        _indicator(
            F.RANGE_POSITION,
            inputs=(P.CLOSE,),
            formula="Bollinger %B(20, 2)",
            units="ratio",
            scaling=_ratio("C_t - lower_band_t", "upper_band_t - lower_band_t"),
            information_horizon="20 bars",
            lookback="20 bars",
            parameters=(("bollinger_period", d(20)), ("bollinger_width", d(2))),
            carried_state=(K.BOLLINGER,),
        ),
        _indicator(
            F.VOLUME_WEIGHTED_ANCHOR,
            inputs=(P.HIGH, P.LOW, P.CLOSE, P.VOLUME, P.BAR_VWAP),
            prerequisites=frozenset({DataPrerequisite.BAR_VWAP_OR_NOTIONAL}),
            formula="(C_t - actual traded session VWAP_t) / ATR(14)_t",
            units="price / price",
            scaling=_ratio("C_t - session_VWAP_t", "ATR14_t"),
            normalizer=N.ATR,
            information_horizon="session to date",
            lookback="session to date, ATR(14)",
            parameters=(("atr_period", d(14)),),
            reproduced_from=(*_PRICE_PRIMITIVES, F.VOLUME, F.BAR_VWAP_OFFSET),
            carried_state=(K.SESSION_VWAP, K.ATR),
        ),
        _indicator(
            F.HIGHER_TIMEFRAME_CONTEXT,
            inputs=(P.DAILY_CLOSE,),
            prerequisites=frozenset({DataPrerequisite.COMPLETED_SESSION_CLOSES}),
            formula="log(prior completed-session close / SMA(50) of completed-session closes)",
            units="dimensionless log price ratio",
            scaling=_log("C_prior_session", "SMA50_session_closes", 1, 0),
            information_cutoff="completed sessions available at bar t's cutoff",
            information_horizon="50 eligible completed sessions",
            lookback="50 eligible sessions",
            parameters=(("sma_sessions", d(50)),),
            typed_states=frozenset({S.UNAVAILABLE, S.WARM_UP, S.UNDEFINED}),
            carried_state=(K.DAILY_CLOSES,),
        ),
        _indicator(
            F.REGIME,
            inputs=(P.OPEN, P.HIGH, P.LOW, P.CLOSE, P.VOLUME),
            prerequisites=frozenset({DataPrerequisite.REGIME_SOURCE}),
            formula="rule-based or filtered-HMM regime state (FR-5)",
            units="categorical",
            scaling=(ScalingTerm("regime_state", 0, 0, None),),
            information_horizon="per regime definition; filtered forward only",
            lookback="per regime definition",
            typed_states=frozenset({S.UNAVAILABLE, S.WARM_UP}),
            zero_denominator_state=None,
            reproduced_from=(*_PRICE_PRIMITIVES, F.VOLUME),
            carried_state=(K.REGIME_FILTER,),
        ),
    )


# --- Validation (FR-1/FR-2/FR-20) -----------------------------------------------------------

_REFERENCE_PARAMETERS = {item.field_id: item.parameters for item in reference_field_specs()}
_INTRADAY = frozenset({N.NONE, N.INTRADAY_SCALE})
# Registered computation per field: category, presence predicate and accepted normalizers.
_REGISTERED: dict[FieldId, tuple[FieldCategory, PresencePredicate, frozenset[Normalizer]]] = {
    F.INTRADAY_GAP: (CAT.PRIMITIVE, PresencePredicate.NON_SESSION_FIRST, _INTRADAY),
    F.OVERNIGHT_GAP: (
        CAT.PRIMITIVE,
        PresencePredicate.SESSION_FIRST_ONLY,
        frozenset({N.NONE, N.OVERNIGHT_SCALE}),
    ),
    F.BODY: (CAT.PRIMITIVE, PresencePredicate.EVERY_BAR, _INTRADAY),
    F.UPPER_WICK: (CAT.PRIMITIVE, PresencePredicate.EVERY_BAR, _INTRADAY),
    F.LOWER_WICK: (CAT.PRIMITIVE, PresencePredicate.EVERY_BAR, _INTRADAY),
    F.VOLUME: (CAT.PRIMITIVE, PresencePredicate.EVERY_BAR, frozenset({N.SLOT_VOLUME_BASELINE})),
    F.BAR_VWAP_OFFSET: (CAT.PRIMITIVE, PresencePredicate.EVERY_BAR, _INTRADAY),
    F.RELATIVE_SPREAD: (CAT.MICROSTRUCTURE, PresencePredicate.EVERY_BAR, frozenset({N.NONE})),
    F.TOP_OF_BOOK_IMBALANCE: (
        CAT.MICROSTRUCTURE,
        PresencePredicate.EVERY_BAR,
        frozenset({N.NONE}),
    ),
    F.MID_CHANGE: (
        CAT.MICROSTRUCTURE,
        PresencePredicate.EVERY_BAR,
        frozenset({N.NONE, N.MID_SCALE}),
    ),
    **{
        F(category.value): (category, PresencePredicate.EVERY_BAR, frozenset({N.NONE, N.ATR}))
        for category in CAT
        if category not in (CAT.PRIMITIVE, CAT.MICROSTRUCTURE)
    },
}
_NON_EMPTY = (
    "formula",
    "units",
    "information_cutoff",
    "information_horizon",
    "representation_rationale",
    "lookback",
    "warm_up",
    "inputs",
    "scaling",
    "typed_states",
)


def _is_count(value: object, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _power_of_ten(value: object) -> bool:
    return (
        isinstance(value, Decimal)
        and value.is_finite()
        and value > 0
        and value.normalize().as_tuple().digits == (1,)
    )


_ATOM_RULES: dict[str, Callable[[object], bool]] = {
    "comparison_precision": _power_of_ten,
    "rounding_rule": lambda v: isinstance(v, RoundingRule),
    "tie_equality": lambda v: isinstance(v, EdgeInclusivity),
    "point_mass_share_threshold": lambda v: isinstance(v, Decimal) and v.is_finite() and 0 < v <= 1,
    "tail_quantile": lambda v: isinstance(v, Decimal) and v.is_finite() and 0 < 2 * v < 1,
    "atom_budget_ordinary": lambda v: _is_count(v, 1),
    "atom_budget_point_mass": lambda v: _is_count(v, 0),
    "atom_budget_typed_state": lambda v: _is_count(v, 0),
    "escape_precision": _power_of_ten,
    "min_bin_width": lambda v: isinstance(v, Decimal) and v.is_finite() and v >= 0,
}


def _unsupported(path: str, value: object) -> UnsupportedSetting:
    return UnsupportedSetting(f"{path}: unsupported value {value!r}")


def _validate_spec(item: FieldSpec) -> None:
    name = item.field_id.value
    for prop in _NON_EMPTY:
        if not getattr(item, prop):
            raise RegistryViolation(name, prop, "missing or empty declaration")
    category, presence, normalizers = _REGISTERED[item.field_id]
    primitive = category in (CAT.PRIMITIVE, CAT.MICROSTRUCTURE)
    membership = SchemaMembership.PRIMITIVE if primitive else SchemaMembership.CONDITIONING
    for prop, expected in (
        ("category", category),
        ("membership", membership),
        ("presence", presence),
    ):
        if getattr(item, prop) is not expected:
            raise RegistryViolation(name, prop, f"the registered computation is {expected.value}")
    if item.normalizer not in normalizers:
        raise RegistryViolation(name, "normalizer", "not accepted by the registered computation")
    if item.parameters != _REFERENCE_PARAMETERS[item.field_id]:  # FR-2 fixes them
        raise RegistryViolation(name, "parameters", "differs from the FR-2 standard values")
    if primitive and not item.inverse:
        raise RegistryViolation(name, "inverse", "a primitive declares its inverse (FR-23)")
    if not primitive and not item.reproduced_from:
        raise RegistryViolation(name, "reproduced_from", "a derived field names its primitives")
    nets: dict[int | None, tuple[int, int]] = {}
    for term in item.scaling:
        price, volume = nets.get(term.log_group, (0, 0))
        nets[term.log_group] = (price + term.price_exponent, volume + term.volume_exponent)
    for group, net in nets.items():
        if net != (0, 0):
            where = "output" if group is None else f"logarithm group {group}"
            raise RegistryViolation(
                name, "scaling", f"net (price, volume) exponents {net} in {where}"
            )
    if S.VALUE in item.typed_states:
        raise RegistryViolation(name, "typed_states", "VALUE is not a typed state")
    denominator = item.normalizer is not N.NONE or any(
        term.price_exponent < 0 or term.volume_exponent < 0 for term in item.scaling
    )
    zero = item.zero_denominator_state
    if (denominator or zero is not None) and zero not in item.typed_states:
        raise RegistryViolation(
            name, "zero_denominator_state", "a denominator needs a declared typed state"
        )
    for prop, supported in _ATOM_RULES.items():
        value = getattr(item.atom, prop)
        if not isinstance(value, Unbound) and not supported(value):
            raise _unsupported(f"field_atom.fields[{name}].atom.{prop}", value)


def validate_registry(config: MstConfig) -> None:
    """Reject missing/incompatible declarations naming field and property (FR-1/FR-20)."""
    specs = require_bound(config.field_atom.fields, "field_atom.fields")
    disabled = require_bound(
        config.field_atom.disabled_categories, "field_atom.disabled_categories"
    )
    if CAT.PRIMITIVE in disabled:
        raise RegistryViolation("primitive", "disabled_categories", "the primitive is mandatory")
    seen: set[FieldId] = set()
    for item in specs:
        if item.field_id in seen:
            raise RegistryViolation(item.field_id.value, "field_id", "declared more than once")
        seen.add(item.field_id)
        _validate_spec(item)
        if item.category in disabled:
            raise RegistryViolation(item.field_id.value, "category", "its category is disabled")
    for field_id in REQUIRED_PRIMITIVES:
        if field_id not in seen:
            raise RegistryViolation(field_id.value, "field_id", "a required primitive is absent")
    enabled = {item.category for item in specs}
    for category in CAT:
        if category not in enabled and category not in disabled:
            raise RegistryViolation(
                category.value, "disabled_categories", "neither enabled nor explicitly disabled"
            )


def bound_registry(binding: ConfigBinding, *sections: str) -> tuple[FieldSpec, ...]:
    """Refuse unbound, mismatched or invalid settings, then return the slot-ordered registry."""
    require_settings(binding, "field_atom", *sections)
    validate_registry(binding.config)
    return require_bound(binding.config.field_atom.fields, "field_atom.fields")


# --- Rendering (DEL-2) ----------------------------------------------------------------------


def _text(value: object) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, ScalingTerm):
        group = "output" if value.log_group is None else f"log group {value.log_group}"
        return (
            f"{value.term} (price^{value.price_exponent}, volume^{value.volume_exponent}, {group})"
        )
    if isinstance(value, frozenset | tuple):
        items = [_text(item) for item in value]
        return ", ".join(sorted(items) if isinstance(value, frozenset) else items) or "none"
    return "none" if value is None else str(value)


def _render(item: FieldSpec) -> str:
    lines = [f"\n## {item.field_id.value}\n"]
    for prop in dataclasses.fields(FieldSpec)[1:-1]:  # field_id is the heading; atom follows
        value = getattr(item, prop.name)
        if prop.name == "parameters":
            lines.append(f"- parameters: {', '.join(f'{k}={v}' for k, v in value) or 'none'}")
        else:
            lines.append(f"- {prop.name}: {_text(value)}")
    lines.extend(
        f"- atom.{prop.name}: {_text(getattr(item.atom, prop.name))}"
        for prop in dataclasses.fields(AtomSettings)
    )
    return "\n".join(lines) + "\n"


def render_registry(fields: Sequence[FieldSpec]) -> str:
    """Render the human-readable field specification (DEL-2)."""
    return "# Market-state field registry\n" + "".join(_render(item) for item in fields)


# --- Computability (registered options) ----------------------------------------------------

_SCALE_OPTIONS = {
    "estimator": frozenset({"rolling_rms"}),
    "initialization": frozenset({"typed_until_lookback"}),
    "session_boundary_rule": frozenset({"carry"}),
    "zero_handling": frozenset({"typed_undefined"}),
}
_CROSS_GAP_OPTIONS = frozenset({"span", "skip", "skip_primitives"})  # c6
_COMPUTED = frozenset(CAT) - {CAT.MICROSTRUCTURE}  # quote fields need DS-2 (TC-6)
# Carried indicator state per conditioning field; categories listed here need state.session_carry.
_NEEDS: dict[FieldId, tuple[StateComponent, ...]] = {
    F.VOLATILITY_STATE: (K.ATR, K.PRIOR_SESSION_ATR_MEAN),
    F.TREND_DIRECTION: (K.ATR, K.EMA),
    F.TREND_STRENGTH: (K.ADX,),
    F.MOMENTUM: (K.RSI,),
    F.RANGE_POSITION: (K.BOLLINGER,),
    F.VOLUME_WEIGHTED_ANCHOR: (K.ATR, K.SESSION_VWAP),
}


class _Bound(NamedTuple):
    specs: tuple[FieldSpec, ...]
    calendar_id: str
    intraday_lookback: int
    intraday_fsum: bool
    overnight_lookback: int
    sessions: int
    min_eligible: int
    carry: frozenset[StateComponent]
    periods: dict[str, Decimal]
    max_minute: int  # the calendar's max_session_minute
    minutes: frozenset[str]  # every canonical session minute, "0" to str(max_minute)
    min_prior_bars: int  # volatility_state_min_prior_bars; 0 is the contiguous rule
    skip_gaps: bool  # cross_gap_differences "skip" or "skip_primitives": no prior close (c6)
    skip_indicators: bool  # cross_gap_differences "skip": ATR, RSI, ADX skip too (c6)
    identity: tuple[str, ...]  # the binding's _IDENTITY section digests


def _computable(binding: ConfigBinding) -> _Bound:
    """The checked settings of ``binding``, checked once per binding object in each thread.

    Reuse is safe: a binding that passes the check canonicalizes, so it holds only frozen
    dataclasses, tuples, frozensets and scalars, and the same object yields the same result.
    Equality is not enough (``True == 1``, ``Decimal("2") == Decimal("2.0")``)."""
    memo = _MEMO.bound
    if memo is not None and memo[0] is binding:
        return memo[1]
    bound = _check_computable(binding)
    _MEMO.bound = (binding, bound)
    return bound


def _check_computable(binding: ConfigBinding) -> _Bound:
    specs = bound_registry(binding, "calendar")
    calendar = require_bound(binding.config.calendar, "calendar")
    top = calendar.max_session_minute
    if top is None:  # no session-minute domain to check contexts and slot keys against
        raise _unsupported("calendar.max_session_minute", None)
    if any(item.field_id in _NEEDS for item in specs):
        require_settings(binding, "state")
    carry: frozenset[StateComponent] = frozenset()
    session_carry = binding.config.state.session_carry
    if not isinstance(session_carry, Unbound):
        # Session aggregates are session-defined and the scales have session_boundary_rule.
        if not frozenset(session_carry) <= _RESETTABLE:
            raise _unsupported("state.session_carry", session_carry)
        carry = session_carry
    fa: FieldAtomSettings = binding.config.field_atom
    base = fa.volume_baseline
    checks: list[tuple[str, object, bool]] = [
        ("field_atom.dtype", fa.dtype, fa.dtype is NumericDtype.FLOAT64),
        (
            "field_atom.causal_state_initialization",
            fa.causal_state_initialization,
            fa.causal_state_initialization == "typed_uninitialized",
        ),
        ("field_atom.mid_scale", fa.mid_scale, fa.mid_scale is None),  # quotes are not admitted
        ("field_atom.regime_source", fa.regime_source, fa.regime_source is RegimeSource.NONE),
        ("field_atom.volume_baseline.sessions", base.sessions, _is_count(base.sessions, 1)),
        (
            "field_atom.volume_baseline.min_eligible_slots",
            base.min_eligible_slots,
            _is_count(base.min_eligible_slots, 1)
            and _is_count(base.sessions, 1)
            and base.min_eligible_slots <= base.sessions,  # ty: ignore[unsupported-operator]
        ),
        (
            "field_atom.volume_baseline.early_close_rule",
            base.early_close_rule,
            base.early_close_rule == "observed_slots_only",
        ),
        (
            "field_atom.volatility_state_min_prior_bars",
            fa.volatility_state_min_prior_bars,
            _is_count(fa.volatility_state_min_prior_bars, 0),
        ),
        (
            "field_atom.cross_gap_differences",
            fa.cross_gap_differences,
            fa.cross_gap_differences in _CROSS_GAP_OPTIONS,
        ),
    ]
    for scale_name in ("intraday_scale", "overnight_scale"):
        settings = getattr(fa, scale_name)
        path = f"field_atom.{scale_name}"
        checks.append((f"{path}.lookback", settings.lookback, _is_count(settings.lookback, 1)))
        for option, allowed in _SCALE_OPTIONS.items():
            if scale_name == "intraday_scale" and option == "estimator":
                allowed = allowed | {"rolling_rms_fsum"}
            value = getattr(settings, option)
            checks.append((f"{path}.{option}", value, value in allowed))
    checks.extend(
        (f"field_atom.fields[{item.field_id.value}]", item.category, item.category in _COMPUTED)
        for item in specs
    )
    for path, value, supported in checks:
        if not supported:
            raise _unsupported(path, value)
    return _Bound(
        specs,
        calendar.profile_id,
        require_bound(fa.intraday_scale.lookback, "field_atom.intraday_scale.lookback"),
        fa.intraday_scale.estimator == "rolling_rms_fsum",
        require_bound(fa.overnight_scale.lookback, "field_atom.overnight_scale.lookback"),
        require_bound(base.sessions, "field_atom.volume_baseline.sessions"),
        require_bound(base.min_eligible_slots, "field_atom.volume_baseline.min_eligible_slots"),
        carry,
        {name: number for item in specs for name, number in item.parameters},
        top,
        frozenset(map(str, range(top + 1))),
        require_bound(
            fa.volatility_state_min_prior_bars, "field_atom.volatility_state_min_prior_bars"
        ),
        fa.cross_gap_differences in ("skip", "skip_primitives"),
        fa.cross_gap_differences == "skip",
        tuple(section_sha256(binding.config, section) for section in _IDENTITY),
    )


# --- Carried state (FR-3/FR-23) -------------------------------------------------------------

_SINGLES = (K.PREVIOUS_CLOSE, K.PREVIOUS_SESSION_CLOSE, K.INTRADAY_SCALE, K.OVERNIGHT_SCALE)
_UNAVAILABLE = FieldValue(S.UNAVAILABLE, None)
# The settings that shape carried entries, in CarriedState digest order.
_IDENTITY = ("field_atom", "calendar", "state.session_carry")


class _State(NamedTuple):
    singles: dict[StateComponent, StateEntry]
    slots: dict[str, StateEntry]
    others: dict[tuple[StateComponent, str], StateEntry]  # keyed indicator state
    days: dict[str, set[str]]  # slot keys by ISO session, so no per-bar helper scans slots


class _Opened(NamedTuple):
    """A carried state and its working state, with its dicts in the order a fresh open builds
    them; ``unchecked`` are the entries not yet checked against the layout, in entry order."""

    state: CarriedState
    bound: _Bound
    working: _State
    unchecked: tuple[StateEntry, ...]


class _Memo(threading.local):
    bound: tuple[ConfigBinding, _Bound] | None = None
    opened: _Opened | None = None


_MEMO = _Memo()


# Seeded windows of mst-carried-state/1: (period parameter, values per observation).
_WINDOWS: dict[tuple[StateComponent, str], tuple[str, int]] = {
    (K.ATR, ""): ("atr_period", 1),
    (K.EMA, ""): ("ema_period", 1),
    (K.RSI, ""): ("rsi_period", 2),
    (K.ADX, "dm"): ("adx_period", 2),
    (K.ADX, "dx"): ("adx_period", 1),
}
# Session aggregates: (component, key prefix before "@<ISO session>") -> VALUE arity.
_SESSION_ARITY = {
    (K.SESSION_VWAP, ""): 3,
    (K.PRIOR_SESSION_ATR_MEAN, "running"): 4,
    (K.PRIOR_SESSION_ATR_MEAN, "prior"): 1,
}


def _iso_date(text: str) -> bool:
    """A strict ASCII ``YYYY-MM-DD`` calendar date, so string order is chronological."""
    try:
        return text.isascii() and date.fromisoformat(text).isoformat() == text
    except ValueError:
        return False


def _well_formed(entry: StateEntry, bound: _Bound) -> bool:
    """Whether a carried entry fits the documented layout for the bound registry."""
    arity, periods = len(entry.values), bound.periods
    enabled = {item.field_id for item in bound.specs}
    component, key = entry.component, entry.key
    where = (component, key)
    if component in (K.PREVIOUS_CLOSE, K.PREVIOUS_SESSION_CLOSE):
        allowed = {
            S.UNINITIALIZED: key == "" and arity == 0,
            S.VALUE: _iso_date(key) and arity == 1,
        }
    elif component in (K.INTRADAY_SCALE, K.OVERNIGHT_SCALE):
        lookback = (
            bound.intraday_lookback if component is K.INTRADAY_SCALE else bound.overnight_lookback
        )
        allowed = {
            S.UNINITIALIZED: key == "" and arity == 0,
            S.WARM_UP: key == "" and 0 < arity < lookback,
            S.VALUE: key == "" and arity == lookback,
        }
    elif component is K.SLOT_VOLUME_BASELINE:
        minute, _, session = key.partition("@")
        canonical = minute in bound.minutes  # never int() of an unbounded string
        allowed = {S.VALUE: canonical and _iso_date(session) and arity == 1}
    elif where in _WINDOWS:
        name, width = _WINDOWS[where]
        span = int(periods[name]) * width if name in periods else 0
        allowed = {
            S.VALUE: span > 0 and arity == width,
            S.WARM_UP: 0 < arity < span and arity % width == 0,
            S.UNINITIALIZED: span > 0 and arity == 0,
        }
    elif where == (K.ADX, "bar"):
        allowed = {S.VALUE: "adx_period" in periods and arity == 2}
    elif where == (K.BOLLINGER, ""):
        window = int(periods.get("bollinger_period", 0))
        allowed = {S.VALUE: window > 0 and arity == window, S.WARM_UP: 0 < arity < window}
    elif entry.component in (K.SESSION_VWAP, K.PRIOR_SESSION_ATR_MEAN):
        kind, _, session = entry.key.rpartition("@")
        size = _SESSION_ARITY.get((entry.component, kind), 0)
        user = F.VOLUME_WEIGHTED_ANCHOR if entry.component is K.SESSION_VWAP else F.VOLATILITY_STATE
        live = user in enabled and size > 0 and _iso_date(session)
        allowed = {S.VALUE: live and arity == size, S.UNAVAILABLE: live and arity == 0}
    else:
        return False  # no carried-indicator layout for this component
    finite = all(map(math.isfinite, entry.values))
    return allowed.get(entry.status, False) and finite and _in_domain(entry)


def _whole(number: float) -> bool:
    return number >= 0 and float(number).is_integer()


def _in_domain(entry: StateEntry) -> bool:
    """Definitional domains and per-entry identities: only values the module itself produces.

    No negative magnitude, price or count; DX and ADX within [0, 100]; no traded value without
    traded volume, no ATR sum over zero bars, and no warm-up pair with both members positive.
    """
    values, component = entry.values, entry.component
    if component in (K.INTRADAY_SCALE, K.OVERNIGHT_SCALE):
        return True  # log returns of either sign
    if component in (K.EMA, K.BOLLINGER, K.PREVIOUS_CLOSE, K.PREVIOUS_SESSION_CLOSE):
        return all(x > 0 for x in values)  # closes and their average are prices
    if component is K.ADX and entry.key == "bar":
        return values[1] > 0 and values[0] >= values[1]  # (high, low)
    if component is K.ADX and entry.key == "dx":
        return all(0 <= x <= 100 for x in values)
    if component is K.SESSION_VWAP and values:
        traded, volume, minute = values
        return traded >= 0 and volume >= 0 and _whole(minute) and (volume > 0 or traded == 0)
    if component is K.PRIOR_SESSION_ATR_MEAN and entry.key.startswith("running@") and values:
        total, count, minute, closed = values
        sized = total >= 0 and _whole(count) and (count > 0 or total == 0)
        return sized and _whole(minute) and closed in (0.0, 1.0)
    if entry.status is S.WARM_UP and (component is K.RSI or entry.key == "dm"):
        pairs = zip(values[0::2], values[1::2], strict=True)  # a gain or a loss; +DM or -DM
        return all(a >= 0 and b >= 0 and (a == 0 or b == 0) for a, b in pairs)
    return all(x >= 0 for x in values)  # true ranges, slot volumes, averages, sums and means


def _open_state(state: CarriedState | None, symbol: str, bound: _Bound, *, take: bool) -> _State:
    """Validate carried state and return its working state.

    The working state of the state this thread last opened or produced under ``bound`` is
    reused, checking again only its entries never checked and its session aggregates: the
    only checks a fresh open of it could still fail, since a produced state carries the
    bound's digests, one entry per (component, key) and every single. ``take`` hands the
    working state to a caller that mutates it, so it is never reused again.
    """
    if state is None:  # typed_uninitialized: no numeric seed for any component
        singles = {k: StateEntry(k, "", S.UNINITIALIZED, (), 0) for k in _SINGLES}
        return _State(singles, {}, {}, {})
    if state.schema_version != STATE_SCHEMA_VERSION or state.symbol != symbol:
        raise SchemaMismatch("carried state schema or symbol differs from the request")
    opened = _MEMO.opened
    if opened is not None and opened.state is state and opened.bound is bound:
        _check_layout(opened.unchecked, bound)
        _check_aggregates(opened.working.others)
        _MEMO.opened = None if take else opened._replace(unchecked=())
        return opened.working
    carried = (state.field_atom_sha256, state.calendar_sha256, state.session_carry_sha256)
    for section, digest, expected in zip(_IDENTITY, carried, bound.identity, strict=True):
        if digest != expected:
            raise ConfigMismatch(f"carried state was produced under another {section} section")
    keys = [(item.component, item.key) for item in state.entries]
    if len(set(keys)) != len(keys):  # a dict would let the last copy silently win
        raise SchemaMismatch("carried state repeats a (component, key) in mst-carried-state/1")
    _check_layout(state.entries, bound)  # one layout predicate, before any single or slot is read
    singles = {item.component: item for item in state.entries if item.component in _SINGLES}
    if len(singles) != len(_SINGLES):
        raise SchemaMismatch("carried state lacks a required component")
    slots = {item.key: item for item in state.entries if item.component is K.SLOT_VOLUME_BASELINE}
    others = {
        (item.component, item.key): item
        for item in state.entries
        if item.component not in _SINGLES and item.component is not K.SLOT_VOLUME_BASELINE
    }
    _check_aggregates(others)
    days: dict[str, set[str]] = {}
    for key in slots:
        days.setdefault(_session_of(key), set()).add(key)
    working = _State(singles, slots, others, days)
    if not take:
        _MEMO.opened = _Opened(state, bound, working, ())
    return working


def _check_layout(entries: Sequence[StateEntry], bound: _Bound) -> None:
    for item in entries:
        if not _well_formed(item, bound):
            label = f"{item.component.value}[{item.key}] {item.status.value}/{len(item.values)}"
            raise SchemaMismatch(f"carried {label} does not fit mst-carried-state/1")


def _check_aggregates(others: dict[tuple[StateComponent, str], StateEntry]) -> None:
    mean_keys = sorted(k for c, k in others if c is K.PRIOR_SESSION_ATR_MEAN)
    running = [k for k in mean_keys if k.startswith("running@")]
    prior = [k for k in mean_keys if k.startswith("prior@")]
    vwap = [k for c, k in others if c is K.SESSION_VWAP]
    ordered = not (running and prior) or _session_of(prior[0]) < _session_of(running[0])
    if max(len(running), len(prior), len(vwap)) > 1 or not ordered:
        raise SchemaMismatch(
            "carried session aggregates must be single and ordered in mst-carried-state/1"
        )


def _check_context(context: BarContext, symbol: str, bound: _Bound) -> None:
    if context.symbol != symbol:
        raise SchemaMismatch("one call serves exactly one symbol")
    if context.calendar_id != bound.calendar_id:
        raise CalendarMismatch(f"bar calendar {context.calendar_id} is not {bound.calendar_id}")
    if context.session_minute > bound.max_minute:
        raise SchemaMismatch(
            f"session_minute {context.session_minute} is past the calendar's "
            f"max_session_minute {bound.max_minute}"
        )


def _session_of(key: str) -> str:
    return key.partition("@")[2]


_DATED = frozenset(
    {
        K.PREVIOUS_CLOSE,
        K.PREVIOUS_SESSION_CLOSE,
        K.SLOT_VOLUME_BASELINE,
        K.SESSION_VWAP,
        K.PRIOR_SESSION_ATR_MEAN,
    }
)


def _refuse_later(state: _State, context: BarContext) -> None:
    """Refuse any carried entry keyed to a session after the bar's, or strictly between the
    clock's previous session and the bar's, where the clock has none (keys are strict ISO)."""
    today = context.session_date.isoformat()
    previous = context.previous_session_date.isoformat()

    def late(session: str) -> bool:
        return session > previous and session != today

    keyed = (*state.singles.values(), *state.others.values())
    if not any(map(late, state.days)) and not any(
        late(entry.key.rpartition("@")[2]) for entry in keyed if entry.component in _DATED
    ):
        return
    entry = next(  # the first in entry order, as a scan of every entry names it
        entry
        for entry in (*state.singles.values(), *state.slots.values(), *state.others.values())
        if entry.component in _DATED and late(entry.key.rpartition("@")[2])
    )
    session = entry.key.rpartition("@")[2]
    when = "after" if session > today else "between the clock's previous session and"
    raise SchemaMismatch(
        f"carried {entry.component.value}[{entry.key}] is dated {when} the bar's session "
        "(mst-carried-state/1)"
    )


def _close(entry: StateEntry, in_scope: bool) -> FieldValue:
    return FieldValue(S.VALUE, entry.values[0]) if in_scope and entry.values else _UNAVAILABLE


def _scale(entry: StateEntry, bound: _Bound) -> FieldValue:
    intraday = entry.component is K.INTRADAY_SCALE
    lookback = bound.intraday_lookback if intraday else bound.overnight_lookback
    window = entry.values[-lookback:]
    if len(window) < lookback:
        return FieldValue(S.WARM_UP if window else S.UNINITIALIZED, None)
    squares = (r * r for r in window)
    total = math.fsum(squares) if intraday and bound.intraday_fsum else sum(squares)
    return FieldValue(S.VALUE, math.sqrt(total / lookback))


def _baseline(context: BarContext, state: _State, bound: _Bound) -> FieldValue:
    today = context.session_date.isoformat()
    prior = sorted(s for s in state.days if s < today)[-bound.sessions :]
    keys = (f"{context.session_minute}@{session}" for session in prior)
    volumes = [state.slots[key].values[0] for key in keys if key in state.slots]
    if len(volumes) < bound.min_eligible:
        return FieldValue(S.WARM_UP if volumes else S.UNINITIALIZED, None)
    return FieldValue(S.VALUE, statistics.median(volumes))


def _crosses_gap(
    context: BarContext, previous: StateEntry, through: datetime | None, bound: _Bound
) -> bool:
    """Under "skip", whether the session's previous observed bar did not end where this one
    starts, so no one-bar difference is taken against it (c6)."""
    same_session = previous.key == context.session_date.isoformat()
    return bound.skip_gaps and same_session and through != context.bar_start


def _priors(context: BarContext, state: _State, bound: _Bound, crossed: bool) -> BarPriors:
    today = context.session_date.isoformat()
    previous, session_close = (
        state.singles[K.PREVIOUS_CLOSE],
        state.singles[K.PREVIOUS_SESSION_CLOSE],
    )
    # Only the clock's previous session's close: an older one spans an unobserved session close
    # or a session with no bars (FR-2/FR-23).
    last_session = context.previous_session_date.isoformat()
    return BarPriors(
        previous_close=_close(previous, previous.key == today and not crossed),
        previous_session_close=_close(session_close, session_close.key == last_session),
        intraday_scale=_scale(state.singles[K.INTRADAY_SCALE], bound),
        overnight_scale=_scale(state.singles[K.OVERNIGHT_SCALE], bound),
        volume_baseline=_baseline(context, state, bound),
    )


def _append(state: _State, component: StateComponent, value: float, lookback: int) -> None:
    window = (*state.singles[component].values, value)[-lookback:]
    status = S.VALUE if len(window) == lookback else S.WARM_UP
    state.singles[component] = StateEntry(component, "", status, window, len(window))


def _advance(bar: ObservedBar, priors: BarPriors, state: _State, bound: _Bound) -> None:
    context = bar.context
    today = context.session_date.isoformat()
    if priors.previous_close.value is not None:  # only same-session close-to-close returns
        _append(
            state,
            K.INTRADAY_SCALE,
            math.log(bar.close / priors.previous_close.value),
            bound.intraday_lookback,
        )
    if context.session_first and priors.previous_session_close.value is not None:
        _append(
            state,
            K.OVERNIGHT_SCALE,
            math.log(bar.open / priors.previous_session_close.value),
            bound.overnight_lookback,
        )
    close = (bar.close,)
    state.singles[K.PREVIOUS_CLOSE] = StateEntry(K.PREVIOUS_CLOSE, today, S.VALUE, close, 1)
    if context.session_last:
        component = K.PREVIOUS_SESSION_CLOSE
        state.singles[component] = StateEntry(component, today, S.VALUE, close, 1)
    key = f"{context.session_minute}@{today}"
    state.slots[key] = StateEntry(K.SLOT_VOLUME_BASELINE, key, S.VALUE, (bar.volume,), 1)
    state.days.setdefault(today, set()).add(key)
    for stale in sorted(state.days)[: -(bound.sessions + 1)]:  # keep sessions + 1 sessions
        for old in state.days.pop(stale):
            del state.slots[old]


# --- Primitive arithmetic (FR-2/FR-20) ------------------------------------------------------


def _standardize(raw: float, scale: FieldValue | None) -> FieldValue:
    if scale is None:
        return FieldValue(S.VALUE, raw)
    if scale.value is None:
        return FieldValue(scale.state, None)
    if scale.value == 0:
        return FieldValue(S.UNDEFINED, None)
    return FieldValue(S.VALUE, raw / scale.value)


def _exclusion(bar: ObservedBar) -> Exclusion | None:
    o, h, lo, cl, v = bar.open, bar.high, bar.low, bar.close, bar.volume
    start = bar.context.bar_start
    if not all(map(math.isfinite, (o, h, lo, cl, v))):
        reason, detail = ExclusionReason.MISSING_REQUIRED_INPUT, "non-finite OHLCV input"
    elif not (0 < lo <= min(o, cl) and max(o, cl) <= h and v >= 0):
        reason, detail = ExclusionReason.INCOHERENT_OHLC, "needs 0 < L <= min(O,C), max(O,C) <= H"
    else:
        return None
    return Exclusion(bar.context.symbol, start, reason, detail)


def _primitives(
    bar: ObservedBar, priors: BarPriors, specs: tuple[FieldSpec, ...]
) -> PrimitiveRecord:
    o, h, lo, cl = bar.open, bar.high, bar.low, bar.close
    scales = {N.INTRADAY_SCALE: priors.intraday_scale, N.OVERNIGHT_SCALE: priors.overnight_scale}
    normalizer = {item.field_id: item.normalizer for item in specs}

    def scaled(field_id: FieldId, raw: float) -> FieldValue:
        return _standardize(raw, scales.get(normalizer[field_id]))

    def gap(field_id: FieldId, prior: FieldValue) -> FieldValue:
        return _UNAVAILABLE if prior.value is None else scaled(field_id, math.log(o / prior.value))

    def vwap() -> FieldValue | None:
        if F.BAR_VWAP_OFFSET not in normalizer:
            return None
        if bar.bar_vwap is None:
            return FieldValue(S.MISSING, None)
        if not lo <= bar.bar_vwap <= h:
            return FieldValue(S.INVALID, None)
        return scaled(F.BAR_VWAP_OFFSET, math.log(bar.bar_vwap / cl))

    first = bar.context.session_first
    return PrimitiveRecord(
        context=bar.context,
        intraday_gap=None if first else gap(F.INTRADAY_GAP, priors.previous_close),
        overnight_gap=gap(F.OVERNIGHT_GAP, priors.previous_session_close) if first else None,
        body=scaled(F.BODY, math.log(cl / o)),
        upper_wick=scaled(F.UPPER_WICK, math.log(h / max(o, cl))),
        lower_wick=scaled(F.LOWER_WICK, math.log(min(o, cl) / lo)),
        volume=_volume(bar.volume, priors.volume_baseline),
        bar_vwap_offset=vwap(),
        relative_spread=None,
        top_of_book_imbalance=None,
        mid_change=None,
        halt_transition=bar.halt_transition,
    )


def _volume(volume: float, baseline: FieldValue) -> FieldValue:
    if volume == 0:
        return FieldValue(S.NO_TRADE, None)
    if baseline.value is None:
        return FieldValue(baseline.state, None)
    if baseline.value == 0:
        return FieldValue(S.UNDEFINED, None)
    return FieldValue(S.VALUE, math.log(volume / baseline.value))


# --- Conditioning indicators (FR-2) ---------------------------------------------------------
# Standard definitions; periods come from the bound registry only. A seeded recursion holds a
# WARM_UP window of observations, is seeded by their mean (or sum), then advances by its step.

_RESETTABLE = frozenset({K.EMA, K.ATR, K.RSI, K.ADX, K.BOLLINGER})
type _Step = Callable[[tuple[float, ...], tuple[float, ...]], tuple[float, ...]]


def _wilder(n: int) -> _Step:
    return lambda prev, x: tuple((p * (n - 1) + v) / n for p, v in zip(prev, x, strict=True))


def _seeded(
    entry: StateEntry | None, x: tuple[float, ...], period: int, step: _Step, *, total: bool
) -> tuple[AtomState, tuple[float, ...]]:
    if entry is not None and entry.status is S.VALUE:
        return S.VALUE, step(entry.values, x)
    window = (*(() if entry is None else entry.values), *x)
    width = len(x)
    if len(window) < period * width:
        return S.WARM_UP, window
    sums = tuple(sum(window[i::width]) for i in range(width))
    return S.VALUE, sums if total else tuple(s / period for s in sums)


def _put(
    state: _State,
    component: StateComponent,
    key: str,
    status: AtomState,
    values: tuple[float, ...],
) -> StateEntry:
    entry = StateEntry(component, key, status, values, len(values))
    state.others[(component, key)] = entry
    return entry


def _first(entry: StateEntry) -> FieldValue:
    """The entry's leading value when VALUE, otherwise its typed state."""
    if entry.status is S.VALUE:
        return FieldValue(S.VALUE, entry.values[0])
    return FieldValue(entry.status, None)


def _session_atr_mean(
    state: _State, context: BarContext, atr: FieldValue, step: int, minimum: int
) -> StateEntry | None:
    """Roll a finished session's mean ATR into the denominator; accumulate today's.

    With ``minimum`` 0 a session's mean counts only with contiguous bar coverage from its
    session-first to its session-last bar and at least one VALUE ATR. With ``minimum`` n >= 1
    it counts with at least n VALUE ATR bars, whatever the gaps and whether its first or last
    bar was observed. Anything else leaves the next denominator UNAVAILABLE. Returns the mean
    of the clock's previous session, if carried; an older session's mean never counts.
    """
    component = K.PRIOR_SESSION_ATR_MEAN
    today = f"running@{context.session_date.isoformat()}"
    mine = {key: entry for (owner, key), entry in state.others.items() if owner is component}
    finished = next((k for k in mine if k.startswith("running@") and k != today), None)
    if finished is not None:
        run = mine[finished]
        for key in mine:
            del state.others[(component, key)]
        done = run.status is S.VALUE and (
            run.values[1] >= minimum if minimum else run.values[3] == 1 and run.values[1] > 0
        )
        key, status = f"prior@{_session_of(finished)}", S.VALUE if done else S.UNAVAILABLE
        _put(state, component, key, status, (run.values[0] / run.values[1],) if done else ())
    run = state.others.get((component, today))
    if run is None:
        live, total, count = context.session_first or minimum > 0, 0.0, 0.0
    else:
        live = run.status is S.VALUE and (
            minimum > 0 or context.session_minute == run.values[2] + step
        )
        total, count = run.values[:2] if live else (0.0, 0.0)
    if live:
        if atr.value is not None:
            total, count = total + atr.value, count + 1
        closed = 1.0 if context.session_last else 0.0
        _put(
            state, component, today, S.VALUE, (total, count, float(context.session_minute), closed)
        )
    else:
        _put(state, component, today, S.UNAVAILABLE, ())
    return state.others.get((component, f"prior@{context.previous_session_date.isoformat()}"))


def _conditioning(
    bar: ObservedBar, previous: StateEntry, state: _State, bound: _Bound, crossed: bool
) -> tuple[tuple[FieldId, FieldValue], ...]:
    """Conditioning fields of one bar; ``previous`` is the close entry before this bar and
    ``crossed`` withholds every difference against it (c6)."""
    context = bar.context
    today = context.session_date.isoformat()
    enabled = {item.field_id for item in bound.specs}
    needed = {component for f in enabled for component in _NEEDS.get(f, ())}
    fresh = _RESETTABLE - bound.carry if previous.key != today else frozenset()
    for stale in [key for key in state.others if key[0] in fresh]:
        del state.others[stale]  # a new session restarts every state not in session_carry
    close = previous.values[0] if previous.values and not crossed else None
    step = (context.bar_end - context.bar_start) // timedelta(minutes=1)
    span = bar.high - bar.low
    out: dict[FieldId, FieldValue] = {}

    def period(name: str) -> int:
        return int(bound.periods[name])

    def prior_close(component: StateComponent) -> float | None:
        return None if component in fresh else close

    atr = _UNAVAILABLE
    if K.ATR in needed:
        n, pc = period("atr_period"), prior_close(K.ATR)
        tr = span if pc is None else max(span, abs(bar.high - pc), abs(bar.low - pc))
        old = state.others.get((K.ATR, ""))
        atr = _first(_put(state, K.ATR, "", *_seeded(old, (tr,), n, _wilder(n), total=False)))
    if F.TREND_DIRECTION in enabled:
        m = period("ema_period")
        alpha = 2 / (m + 1)

        def ema_step(prev: tuple[float, ...], x: tuple[float, ...]) -> tuple[float, ...]:
            return (alpha * x[0] + (1 - alpha) * prev[0],)

        old = state.others.get((K.EMA, ""))
        ema = _first(_put(state, K.EMA, "", *_seeded(old, (bar.close,), m, ema_step, total=False)))
        out[F.TREND_DIRECTION] = (
            FieldValue(S.WARM_UP, None)
            if ema.value is None
            else _standardize(bar.close - ema.value, atr)
        )
    if F.MOMENTUM in enabled:
        n, pc = period("rsi_period"), prior_close(K.RSI)
        rsi = state.others.get((K.RSI, ""))
        if pc is not None:
            change = bar.close - pc
            gain_loss = (max(change, 0.0), max(-change, 0.0))
            rsi = _put(state, K.RSI, "", *_seeded(rsi, gain_loss, n, _wilder(n), total=False))
        rsi = rsi or _put(state, K.RSI, "", S.UNINITIALIZED, ())
        if rsi.status is not S.VALUE:
            out[F.MOMENTUM] = FieldValue(rsi.status, None)
        else:
            gain, loss = rsi.values
            total = gain + loss  # ratio first, so the value never exceeds 100
            out[F.MOMENTUM] = (
                FieldValue(S.UNDEFINED, None)
                if total == 0
                else FieldValue(S.VALUE, 100 * (gain / total))
            )
    if F.TREND_STRENGTH in enabled:
        n = period("adx_period")
        last = None if crossed else state.others.get((K.ADX, "bar"))
        if last is not None:
            up, down = bar.high - last.values[0], last.values[1] - bar.low
            moves = (up if up > max(down, 0.0) else 0.0, down if down > max(up, 0.0) else 0.0)

            def smooth(prev: tuple[float, ...], x: tuple[float, ...]) -> tuple[float, ...]:
                return tuple(p - p / n + v for p, v in zip(prev, x, strict=True))

            old = state.others.get((K.ADX, "dm"))
            dm = _put(state, K.ADX, "dm", *_seeded(old, moves, n, smooth, total=True))
            if dm.status is S.VALUE and sum(dm.values) > 0:  # +DI/-DI share the smoothed TR
                plus, minus = dm.values
                dx = 100 * (abs(plus - minus) / (plus + minus))  # ratio first: <= 100
                old = state.others.get((K.ADX, "dx"))
                _put(state, K.ADX, "dx", *_seeded(old, (dx,), n, _wilder(n), total=False))
        _put(state, K.ADX, "bar", S.VALUE, (bar.high, bar.low))
        adx = state.others.get((K.ADX, "dx"))
        warming = S.WARM_UP if (K.ADX, "dm") in state.others else S.UNINITIALIZED
        out[F.TREND_STRENGTH] = (
            _first(adx) if adx is not None and adx.status is S.VALUE else FieldValue(warming, None)
        )
    if F.RANGE_POSITION in enabled:
        p, width = period("bollinger_period"), float(bound.periods["bollinger_width"])
        old = state.others.get((K.BOLLINGER, ""))
        window = (*(() if old is None else old.values), bar.close)[-p:]
        full = len(window) == p
        _put(state, K.BOLLINGER, "", S.VALUE if full else S.WARM_UP, window)
        if not full:
            out[F.RANGE_POSITION] = FieldValue(S.WARM_UP, None)
        else:
            mean = sum(window) / p
            sd = math.sqrt(sum((x - mean) * (x - mean) for x in window) / p)  # population sigma
            band = FieldValue(S.VALUE, 2 * width * sd)  # a flat window is UNDEFINED
            out[F.RANGE_POSITION] = _standardize(bar.close - (mean - width * sd), band)
    if F.VOLATILITY_LEVEL in enabled:
        sigma = _scale(state.singles[K.INTRADAY_SCALE], bound)
        if sigma.value is None:
            out[F.VOLATILITY_LEVEL] = sigma
        elif sigma.value == 0:
            out[F.VOLATILITY_LEVEL] = FieldValue(S.UNDEFINED, None)
        else:
            out[F.VOLATILITY_LEVEL] = FieldValue(S.VALUE, math.log(sigma.value))
    if F.VOLATILITY_STATE in enabled:
        prior = _session_atr_mean(state, context, atr, step, bound.min_prior_bars)
        if prior is None or prior.status is not S.VALUE:
            out[F.VOLATILITY_STATE] = _UNAVAILABLE
        elif atr.value is None:
            out[F.VOLATILITY_STATE] = atr
        else:
            out[F.VOLATILITY_STATE] = _standardize(atr.value, _first(prior))
    if F.VOLUME_WEIGHTED_ANCHOR in enabled:
        for stale in [k for k in state.others if k[0] is K.SESSION_VWAP and k[1] != today]:
            del state.others[stale]
        run = state.others.get((K.SESSION_VWAP, today))
        if run is None:  # session-to-date coverage starts only at the session-first bar
            live, traded, volume = context.session_first, 0.0, 0.0
        else:
            live = run.status is S.VALUE and context.session_minute == run.values[2] + step
            traded, volume = run.values[:2] if live else (0.0, 0.0)
        source = bar.bar_vwap
        if live and source is not None and bar.low <= source <= bar.high:
            traded, volume = traded + source * bar.volume, volume + bar.volume
            values = (traded, volume, float(context.session_minute))
            _put(state, K.SESSION_VWAP, today, S.VALUE, values)
            if atr.value is None:
                out[F.VOLUME_WEIGHTED_ANCHOR] = atr
            elif volume == 0:  # no volume traded yet: the session VWAP is undefined
                out[F.VOLUME_WEIGHTED_ANCHOR] = FieldValue(S.UNDEFINED, None)
            else:
                out[F.VOLUME_WEIGHTED_ANCHOR] = _standardize(bar.close - traded / volume, atr)
        else:
            _put(state, K.SESSION_VWAP, today, S.UNAVAILABLE, ())
            out[F.VOLUME_WEIGHTED_ANCHOR] = _UNAVAILABLE
    # Higher-timeframe context and regime have no admitted source, so they stay UNAVAILABLE.
    return tuple(
        (item.field_id, out.get(item.field_id, _UNAVAILABLE))
        for item in bound.specs
        if item.membership is SchemaMembership.CONDITIONING
    )


# --- Entry points ---------------------------------------------------------------------------


def compute_fields(
    bars: Sequence[ObservedBar],
    binding: ConfigBinding,
    *,
    state: CarriedState | None,
    daily_context: Sequence[DailyContextObservation],
) -> FieldComputation:
    """Causally compute one symbol's fields and carried state (FR-2/FR-3/FR-20/FR-23).

    Refuses carried state whose identity digests differ from the binding (ConfigMismatch)."""
    return _compute(bars, binding, state, daily_context, None)


def compute_fields_with_priors(
    bars: Sequence[ObservedBar],
    binding: ConfigBinding,
    *,
    state: CarriedState | None,
    daily_context: Sequence[DailyContextObservation],
) -> tuple[FieldComputation, tuple[BarPriors, ...]]:
    """:func:`compute_fields`, plus the causal priors of every input bar.

    Returns ``(computation, priors)``: ``computation`` equals ``compute_fields`` with the same
    arguments, and ``priors[i]`` belongs to ``bars[i]``, an excluded bar included (one entry
    per input bar, so ``len(priors) == len(bars)``). It equals what
    ``next_priors(bars[i].context, s, binding)`` returns for ``s`` the state ``compute_fields``
    returns after ``bars[:i]``. With ``state`` None the first bar's priors are those of a state
    whose every component is UNINITIALIZED. The same refusals apply as in ``compute_fields``.
    """
    priors: list[BarPriors] = []
    computation = _compute(bars, binding, state, daily_context, priors)
    return computation, tuple(priors)


def _compute(
    bars: Sequence[ObservedBar],
    binding: ConfigBinding,
    state: CarriedState | None,
    daily_context: Sequence[DailyContextObservation],
    priors_out: list[BarPriors] | None,
) -> FieldComputation:
    bound = _computable(binding)
    if state is None and not bars:
        raise SchemaMismatch("supply a bar or carried state to identify the symbol")
    if len({bar.price_basis for bar in bars}) > 1:  # fields are scale-free within one scale only
        raise SchemaMismatch("every bar in one call must share one price_basis")
    symbol = bars[0].context.symbol if state is None else state.symbol
    for observation in daily_context:  # typed adapter output; never a value source here
        if observation.symbol != symbol:
            raise SchemaMismatch("daily context must belong to the call's symbol")
        if observation.status is S.VALUE or observation.close is not None:
            raise UnsupportedSetting(
                "daily_context: a positive daily close needs admitted evidence"
            )
    working = _open_state(state, symbol, bound, take=True)
    through: datetime | None = None if state is None else state.through
    cursor = through
    for bar in bars:
        _check_context(bar.context, symbol, bound)
        if cursor is not None and bar.context.bar_start < cursor:
            raise SchemaMismatch("bars must follow the carried state and each other in time")
        cursor = bar.context.bar_end
    computed: list[BarFields] = []
    exclusions: list[Exclusion] = []
    for bar in bars:
        _refuse_later(working, bar.context)
        previous = working.singles[K.PREVIOUS_CLOSE]
        crossed = _crosses_gap(bar.context, previous, through, bound)
        exclusion = _exclusion(bar)
        if exclusion is not None:
            exclusions.append(exclusion)
            if priors_out is not None:  # what next_priors returns before an excluded bar
                priors_out.append(_priors(bar.context, working, bound, crossed))
            continue
        priors = _priors(bar.context, working, bound, crossed)
        if priors_out is not None:
            priors_out.append(priors)
        record = _primitives(bar, priors, bound.specs)
        _advance(bar, priors, working, bound)
        conditioning = _conditioning(
            bar, previous, working, bound, crossed and bound.skip_indicators
        )
        computed.append(BarFields(record, conditioning, False))
        through = bar.context.bar_end
    # The dicts in the order a fresh open of the produced state builds them, so a reopen of it
    # names the same entry in any refusal.
    singles = {k: working.singles[k] for k in _SINGLES}
    slots = {key: working.slots[key] for key in sorted(working.slots)}
    others = {key: working.others[key] for key in sorted(working.others)}
    entries = (*singles.values(), *slots.values(), *others.values())
    field_atom, calendar, carry = bound.identity
    carried = CarriedState(
        STATE_SCHEMA_VERSION, symbol, field_atom, calendar, carry, through, entries
    )
    inherited = set() if state is None else set(map(id, state.entries))  # checked on open
    unchecked = tuple(item for item in entries if id(item) not in inherited)
    _MEMO.opened = _Opened(carried, bound, _State(singles, slots, others, working.days), unchecked)
    return FieldComputation(tuple(computed), carried, tuple(exclusions))


def next_priors(context: BarContext, state: CarriedState, binding: ConfigBinding) -> BarPriors:
    """Return the causal priors for the bar described by ``context``.

    Refuses carried state whose identity digests differ from the binding (ConfigMismatch)."""
    bound = _computable(binding)
    working = _open_state(state, context.symbol, bound, take=False)
    _check_context(context, state.symbol, bound)
    _refuse_later(working, context)
    crossed = _crosses_gap(context, working.singles[K.PREVIOUS_CLOSE], state.through, bound)
    return _priors(context, working, bound, crossed)
