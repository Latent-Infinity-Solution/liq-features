"""UNIT tests for the FR-2 scale-free primitive record and conditioning availability.

Every observed bar here is one neutral UNIT record with explicit neutral carried state; no
OHLCV or bar-shaped series is built. Expected values follow the FR-2 formulas directly.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import date, datetime, timedelta

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import fields, inversion

from .unit_builders.fr_1 import (
    EARLIER,
    EARLIEST,
    LATER,
    MINUTE,
    NO_BARS,
    PRIOR,
    REQUIRED_PRIMITIVES,
    SESSION,
    T0,
    F,
    S,
    bar,
    bind,
    compute,
    config,
    context,
    reference,
    spec,
    state,
    typed,
    value,
)


def _primitive(result: c.FieldComputation) -> c.PrimitiveRecord:
    assert result.exclusions == ()
    (only,) = result.fields
    return only.primitive


def test_reference_gap_primitives_are_separately_scoped_and_scaled() -> None:
    specs = {item.field_id: item for item in reference()}
    intraday, overnight = specs[F.INTRADAY_GAP], specs[F.OVERNIGHT_GAP]
    assert intraday.presence is c.PresencePredicate.NON_SESSION_FIRST
    assert overnight.presence is c.PresencePredicate.SESSION_FIRST_ONLY
    assert intraday.normalizer is c.Normalizer.INTRADAY_SCALE
    assert overnight.normalizer is c.Normalizer.OVERNIGHT_SCALE
    assert c.StateComponent.PREVIOUS_CLOSE in intraday.carried_state
    assert c.StateComponent.INTRADAY_SCALE in intraday.carried_state
    assert c.StateComponent.PREVIOUS_SESSION_CLOSE in overnight.carried_state
    assert c.StateComponent.OVERNIGHT_SCALE in overnight.carried_state
    assert c.StateComponent.INTRADAY_SCALE not in overnight.carried_state


def test_non_first_bar_primitives_follow_the_fr2_formulas() -> None:
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, SESSION),
        intraday=(2.0, 2.0),  # UNIT: sigma_in = 2.0
        overnight=(4.0, 4.0),
        slots={(MINUTE, PRIOR): 2.0},
    )
    item = bar(4.0, 8.0, 1.0, 2.0, 4.0, halt=c.HaltTransition.RESUME)  # UNIT
    result = compute(cfg, item, carried)
    record = _primitive(result)
    assert record.overnight_gap is None
    assert record.intraday_gap == value(math.log(4.0 / 2.0) / 2.0)
    assert record.body == value(math.log(2.0 / 4.0) / 2.0)
    assert record.upper_wick == value(math.log(8.0 / 4.0) / 2.0)
    assert record.lower_wick == value(math.log(2.0 / 1.0) / 2.0)
    assert record.volume == value(math.log(4.0 / 2.0))
    assert record.bar_vwap_offset is None
    assert record.relative_spread is None
    (only,) = result.fields
    assert record.halt_transition is c.HaltTransition.RESUME
    assert only.regime_change is False
    assert only.conditioning == ()
    assert record.context == item.context


def test_session_first_bar_uses_the_overnight_gap_and_its_own_scale() -> None:
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, PRIOR),
        session_close=(2.0, PRIOR),
        intraday=(2.0, 2.0),
        overnight=(4.0, 4.0),  # UNIT: sigma_on = 4.0
    )
    record = _primitive(compute(cfg, bar(4.0, 4.0, 4.0, 4.0, first=True), carried))
    assert record.intraday_gap is None
    assert record.overnight_gap == value(math.log(4.0 / 2.0) / 4.0)
    assert record.body == value(0.0)


def test_gaps_without_their_scoped_prior_close_are_unavailable_not_zero() -> None:
    cfg = config()
    carried = state(cfg, previous_close=(2.0, PRIOR), intraday=(2.0, 2.0), overnight=(4.0, 4.0))
    later = _primitive(compute(cfg, bar(), carried))  # the session-first bar was never admitted
    assert later.intraday_gap == typed(S.UNAVAILABLE)
    first = _primitive(compute(cfg, bar(first=True), carried))  # no completed-session close
    assert first.overnight_gap == typed(S.UNAVAILABLE)


def test_volume_baseline_is_the_prior_session_same_slot_median() -> None:
    cfg = config()
    carried = state(
        cfg,
        slots={
            (MINUTE, EARLIEST): 100.0,  # outside the two most recent prior sessions
            (MINUTE, EARLIER): 1.0,
            (MINUTE, PRIOR): 4.0,
            (MINUTE + 5, PRIOR): 50.0,  # another slot
        },
    )
    record = _primitive(compute(cfg, bar(v=5.0), carried))
    assert record.volume == value(math.log(5.0 / 2.5))


@pytest.mark.parametrize(
    ("slots", "min_eligible", "volume", "expected"),
    [
        ({}, 1, 1.0, S.UNINITIALIZED),
        ({(MINUTE + 5, PRIOR): 1.0}, 1, 1.0, S.UNINITIALIZED),
        ({(MINUTE, PRIOR): 1.0}, 2, 1.0, S.WARM_UP),
        ({(MINUTE, PRIOR): 1.0}, 1, 0.0, S.NO_TRADE),
        ({}, 1, 0.0, S.NO_TRADE),
    ],
)
def test_volume_short_history_and_no_trade_stay_typed(
    slots: dict, min_eligible: int, volume: float, expected: c.AtomState
) -> None:
    cfg = config(volume_baseline=c.VolumeBaselineSettings(2, min_eligible, "observed_slots_only"))
    record = _primitive(compute(cfg, bar(v=volume), state(cfg, slots=slots)))
    assert record.volume == typed(expected)


def _vwap_config() -> c.MstConfig:
    return config((*(spec(f) for f in REQUIRED_PRIMITIVES), spec(F.BAR_VWAP_OFFSET)))


@pytest.mark.parametrize(
    ("vwap", "expected"),
    [
        (None, typed(S.MISSING)),
        (0.5, typed(S.INVALID)),  # below the bar low
        (9.0, typed(S.INVALID)),  # above the bar high
        (float("nan"), typed(S.INVALID)),
        (3.0, value(math.log(3.0 / 2.0) / 2.0)),
    ],
)
def test_bar_vwap_offset_uses_only_an_actual_coherent_source_vwap(
    vwap: float | None, expected: c.FieldValue
) -> None:
    cfg = _vwap_config()
    carried = state(cfg, previous_close=(2.0, SESSION), intraday=(2.0, 2.0))
    record = _primitive(compute(cfg, bar(4.0, 8.0, 1.0, 2.0, vwap=vwap), carried))
    assert record.bar_vwap_offset == expected


@pytest.mark.parametrize(
    ("prices", "reason"),
    [
        ((1.0, 0.5, 0.5, 1.0, 1.0), c.ExclusionReason.INCOHERENT_OHLC),  # high below open
        ((1.0, 2.0, 1.5, 2.0, 1.0), c.ExclusionReason.INCOHERENT_OHLC),  # low above open
        ((0.0, 1.0, 0.0, 1.0, 1.0), c.ExclusionReason.INCOHERENT_OHLC),  # non-positive price
        ((1.0, 1.0, 1.0, 1.0, -1.0), c.ExclusionReason.INCOHERENT_OHLC),  # negative volume
        ((1.0, 1.0, 1.0, float("nan"), 1.0), c.ExclusionReason.MISSING_REQUIRED_INPUT),
        ((1.0, 1.0, 1.0, 1.0, float("inf")), c.ExclusionReason.MISSING_REQUIRED_INPUT),
    ],
)
def test_incoherent_or_missing_required_inputs_are_recorded_exclusions(
    prices: tuple[float, float, float, float, float], reason: c.ExclusionReason
) -> None:
    cfg = config()
    carried = state(cfg, previous_close=(1.0, SESSION), intraday=(2.0, 2.0))
    item = bar(*prices)
    result = compute(cfg, item, carried)
    assert result.fields == ()
    (exclusion,) = result.exclusions
    assert (exclusion.symbol, exclusion.bar_start, exclusion.reason) == (
        "UNIT",
        item.context.bar_start,
        reason,
    )
    assert exclusion.detail
    assert set(result.state.entries) == set(carried.entries)
    assert result.state.through == carried.through


def test_conditioning_without_an_admitted_source_is_typed_unavailable() -> None:
    specs = (
        *(spec(f) for f in REQUIRED_PRIMITIVES),
        spec(F.HIGHER_TIMEFRAME_CONTEXT),
        spec(F.REGIME),
    )
    cfg = config(specs)
    (only,) = compute(cfg, bar()).fields
    assert only.conditioning == (
        (F.HIGHER_TIMEFRAME_CONTEXT, typed(S.UNAVAILABLE)),
        (F.REGIME, typed(S.UNAVAILABLE)),
    )


@pytest.mark.parametrize("field_id", [F.RELATIVE_SPREAD])  # quote fields need DS-2 (TC-6)
def test_fields_without_a_registered_computation_are_refused(field_id: c.FieldId) -> None:
    cfg = config((*(spec(f) for f in REQUIRED_PRIMITIVES), spec(field_id)))
    with pytest.raises(e.UnsupportedSetting, match=field_id.value):
        compute(cfg, bar())


@pytest.mark.parametrize("source", [c.RegimeSource.RULE_BASED, c.RegimeSource.FILTERED_HMM])
def test_unimplemented_regime_sources_are_refused(source: c.RegimeSource) -> None:
    cfg = config(regime_source=source)
    with pytest.raises(e.UnsupportedSetting, match="regime_source"):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())


def test_an_unobserved_session_close_leaves_the_next_overnight_gap_unavailable() -> None:
    # FR-2/FR-23: the overnight gap uses C_previous-session-close, the close of the prior
    # completed session. Carried state here shows bars of session PRIOR but a stored session
    # close from EARLIER (PRIOR's last bar was never observed), so no such close is known.
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, PRIOR),
        session_close=(1.0, EARLIER),
        intraday=(2.0, 2.0),
        overnight=(4.0, 4.0),
    )
    result = compute(cfg, bar(2.0, 2.0, 2.0, 2.0, first=True), carried)
    assert result.fields[0].primitive.overnight_gap == typed(S.UNAVAILABLE)
    windows = [
        item.values
        for item in result.state.entries
        if item.component is c.StateComponent.OVERNIGHT_SCALE
    ]
    assert windows == [(4.0, 4.0)]  # sigma_on is not advanced by a spanning gap
    assert fields.next_priors(context(first=True), carried, bind(cfg)).previous_session_close == (
        typed(S.UNAVAILABLE)
    )


def test_a_later_observed_session_in_slot_history_also_retires_an_older_session_close() -> None:
    # Mid-session D+1: slot history shows session PRIOR (D), the stored close is from EARLIER.
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, SESSION),
        session_close=(1.0, EARLIER),
        slots={(MINUTE, PRIOR): 1.0},
    )
    priors = fields.next_priors(context(), carried, bind(cfg))
    assert priors.previous_session_close == typed(S.UNAVAILABLE)


@pytest.mark.parametrize(
    ("previous", "close", "gap", "sigma_on"),
    [
        (NO_BARS, typed(S.UNAVAILABLE), typed(S.UNAVAILABLE), (4.0, 4.0)),
        (SESSION, value(1.0), value(0.0), (4.0, 0.0)),  # log(1 / 1) / 4, then appended
    ],
)
def test_the_previous_session_close_is_served_only_for_the_clocks_previous_session(
    previous: date, close: c.FieldValue, gap: c.FieldValue, sigma_on: tuple[float, ...]
) -> None:
    # FR-2/FR-23: a session with no bars leaves no key. The stored SESSION close serves LATER
    # only if the clock's previous session of LATER is SESSION; past NO_BARS it is stale.
    cfg = config()
    carried = state(
        cfg,
        previous_close=(1.0, SESSION),
        session_close=(1.0, SESSION),
        intraday=(2.0, 2.0),
        overnight=(4.0, 4.0),
    )
    item = bar(first=True, session=LATER, previous=previous, start=T0 + timedelta(days=2))
    result = compute(cfg, item, carried)
    assert result.fields[0].primitive.overnight_gap == gap
    windows = [
        x.values for x in result.state.entries if x.component is c.StateComponent.OVERNIGHT_SCALE
    ]
    assert windows == [sigma_on]  # sigma_on advances only over a known previous-session close
    assert fields.next_priors(item.context, carried, bind(cfg)).previous_session_close == close


def test_an_unobserved_opening_bar_leaves_the_first_observed_bar_in_intraday_scope() -> None:
    # FR-2/FR-22: the session-first predicate comes from the admitted session clock (the
    # session-origin bar), and the gap predicates are mutually exclusive. With the origin bar
    # unobserved, the first observed bar (bucket 1) is not session-first: it carries the intraday
    # slot, whose prior observed close is from another session, so that gap is UNAVAILABLE. The
    # session has no overnight gap, and neither scale advances on a cross-session return.
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, PRIOR),
        session_close=(2.0, PRIOR),
        intraday=(2.0, 2.0),
        overnight=(4.0, 4.0),
    )
    result = compute(cfg, bar(4.0, 4.0, 4.0, 4.0, minute=MINUTE), carried)
    record = result.fields[0].primitive
    assert record.overnight_gap is None
    assert record.intraday_gap == typed(S.UNAVAILABLE)
    scales = (c.StateComponent.INTRADAY_SCALE, c.StateComponent.OVERNIGHT_SCALE)
    windows = {e.component: e.values for e in result.state.entries if e.component in scales}
    assert windows == {scales[0]: (2.0, 2.0), scales[1]: (4.0, 4.0)}


# --- cross_gap_differences "skip": no intraday difference across a missing bar ------------
# Every price below is a made-up UNIT number, not market data.

GAP_AT = T0 - timedelta(minutes=5)  # UNIT: the previous bar ended one bucket before T0
SPANNED = value(math.log(4.0 / 2.0) / 2.0)  # log(O_t / C_prev) / sigma_in, with sigma_in 2


@pytest.mark.parametrize(
    ("rule", "through", "gap"),
    [
        ("skip", GAP_AT, typed(S.UNAVAILABLE)),
        ("skip", None, typed(S.UNAVAILABLE)),  # no carried bar end proves adjacency
        ("skip", T0, SPANNED),  # the previous bar is the immediately preceding bucket
        ("skip_primitives", GAP_AT, typed(S.UNAVAILABLE)),
        ("skip_primitives", T0, SPANNED),
        ("span", GAP_AT, SPANNED),
    ],
)
def test_skip_leaves_the_intraday_gap_after_a_missing_bar_unavailable(
    rule: str, through: datetime | None, gap: c.FieldValue
) -> None:
    cfg = config(cross_gap_differences=rule)
    carried = state(cfg, previous_close=(2.0, SESSION), intraday=(2.0, 2.0), through=through)
    item = bar(4.0, 8.0, 1.0, 3.0)
    result = compute(cfg, item, carried)
    record = _primitive(result)
    assert record.intraday_gap == gap
    assert record.body == value(math.log(3.0 / 4.0) / 2.0)  # within-bar primitives are unchanged
    skipped = gap.value is None
    windows = [
        x.values for x in result.state.entries if x.component is c.StateComponent.INTRADAY_SCALE
    ]
    assert windows == [(2.0, 2.0) if skipped else (2.0, math.log(3.0 / 2.0))]
    priors = fields.next_priors(item.context, carried, bind(cfg))
    assert priors.previous_close == (typed(S.UNAVAILABLE) if skipped else value(2.0))


def test_a_bar_after_a_missing_bar_refuses_inversion_under_skip() -> None:
    cfg = config(cross_gap_differences="skip")
    carried = state(cfg, previous_close=(2.0, SESSION), intraday=(2.0, 2.0), through=GAP_AT)
    item = bar(4.0, 8.0, 1.0, 3.0)
    record = _primitive(compute(cfg, item, carried))
    priors = fields.next_priors(item.context, carried, bind(cfg))
    with pytest.raises(e.PriorUnavailable) as caught:
        inversion.invert_primitives(record, priors)
    assert (caught.value.name, caught.value.state) == ("previous_close", S.UNAVAILABLE)
    anchored = dataclasses.replace(priors, previous_close=value(2.0))
    with pytest.raises(e.PriorUnavailable) as caught:  # the typed gap itself never inverts
        inversion.invert_primitives(record, anchored)
    assert (caught.value.name, caught.value.state) == (F.INTRADAY_GAP, S.UNAVAILABLE)
