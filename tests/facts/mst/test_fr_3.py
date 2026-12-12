"""UNIT tests for FR-3 causality, typed short history and refusal before computation.

Each observed bar is one neutral UNIT record with explicit neutral carried state; there is no
bar series. Settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
import math
import re
import sys
from collections.abc import Callable
from datetime import timedelta

import pytest

from liq.features.market_state_tokenizer import atoms, fields
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

from .unit_builders.fr_1 import (
    CALENDAR,
    EARLIER,
    EARLIEST,
    MINUTE,
    NEUTRAL_SHA,
    PRIOR,
    SESSION,
    STATE_SCHEMA,
    T0,
    F,
    S,
    bar,
    bind,
    compute,
    config,
    context,
    scale,
    state,
    typed,
    value,
)

_INCOHERENT = bar(1.0, 0.5, 0.5, 1.0)  # UNIT: would be an exclusion


def _with_field_atom(cfg: c.MstConfig, **changes: object) -> c.MstConfig:
    return dataclasses.replace(cfg, field_atom=dataclasses.replace(cfg.field_atom, **changes))


def _unbound_body_precision(cfg: c.MstConfig) -> c.MstConfig:
    specs = tuple(
        dataclasses.replace(
            item, atom=dataclasses.replace(item.atom, comparison_precision=c.UNBOUND)
        )
        if item.field_id is F.BODY
        else item
        for item in cfg.field_atom.fields  # ty: ignore[not-iterable]
    )
    return _with_field_atom(cfg, fields=specs)


_UNBOUND_CASES = [
    (lambda cfg: _with_field_atom(cfg, dtype=c.UNBOUND), "field_atom.dtype"),
    (
        lambda cfg: _with_field_atom(cfg, intraday_scale=scale(lookback=c.UNBOUND)),
        "field_atom.intraday_scale.lookback",
    ),
    (
        lambda cfg: _with_field_atom(cfg, overnight_scale=scale(initialization=c.UNBOUND)),
        "field_atom.overnight_scale.initialization",
    ),
    (_unbound_body_precision, "field_atom.fields[body].atom.comparison_precision"),
    (lambda cfg: dataclasses.replace(cfg, calendar=c.UNBOUND), "calendar"),
    (
        lambda cfg: dataclasses.replace(cfg, resource_limits=c.ResourceLimits(c.UNBOUND, 1, 1, 1)),
        "resource_limits.max_wall_seconds",
    ),
]


@pytest.mark.parametrize(("mutate", "path"), _UNBOUND_CASES)
def test_field_entry_points_refuse_unbound_settings_before_computation(
    mutate: object, path: str
) -> None:
    cfg = mutate(config())  # ty: ignore[call-non-callable]
    binding = bind(cfg)
    with pytest.raises(e.UnboundSetting) as caught:
        fields.compute_fields((_INCOHERENT,), binding, state=None, daily_context=())
    assert path in caught.value.settings
    with pytest.raises(e.UnboundSetting) as caught:
        fields.next_priors(context(), state(config()), binding)
    assert path in caught.value.settings


def test_field_entry_points_refuse_unbound_receipts_and_mismatched_identity() -> None:
    cfg = config()
    unbound = c.ConfigBinding(cfg, c.unbound_receipts())
    with pytest.raises(e.UnboundSetting):
        fields.compute_fields((_INCOHERENT,), unbound, state=None, daily_context=())
    mismatched = dataclasses.replace(
        bind(cfg), receipts=dataclasses.replace(bind(cfg).receipts, bound_config_sha256=NEUTRAL_SHA)
    )
    with pytest.raises(e.ConfigMismatch):
        fields.compute_fields((_INCOHERENT,), mismatched, state=None, daily_context=())
    with pytest.raises(e.ConfigMismatch):
        fields.next_priors(context(), state(cfg), mismatched)


@pytest.mark.parametrize(
    "changes",
    [
        {"dtype": c.NumericDtype.FLOAT32},
        {"causal_state_initialization": "prior_session_baseline"},
        {"intraday_scale": scale(estimator="ewma")},
        {"intraday_scale": scale(lookback=0)},
        {"intraday_scale": scale(lookback=True)},
        {"intraday_scale": scale(initialization="seed_with_first_return")},
        {"overnight_scale": scale(session_boundary_rule="reset")},
        {"overnight_scale": scale(zero_handling="floor")},
        {"mid_scale": scale()},
        {"volume_baseline": c.VolumeBaselineSettings(0, 1, "observed_slots_only")},
        {"volume_baseline": c.VolumeBaselineSettings(2, 0, "observed_slots_only")},
        {"volume_baseline": c.VolumeBaselineSettings(2, 3, "observed_slots_only")},
        {"volume_baseline": c.VolumeBaselineSettings(2, 1, "drop_early_close_sessions")},
    ],
)
def test_unsupported_scale_and_state_settings_are_refused_not_coerced(
    changes: dict[str, object],
) -> None:
    cfg = _with_field_atom(config(), **changes)
    with pytest.raises(e.UnsupportedSetting):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    with pytest.raises(e.UnsupportedSetting):
        fields.next_priors(context(), state(cfg), bind(cfg))


def test_a_symbol_without_history_starts_typed_uninitialized() -> None:
    cfg = config()
    item = bar(2.0, 2.0, 2.0, 2.0, 3.0)  # UNIT
    result = compute(cfg, item)
    (only,) = result.fields
    record = only.primitive
    assert record.intraday_gap == typed(S.UNAVAILABLE)
    for name in ("body", "upper_wick", "lower_wick", "volume"):
        assert getattr(record, name) == typed(S.UNINITIALIZED), name
    carried = result.state
    assert (carried.schema_version, carried.symbol, carried.through) == (
        STATE_SCHEMA,
        "UNIT",
        item.context.bar_end,
    )
    assert carried.field_atom_sha256 == c.section_sha256(cfg, "field_atom")
    first = compute(cfg, bar(first=True)).fields[0].primitive
    assert first.overnight_gap == typed(S.UNAVAILABLE)


def test_short_scale_history_is_warm_up_not_a_fabricated_scale() -> None:
    cfg = config()
    carried = state(cfg, previous_close=(1.0, SESSION), intraday=(2.0,))
    record = compute(cfg, bar(), carried).fields[0].primitive
    assert record.intraday_gap == typed(S.WARM_UP)
    assert record.body == typed(S.WARM_UP)


def test_next_priors_reports_the_causal_values_known_before_the_bar() -> None:
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, SESSION),
        session_close=(3.0, PRIOR),
        intraday=(2.0, 2.0),
        overnight=(4.0, 4.0),
        slots={(MINUTE, PRIOR): 2.0},
    )
    assert fields.next_priors(context(), carried, bind(cfg)) == c.BarPriors(
        previous_close=value(2.0),
        previous_session_close=value(3.0),
        intraday_scale=value(2.0),
        overnight_scale=value(4.0),
        volume_baseline=value(2.0),
    )
    empty = fields.next_priors(context(first=True), state(cfg), bind(cfg))
    assert empty == c.BarPriors(
        previous_close=typed(S.UNAVAILABLE),
        previous_session_close=typed(S.UNAVAILABLE),
        intraday_scale=typed(S.UNINITIALIZED),
        overnight_scale=typed(S.UNINITIALIZED),
        volume_baseline=typed(S.UNINITIALIZED),
    )


def _entry(carried: c.CarriedState, component: c.StateComponent) -> c.StateEntry:
    (only,) = [item for item in carried.entries if item.component is component]
    return only


def test_a_bar_is_standardized_by_scales_through_the_prior_bar_only() -> None:
    cfg = config()
    carried = state(cfg, previous_close=(2.0, SESSION), intraday=(2.0, 2.0), through=T0)
    result = compute(cfg, bar(2.0, 4.0, 2.0, 4.0), carried)  # UNIT
    record = result.fields[0].primitive
    assert record.body == value(math.log(4.0 / 2.0) / 2.0)  # the bar's own return is excluded
    assert record.intraday_gap == value(0.0)
    window = _entry(result.state, c.StateComponent.INTRADAY_SCALE)
    assert window.values == (2.0, math.log(4.0 / 2.0))  # oldest dropped at the lookback
    assert window.status is S.VALUE
    previous = _entry(result.state, c.StateComponent.PREVIOUS_CLOSE)
    assert (previous.key, previous.values, previous.status) == (
        SESSION.isoformat(),
        (4.0,),
        S.VALUE,
    )


def test_session_boundaries_update_only_their_own_scale_and_close() -> None:
    cfg = config()
    carried = state(
        cfg,
        previous_close=(2.0, PRIOR),
        session_close=(2.0, PRIOR),
        intraday=(2.0, 2.0),
        overnight=(4.0, 4.0),
    )
    result = compute(cfg, bar(4.0, 4.0, 4.0, 4.0, first=True), carried)
    assert _entry(result.state, c.StateComponent.OVERNIGHT_SCALE).values == (
        4.0,
        math.log(4.0 / 2.0),
    )
    assert _entry(result.state, c.StateComponent.INTRADAY_SCALE).values == (2.0, 2.0)
    closing = compute(cfg, bar(cl=1.0, last=True), state(cfg))
    session_close = _entry(closing.state, c.StateComponent.PREVIOUS_SESSION_CLOSE)
    assert (session_close.key, session_close.values) == (SESSION.isoformat(), (1.0,))


def test_slot_volume_history_keeps_only_the_sessions_the_baseline_can_use() -> None:
    cfg = config()  # TEST-ONLY: two prior sessions
    carried = state(
        cfg,
        slots={(MINUTE, EARLIEST): 1.0, (MINUTE, EARLIER): 1.0, (MINUTE, PRIOR): 1.0},
    )
    result = compute(cfg, bar(v=2.0), carried)
    slots = {
        item.key: item.values
        for item in result.state.entries
        if item.component is c.StateComponent.SLOT_VOLUME_BASELINE
    }
    assert slots == {
        f"{MINUTE}@{EARLIER.isoformat()}": (1.0,),
        f"{MINUTE}@{PRIOR.isoformat()}": (1.0,),
        f"{MINUTE}@{SESSION.isoformat()}": (2.0,),
    }


def test_a_bar_before_the_carried_state_cutoff_is_refused() -> None:
    cfg = config()
    carried = state(cfg, through=T0 + timedelta(minutes=10))
    with pytest.raises(e.SchemaMismatch):
        compute(cfg, bar(), carried)


@pytest.mark.parametrize(
    ("item", "carried_changes", "error"),
    [
        (bar(symbol="OTHER"), {}, e.SchemaMismatch),
        (bar(calendar="OTHER-CAL"), {}, e.CalendarMismatch),
        (bar(), {"sha": NEUTRAL_SHA}, e.ConfigMismatch),
        (bar(), {"schema": "mst-carried-state/0"}, e.SchemaMismatch),
    ],
)
def test_symbol_calendar_and_carried_state_identity_are_checked(
    item: c.ObservedBar, carried_changes: dict[str, object], error: type[Exception]
) -> None:
    cfg = config()
    carried = state(cfg, **carried_changes)  # ty: ignore[invalid-argument-type]
    with pytest.raises(error):
        compute(cfg, item, carried)
    with pytest.raises(error):
        fields.next_priors(item.context, carried, bind(cfg))


def _without_carry(cfg: c.MstConfig) -> c.MstConfig:
    return dataclasses.replace(cfg, state=c.StateSettings(frozenset(), 1))  # TEST-ONLY


def _other_clock(cfg: c.MstConfig) -> c.MstConfig:
    calendar = dataclasses.replace(CALENDAR, session_clock_id="UNIT-CLOCK-2")  # UNIT label
    return dataclasses.replace(cfg, calendar=calendar)


@pytest.mark.parametrize(
    ("other", "section"),
    [(_without_carry, "state.session_carry"), (_other_clock, "calendar")],
)
def test_carried_state_from_another_session_carry_or_calendar_is_refused(
    other: Callable[[c.MstConfig], c.MstConfig], section: str
) -> None:
    # The field_atom digest is equal under both changes; the state's own digests tell them.
    cfg = dataclasses.replace(config(), state=c.StateSettings(frozenset({c.StateComponent.EMA}), 1))
    produced = compute(cfg, bar()).state
    assert (produced.calendar_sha256, produced.session_carry_sha256) == (
        c.section_sha256(cfg, "calendar"),
        c.section_sha256(cfg, "state.session_carry"),
    )
    later = context(start=T0 + timedelta(minutes=5), minute=10)
    assert fields.next_priors(later, produced, bind(cfg)).previous_close == value(1.0)
    changed = other(cfg)
    assert c.section_sha256(changed, "field_atom") == produced.field_atom_sha256
    with pytest.raises(e.ConfigMismatch, match=f"another {re.escape(section)}"):
        compute(changed, bar(start=T0 + timedelta(minutes=5), minute=10), produced)
    with pytest.raises(e.ConfigMismatch, match=f"another {re.escape(section)}"):
        fields.next_priors(later, produced, bind(changed))


def test_carried_state_missing_a_component_is_refused() -> None:
    cfg = config()
    carried = state(cfg)
    partial = dataclasses.replace(carried, entries=carried.entries[1:])
    with pytest.raises(e.SchemaMismatch):
        compute(cfg, bar(), partial)


def test_typed_daily_context_is_accepted_but_a_positive_close_is_refused() -> None:
    # With the adapter in place a typed-unavailable observation is accepted, while a positive
    # daily close stays refused until admitted evidence exists (no SMA claim, FR-29).
    cfg = config()
    observation = c.DailyContextObservation(
        "UNIT", PRIOR, T0, None, S.UNAVAILABLE, "UNIT", NEUTRAL_SHA
    )
    result = fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=(observation,))
    assert len(result.fields) == 1
    positive = dataclasses.replace(observation, close=1.0, status=S.VALUE)  # UNIT neutral close
    with pytest.raises(e.UnsupportedSetting, match="daily_context"):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=(positive,))


def test_alphabet_fitting_refuses_records_outside_the_fit_window() -> None:
    cfg = config()
    item = compute(cfg, bar()).fields[0]
    inside = c.FitWindow(T0, T0 + timedelta(minutes=5))
    assert len(atoms.fit_alphabets((item,), bind(cfg), fit_window=inside)) == 6
    for window in (
        c.FitWindow(T0 + timedelta(minutes=5), T0 + timedelta(days=1)),  # starts after the bar
        c.FitWindow(T0 - timedelta(days=1), T0),  # ends at the bar start
        c.FitWindow(T0, T0 + timedelta(minutes=4)),  # ends before the bar end
    ):
        with pytest.raises(e.FitWindowViolation):
            atoms.fit_alphabets((item,), bind(cfg), fit_window=window)
    # A naive or empty window cannot reach the fit: FitWindow itself refuses at construction.
    with pytest.raises(e.SchemaMismatch):
        c.FitWindow(T0.replace(tzinfo=None), T0 + timedelta(days=1))
    with pytest.raises(e.SchemaMismatch):
        c.FitWindow(T0, T0)


def test_a_call_with_neither_bars_nor_state_names_no_symbol_and_is_refused() -> None:
    cfg = config()
    with pytest.raises(e.SchemaMismatch):
        fields.compute_fields((), bind(cfg), state=None, daily_context=())
    carried = state(cfg, previous_close=(1.0, SESSION))
    assert fields.compute_fields((), bind(cfg), state=carried, daily_context=()).state == carried


# --- the calendar's session-minute domain -------------------------------------------------


def _max_minute() -> int:
    bound = CALENDAR.max_session_minute
    assert bound is not None  # the UNIT calendar declares its domain
    return bound


def _with_slot(cfg: c.MstConfig, minute: str) -> c.CarriedState:
    base = state(cfg, previous_close=(1.0, SESSION))
    key = f"{minute}@{PRIOR.isoformat()}"
    slot = c.StateEntry(c.StateComponent.SLOT_VOLUME_BASELINE, key, S.VALUE, (1.0,), 1)
    return dataclasses.replace(base, entries=(*base.entries, slot))


def _refuses_slot(cfg: c.MstConfig, minute: str) -> None:
    carried = _with_slot(cfg, minute)
    with pytest.raises(e.SchemaMismatch, match="mst-carried-state/1"):
        compute(cfg, bar(), carried)
    with pytest.raises(e.SchemaMismatch, match="mst-carried-state/1"):
        fields.next_priors(context(), carried, bind(cfg))


@pytest.mark.parametrize(
    "minute",
    [lambda m: "1" * 4300, lambda m: "1" * 4301, lambda m: str(m + 1)],
    ids=["4300-digits", "4301-digits", "max-plus-one"],
)
def test_a_slot_minute_outside_the_calendar_domain_is_refused(
    minute: Callable[[int], str],
) -> None:
    # A slot key names a session minute: one past max_session_minute, or a huge one, is no slot.
    _refuses_slot(config(), minute(_max_minute()))


@pytest.mark.parametrize("limit", [0, 640])  # unlimited, and the smallest limit Python allows
def test_the_slot_minute_check_does_not_depend_on_the_int_digit_limit(limit: int) -> None:
    saved = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        _refuses_slot(config(), "1" * 4301)
    finally:
        sys.set_int_max_str_digits(saved)
    assert sys.get_int_max_str_digits() == saved


@pytest.mark.parametrize(
    "call",
    [
        lambda cfg, item: compute(cfg, item),
        lambda cfg, item: fields.next_priors(item.context, state(cfg), bind(cfg)),
    ],
    ids=["compute_fields", "next_priors"],
)
def test_a_context_past_the_calendar_domain_is_refused(
    call: Callable[[c.MstConfig, c.ObservedBar], object],
) -> None:
    item = bar(minute=_max_minute() + 1)
    with pytest.raises(e.SchemaMismatch, match="max_session_minute"):
        call(config(), item)


def test_a_calendar_without_a_session_minute_domain_is_unsupported() -> None:
    calendar = dataclasses.replace(CALENDAR, max_session_minute=None)
    cfg = dataclasses.replace(config(), calendar=calendar)
    with pytest.raises(e.UnsupportedSetting, match=r"calendar\.max_session_minute"):
        compute(cfg, bar())
    with pytest.raises(e.UnsupportedSetting, match=r"calendar\.max_session_minute"):
        fields.next_priors(context(), state(cfg), bind(cfg))


@pytest.mark.parametrize("minute", [lambda m: "0", lambda m: str(m)], ids=["zero", "max"])
def test_slot_minutes_inside_the_calendar_domain_are_accepted(
    minute: Callable[[int], str],
) -> None:
    cfg = config()
    carried = _with_slot(cfg, minute(_max_minute()))
    assert len(compute(cfg, bar(), carried).fields) == 1
    assert isinstance(fields.next_priors(context(), carried, bind(cfg)), c.BarPriors)


def test_a_context_at_the_calendar_bound_is_accepted() -> None:
    cfg = config()
    item = bar(minute=_max_minute())
    assert len(compute(cfg, item).fields) == 1
    assert isinstance(fields.next_priors(item.context, state(cfg), bind(cfg)), c.BarPriors)
