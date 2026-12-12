"""UNIT tests that stepping bar by bar and one batch call compute identical fields and state.

The bars are a short made-up UNIT path over six UNIT sessions, with one missing bar, one
incoherent (excluded) bar, one zero-volume bar and a few bars without a source VWAP. Numbers
are UNIT values, not market data. Settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
import math
import threading
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import fields
from liq.features.market_state_tokenizer import state as carried_io

from .unit_builders.fr_1 import (
    EARLIER,
    EARLIEST,
    PRIOR,
    REQUIRED_PRIMITIVES,
    SESSION,
    F,
    atom_settings,
    bar,
    bind,
    config,
    reference,
    spec,
    state,
)

K = c.StateComponent
# UNIT session clock: each day's previous session is the day before it in this tuple.
DAYS = (date(1999, 12, 27), date(1999, 12, 28), EARLIEST, EARLIER, PRIOR, SESSION)
BEFORE_FIRST = date(1999, 12, 24)  # UNIT: the first day's previous session, with no bars
LAST_MINUTE = 120  # UNIT session-last slot
MISSING = (2, 25)  # UNIT (day index, minute) with no bar
INCOHERENT = (3, 30)  # UNIT (day index, minute) whose high is below its body: excluded
NO_TRADE = (4, 10)  # UNIT (day index, minute) with zero volume
CONDITIONING = (
    F.VOLATILITY_LEVEL,
    F.VOLATILITY_STATE,
    F.TREND_DIRECTION,
    F.TREND_STRENGTH,
    F.MOMENTUM,
    F.RANGE_POSITION,
    F.VOLUME_WEIGHTED_ANCHOR,
)


def _series() -> tuple[c.ObservedBar, ...]:
    """The UNIT path: 25 five-minute bars per UNIT session, minus MISSING."""
    out: list[c.ObservedBar] = []
    close, i = 10.0, 0
    for k, day in enumerate(DAYS):
        opened = datetime.combine(day, time(15), UTC)  # UNIT session origin
        close *= 1 + 0.02 * math.sin(2.0 * k + 1)  # UNIT overnight move
        for minute in range(0, LAST_MINUTE + 5, 5):
            i += 1
            if (k, minute) == MISSING:
                continue
            o = close
            close = o * (1 + 0.01 * math.sin(1.7 * i))
            high, low = max(o, close) + 0.05 + 0.01 * (i % 3), min(o, close) - 0.04
            if (k, minute) == INCOHERENT:
                high = low
            out.append(
                bar(
                    o,
                    high,
                    low,
                    close,
                    0.0 if (k, minute) == NO_TRADE else 100.0 + (i * 37) % 50,
                    vwap=None if i % 11 == 0 else (high + low) / 2,
                    first=minute == 0,
                    last=minute == LAST_MINUTE,
                    session=day,
                    previous=DAYS[k - 1] if k else BEFORE_FIRST,
                    minute=minute,
                    start=opened + timedelta(minutes=minute),
                )
            )
    return tuple(out)


BARS = _series()


def _reference(field_id: c.FieldId) -> c.FieldSpec:
    (item,) = [x for x in reference() if x.field_id is field_id]
    return dataclasses.replace(item, atom=atom_settings())


def _config(cross: str = "span", minimum: int = 0) -> c.MstConfig:
    conditioning = tuple(_reference(f) for f in CONDITIONING)
    specs = (*(spec(f) for f in REQUIRED_PRIMITIVES), spec(F.BAR_VWAP_OFFSET), *conditioning)
    cfg = config(specs, cross_gap_differences=cross, volatility_state_min_prior_bars=minimum)
    carry = frozenset({K.ATR, K.EMA, K.RSI, K.ADX})  # BOLLINGER restarts each session
    return dataclasses.replace(cfg, state=c.StateSettings(carry, 1))  # TEST-ONLY


SETTINGS = [(cross, minimum) for cross in ("span", "skip", "skip_primitives") for minimum in (0, 2)]


class Stepped:
    """Every output of stepping ``bars`` one call at a time from ``start``."""

    def __init__(
        self,
        bars: Sequence[c.ObservedBar],
        binding: c.ConfigBinding | None,
        start: c.CarriedState,
        cfg: c.MstConfig | None = None,
    ) -> None:
        def current() -> c.ConfigBinding:  # None: a fresh, equal binding on every call
            return bind(cfg) if binding is None else binding  # ty: ignore[invalid-argument-type]

        self.priors: list[c.BarPriors] = []
        out: list[c.BarFields] = []
        excluded: list[c.Exclusion] = []
        carried = start
        for item in bars:
            self.priors.append(fields.next_priors(item.context, carried, current()))
            step = fields.compute_fields((item,), current(), state=carried, daily_context=())
            out += step.fields
            excluded += step.exclusions
            carried = step.state
        self.result = c.FieldComputation(tuple(out), carried, tuple(excluded))


def _bytes(result: c.FieldComputation) -> bytes:
    return carried_io.serialize_state(result.state)


def test_the_unit_path_exercises_gaps_exclusions_and_every_conditioning_field() -> None:
    result = fields.compute_fields(BARS, bind(_config()), state=None, daily_context=())
    assert len(result.exclusions) == 1 and len(result.fields) == len(BARS) - 1
    reached = {f for item in result.fields for f, v in item.conditioning if v.value is not None}
    assert reached == set(CONDITIONING)
    assert result.fields[-1].primitive.volume.state is c.AtomState.VALUE
    sessions = {
        key.partition("@")[2] for key in (x.key for x in result.state.entries) if "@" in key
    }
    assert len(sessions) < len(DAYS)  # slot history was pruned to the baseline's sessions


@pytest.mark.parametrize(("cross", "minimum"), SETTINGS)
@pytest.mark.parametrize("split", [1, 30])
def test_stepping_bar_by_bar_equals_one_batch_call_value_for_value(
    cross: str, minimum: int, split: int
) -> None:
    cfg = _config(cross, minimum)
    binding = bind(cfg)
    head = fields.compute_fields(BARS[:split], binding, state=None, daily_context=())
    batch = fields.compute_fields(BARS[split:], binding, state=head.state, daily_context=())
    stepped = Stepped(BARS[split:], binding, head.state)
    assert stepped.result == batch
    assert repr(stepped.result) == repr(batch)  # floats bit for bit
    assert _bytes(stepped.result) == _bytes(batch)
    whole = fields.compute_fields(BARS, bind(cfg), state=None, daily_context=())
    assert (*head.fields, *batch.fields) == whole.fields
    assert _bytes(batch) == _bytes(whole)


def test_an_equal_binding_on_every_call_steps_to_the_same_result() -> None:
    cfg = _config("skip", 2)
    head = fields.compute_fields(BARS[:30], bind(cfg), state=None, daily_context=())
    reused = Stepped(BARS[30:], bind(cfg), head.state)
    fresh = Stepped(BARS[30:], None, head.state, cfg)
    assert repr((fresh.result, fresh.priors)) == repr((reused.result, reused.priors))


@pytest.mark.parametrize(("cross", "minimum"), SETTINGS)
def test_batch_priors_equal_the_stepped_next_priors_sequence(cross: str, minimum: int) -> None:
    binding = bind(_config(cross, minimum))
    head = fields.compute_fields(BARS[:5], binding, state=None, daily_context=())
    stepped = Stepped(BARS[5:], binding, head.state)
    result, priors = fields.compute_fields_with_priors(
        BARS[5:], binding, state=head.state, daily_context=()
    )
    assert len(priors) == len(BARS) - 5  # one per input bar, the excluded bar included
    assert list(priors) == stepped.priors
    assert repr(list(priors)) == repr(stepped.priors)
    assert result == fields.compute_fields(BARS[5:], binding, state=head.state, daily_context=())


def test_batch_priors_without_carried_state_start_typed_uninitialized() -> None:
    cfg = _config()
    binding = bind(cfg)
    result, priors = fields.compute_fields_with_priors(BARS, binding, state=None, daily_context=())
    assert priors[0] == fields.next_priors(BARS[0].context, state(cfg), binding)
    assert list(priors[1:]) == Stepped(BARS[1:], binding, result_after(binding, 1)).priors
    assert result == fields.compute_fields(BARS, binding, state=None, daily_context=())


def result_after(binding: c.ConfigBinding, count: int) -> c.CarriedState:
    return fields.compute_fields(BARS[:count], binding, state=None, daily_context=()).state


def test_one_carried_state_can_be_stepped_from_more_than_once() -> None:
    binding = bind(_config())
    start = result_after(binding, 20)
    item = BARS[20]
    first = fields.next_priors(item.context, start, binding)
    once = fields.compute_fields((item,), binding, state=start, daily_context=())
    again = fields.compute_fields((item,), binding, state=start, daily_context=())
    assert once == again
    assert fields.next_priors(item.context, start, binding) == first
    assert fields.compute_fields((item,), binding, state=start, daily_context=()) == once


def test_a_cached_carried_state_still_refuses_another_symbol() -> None:
    binding = bind(_config())
    start = result_after(binding, 20)
    item = BARS[20]
    fields.next_priors(item.context, start, binding)
    other = dataclasses.replace(item.context, symbol="OTHER")
    with pytest.raises(e.SchemaMismatch, match="schema or symbol"):
        fields.next_priors(other, start, binding)


def test_a_later_dated_entry_is_named_as_a_freshly_opened_state_names_it() -> None:
    cfg = _config()
    binding = bind(cfg)
    start = result_after(binding, 100)
    early = dataclasses.replace(
        BARS[0].context, session_date=DAYS[1], previous_session_date=DAYS[0]
    )
    with pytest.raises(e.SchemaMismatch) as cached:
        fields.next_priors(early, start, binding)
    with pytest.raises(e.SchemaMismatch) as fresh:
        fields.next_priors(early, start, bind(cfg))
    assert "dated after" in str(cached.value)
    assert str(cached.value) == str(fresh.value)


def _overflowing(count: int) -> tuple[c.ObservedBar, ...]:
    """UNIT bars alternating between near the float maximum and 1.0, so the ADX seed sums of
    directional movement are infinite: a produced entry outside the carried-state layout."""
    opened = datetime.combine(SESSION, time(15), UTC)
    out = []
    for index in range(count):
        big = index % 2 == 0
        level = 1.45e308 if big else 1.0
        high, low = (1.5e308, 1.4e308) if big else (1.0, 1.0)
        minute = 5 * index
        start = opened + timedelta(minutes=minute)
        out.append(bar(level, high, low, level, first=index == 0, minute=minute, start=start))
    return tuple(out)


@pytest.mark.parametrize("reopen", ["next_priors", "compute_fields"])
def test_a_produced_entry_outside_the_layout_is_refused_when_reopened(reopen: str) -> None:
    cfg = config((*(spec(f) for f in REQUIRED_PRIMITIVES), _reference(F.TREND_STRENGTH)))
    cfg = dataclasses.replace(cfg, state=c.StateSettings(frozenset({K.ADX}), 1))  # TEST-ONLY
    binding = bind(cfg)
    bars = _overflowing(16)
    produced = fields.compute_fields(bars[:15], binding, state=None, daily_context=())
    (dm,) = [x for x in produced.state.entries if (x.component, x.key) == (K.ADX, "dm")]
    assert dm.values == (math.inf, math.inf)
    for current in (binding, binding, bind(cfg)):  # refused again, and as a fresh open refuses
        with pytest.raises(e.SchemaMismatch, match=r"carried adx\[dm\] value/2 does not fit"):
            if reopen == "next_priors":
                fields.next_priors(bars[15].context, produced.state, current)
            else:
                fields.compute_fields(bars[15:], current, state=produced.state, daily_context=())


def test_threads_stepping_one_binding_each_get_the_batch_result() -> None:
    binding = bind(_config("skip", 2))
    head = fields.compute_fields(BARS[:10], binding, state=None, daily_context=())
    batch = fields.compute_fields(BARS[10:], binding, state=head.state, daily_context=())
    results: list[c.FieldComputation] = []

    def work() -> None:
        results.append(Stepped(BARS[10:], binding, head.state).result)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [batch] * 4
