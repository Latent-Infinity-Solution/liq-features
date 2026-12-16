"""UNIT tests for the FR-2 conditioning indicators.

Each computation is one neutral UNIT bar plus explicit neutral carried state (FR-23); no bar or
price series is built. Indicator windows inside carried state are constant or two-valued
neutral scalars, labelled UNIT. Expected values follow the FR-2 table and the standard
indicator definitions (Wilder ATR/RSI/ADX, SMA-seeded EMA, population-sigma %B).
Settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import fields
from liq.features.market_state_tokenizer import state as carried_io

from .unit_builders.fr_1 import (
    EARLIER,
    EARLIEST,
    LATER,
    NO_BARS,
    PRIOR,
    REQUIRED_PRIMITIVES,
    SESSION,
    T0,
    F,
    S,
    atom_settings,
    bar,
    bind,
    config,
    context,
    reference,
    scale,
    spec,
    state,
    typed,
    value,
)
from .unit_builders.fr_23 import artifact

K = c.StateComponent
ALPHA = 2 / (20 + 1)  # EMA(20) weight from the FR-2 fixed period


def _config(
    *enabled: c.FieldId, carry: frozenset[c.StateComponent] = frozenset(), **field_atom: object
) -> c.MstConfig:
    by_id = {item.field_id: item for item in reference()}
    conditioning = tuple(dataclasses.replace(by_id[f], atom=atom_settings()) for f in enabled)
    cfg = config(
        (*(spec(f) for f in REQUIRED_PRIMITIVES), *conditioning), disabled=None, **field_atom
    )
    return dataclasses.replace(cfg, state=c.StateSettings(carry, 1))  # TEST-ONLY


def _entry(
    component: c.StateComponent,
    values: tuple[float, ...],
    status: c.AtomState = S.VALUE,
    key: str = "",
) -> c.StateEntry:
    return c.StateEntry(component, key, status, values, len(values))


def _run(
    cfg: c.MstConfig, item: c.ObservedBar, *extra: c.StateEntry, **carried: object
) -> tuple[dict[c.FieldId, c.FieldValue], c.CarriedState]:
    base = state(cfg, **carried)  # ty: ignore[invalid-argument-type]
    base = dataclasses.replace(base, entries=(*base.entries, *extra))
    result = fields.compute_fields((item,), bind(cfg), state=base, daily_context=())
    assert result.exclusions == ()
    (only,) = result.fields
    return dict(only.conditioning), result.state


def _state(carried: c.CarriedState, component: c.StateComponent, key: str = "") -> c.StateEntry:
    (only,) = [x for x in carried.entries if x.component is component and x.key == key]
    return only


# --- registry and settings ----------------------------------------------------------------


def test_indicator_parameters_must_equal_the_fr2_standard_values() -> None:
    # Computations read FieldSpec.parameters, so the registry pins them.
    specs = tuple(
        dataclasses.replace(item, parameters=(("rsi_period", Decimal(7)),))
        if item.field_id is F.MOMENTUM
        else item
        for item in reference()
    )
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs, disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == ("momentum", "parameters")


def test_an_enabled_indicator_requires_the_bound_session_carry_rules() -> None:
    cfg = dataclasses.replace(_config(F.MOMENTUM), state=c.StateSettings(c.UNBOUND, 1))
    with pytest.raises(e.UnboundSetting) as caught:
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    assert caught.value.settings == ("state.session_carry",)


# --- ATR and trend direction (C - EMA(20)) / ATR(14) --------------------------------------


def test_trend_direction_uses_wilder_atr_and_the_ema_after_the_bar() -> None:
    cfg = _config(F.TREND_DIRECTION)
    item = bar(2.0, 16.0, 1.0, 4.0)  # UNIT: true range 15 against the prior close 2
    out, carried = _run(
        cfg,
        item,
        _entry(K.ATR, (1.0,)),
        _entry(K.EMA, (2.0,)),
        previous_close=(2.0, SESSION),
    )
    atr = (1.0 * 13 + 15.0) / 14
    ema = ALPHA * 4.0 + (1 - ALPHA) * 2.0
    assert out[F.TREND_DIRECTION] == value((4.0 - ema) / atr)
    assert _state(carried, K.ATR).values == (atr,)
    assert _state(carried, K.EMA).values == (ema,)


def test_atr_and_ema_seed_from_the_mean_of_their_first_window() -> None:
    cfg = _config(F.TREND_DIRECTION)
    item = bar(1.0, 16.0, 1.0, 16.0)  # UNIT: true range 15
    out, carried = _run(
        cfg,
        item,
        _entry(K.ATR, (1.0,) * 13, S.WARM_UP),
        _entry(K.EMA, (1.0,) * 19, S.WARM_UP),
        previous_close=(1.0, SESSION),
    )
    assert _state(carried, K.ATR) == _entry(K.ATR, (2.0,))  # (13 * 1 + 15) / 14
    assert _state(carried, K.EMA) == _entry(K.EMA, (1.75,))  # (19 * 1 + 16) / 20
    assert out[F.TREND_DIRECTION] == value((16.0 - 1.75) / 2.0)


def test_trend_direction_stays_typed_until_both_windows_fill_or_atr_is_zero() -> None:
    cfg = _config(F.TREND_DIRECTION)
    warming, _ = _run(
        cfg,
        bar(),
        _entry(K.ATR, (1.0,)),
        _entry(K.EMA, (1.0,) * 5, S.WARM_UP),
        previous_close=(1.0, SESSION),
    )
    assert warming[F.TREND_DIRECTION] == typed(S.WARM_UP)
    flat, _ = _run(
        cfg, bar(), _entry(K.ATR, (0.0,)), _entry(K.EMA, (1.0,)), previous_close=(1.0, SESSION)
    )
    assert flat[F.TREND_DIRECTION] == typed(S.UNDEFINED)


def test_indicator_state_resets_at_a_new_session_unless_carried() -> None:
    item = bar(2.0, 4.0, 2.0, 4.0, first=True)  # UNIT: first bar of SESSION
    entries = (_entry(K.ATR, (1.0,)), _entry(K.EMA, (2.0,)))
    reset, carried = _run(_config(F.TREND_DIRECTION), item, *entries, previous_close=(2.0, PRIOR))
    assert reset[F.TREND_DIRECTION] == typed(S.WARM_UP)
    assert _state(carried, K.ATR) == _entry(K.ATR, (2.0,), S.WARM_UP)  # H - L, no prior close
    assert _state(carried, K.EMA) == _entry(K.EMA, (4.0,), S.WARM_UP)
    kept, _ = _run(
        _config(F.TREND_DIRECTION, carry=frozenset({K.ATR, K.EMA})),
        item,
        *entries,
        previous_close=(2.0, PRIOR),
    )
    atr = (1.0 * 13 + 2.0) / 14  # the true range now spans the prior-session close
    ema = ALPHA * 4.0 + (1 - ALPHA) * 2.0
    assert kept[F.TREND_DIRECTION] == value((4.0 - ema) / atr)


# --- momentum RSI(14) ---------------------------------------------------------------------


def test_rsi_uses_wilder_averages_of_close_to_close_changes() -> None:
    cfg = _config(F.MOMENTUM)
    out, carried = _run(
        cfg, bar(1.0, 15.0, 1.0, 15.0), _entry(K.RSI, (1.0, 1.0)), previous_close=(1.0, SESSION)
    )
    gain, loss = (1.0 * 13 + 14.0) / 14, (1.0 * 13 + 0.0) / 14
    assert out[F.MOMENTUM] == value(100 * gain / (gain + loss))
    assert _state(carried, K.RSI).values == (gain, loss)


def test_rsi_seeds_from_the_first_fourteen_changes_and_types_a_flat_window() -> None:
    cfg = _config(F.MOMENTUM)
    changes = (1.0, 0.0) * 7 + (0.0, 1.0) * 6  # UNIT (gain, loss) pairs
    seeded, carried = _run(
        cfg,
        bar(2.0, 2.0, 1.0, 1.0),  # UNIT: change -1 against the prior close 2
        _entry(K.RSI, changes, S.WARM_UP),
        previous_close=(2.0, SESSION),
    )
    assert seeded[F.MOMENTUM] == value(50.0)
    assert _state(carried, K.RSI).values == (0.5, 0.5)
    flat, _ = _run(cfg, bar(), _entry(K.RSI, (0.0, 0.0)), previous_close=(1.0, SESSION))
    assert flat[F.MOMENTUM] == typed(S.UNDEFINED)
    fresh, carried = _run(
        cfg, bar(first=True), _entry(K.RSI, (1.0, 1.0)), previous_close=(1.0, PRIOR)
    )
    assert fresh[F.MOMENTUM] == typed(S.UNINITIALIZED)  # reset, and no same-session change yet
    assert _state(carried, K.RSI) == _entry(K.RSI, (), S.UNINITIALIZED)


# --- trend strength ADX(14) ---------------------------------------------------------------


def _adx_entries(
    dm: tuple[float, ...], dx: tuple[float, ...], dm_status=S.VALUE, dx_status=S.VALUE
):
    return (
        _entry(K.ADX, (2.0, 1.0), key="bar"),
        _entry(K.ADX, dm, dm_status, key="dm"),
        _entry(K.ADX, dx, dx_status, key="dx"),
    )


def test_adx_smooths_directional_movement_and_averages_dx() -> None:
    cfg = _config(F.TREND_STRENGTH)
    item = bar(2.0, 3.0, 2.0, 2.5)  # UNIT: +DM 1, -DM 0, true range 1.5
    out, carried = _run(
        cfg, item, *_adx_entries((7.0, 0.0), (50.0,)), previous_close=(1.5, SESSION)
    )
    pdm, mdm = 7.0 - 7.0 / 14 + 1.0, 0.0 - 0.0 / 14 + 0.0  # Wilder-smoothed +DM, -DM
    dx = 100 * abs(pdm - mdm) / (pdm + mdm)  # the shared smoothed true range cancels
    adx = (50.0 * 13 + dx) / 14
    assert out[F.TREND_STRENGTH] == value(adx)
    assert _state(carried, K.ADX, "bar").values == (3.0, 2.0)
    assert _state(carried, K.ADX, "dm").values == (pdm, mdm)
    assert _state(carried, K.ADX, "dx").values == (adx,)


def test_adx_warms_up_through_both_smoothing_windows() -> None:
    cfg = _config(F.TREND_STRENGTH)
    item = bar(2.0, 3.0, 2.0, 2.5)
    first_dm, carried = _run(
        cfg,
        item,
        *_adx_entries((1.0, 0.0) * 13, (), S.WARM_UP, S.UNINITIALIZED),
        previous_close=(1.5, SESSION),
    )
    assert first_dm[F.TREND_STRENGTH] == typed(S.WARM_UP)
    assert _state(carried, K.ADX, "dm").values == (13.0 + 1.0, 0.0)
    assert _state(carried, K.ADX, "dx") == _entry(K.ADX, (100.0,), S.WARM_UP, key="dx")
    seeded, carried = _run(
        cfg,
        item,
        *_adx_entries((7.0, 0.0), (100.0,) * 13, S.VALUE, S.WARM_UP),
        previous_close=(1.5, SESSION),
    )
    assert seeded[F.TREND_STRENGTH] == value(100.0)
    none_yet, carried = _run(cfg, bar())
    assert none_yet[F.TREND_STRENGTH] == typed(S.UNINITIALIZED)
    assert _state(carried, K.ADX, "bar").values == (1.0, 1.0)


def test_an_undefined_dx_leaves_the_adx_average_unchanged() -> None:
    cfg = _config(F.TREND_STRENGTH)
    flat = (
        _entry(K.ADX, (1.0, 1.0), key="bar"),
        _entry(K.ADX, (0.0, 0.0), key="dm"),
        _entry(K.ADX, (50.0,), key="dx"),
    )
    # UNIT: no range and no directional movement
    out, carried = _run(cfg, bar(), *flat, previous_close=(1.0, SESSION))
    assert out[F.TREND_STRENGTH] == value(50.0)
    assert _state(carried, K.ADX, "dx").values == (50.0,)


# --- range position Bollinger %B(20, 2) ---------------------------------------------------


def test_percent_b_uses_the_sma_and_population_sigma_of_the_last_twenty_closes() -> None:
    cfg = _config(F.RANGE_POSITION)
    window = (1.0,) * 10 + (3.0,) * 10  # UNIT two-valued window: mean 2, sigma 1
    same = {"previous_close": (1.0, SESSION)}
    out, carried = _run(cfg, bar(), _entry(K.BOLLINGER, window), **same)
    assert out[F.RANGE_POSITION] == value((1.0 - (2.0 - 2 * 1.0)) / (2 * 2 * 1.0))
    assert _state(carried, K.BOLLINGER).values == (1.0,) * 9 + (3.0,) * 10 + (1.0,)
    warming, _ = _run(cfg, bar(), _entry(K.BOLLINGER, (1.0,) * 18, S.WARM_UP), **same)
    assert warming[F.RANGE_POSITION] == typed(S.WARM_UP)
    flat, _ = _run(cfg, bar(), _entry(K.BOLLINGER, (1.0,) * 19, S.WARM_UP), **same)
    assert flat[F.RANGE_POSITION] == typed(S.UNDEFINED)


# --- volatility level log(sigma_in_t) -----------------------------------------------------


def test_intraday_fsum_keeps_prior_and_updated_scales_consistent() -> None:
    factors = (1_187_305_272.820613,) * 3 + (45_217_869.392273, 8_000_000.238418583)
    window = tuple(math.log(x / 8_000_000.0) for x in factors) + (0.0,) * 73
    truth = float(sum(Fraction(x * x) for x in window))
    unit = dataclasses.replace(bar(), price_basis=c.PriceBasis.AS_TRADED)
    for estimator in ("rolling_rms", "rolling_rms_fsum"):
        cfg = _config(F.VOLATILITY_LEVEL, intraday_scale=scale(lookback=78, estimator=estimator))
        binding = bind(cfg)
        carried = state(cfg, previous_close=(1.0, SESSION), intraday=(0.0, *window[:-1]))
        expected = math.sqrt(
            (truth if estimator == "rolling_rms_fsum" else sum(x * x for x in window)) / 78
        )
        prior = fields.next_priors(unit.context, carried, binding)
        assert prior.intraday_scale == value(expected)
        measured, priors = fields.compute_fields_with_priors(
            (unit,), binding, state=carried, daily_context=()
        )
        assert priors == (prior,)
        assert _state(measured.state, K.INTRADAY_SCALE).values == window
        assert dict(measured.fields[0].conditioning)[F.VOLATILITY_LEVEL] == value(
            math.log(expected)
        )
    assert math.sqrt(truth / 78) == 1.0


def test_intraday_fsum_only_applies_to_the_intraday_window() -> None:
    with pytest.raises(e.UnsupportedSetting, match="overnight_scale.estimator"):
        _run(
            _config(F.VOLATILITY_LEVEL, overnight_scale=scale(estimator="rolling_rms_fsum")), bar()
        )
    cfg = _config(F.VOLATILITY_LEVEL, intraday_scale=scale(estimator="rolling_rms_fsum"))
    assert _run(cfg, bar(), intraday=(0.0, 0.0))[0][F.VOLATILITY_LEVEL] == typed(S.UNDEFINED)
    assert _run(cfg, bar(), intraday=(2.0, 2.0))[0][F.VOLATILITY_LEVEL] == value(math.log(2.0))
    assert _run(cfg, bar())[0][F.VOLATILITY_LEVEL] == typed(S.UNINITIALIZED)


def test_volatility_level_is_the_log_of_the_intraday_scale_including_the_bar() -> None:
    cfg = _config(F.VOLATILITY_LEVEL)
    out, _ = _run(cfg, bar(), previous_close=(1.0, SESSION), intraday=(2.0, 2.0))
    assert out[F.VOLATILITY_LEVEL] == value(math.log(math.sqrt((2.0 * 2.0 + 0.0 * 0.0) / 2)))
    fresh, _ = _run(cfg, bar())
    assert fresh[F.VOLATILITY_LEVEL] == typed(S.UNINITIALIZED)
    flat, _ = _run(cfg, bar(), previous_close=(1.0, SESSION), intraday=(0.0, 0.0))
    assert flat[F.VOLATILITY_LEVEL] == typed(S.UNDEFINED)


# --- volatility state ATR / mean ATR over the prior completed session ---------------------


def test_volatility_state_divides_by_the_prior_completed_session_mean_atr() -> None:
    cfg = _config(F.VOLATILITY_STATE)
    running = _entry(K.PRIOR_SESSION_ATR_MEAN, (0.0, 0.0, 0.0, 0.0), key=f"running@{SESSION}")
    out, carried = _run(
        cfg,
        bar(2.0, 2.0, 2.0, 2.0),  # UNIT: true range 0
        _entry(K.ATR, (2.0,)),
        _entry(K.PRIOR_SESSION_ATR_MEAN, (4.0,), key=f"prior@{PRIOR}"),
        running,
        previous_close=(2.0, SESSION),
    )
    atr = (2.0 * 13 + 0.0) / 14
    assert out[F.VOLATILITY_STATE] == value(atr / 4.0)
    # contiguous coverage (minute 0 then 5) accumulates this bar's ATR into the session mean
    assert _state(carried, K.PRIOR_SESSION_ATR_MEAN, f"running@{SESSION}").values == (
        atr,
        1.0,
        5.0,
        0.0,
    )


def test_a_completed_session_rolls_into_the_next_sessions_denominator() -> None:
    cfg = _config(F.VOLATILITY_STATE, carry=frozenset({K.ATR}))
    closed = _entry(K.PRIOR_SESSION_ATR_MEAN, (6.0, 3.0, 10.0, 1.0), key=f"running@{PRIOR}")
    out, carried = _run(
        cfg,
        bar(2.0, 2.0, 2.0, 2.0, first=True),
        _entry(K.ATR, (2.0,)),
        closed,
        previous_close=(2.0, PRIOR),
    )
    atr = (2.0 * 13 + 0.0) / 14
    assert out[F.VOLATILITY_STATE] == value(atr / 2.0)  # 6 / 3 from the completed session
    assert _state(carried, K.PRIOR_SESSION_ATR_MEAN, f"prior@{PRIOR}").values == (2.0,)
    assert _state(carried, K.PRIOR_SESSION_ATR_MEAN, f"running@{SESSION}").values == (
        atr,
        1.0,
        0.0,
        0.0,
    )


@pytest.mark.parametrize(
    "prior",
    [
        _entry(K.PRIOR_SESSION_ATR_MEAN, (6.0, 3.0, 10.0, 0.0), key=f"running@{PRIOR}"),  # unclosed
        _entry(K.PRIOR_SESSION_ATR_MEAN, (), S.UNAVAILABLE, key=f"running@{PRIOR}"),  # gap
        _entry(K.PRIOR_SESSION_ATR_MEAN, (0.0, 0.0, 10.0, 1.0), key=f"running@{PRIOR}"),  # no ATR
    ],
)
def test_missing_prior_session_coverage_stays_unavailable(prior: c.StateEntry) -> None:
    cfg = _config(F.VOLATILITY_STATE, carry=frozenset({K.ATR}))
    out, _ = _run(cfg, bar(first=True), _entry(K.ATR, (2.0,)), prior, previous_close=(1.0, PRIOR))
    assert out[F.VOLATILITY_STATE] == typed(S.UNAVAILABLE)


def test_volatility_state_types_a_warm_atr_and_a_zero_denominator() -> None:
    cfg = _config(F.VOLATILITY_STATE)
    prior = _entry(K.PRIOR_SESSION_ATR_MEAN, (0.0,), key=f"prior@{PRIOR}")
    zero, _ = _run(cfg, bar(), _entry(K.ATR, (1.0,)), prior, previous_close=(1.0, SESSION))
    assert zero[F.VOLATILITY_STATE] == typed(S.UNDEFINED)
    real = _entry(K.PRIOR_SESSION_ATR_MEAN, (2.0,), key=f"prior@{PRIOR}")
    warming, _ = _run(
        cfg, bar(), _entry(K.ATR, (1.0,), S.WARM_UP), real, previous_close=(1.0, SESSION)
    )
    assert warming[F.VOLATILITY_STATE] == typed(S.WARM_UP)


@pytest.mark.parametrize(
    ("previous", "expected"),
    [
        (NO_BARS, typed(S.UNAVAILABLE)),  # the SESSION mean is two clock sessions back
        (SESSION, value(((2.0 * 13 + 0.0) / 14) / 4.0)),
    ],
)
def test_volatility_state_counts_only_the_clocks_previous_session_mean(
    previous: date, expected: c.FieldValue
) -> None:
    cfg = _config(F.VOLATILITY_STATE, carry=frozenset({K.ATR}))
    item = bar(2.0, 2.0, 2.0, 2.0, first=True, session=LATER, previous=previous)  # UNIT: TR 0
    out, _ = _run(
        cfg,
        item,
        _entry(K.ATR, (2.0,)),
        _entry(K.PRIOR_SESSION_ATR_MEAN, (4.0,), key=f"prior@{SESSION}"),
        previous_close=(2.0, SESSION),
    )
    assert out[F.VOLATILITY_STATE] == expected


# --- volatility state: a minimum of observed prior-session ATR bars -----------------------
# Every price below is a made-up UNIT number, not market data. Flat UNIT bars at 1.0 have true
# range 0, so a carried ATR of 2.0 decays by 13/14 per bar and every bar's ATR is distinct.

MINIMUM = "volatility_state_min_prior_bars"


def _minimum_config(n: object) -> c.MstConfig:
    return _config(F.VOLATILITY_STATE, carry=frozenset({K.ATR}), **{MINIMUM: n})


def _session(day: date, minutes: tuple[int, ...], last: int | None) -> list[c.ObservedBar]:
    """Flat UNIT bars of one session at ``minutes``; minute 0 is session-first, ``last`` is the
    session-last minute (None when that bar is missing)."""
    opened = datetime.combine(day, time(15), UTC)  # UNIT session origin
    return [
        bar(
            first=m == 0, last=m == last, session=day, minute=m, start=opened + timedelta(minutes=m)
        )
        for m in minutes
    ]


def _start(cfg: c.MstConfig, before: date, atr: c.StateEntry | None = None) -> c.CarriedState:
    base = state(cfg, previous_close=(1.0, before))
    seeded = _entry(K.ATR, (2.0,)) if atr is None else atr
    return dataclasses.replace(base, entries=(*base.entries, seeded))


def _volatility(
    cfg: c.MstConfig, bars: list[c.ObservedBar], carried: c.CarriedState
) -> tuple[list[c.FieldValue], c.FieldComputation]:
    result = fields.compute_fields(tuple(bars), bind(cfg), state=carried, daily_context=())
    assert result.exclusions == ()
    return [dict(item.conditioning)[F.VOLATILITY_STATE] for item in result.fields], result


def _decayed(count: int) -> list[float]:
    """The UNIT Wilder ATR(14) after each of ``count`` zero-true-range bars from 2.0."""
    out, atr = [], 2.0
    for _ in range(count):
        atr = (atr * 13 + 0.0) / 14
        out.append(atr)
    return out


# PRIOR misses its interior minute 10; SESSION follows it on the UNIT clock.
GAPPED = [*_session(PRIOR, (0, 5, 15, 20), 20), *_session(SESSION, (0, 5), None)]
CONTIGUOUS = [*_session(PRIOR, (0, 5, 10, 15, 20), 20), *_session(SESSION, (0, 5), None)]
# SHA-256 of the default rule's fields and carried entries on GAPPED then CONTIGUOUS, recorded
# before the minimum setting existed.
DEFAULT_RULE_SHA256 = "3e357023edd9ce5f848ebc6e64b6a775ac4c6c038dd9274957ac77b3e5ccad16"


def test_the_default_minimum_keeps_the_contiguous_rule_bit_for_bit() -> None:
    cfg = _config(F.VOLATILITY_STATE, carry=frozenset({K.ATR}))
    records = []
    for bars in (GAPPED, CONTIGUOUS):
        out, result = _volatility(cfg, bars, _start(cfg, EARLIER))
        records.append((result.fields, result.state.through, result.state.entries))
    gapped, contiguous = (dict(item.conditioning) for item in (records[0][0][4], records[1][0][5]))
    assert gapped[F.VOLATILITY_STATE] == typed(S.UNAVAILABLE)  # one missing interior bar
    atrs = _decayed(6)
    assert contiguous[F.VOLATILITY_STATE] == value(atrs[5] / (sum(atrs[:5]) / 5))
    digest = hashlib.sha256(c.canonical_json(tuple(records))).hexdigest()
    assert digest == DEFAULT_RULE_SHA256


def test_the_minimum_precedes_the_cross_gap_rule_and_defaults_to_zero() -> None:
    names = [item.name for item in dataclasses.fields(c.FieldAtomSettings)]
    assert names[-2:] == [MINIMUM, "cross_gap_differences"]
    assert getattr(c.unbound_config().field_atom, MINIMUM) == 0
    assert getattr(_config(F.VOLATILITY_STATE).field_atom, MINIMUM) == 0


def test_one_missing_interior_bar_still_yields_the_previous_session_mean() -> None:
    cfg = _minimum_config(1)
    out, result = _volatility(cfg, GAPPED, _start(cfg, EARLIER))
    atrs = _decayed(6)
    mean = sum(atrs[:4]) / 4  # PRIOR's four observed VALUE ATRs; minute 10 is missing
    assert out[4:] == [value(atrs[4] / mean), value(atrs[5] / mean)]
    assert _state(result.state, K.PRIOR_SESSION_ATR_MEAN, f"prior@{PRIOR}").values == (mean,)


@pytest.mark.parametrize(
    ("minutes", "last"),
    [((5, 10, 15, 20), 20), ((0, 5, 10, 15), None)],
    ids=["no-session-first", "no-session-last"],
)
def test_a_missing_session_first_or_last_bar_is_tolerated(
    minutes: tuple[int, ...], last: int | None
) -> None:
    cfg = _minimum_config(4)
    bars = [*_session(PRIOR, minutes, last), *_session(SESSION, (0,), None)]
    out, _ = _volatility(cfg, bars, _start(cfg, EARLIER))
    atrs = _decayed(5)
    assert out[-1] == value(atrs[4] / (sum(atrs[:4]) / 4))


@pytest.mark.parametrize(
    ("atr", "n", "available"),
    [
        (_entry(K.ATR, (2.0,)), 4, True),  # four VALUE ATR bars meet a minimum of 4
        (_entry(K.ATR, (2.0,)), 5, False),
        (_entry(K.ATR, (2.0,) * 12, S.WARM_UP), 3, True),  # two warm-up bars add nothing (c2)
        (_entry(K.ATR, (2.0,) * 12, S.WARM_UP), 4, False),
    ],
)
def test_fewer_value_atr_bars_than_the_minimum_stay_unavailable(
    atr: c.StateEntry, n: int, available: bool
) -> None:
    cfg = _minimum_config(n)
    bars = [*_session(PRIOR, (0, 5, 15, 20), 20), *_session(SESSION, (0,), None)]
    out, result = _volatility(cfg, bars, _start(cfg, EARLIER, atr))
    expected = S.VALUE if available else S.UNAVAILABLE
    assert out[-1].state is expected
    assert _state(result.state, K.PRIOR_SESSION_ATR_MEAN, f"prior@{PRIOR}").status is expected


def test_an_older_session_mean_never_counts_under_a_minimum() -> None:
    cfg = _minimum_config(1)
    bars = [*_session(EARLIER, (0, 5, 10), 10), *_session(SESSION, (0, 5), None)]
    out, result = _volatility(cfg, bars, _start(cfg, EARLIEST))
    assert out[3:] == [typed(S.UNAVAILABLE)] * 2  # SESSION's clock previous session is PRIOR
    assert _state(result.state, K.PRIOR_SESSION_ATR_MEAN, f"prior@{EARLIER}").status is S.VALUE


@pytest.mark.parametrize("n", [0, 2])
def test_resuming_from_serialized_state_at_any_bar_matches_one_shot_computation(n: int) -> None:
    cfg = _minimum_config(n)
    start, bound = _start(cfg, EARLIER), artifact(cfg)
    direct = fields.compute_fields(tuple(GAPPED), bind(cfg), state=start, daily_context=())
    for k in range(len(GAPPED) + 1):
        head = fields.compute_fields(tuple(GAPPED[:k]), bind(cfg), state=start, daily_context=())
        data = carried_io.serialize_state(head.state)
        resumed_from = carried_io.deserialize_state(data, artifact=bound)
        assert resumed_from == head.state, k
        tail = fields.compute_fields(
            tuple(GAPPED[k:]), bind(cfg), state=resumed_from, daily_context=()
        )
        assert (*head.fields, *tail.fields) == direct.fields, k
        assert tail.state == direct.state, k


def test_the_minimum_is_part_of_the_carried_state_identity() -> None:
    zero, one = _minimum_config(0), _minimum_config(1)
    assert c.section_sha256(zero, "field_atom") != c.section_sha256(one, "field_atom")
    produced = fields.compute_fields((bar(),), bind(zero), state=None, daily_context=()).state
    later = bar(start=T0 + timedelta(minutes=5), minute=10)
    with pytest.raises(e.ConfigMismatch, match="field_atom"):
        fields.compute_fields((later,), bind(one), state=produced, daily_context=())


@pytest.mark.parametrize("unsupported", [-1, True, 1.0, Decimal(1), "1"])
def test_the_minimum_must_be_a_non_negative_int(unsupported: object) -> None:
    cfg = _minimum_config(unsupported)
    with pytest.raises(e.UnsupportedSetting, match=rf"field_atom\.{MINIMUM}"):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    with pytest.raises(e.UnsupportedSetting, match=rf"field_atom\.{MINIMUM}"):
        fields.next_priors(context(), state(cfg), bind(cfg))


def test_an_unbound_minimum_is_refused() -> None:
    cfg = _minimum_config(c.UNBOUND)
    with pytest.raises(e.UnboundSetting) as caught:
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    assert caught.value.settings == (f"field_atom.{MINIMUM}",)


# --- cross-gap differences: "span" or "skip" ----------------------------------------------
# Every price below is a made-up UNIT number, not market data.

CROSS = "cross_gap_differences"
GAP_AT = T0 - timedelta(minutes=5)  # UNIT: the previous bar ended one bucket before T0
_DIFFERENCED = (F.TREND_DIRECTION, F.MOMENTUM, F.TREND_STRENGTH, F.VOLATILITY_LEVEL)
_PRIOR_END = datetime.combine(PRIOR, time(21), UTC)  # UNIT: PRIOR's last bar ended here


def _differenced(
    cfg: c.MstConfig, through: datetime
) -> tuple[dict[c.FieldId, c.FieldValue], c.CarriedState]:
    item = bar(8.0, 10.0, 8.0, 9.0)  # UNIT: H - L = 2; against the prior close 2, TR = 8
    return _run(
        cfg,
        item,
        _entry(K.ATR, (1.0,)),
        _entry(K.EMA, (2.0,)),
        _entry(K.RSI, (1.0, 1.0)),
        *_adx_entries((7.0, 0.0), (50.0,)),
        previous_close=(2.0, SESSION),
        intraday=(2.0, 2.0),
        through=through,
    )


def test_skip_takes_no_one_bar_difference_across_a_missing_bar() -> None:
    out, carried = _differenced(_config(*_DIFFERENCED, cross_gap_differences="skip"), GAP_AT)
    atr = (1.0 * 13 + 2.0) / 14  # the true range is H - L only
    ema = ALPHA * 9.0 + (1 - ALPHA) * 2.0  # closes only, as under "span"
    assert _state(carried, K.ATR).values == (atr,)
    assert out[F.TREND_DIRECTION] == value((9.0 - ema) / atr)
    assert _state(carried, K.RSI).values == (1.0, 1.0)  # no gain/loss step
    assert out[F.MOMENTUM] == value(50.0)
    assert _state(carried, K.ADX, "dm").values == (7.0, 0.0)  # no directional step
    assert _state(carried, K.ADX, "dx").values == (50.0,)
    assert out[F.TREND_STRENGTH] == value(50.0)
    assert _state(carried, K.ADX, "bar").values == (10.0, 8.0)  # the next step starts here
    assert _state(carried, K.INTRADAY_SCALE).values == (2.0, 2.0)  # no sigma_in append
    assert out[F.VOLATILITY_LEVEL] == value(math.log(2.0))


def test_span_takes_the_same_differences_across_the_missing_bar() -> None:
    _, carried = _differenced(_config(*_DIFFERENCED), GAP_AT)
    assert _state(carried, K.ATR).values == ((1.0 * 13 + 8.0) / 14,)  # |H - C_prev| = 8
    assert _state(carried, K.RSI).values == ((1.0 * 13 + 7.0) / 14, (1.0 * 13 + 0.0) / 14)
    assert _state(carried, K.ADX, "dm").values == (7.0 - 7.0 / 14 + 8.0, 0.0)  # +DM 10 - 2
    assert _state(carried, K.INTRADAY_SCALE).values == (2.0, math.log(9.0 / 2.0))


def test_skip_primitives_withholds_the_prior_close_but_spans_the_indicators() -> None:
    _, mixed = _differenced(_config(*_DIFFERENCED, cross_gap_differences="skip_primitives"), GAP_AT)
    _, span = _differenced(_config(*_DIFFERENCED), GAP_AT)
    for component, key in ((K.ATR, ""), (K.RSI, ""), (K.ADX, "dm"), (K.ADX, "dx"), (K.EMA, "")):
        assert _state(mixed, component, key).values == _state(span, component, key).values
    assert _state(mixed, K.INTRADAY_SCALE).values == (2.0, 2.0)  # no sigma_in append


def test_an_adjacent_bar_is_identical_under_both_rules() -> None:
    span = _differenced(_config(*_DIFFERENCED), T0)
    skip = _differenced(_config(*_DIFFERENCED, cross_gap_differences="skip"), T0)
    assert span[0] == skip[0]
    assert span[1].entries == skip[1].entries


@pytest.mark.parametrize(
    ("first", "minute"), [(True, 0), (False, 5)], ids=["session-first", "unobserved-opening"]
)
def test_the_first_observed_bar_of_a_session_is_identical_under_both_rules(
    first: bool, minute: int
) -> None:
    carry = frozenset({K.ATR, K.RSI, K.ADX})
    item = bar(8.0, 10.0, 8.0, 9.0, first=first, minute=minute)
    runs = []
    for extra in ({}, {CROSS: "skip"}):
        cfg = _config(*_DIFFERENCED, carry=carry, **extra)
        base = state(
            cfg,
            previous_close=(2.0, PRIOR),
            session_close=(2.0, PRIOR),
            intraday=(2.0, 2.0),
            overnight=(4.0, 4.0),
            through=_PRIOR_END,
        )
        seeded = (_entry(K.ATR, (1.0,)), _entry(K.RSI, (1.0, 1.0)))
        seeded += _adx_entries((7.0, 0.0), (50.0,))
        base = dataclasses.replace(base, entries=(*base.entries, *seeded))
        result = fields.compute_fields((item,), bind(cfg), state=base, daily_context=())
        runs.append((result.fields, result.state.through, result.state.entries))
    assert runs[0] == runs[1]
    (atr,) = [x for x in runs[1][2] if x.component is K.ATR]
    assert atr.values == ((1.0 * 13 + 8.0) / 14,)  # carried ATR still spans the session close


# (session, minute, open, high, low, close) UNIT rows. Each session misses its minute 10, so
# the rows at _AFTER_GAP follow a missing bar.
_ROWS = (
    (PRIOR, 0, 10.0, 10.5, 9.5, 10.0),
    (PRIOR, 5, 10.0, 11.0, 9.75, 10.75),
    (PRIOR, 15, 11.5, 12.5, 11.25, 12.0),
    (PRIOR, 20, 12.0, 12.25, 10.5, 11.0),
    (SESSION, 0, 10.0, 10.75, 9.0, 9.5),
    (SESSION, 5, 9.5, 10.25, 9.25, 10.0),
    (SESSION, 15, 10.5, 11.0, 10.25, 10.75),
)
_AFTER_GAP = [2, 6]
_PATH_FIELDS = (
    F.TREND_DIRECTION,
    F.TREND_STRENGTH,
    F.MOMENTUM,
    F.RANGE_POSITION,
    F.VOLATILITY_LEVEL,
    F.VOLATILITY_STATE,
)
# SHA-256 of the default rule's fields and carried entries on the gapped UNIT path, recorded
# before the cross-gap setting existed.
SPAN_PATH_SHA256 = "1f79bd36edcd0a1fd0033439f1551e46265c930594882fda13dc8312c8f6bc43"


def _path_config(**field_atom: object) -> c.MstConfig:
    carry = frozenset({K.ATR, K.EMA, K.RSI, K.ADX})
    return _config(*_PATH_FIELDS, carry=carry, **field_atom)


def _path(*, contiguous: bool = False) -> tuple[c.ObservedBar, ...]:
    """The UNIT rows as bars; ``contiguous`` renumbers each session's minutes 0, 5, 10, ..."""
    out: list[c.ObservedBar] = []
    for index, (day, minute, o, h, lo, cl) in enumerate(_ROWS):
        if contiguous:
            minute = 5 * len([x for x in out if x.context.session_date == day])
        start = datetime.combine(day, time(15), UTC) + timedelta(minutes=minute)
        first, last = minute == 0, index == 3  # PRIOR's last row is its session-last bar
        out.append(
            bar(o, h, lo, cl, first=first, last=last, session=day, minute=minute, start=start)
        )
    return tuple(out)


def _path_start(cfg: c.MstConfig) -> c.CarriedState:
    start = state(
        cfg,
        previous_close=(10.0, EARLIER),
        session_close=(10.0, EARLIER),
        intraday=(0.01, 0.02),
        overnight=(0.03, 0.04),
    )
    seeded = (
        _entry(K.ATR, (0.5,)),
        _entry(K.EMA, (10.0,)),
        _entry(K.RSI, (0.2, 0.1)),
        _entry(K.ADX, (10.25, 9.75), key="bar"),
        _entry(K.ADX, (1.0, 0.5), key="dm"),
        _entry(K.ADX, (40.0,), key="dx"),
    )
    return dataclasses.replace(start, entries=(*start.entries, *seeded))


def _path_run(cfg: c.MstConfig, bars: tuple[c.ObservedBar, ...]) -> c.FieldComputation:
    result = fields.compute_fields(bars, bind(cfg), state=_path_start(cfg), daily_context=())
    assert result.exclusions == ()
    return result


def _record(result: c.FieldComputation) -> tuple[object, ...]:
    return result.fields, result.state.through, result.state.entries


@pytest.mark.parametrize("field_atom", [{}, {CROSS: "span"}], ids=["default", "explicit"])
def test_the_default_span_rule_is_bit_identical_on_a_gapped_path(
    field_atom: dict[str, object],
) -> None:
    result = _path_run(_path_config(**field_atom), _path())
    gaps = [result.fields[i].primitive.intraday_gap for i in _AFTER_GAP]
    assert all(gap is not None and gap.state is S.VALUE for gap in gaps)  # spanning the gaps
    digest = hashlib.sha256(c.canonical_json(_record(result))).hexdigest()
    assert digest == SPAN_PATH_SHA256


def test_a_contiguous_path_is_identical_under_both_rules() -> None:
    span = _path_run(_path_config(), _path(contiguous=True))
    skip = _path_run(_path_config(cross_gap_differences="skip"), _path(contiguous=True))
    assert _record(span) == _record(skip)


def test_resuming_under_skip_at_any_bar_matches_one_shot_computation() -> None:
    cfg = _path_config(cross_gap_differences="skip")
    bars, bound = _path(), artifact(cfg)
    direct = _path_run(cfg, bars)
    gaps = [item.primitive.intraday_gap for item in direct.fields]
    assert [i for i, gap in enumerate(gaps) if gap == typed(S.UNAVAILABLE)] == _AFTER_GAP
    start = _path_start(cfg)
    for k in range(len(bars) + 1):
        head = fields.compute_fields(bars[:k], bind(cfg), state=start, daily_context=())
        data = carried_io.serialize_state(head.state)
        resumed_from = carried_io.deserialize_state(data, artifact=bound)
        assert resumed_from == head.state, k
        tail = fields.compute_fields(bars[k:], bind(cfg), state=resumed_from, daily_context=())
        assert (*head.fields, *tail.fields) == direct.fields, k
        assert tail.state == direct.state, k


def test_the_rule_is_part_of_the_carried_state_identity() -> None:
    span, skip = _config(F.MOMENTUM), _config(F.MOMENTUM, cross_gap_differences="skip")
    assert c.section_sha256(span, "field_atom") != c.section_sha256(skip, "field_atom")
    produced = fields.compute_fields((bar(),), bind(span), state=None, daily_context=()).state
    later = bar(start=T0 + timedelta(minutes=5), minute=10)
    with pytest.raises(e.ConfigMismatch, match="field_atom"):
        fields.compute_fields((later,), bind(skip), state=produced, daily_context=())


def test_the_rule_is_the_last_field_atom_setting_and_defaults_to_span() -> None:
    assert dataclasses.fields(c.FieldAtomSettings)[-1].name == CROSS
    assert getattr(c.unbound_config().field_atom, CROSS) == "span"
    assert getattr(_config(F.MOMENTUM).field_atom, CROSS) == "span"


@pytest.mark.parametrize(
    "unsupported", ["SPAN", "skip ", "", "rolling_rms", "skip_indicators", None, 0, True]
)
def test_the_rule_must_be_span_or_skip(unsupported: object) -> None:
    cfg = _config(F.MOMENTUM, cross_gap_differences=unsupported)
    with pytest.raises(e.UnsupportedSetting, match=rf"field_atom\.{CROSS}"):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    with pytest.raises(e.UnsupportedSetting, match=rf"field_atom\.{CROSS}"):
        fields.next_priors(context(), state(cfg), bind(cfg))


def test_an_unbound_rule_is_refused() -> None:
    cfg = _config(F.MOMENTUM, cross_gap_differences=c.UNBOUND)
    with pytest.raises(e.UnboundSetting) as caught:
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    assert caught.value.settings == (f"field_atom.{CROSS}",)


# --- volume-weighted anchor (C - session VWAP) / ATR --------------------------------------


def _vwap(values: tuple[float, ...], status: c.AtomState = S.VALUE) -> c.StateEntry:
    return _entry(K.SESSION_VWAP, values, status, key=SESSION.isoformat())


def test_the_volume_weighted_anchor_uses_the_session_to_date_traded_vwap() -> None:
    cfg = _config(F.VOLUME_WEIGHTED_ANCHOR)
    item = bar(2.0, 4.0, 2.0, 4.0, 2.0, vwap=3.0)  # UNIT, the bar after minute 0
    out, carried = _run(
        cfg, item, _entry(K.ATR, (2.0,)), _vwap((4.0, 2.0, 0.0)), previous_close=(2.0, SESSION)
    )
    assert out[F.VOLUME_WEIGHTED_ANCHOR] == value((4.0 - 10.0 / 4.0) / 2.0)
    assert _state(carried, K.SESSION_VWAP, SESSION.isoformat()).values == (10.0, 4.0, 5.0)


@pytest.mark.parametrize(
    ("vwap", "carried_vwap", "first"),
    [
        (None, (4.0, 2.0, 0.0), False),  # the bar has no source VWAP
        (9.0, (4.0, 2.0, 0.0), False),  # the source VWAP lies outside the bar
        (3.0, (4.0, 2.0, 10.0), False),  # coverage that does not end at the previous slot
        (3.0, None, False),  # the session's first bar was never observed
    ],
)
def test_the_anchor_is_unavailable_without_complete_session_vwap_coverage(
    vwap: float | None, carried_vwap: tuple[float, ...] | None, first: bool
) -> None:
    cfg = _config(F.VOLUME_WEIGHTED_ANCHOR)
    extra = () if carried_vwap is None else (_vwap(carried_vwap),)
    prior = (2.0, PRIOR) if carried_vwap is None else (2.0, SESSION)
    out, carried = _run(
        cfg,
        bar(2.0, 4.0, 2.0, 4.0, 2.0, vwap=vwap, first=first),
        _entry(K.ATR, (2.0,)),
        *extra,
        previous_close=prior,
    )
    assert out[F.VOLUME_WEIGHTED_ANCHOR] == typed(S.UNAVAILABLE)
    assert _state(carried, K.SESSION_VWAP, SESSION.isoformat()).status is S.UNAVAILABLE


def test_the_anchor_types_a_no_volume_session_and_a_warm_atr() -> None:
    cfg = _config(F.VOLUME_WEIGHTED_ANCHOR)
    item = bar(1.0, 1.0, 1.0, 1.0, 0.0, vwap=1.0, first=True)
    empty, _ = _run(cfg, item, _entry(K.ATR, (2.0,)), previous_close=(1.0, PRIOR))
    assert empty[F.VOLUME_WEIGHTED_ANCHOR] == typed(S.WARM_UP)  # ATR reset at the new session
    carried_atr = _config(F.VOLUME_WEIGHTED_ANCHOR, carry=frozenset({K.ATR}))
    empty, _ = _run(carried_atr, item, _entry(K.ATR, (2.0,)), previous_close=(1.0, PRIOR))
    assert empty[F.VOLUME_WEIGHTED_ANCHOR] == typed(S.UNDEFINED)  # no volume traded yet
    opened, carried = _run(
        carried_atr,
        bar(1.0, 1.0, 1.0, 1.0, 2.0, vwap=1.0, first=True),
        _entry(K.ATR, (2.0,)),
        previous_close=(1.0, PRIOR),
    )
    assert opened[F.VOLUME_WEIGHTED_ANCHOR] == value((1.0 - 2.0 / 2.0) / ((2.0 * 13 + 0.0) / 14))
    assert _state(carried, K.SESSION_VWAP, SESSION.isoformat()).values == (2.0, 2.0, 0.0)


def test_carried_volume_without_traded_value_is_accepted_on_the_next_call() -> None:
    # Verify: volume > 0 does not imply traded value > 0, because an admitted bar of tiny VWAP
    # and volume underflows to (0.0, 1e-170, m). The next call accepts that carried entry.
    cfg = _config(F.VOLUME_WEIGHTED_ANCHOR)
    item = bar(2.0, 4.0, 2.0, 4.0, 2.0, vwap=3.0)  # UNIT, the bar after minute 0
    out, carried = _run(
        cfg, item, _entry(K.ATR, (2.0,)), _vwap((0.0, 1e-170, 0.0)), previous_close=(2.0, SESSION)
    )
    assert out[F.VOLUME_WEIGHTED_ANCHOR] == value((4.0 - 6.0 / (1e-170 + 2.0)) / 2.0)
    assert _state(carried, K.SESSION_VWAP, SESSION.isoformat()).values == (6.0, 1e-170 + 2.0, 5.0)


# --- scale-freeness (FR-20) ---------------------------------------------------------------

_ALL = (
    F.VOLATILITY_LEVEL,
    F.VOLATILITY_STATE,
    F.TREND_DIRECTION,
    F.TREND_STRENGTH,
    F.MOMENTUM,
    F.RANGE_POSITION,
    F.VOLUME_WEIGHTED_ANCHOR,
)


@pytest.mark.parametrize("k", [2.0**10, 2.0**-7])
def test_common_price_rescaling_leaves_every_indicator_unchanged(k: float) -> None:
    cfg = _config(*_ALL)

    def run(factor: float) -> dict[c.FieldId, c.FieldValue]:
        p = factor  # every price-dimensioned input and state entry scales by p
        out, _ = _run(
            cfg,
            bar(3.0 * p, 5.0 * p, 2.0 * p, 4.0 * p, 2.0, vwap=3.5 * p),
            _entry(K.ATR, (1.5 * p,)),
            _entry(K.EMA, (3.0 * p,)),
            _entry(K.RSI, (0.5 * p, 0.25 * p)),
            _entry(K.ADX, (4.5 * p, 2.5 * p), key="bar"),
            _entry(K.ADX, (7.0 * p, 3.0 * p), key="dm"),
            _entry(K.ADX, (40.0,), key="dx"),
            _entry(K.BOLLINGER, (2.0 * p,) * 10 + (4.0 * p,) * 10),
            _entry(K.PRIOR_SESSION_ATR_MEAN, (1.25 * p,), key=f"prior@{PRIOR}"),
            _vwap((6.0 * p, 2.0, 0.0)),
            previous_close=(3.5 * p, SESSION),
            intraday=(0.5, 0.5),
        )
        return out

    base, scaled = run(1.0), run(k)
    assert base == scaled
    assert all(item.state is S.VALUE for item in base.values())


def test_a_warm_atr_bar_keeps_coverage_but_adds_nothing_to_the_session_mean() -> None:
    # Verify (written after implementation): only VALUE ATRs enter the session mean.
    cfg = _config(F.VOLATILITY_STATE)
    running = _entry(K.PRIOR_SESSION_ATR_MEAN, (0.0, 0.0, 0.0, 0.0), key=f"running@{SESSION}")
    _, carried = _run(
        cfg, bar(), _entry(K.ATR, (1.0,), S.WARM_UP), running, previous_close=(1.0, SESSION)
    )
    assert _state(carried, K.PRIOR_SESSION_ATR_MEAN, f"running@{SESSION}").values == (
        0.0,
        0.0,
        5.0,
        0.0,
    )


def test_a_new_session_drops_the_previous_sessions_vwap_state() -> None:
    # Verify (written after implementation): session-to-date VWAP never outlives its session.
    cfg = _config(F.VOLUME_WEIGHTED_ANCHOR)
    stale = _entry(K.SESSION_VWAP, (4.0, 2.0, 380.0), key=PRIOR.isoformat())
    _, carried = _run(cfg, bar(vwap=1.0, first=True), stale, previous_close=(1.0, PRIOR))
    keys = [x.key for x in carried.entries if x.component is K.SESSION_VWAP]
    assert keys == [SESSION.isoformat()]


# --- refusals of unsupported carry rules and malformed carried state -----------------------


@pytest.mark.parametrize("member", [K.SESSION_VWAP, K.INTRADAY_SCALE, K.PREVIOUS_CLOSE])
def test_session_carry_may_name_only_the_resettable_indicator_state(
    member: c.StateComponent,
) -> None:
    # Session aggregates are session-defined and the scales have their own
    # session_boundary_rule, so any other member is an unsupported carry rule, not ignored.
    cfg = _config(F.MOMENTUM, carry=frozenset({K.RSI, member}))
    with pytest.raises(e.UnsupportedSetting, match=r"state\.session_carry"):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())
    with pytest.raises(e.UnsupportedSetting, match=r"state\.session_carry"):
        fields.next_priors(context(), state(cfg), bind(cfg))


def test_a_bound_session_carry_is_checked_even_without_an_indicator() -> None:
    cfg = _config(carry=frozenset({K.SESSION_VWAP}))
    with pytest.raises(e.UnsupportedSetting, match=r"state\.session_carry"):
        fields.compute_fields((bar(),), bind(cfg), state=None, daily_context=())


_MALFORMED = [
    _entry(K.ATR, ()),  # VALUE without its value
    _entry(K.ATR, (1.0, 2.0)),  # VALUE with two values
    _entry(K.ATR, (1.0,) * 20, S.WARM_UP),  # a window past its period would silently seed
    _entry(K.EMA, (1.0,) * 20, S.WARM_UP),
    _entry(K.ATR, (1.0,), S.UNAVAILABLE),  # a status the layout does not give this window
    _entry(K.ATR, (1.0,), key="x"),  # an undocumented key
    _entry(K.ATR, (float("nan"),)),  # a non-finite carried value
    _entry(K.RSI, (1.0,), S.WARM_UP),  # half of a (gain, loss) pair
    _entry(K.ADX, (1.0, 1.0, 1.0), key="bar"),
    _entry(K.ADX, (1.0,), S.WARM_UP, key="bar"),
    _entry(K.BOLLINGER, (1.0,) * 21),
    _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), key="20000103"),  # not an ISO session date
    _entry(K.SESSION_VWAP, (1.0, 1.0), key=SESSION.isoformat()),
    _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), S.WARM_UP, key=SESSION.isoformat()),
    _entry(K.PRIOR_SESSION_ATR_MEAN, (1.0, 1.0, 0.0), key=f"running@{SESSION}"),
    _entry(K.PRIOR_SESSION_ATR_MEAN, (1.0,), key=f"later@{SESSION}"),
    _entry(K.DAILY_CLOSES, (1.0,)),  # a component with no carried-indicator layout
]


@pytest.mark.parametrize("entry", _MALFORMED)
def test_a_malformed_carried_indicator_entry_is_refused(entry: c.StateEntry) -> None:
    cfg = _config(*_ALL)
    base = state(cfg, previous_close=(1.0, SESSION))
    carried = dataclasses.replace(base, entries=(*base.entries, entry))
    with pytest.raises(e.SchemaMismatch, match="mst-carried-state/1"):
        fields.compute_fields((bar(),), bind(cfg), state=carried, daily_context=())
    with pytest.raises(e.SchemaMismatch, match="mst-carried-state/1"):
        fields.next_priors(context(), carried, bind(cfg))


def test_state_of_an_indicator_that_is_not_enabled_is_refused() -> None:
    cfg = _config(F.TREND_DIRECTION)
    base = state(cfg, previous_close=(1.0, SESSION))
    carried = dataclasses.replace(base, entries=(*base.entries, _entry(K.RSI, (1.0, 1.0))))
    with pytest.raises(e.SchemaMismatch, match="mst-carried-state/1"):
        fields.compute_fields((bar(),), bind(cfg), state=carried, daily_context=())


# --- set-level and value-domain refusals of carried state ---------------------------------

FUTURE = SESSION + timedelta(days=1)  # UNIT: a session after the bar's session


def _with_entries(cfg: c.MstConfig, *entries: c.StateEntry) -> c.CarriedState:
    base = state(cfg, previous_close=(1.0, SESSION), slots={(5, PRIOR): 1.0})
    return dataclasses.replace(base, entries=(*base.entries, *entries))


def _refused(
    cfg: c.MstConfig,
    carried: c.CarriedState,
    *,
    priors: bool = True,
    match: str = "mst-carried-state/1",
) -> None:
    with pytest.raises(e.SchemaMismatch, match=match):
        fields.compute_fields((bar(),), bind(cfg), state=carried, daily_context=())
    if priors:
        with pytest.raises(e.SchemaMismatch, match=match):
            fields.next_priors(context(), carried, bind(cfg))


_PREVIOUS = c.StateEntry(K.PREVIOUS_CLOSE, SESSION.isoformat(), S.VALUE, (1.0,), 1)
_SLOT = c.StateEntry(K.SLOT_VOLUME_BASELINE, f"5@{PRIOR}", S.VALUE, (1.0,), 1)


@pytest.mark.parametrize(
    "duplicate",
    [
        (_entry(K.ATR, (2.0,)), _entry(K.ATR, (100.0,))),  # the last copy would silently win
        (_PREVIOUS,),  # a second copy of a single
        (_SLOT,),  # a second copy of a slot
    ],
)
def test_a_repeated_component_and_key_is_refused(duplicate: tuple[c.StateEntry, ...]) -> None:
    cfg = _config(*_ALL)
    _refused(cfg, _with_entries(cfg, *duplicate))


def _mean(key: str, values: tuple[float, ...]) -> c.StateEntry:
    return _entry(K.PRIOR_SESSION_ATR_MEAN, values, key=key)


@pytest.mark.parametrize(
    "entries",
    [
        (_mean(f"prior@{PRIOR}", (1.0,)), _mean(f"prior@{EARLIER}", (2.0,))),  # two prior means
        (
            _mean(f"running@{SESSION}", (0.0, 0.0, 0.0, 0.0)),
            _mean(f"running@{PRIOR}", (0.0, 0.0, 0.0, 0.0)),
        ),
        (_vwap((1.0, 1.0, 0.0)), _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), key=PRIOR.isoformat())),
        (_mean(f"prior@{SESSION}", (1.0,)), _mean(f"running@{PRIOR}", (0.0, 0.0, 0.0, 0.0))),
        (_mean(f"prior@{PRIOR}", (1.0,)), _mean(f"running@{PRIOR}", (0.0, 0.0, 0.0, 0.0))),
    ],
)
def test_session_aggregates_are_single_and_ordered(entries: tuple[c.StateEntry, ...]) -> None:
    # One running@, one prior@ and one SESSION_VWAP at most; prior@ predates its running@.
    cfg = _config(*_ALL)
    _refused(cfg, _with_entries(cfg, *entries))


@pytest.mark.parametrize(
    "entry",
    [
        _mean(f"prior@{FUTURE}", (1.0,)),  # a denominator from a later session
        _mean(f"running@{FUTURE}", (0.0, 0.0, 0.0, 0.0)),
        _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), key=FUTURE.isoformat()),
    ],
)
def test_a_session_keyed_entry_dated_after_the_bar_is_refused(entry: c.StateEntry) -> None:
    cfg = _config(*_ALL)
    _refused(cfg, _with_entries(cfg, entry), priors=False)


_IMPOSSIBLE = [
    _entry(K.ATR, (-1.0,)),  # a negative ATR
    _entry(K.ATR, (-1.0,), S.WARM_UP),  # a negative true range
    _entry(K.EMA, (0.0,)),  # a non-positive EMA
    _entry(K.EMA, (-1.0,), S.WARM_UP),
    _entry(K.RSI, (-1.0, 1.0)),  # a negative average gain
    _entry(K.RSI, (1.0, -1.0)),
    _entry(K.RSI, (1.0, -1.0), S.WARM_UP),
    _entry(K.ADX, (1.0, 2.0), key="bar"),  # a high below its low
    _entry(K.ADX, (1.0, 0.0), key="bar"),  # a non-positive price
    _entry(K.ADX, (-1.0, 1.0), key="dm"),  # a negative Wilder sum
    _entry(K.ADX, (1.0, -1.0), S.WARM_UP, key="dm"),  # a negative directional movement
    _entry(K.ADX, (101.0,), key="dx"),  # an ADX above 100
    _entry(K.ADX, (-1.0,), S.WARM_UP, key="dx"),  # a DX below 0
    _entry(K.BOLLINGER, (0.0,), S.WARM_UP),
    _vwap((-1.0, 1.0, 0.0)),
    _vwap((1.0, -1.0, 0.0)),
    _vwap((1.0, 1.0, 2.5)),  # a non-whole session minute
    _vwap((1.0, 1.0, -5.0)),
    _mean(f"running@{SESSION}", (1.0, 0.5, 0.0, 0.0)),  # a count of 0.5
    _mean(f"running@{SESSION}", (-1.0, 1.0, 0.0, 0.0)),
    _mean(f"running@{SESSION}", (1.0, 1.0, -5.0, 0.0)),
    _mean(f"running@{SESSION}", (1.0, 1.0, 0.0, 0.5)),  # closed must be 0 or 1
    _mean(f"prior@{PRIOR}", (-1.0,)),
]


@pytest.mark.parametrize("entry", _IMPOSSIBLE)
def test_an_impossible_carried_value_is_refused(entry: c.StateEntry) -> None:
    # Finite values outside their definitional domain never reach a VALUE field.
    cfg = _config(*_ALL)
    _refused(cfg, _with_entries(cfg, entry))


# --- bounded ratios, strict keys, internal consistency, singles and slots -----------------


def test_adx_round_trips_a_one_sided_trend_without_refusing_its_own_state() -> None:
    # With S- = 0 the product-first DX 100 * |p - m| / (p + m) gives 100.00000000000001
    # for this UNIT sum, so the next call would refuse its own saved dx window.
    cfg = _config(F.TREND_STRENGTH)
    first, carried = _run(
        cfg,
        bar(),  # UNIT: no directional movement against the previous (1, 1) bar
        _entry(K.ADX, (1.0, 1.0), key="bar"),
        _entry(K.ADX, (11.1, 0.0), key="dm"),
        _entry(K.ADX, (100.0,), S.WARM_UP, key="dx"),
        previous_close=(1.0, SESSION),
    )
    assert first[F.TREND_STRENGTH] == typed(S.WARM_UP)
    assert all(0 <= x <= 100 for x in _state(carried, K.ADX, "dx").values)
    later = bar(start=T0 + timedelta(minutes=5), minute=10)
    result = fields.compute_fields((later,), bind(cfg), state=carried, daily_context=())
    assert all(0 <= x <= 100 for x in _state(result.state, K.ADX, "dx").values)


def test_rsi_of_a_one_sided_window_is_exactly_100() -> None:
    # The product-first 100 * G / (G + L) gives 100.00000000000001 for this UNIT gain.
    out, _ = _run(
        _config(F.MOMENTUM), bar(), _entry(K.RSI, (33.7, 0.0)), previous_close=(1.0, SESSION)
    )
    assert out[F.MOMENTUM] == value(100.0)


@pytest.mark.parametrize(
    "entry",
    [
        _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), key="1999-02-30"),  # an impossible date
        _mean("prior@1999-02-30", (1.0,)),
        _mean("running@1999-02-30", (0.0, 0.0, 0.0, 0.0)),
        _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), key="١٩٩٩-١٢-٣١"),
    ],
)
def test_session_keys_must_be_strict_ascii_iso_dates(entry: c.StateEntry) -> None:
    # The ordering and future checks compare these strings chronologically.
    cfg = _config(*_ALL)
    _refused(cfg, _with_entries(cfg, entry))


@pytest.mark.parametrize(
    "entry",
    [
        _vwap((5.0, 0.0, 0.0)),  # traded value with no traded volume
        _mean(f"running@{SESSION}", (5.0, 0.0, 0.0, 0.0)),  # an ATR sum over no bars
        _entry(K.RSI, (1.0, 1.0), S.WARM_UP),  # a change is a gain or a loss, not both
        _entry(K.ADX, (1.0, 1.0), S.WARM_UP, key="dm"),  # at most one directional movement
    ],
)
def test_internally_inconsistent_carried_values_are_refused(entry: c.StateEntry) -> None:
    # Each entry must be one the module itself could have produced.
    cfg = _config(*_ALL)
    _refused(cfg, _with_entries(cfg, entry))


def _single(
    component: c.StateComponent, key: str, status: c.AtomState, values: tuple
) -> c.StateEntry:
    return c.StateEntry(component, key, status, values, len(values))


_BAD_SINGLES_AND_SLOTS = [
    _single(K.PREVIOUS_CLOSE, SESSION.isoformat(), S.UNAVAILABLE, (1.0,)),  # status/value mismatch
    _single(K.PREVIOUS_CLOSE, "", S.VALUE, (1.0,)),
    _single(K.PREVIOUS_CLOSE, SESSION.isoformat(), S.VALUE, (0.0,)),  # a non-positive close
    _single(K.PREVIOUS_SESSION_CLOSE, "", S.UNINITIALIZED, (1.0,)),
    _single(K.PREVIOUS_SESSION_CLOSE, "1999-02-30", S.VALUE, (1.0,)),
    _single(K.INTRADAY_SCALE, "", S.VALUE, (1.0,)),  # VALUE needs the full lookback
    _single(K.INTRADAY_SCALE, "", S.WARM_UP, (1.0, 1.0)),
    _single(K.OVERNIGHT_SCALE, "", S.VALUE, (1.0, 1.0, 1.0)),
    _single(K.OVERNIGHT_SCALE, "x", S.UNINITIALIZED, ()),
    _single(K.SLOT_VOLUME_BASELINE, f"5@{EARLIER}", S.VALUE, ()),  # an empty slot
    _single(K.SLOT_VOLUME_BASELINE, f"05@{EARLIER}", S.VALUE, (1.0,)),  # a non-canonical minute
    _single(K.SLOT_VOLUME_BASELINE, f"5@{EARLIER}", S.VALUE, (-1.0,)),
    _single(K.SLOT_VOLUME_BASELINE, f"5@{EARLIER}", S.WARM_UP, (1.0,)),
    _single(K.SLOT_VOLUME_BASELINE, f"5@{FUTURE}", S.VALUE, (1.0,)),  # dated after the bar
    _single(K.PREVIOUS_CLOSE, FUTURE.isoformat(), S.VALUE, (1.0,)),  # dated after the bar
]


@pytest.mark.parametrize("entry", _BAD_SINGLES_AND_SLOTS)
def test_singles_and_slots_must_fit_the_layout(entry: c.StateEntry) -> None:
    # One predicate covers every entry, before any single or slot is read.
    cfg = config()
    base = state(cfg, previous_close=(1.0, SESSION), slots={(5, PRIOR): 1.0})
    kept = tuple(
        x
        for x in base.entries
        if x.component is K.SLOT_VOLUME_BASELINE or x.component is not entry.component
    )
    carried = dataclasses.replace(base, entries=(*kept, entry))
    _refused(cfg, carried)


def test_an_unobserved_bar_breaks_session_vwap_coverage() -> None:
    # A producible gap: last covered minute 5, then a bar at minute 15.
    cfg = _config(F.VOLUME_WEIGHTED_ANCHOR)
    item = bar(2.0, 4.0, 2.0, 4.0, 2.0, vwap=3.0, start=T0 + timedelta(minutes=15), minute=15)
    out, carried = _run(
        cfg, item, _entry(K.ATR, (2.0,)), _vwap((4.0, 2.0, 5.0)), previous_close=(2.0, SESSION)
    )
    assert out[F.VOLUME_WEIGHTED_ANCHOR] == typed(S.UNAVAILABLE)
    assert _state(carried, K.SESSION_VWAP, SESSION.isoformat()).status is S.UNAVAILABLE


# --- session keys between the clock's previous session and the bar's session ---------------

BETWEEN = PRIOR + timedelta(days=1)  # UNIT: the UNIT clock has no session between PRIOR, SESSION


@pytest.mark.parametrize(
    "entry",
    [
        _single(K.PREVIOUS_CLOSE, BETWEEN.isoformat(), S.VALUE, (1.0,)),
        _single(K.PREVIOUS_SESSION_CLOSE, BETWEEN.isoformat(), S.VALUE, (1.0,)),
        _single(K.SLOT_VOLUME_BASELINE, f"5@{BETWEEN}", S.VALUE, (1.0,)),
        _entry(K.SESSION_VWAP, (1.0, 1.0, 0.0), key=BETWEEN.isoformat()),
        _mean(f"prior@{BETWEEN}", (1.0,)),
        _mean(f"running@{BETWEEN}", (0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_a_session_keyed_entry_dated_between_the_clock_sessions_is_refused(
    entry: c.StateEntry,
) -> None:
    # The bar's previous_session_date is the clock's previous session, so no observed session
    # lies strictly between them; such a key comes from another clock or a wrong context.
    cfg = _config(*_ALL)
    base = state(cfg, previous_close=(1.0, SESSION), slots={(5, PRIOR): 1.0})
    kept = tuple(
        x
        for x in base.entries
        if x.component is K.SLOT_VOLUME_BASELINE or x.component is not entry.component
    )
    message = (
        f"carried {entry.component.value}[{entry.key}] is dated between the clock's previous "
        "session and the bar's session (mst-carried-state/1)"
    )
    carried = dataclasses.replace(base, entries=(*kept, entry))
    _refused(cfg, carried, match=f"^{re.escape(message)}$")  # the exact message, not a shared tag
