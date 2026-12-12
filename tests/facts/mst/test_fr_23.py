"""UNIT tests for FR-23: versioned carried state, split/resume and coherent inversion.

Source-free. Inputs are neutral normalized scalars, typed states, neutral UTC timestamps and
TEST-ONLY settings. The only price-like numbers are outputs of one inversion onto a relative
path anchored at a neutral 1.0; no OHLCV, price, volume or bar-shaped series is constructed.
The UNIT builders here are shared with ``test_fr_11_state`` and ``test_fr_12``.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import re
from collections.abc import Sequence
from datetime import timedelta
from decimal import ROUND_HALF_EVEN, Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import inversion, state

from .unit_builders.fr_23 import (
    CANON,
    CODEC_CASES,
    IDENTITY_CHANGES,
    NEUTRAL_SHA,
    T0,
    UNAVAILABLE,
    artifact,
    binding,
    bound_config,
    carried,
    codec_artifact,
    codec_config,
    codec_record,
    codec_state,
    record,
    sample_entries,
    typed,
    value,
    with_section,
)


def number(item: c.FieldValue) -> float:
    assert item.value is not None
    return item.value


def canon(x: float) -> Decimal:
    return Decimal(x).quantize(CANON, rounding=ROUND_HALF_EVEN)


def priors(**overrides: c.FieldValue) -> c.BarPriors:
    parts = {
        "previous_close": value(1.0),  # UNIT relative anchor
        "previous_session_close": value(1.0),  # UNIT relative anchor
        "intraday_scale": value(0.5),  # UNIT
        "overnight_scale": value(0.5),  # UNIT
        "volume_baseline": value(1.0),  # UNIT
    } | overrides
    return c.BarPriors(**parts)


def fr2_primitives(bar: c.ObservedBar, prior: c.BarPriors) -> dict[c.FieldId, float]:
    """FR-2 primitive formulas written from the requirement table (independent UNIT oracle)."""
    sigma = number(prior.intraday_scale)
    hi, lo = max(bar.open, bar.close), min(bar.open, bar.close)
    out = {
        c.FieldId.BODY: math.log(bar.close / bar.open) / sigma,
        c.FieldId.UPPER_WICK: math.log(bar.high / hi) / sigma,
        c.FieldId.LOWER_WICK: math.log(lo / bar.low) / sigma,
        c.FieldId.VOLUME: math.log(bar.volume / number(prior.volume_baseline)),
    }
    if bar.context.session_first:
        anchor, scale = number(prior.previous_session_close), number(prior.overnight_scale)
        out[c.FieldId.OVERNIGHT_GAP] = math.log(bar.open / anchor) / scale
    else:
        out[c.FieldId.INTRADAY_GAP] = math.log(bar.open / number(prior.previous_close)) / sigma
    if bar.bar_vwap is not None:
        out[c.FieldId.BAR_VWAP_OFFSET] = math.log(bar.bar_vwap / bar.close) / sigma
    return out


# --- UNIT codec builders for the composed replay (FIELD and GRAMMAR integrated) ----------


# --- signatures ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("impl", "name"),
    [
        (state.serialize_state, "serialize_state"),
        (state.deserialize_state, "deserialize_state"),
        (inversion.invert_primitives, "invert_primitives"),
    ],
)
def test_entry_point_signature_matches_the_contract(impl: object, name: str) -> None:
    assert callable(impl)
    expected = inspect.signature(getattr(c, name), eval_str=True)
    assert inspect.signature(impl, eval_str=True) == expected


# --- coherent inversion -------------------------------------------------------------------


@pytest.mark.parametrize("session_first", [False, True])
def test_inversion_then_fr2_recompute_reproduces_the_primitive_record(session_first: bool) -> None:
    rec = record(session_first=session_first, vwap=value(0.125))
    prior = priors(overnight_scale=value(0.25))
    bar = inversion.invert_primitives(rec, prior)
    expected = {field_id: canon(number(item)) for field_id, item in rec.items()}
    assert {k: canon(v) for k, v in fr2_primitives(bar, prior).items()} == expected
    assert bar.context == rec.context
    assert bar.price_basis is c.PriceBasis.RELATIVE_ANCHOR
    assert bar.source_precision is None  # no source rounding on a reconstructed path
    assert bar.halt_transition is None


@pytest.mark.parametrize("halt", [None, c.HaltTransition.HALT, c.HaltTransition.RESUME])
def test_inversion_carries_the_record_halt_transition(halt: c.HaltTransition | None) -> None:
    assert inversion.invert_primitives(record(halt=halt), priors()).halt_transition is halt


@settings(database=None, max_examples=200)
@given(
    gap=st.floats(-4, 4),
    body=st.floats(-4, 4),
    upper=st.floats(0, 4),
    lower=st.floats(0, 4),
)
def test_inverted_candles_satisfy_the_coupled_bounds(
    gap: float, body: float, upper: float, lower: float
) -> None:
    rec = record(gap=value(gap), body=value(body), upper=value(upper), lower=value(lower))
    bar = inversion.invert_primitives(rec, priors())
    assert 0.0 < bar.low <= min(bar.open, bar.close)
    assert max(bar.open, bar.close) <= bar.high < math.inf


def test_vwap_offset_inverts_inside_the_candle_and_stays_absent_when_not_admitted() -> None:
    bar = inversion.invert_primitives(record(vwap=value(0.125)), priors())
    assert bar.bar_vwap is not None
    assert bar.low <= bar.bar_vwap <= bar.high
    assert inversion.invert_primitives(record(), priors()).bar_vwap is None
    missing = record(vwap=typed(c.AtomState.MISSING))
    assert inversion.invert_primitives(missing, priors()).bar_vwap is None


def test_only_the_scoped_gap_is_inverted_against_its_own_prior_close_and_scale() -> None:
    gone = typed(UNAVAILABLE)
    later = inversion.invert_primitives(
        record(gap=value(1.0)),
        priors(previous_close=value(2.0), previous_session_close=gone, overnight_scale=gone),
    )
    first = inversion.invert_primitives(
        record(session_first=True, gap=value(1.0)),
        priors(previous_close=gone, previous_session_close=value(4.0), overnight_scale=value(0.25)),
    )
    assert canon(math.log(later.open / 2.0)) == canon(0.5)  # gap x intraday scale
    assert canon(math.log(first.open / 4.0)) == canon(0.25)  # gap x overnight scale


@pytest.mark.parametrize(
    ("session_first", "prior", "status"),
    [
        (False, "previous_close", UNAVAILABLE),
        (False, "intraday_scale", c.AtomState.UNINITIALIZED),
        (False, "volume_baseline", c.AtomState.WARM_UP),
        (True, "previous_session_close", UNAVAILABLE),
        (True, "overnight_scale", c.AtomState.UNINITIALIZED),
        (True, "intraday_scale", c.AtomState.WARM_UP),
    ],
)
def test_a_missing_scoped_prior_stays_unavailable_and_refuses(
    session_first: bool, prior: str, status: c.AtomState
) -> None:
    with pytest.raises(e.PriorUnavailable) as caught:
        inversion.invert_primitives(
            record(session_first=session_first), priors(**{prior: typed(status)})
        )
    assert (caught.value.name, caught.value.state) == (prior, status)
    assert not isinstance(caught.value, e.SchemaMismatch)  # no malformed-input handler


@pytest.mark.parametrize(
    "prior", ["previous_close", "intraday_scale", "volume_baseline", "previous_session_close"]
)
def test_a_non_positive_prior_refuses_rather_than_seeding_a_path(prior: str) -> None:
    session_first = prior == "previous_session_close"
    with pytest.raises(e.SchemaMismatch, match=f"{prior}.*positive"):
        inversion.invert_primitives(
            record(session_first=session_first), priors(**{prior: value(0.0)})
        )


@pytest.mark.parametrize(
    ("part", "status"),
    [
        ("intraday_gap", c.AtomState.WARM_UP),
        ("body", c.AtomState.UNINITIALIZED),
        ("upper_wick", c.AtomState.UNDEFINED),
        ("volume", c.AtomState.UNDEFINED),
    ],
)
def test_a_typed_primitive_is_not_inverted_into_a_number(part: str, status: c.AtomState) -> None:
    with pytest.raises(e.PriorUnavailable) as caught:
        inversion.invert_primitives(
            dataclasses.replace(record(), **{part: typed(status)}), priors()
        )
    assert (caught.value.name, caught.value.state) == (part, status)
    assert not isinstance(caught.value, e.SchemaMismatch)


def test_observed_zero_volume_inverts_to_exactly_zero() -> None:
    bar = inversion.invert_primitives(
        record(volume=typed(c.AtomState.NO_TRADE)), priors(volume_baseline=typed(UNAVAILABLE))
    )
    assert bar.volume == 0.0


@pytest.mark.parametrize(
    ("overrides", "vwap", "prior"),
    [
        ({"upper_wick": value(-0.125)}, None, {}),
        ({"lower_wick": value(-0.125)}, None, {}),
        ({}, value(0.5), {}),  # VWAP above the high
        ({}, value(-0.5), {}),  # VWAP below the low
        ({"intraday_gap": value(1e6)}, None, {}),  # exp overflow
        ({"intraday_gap": value(-1e6)}, None, {}),  # underflow to a zero price
        ({"volume": value(1e6)}, None, {}),  # exp overflow
        ({"volume": value(10.0)}, None, {"volume_baseline": value(1e308)}),  # infinite volume
    ],
)
def test_incoherent_or_non_finite_inversion_raises_instead_of_clipping(
    overrides: dict[str, c.FieldValue], vwap: c.FieldValue | None, prior: dict[str, c.FieldValue]
) -> None:
    with pytest.raises(e.IncoherentInversion):
        inversion.invert_primitives(
            dataclasses.replace(record(vwap=vwap), **overrides), priors(**prior)
        )


def test_quote_primitives_refuse_because_an_observed_bar_cannot_carry_them() -> None:
    rec = dataclasses.replace(record(), relative_spread=value(0.125))
    with pytest.raises(e.SchemaMismatch, match="quote"):
        inversion.invert_primitives(rec, priors())


def test_rescaled_anchor_and_volume_unit_scale_the_path_but_not_the_primitives() -> None:
    rec = record(vwap=value(0.125))
    base_priors = priors()
    scaled_priors = priors(
        previous_close=value(8.0), previous_session_close=value(8.0), volume_baseline=value(1024.0)
    )
    base = inversion.invert_primitives(rec, base_priors)
    scaled = inversion.invert_primitives(rec, scaled_priors)
    prices = ("open", "high", "low", "close", "bar_vwap")
    assert [getattr(scaled, p) for p in prices] == [8.0 * getattr(base, p) for p in prices]
    assert scaled.volume == 1024.0 * base.volume
    assert fr2_primitives(scaled, scaled_priors) == fr2_primitives(base, base_priors)


# --- versioned carried state --------------------------------------------------------------


def test_state_round_trips_exactly_and_keeps_unavailable_history_typed() -> None:
    bound = artifact(bound_config())
    original = carried(bound, sample_entries())
    restored = state.deserialize_state(state.serialize_state(original), artifact=bound)
    assert restored == original
    gone = [entry for entry in restored.entries if entry.status is UNAVAILABLE]
    assert [entry.component for entry in gone] == [
        c.StateComponent.DAILY_CLOSES,
        c.StateComponent.REGIME_FILTER,
    ]
    assert all(entry.values == () for entry in gone)
    empty = carried(bound, (), through=None)
    assert state.deserialize_state(state.serialize_state(empty), artifact=bound) == empty


def test_an_unreachable_regime_state_round_trips_and_decodes_to_minus_inf() -> None:
    bound = artifact(bound_config())
    filtered = c.RegimeFilterState(NEUTRAL_SHA, (0.0, -math.inf))  # UNIT digest and state
    original = carried(bound, (c.regime_filter_state_entry(filtered),))
    restored = state.deserialize_state(state.serialize_state(original), artifact=bound)
    assert restored == original
    (entry,) = restored.entries
    assert c.regime_filter_state_from_entry(entry).log_filtered == (0.0, -math.inf)


def test_serialized_state_is_deterministic_and_carries_its_format_version() -> None:
    bound = artifact(bound_config())
    data = state.serialize_state(carried(bound, sample_entries()))
    assert data == state.serialize_state(carried(bound, sample_entries()))
    assert json.loads(data)[0] == state.STATE_FORMAT


def test_deserialize_refuses_an_incompatible_format_version() -> None:
    bound = artifact(bound_config())
    data = state.serialize_state(carried(bound, sample_entries()))
    other = data.replace(state.STATE_FORMAT.encode(), b"mst-carried-state/0", 1)
    with pytest.raises(e.ArtifactIncompatible, match="format"):
        state.deserialize_state(other, artifact=bound)


def test_state_format_tag_is_distinct_from_the_contract_state_schema() -> None:
    assert state.STATE_FORMAT != c.STATE_SCHEMA_VERSION


def test_state_and_artifact_agreeing_on_a_non_contract_schema_still_refuse() -> None:
    elsewhere = artifact(bound_config(), state_schema_version="UNIT-STATE/1")
    data = state.serialize_state(carried(elsewhere, sample_entries()))
    with pytest.raises(e.ArtifactIncompatible, match="schema"):
        state.deserialize_state(data, artifact=elsewhere)


@pytest.mark.parametrize(("section", "changes", "digest"), IDENTITY_CHANGES)
def test_deserialize_is_bound_to_the_calendar_and_session_carry_identity(
    section: str, changes: dict[str, object], digest: str
) -> None:
    bound = artifact(bound_config())
    original = carried(bound, sample_entries())
    data = state.serialize_state(original)
    assert state.deserialize_state(data, artifact=bound) == original
    other = artifact(with_section(bound_config(), section, **changes))
    with pytest.raises(e.ArtifactIncompatible, match=digest):
        state.deserialize_state(data, artifact=other)


@pytest.mark.parametrize("key", ["calendar_sha256", "session_carry_sha256"])
def test_state_bytes_without_a_configuration_digest_refuse(key: str) -> None:
    bound = artifact(bound_config())
    original = carried(bound, sample_entries())
    data = state.serialize_state(original)
    assert state.deserialize_state(data, artifact=bound) == original
    keyless = re.sub(b'"' + key.encode() + b'":"[0-9a-f]{64}",', b"", data)
    assert keyless != data
    with pytest.raises(e.ArtifactIncompatible, match=key):
        state.deserialize_state(keyless, artifact=bound)


def test_deserialize_is_bound_to_the_artifact_state_schema_and_field_atom_identity() -> None:
    bound = artifact(bound_config())
    data = state.serialize_state(carried(bound, sample_entries()))
    with pytest.raises(e.ArtifactIncompatible, match="schema"):
        state.deserialize_state(
            data, artifact=artifact(bound_config(), state_schema_version="UNIT-STATE/2")
        )
    with pytest.raises(e.ArtifactIncompatible, match="field_atom"):
        state.deserialize_state(data, artifact=artifact(bound_config(c.RoundingRule.HALF_UP)))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (None, b"not json"),
        (None, b"\xff"),
        (None, b"[]"),
        (None, b'{"a":1,"b":2}'),
        (b"0.1,0.2", b"NaN,0.2"),  # non-finite constant
        (b'"symbol":"UNIT",', b""),  # missing key
        (b'"symbol":"UNIT",', b'"extra":1,"symbol":"UNIT",'),  # extra key
        (b"0.1,0.2", b'"0.1",0.2'),  # string-typed number
        (b'"eligible_count":1,', b'"eligible_count":true,'),  # bool-typed count
        (b'"warm_up"', b'"bogus"'),  # unknown status
        (b'{"$datetime":"2000-01-03T14:30:00+00:00"}', b'"2000-01-03"'),  # untagged datetime
    ],
)
def test_deserialize_refuses_malformed_or_non_canonical_bytes(
    old: bytes | None, new: bytes
) -> None:
    bound = artifact(bound_config())
    data = state.serialize_state(carried(bound, sample_entries()))
    if old is not None:
        assert old in data
    mutated = new if old is None else data.replace(old, new, 1)
    with pytest.raises(e.ArtifactIncompatible):
        state.deserialize_state(mutated, artifact=bound)


@pytest.mark.parametrize(
    "entry",
    [
        c.StateEntry(c.StateComponent.DAILY_CLOSES, "", UNAVAILABLE, (0.0,), 0),
        c.StateEntry(c.StateComponent.ATR, "", c.AtomState.UNINITIALIZED, (0.0,), 0),
        c.StateEntry(c.StateComponent.EMA, "", c.AtomState.NO_TRADE, (), 0),
        c.StateEntry(c.StateComponent.EMA, "", c.AtomState.VALUE, (math.inf,), 1),
    ],
)
def test_state_refuses_a_numeric_seed_for_unavailable_history_or_invalid_entries(
    entry: c.StateEntry,
) -> None:
    bound = artifact(bound_config())
    with pytest.raises(e.SchemaMismatch):
        state.serialize_state(carried(bound, (entry,)))


def test_deserialize_refuses_well_formed_bytes_that_seed_unavailable_history() -> None:
    bound = artifact(bound_config())
    data = state.serialize_state(carried(bound, sample_entries()))
    seeded = data.replace(
        b'"status":"unavailable","values":[]', b'"status":"unavailable","values":[0.0]', 1
    )
    assert seeded != data
    with pytest.raises(e.SchemaMismatch):
        state.deserialize_state(seeded, artifact=bound)


def test_deserialize_refuses_a_non_utc_through_time() -> None:
    bound = artifact(bound_config())
    data = state.serialize_state(carried(bound, sample_entries()))
    shifted = data.replace(b"+00:00", b"+01:00", 1)
    with pytest.raises(e.SchemaMismatch):
        state.deserialize_state(shifted, artifact=bound)


# --- split / resume -----------------------------------------------------------------------


def _fold(carry: c.CarriedState, items: Sequence[int]) -> c.CarriedState:
    """UNIT neutral causal fold: a running sum that warms up over three items."""
    for item in items:
        running, history = carry.entries
        count = running.eligible_count + 1
        total = (running.values[0] if running.values else 0.0) + item / 10
        status = c.AtomState.VALUE if count >= 3 else c.AtomState.WARM_UP  # TEST-ONLY window
        running = c.StateEntry(running.component, running.key, status, (total,), count)
        carry = dataclasses.replace(
            carry, through=T0 + timedelta(minutes=5 * count), entries=(running, history)
        )
    return carry


def test_split_and_resume_through_serialized_state_equals_uninterrupted_processing() -> None:
    bound = artifact(bound_config())
    initial = carried(
        bound,
        (
            c.StateEntry(c.StateComponent.EMA, "", c.AtomState.UNINITIALIZED, (), 0),
            c.StateEntry(c.StateComponent.DAILY_CLOSES, "", UNAVAILABLE, (), 0),
        ),
        through=None,
    )
    items = (3, 1, 4, 1, 5, 9, 2, 6)  # UNIT neutral integers
    direct = _fold(initial, items)
    for k in range(len(items) + 1):
        resumed_from = state.deserialize_state(
            state.serialize_state(_fold(initial, items[:k])), artifact=bound
        )
        resumed = _fold(resumed_from, items[k:])
        assert resumed == direct, k
        assert state.serialize_state(resumed) == state.serialize_state(direct), k
    assert direct.entries[1].status is UNAVAILABLE
    assert direct.entries[1].values == ()


# --- composed replay: sufficiency and one-step split/resume (FR-23) ----------------------


@pytest.mark.parametrize(("session_first", "halt"), CODEC_CASES)
def test_replay_recomputes_the_primitive_record_from_the_record_and_carried_state_alone(
    session_first: bool, halt: c.HaltTransition | None
) -> None:
    config = codec_config()
    rec = codec_record(session_first=session_first, halt=halt)
    carry = codec_state(config, session_first=session_first)
    result = state.recompute_and_encode((rec,), carry, codec_artifact(config), binding(config))
    (fields,) = result.computation.fields
    again = fields.primitive
    assert again.context == rec.context
    assert again.halt_transition is halt  # the halt survives the replay
    assert [(f, v.state, canon(number(v))) for f, v in again.items()] == [
        (f, v.state, canon(number(v))) for f, v in rec.items()
    ]
    assert fields.conditioning == ((c.FieldId.REGIME, typed(UNAVAILABLE)),)  # no regime source
    assert result.computation.state.through == rec.context.bar_end
    assert result.computation.exclusions == ()


@pytest.mark.parametrize(("session_first", "halt"), CODEC_CASES)
def test_one_replay_step_resumed_from_serialized_state_equals_the_uninterrupted_step(
    session_first: bool, halt: c.HaltTransition | None
) -> None:
    config = codec_config()
    bound, bind = codec_artifact(config), binding(config)
    carry = codec_state(config, session_first=session_first)
    rec = codec_record(session_first=session_first, halt=halt)
    resumed_from = state.deserialize_state(state.serialize_state(carry), artifact=bound)
    direct = state.recompute_and_encode((rec,), carry, bound, bind)
    resumed = state.recompute_and_encode((rec,), resumed_from, bound, bind)
    assert resumed == direct
    assert resumed.sequences[0].token_ids == direct.sequences[0].token_ids
    assert state.serialize_state(resumed.computation.state) == state.serialize_state(
        direct.computation.state
    )


def test_a_resumed_step_without_a_previous_close_stops_exactly_like_the_direct_step() -> None:
    config = codec_config()
    bound, bind = codec_artifact(config), binding(config)
    carry = codec_state(config, stale_close=True)
    resumed_from = state.deserialize_state(state.serialize_state(carry), artifact=bound)
    for start in (carry, resumed_from):
        with pytest.raises(e.PriorUnavailable) as caught:
            state.recompute_and_encode((codec_record(),), start, bound, bind)
        assert (caught.value.name, caught.value.state) == ("previous_close", UNAVAILABLE)
