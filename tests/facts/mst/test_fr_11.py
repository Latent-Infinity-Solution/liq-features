"""UNIT tests for FR-11 bin-level decode: representatives, bounds and source-checked errors.

Source-free: grammar strings over neutral UNIT alphabets; the ``source`` records hold neutral
UNIT field scalars and typed states, never prices or volumes. Expected values are derived by
hand from the registered decode rule. All settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
from decimal import Decimal
from typing import cast

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer.decode import decode

from .unit_builders.fr_22 import (
    BODY,
    ESCAPE_BAR,
    FIRST_BAR,
    IG,
    LATER_BAR,
    MOM,
    OG,
    SESSION_TOKENS,
    S,
    artifact,
    context,
)

K = c.AtomKind
VALUE = c.AtomState.VALUE
WARM_UP = c.AtomState.WARM_UP
UNAVAILABLE = c.FieldValue(c.AtomState.UNAVAILABLE, None)


def _value(
    field: c.FieldId, kind: c.AtomKind, rep: float, lower: float, upper: float
) -> c.DecodedValue:
    return c.DecodedValue(field, kind, VALUE, rep, lower, upper, None)


WARM = c.DecodedValue(MOM, K.STATE, WARM_UP, None, None, None, None)


def test_ordinary_bins_decode_to_the_uniform_mean_with_bin_bounds() -> None:
    (decoded,) = decode(LATER_BAR, artifact(), source=None)
    assert decoded == c.DecodedBar(
        0,
        1,
        (),
        (_value(IG, K.ORDINARY, 0.5, 0.0, 1.0), _value(BODY, K.ORDINARY, -0.5, -1.0, 0.0), WARM),
        c.Tier.ATOM,
    )


def test_point_representative_rule_decodes_to_the_bin_representative() -> None:
    art = artifact(decode_rule=c.DecodeRule.POINT_REPRESENTATIVE)
    (decoded,) = decode(LATER_BAR, art, source=None)
    assert decoded.values[:2] == (
        _value(IG, K.ORDINARY, 0.75, 0.0, 1.0),
        _value(BODY, K.ORDINARY, -0.75, -1.0, 0.0),
    )


def test_point_masses_decode_exactly_and_typed_states_as_themselves() -> None:
    (decoded,) = decode(FIRST_BAR, artifact(), source=None)
    assert decoded.controls == (S.SESSION_OPEN,)
    assert decoded.time_bucket == 0
    assert decoded.values == (
        _value(OG, K.ORDINARY, 0.0, -1.0, 1.0),
        _value(BODY, K.POINT_MASS, 0.0, 0.0, 0.0),
        _value(MOM, K.POINT_MASS, 0.5, 0.5, 0.5),
    )
    (later,) = decode(LATER_BAR, artifact(), source=None)
    assert later.values[2].representative is None
    assert later.values[2].state is WARM_UP


def test_escapes_decode_at_the_declared_precision() -> None:
    (decoded,) = decode(ESCAPE_BAR, artifact(), source=None)  # code -12, precision 0.25
    assert decoded.values[0] == _value(IG, K.ESCAPE, -3.0, -3.25, -2.75)
    tokens = [c.TIME_OF_DAY_BASE, S.ESC, 39, S.ESC_END, 516, 518, S.END_OF_BAR]  # code 7
    (decoded,) = decode(tokens, artifact(escape_precision=Decimal("0.1")), source=None)
    assert decoded.values[0] == _value(IG, K.ESCAPE, 0.7, 0.6, 0.8)  # decimal, not 7 * 0.1


def test_sequence_decode_reports_position_bucket_controls_and_tier() -> None:
    decoded = decode(SESSION_TOKENS, artifact(), source=None)
    assert [(d.position, d.time_bucket, d.controls, d.tier) for d in decoded] == [
        (0, 0, (S.SESSION_OPEN,), c.Tier.ATOM),
        (1, 1, (S.HALT,), c.Tier.ATOM),
        (2, 2, (S.SESSION_CLOSE, S.EARLY_CLOSE), c.Tier.ATOM),
    ]
    assert [v.field_id for v in decoded[0].values] == [OG, BODY, MOM]
    assert [v.field_id for v in decoded[1].values] == [IG, BODY, MOM]


def _source(**fields: c.FieldValue) -> c.BarFields:
    first = "overnight_gap" in fields
    primitive = c.PrimitiveRecord(
        context=context(0 if first else 35, first=first),
        intraday_gap=fields.get("intraday_gap"),
        overnight_gap=fields.get("overnight_gap"),
        body=fields.get("body", UNAVAILABLE),
        upper_wick=UNAVAILABLE,
        lower_wick=UNAVAILABLE,
        volume=UNAVAILABLE,
        bar_vwap_offset=None,
        relative_spread=None,
        top_of_book_imbalance=None,
        mid_change=None,
        halt_transition=None,
    )
    conditioning = (MOM, fields["momentum"]) if "momentum" in fields else None
    return c.BarFields(primitive, (conditioning,) if conditioning else (), False)


LATER_SOURCE = _source(  # UNIT neutral scalars
    intraday_gap=c.FieldValue(VALUE, 0.625),
    body=c.FieldValue(VALUE, -0.125),
    momentum=c.FieldValue(WARM_UP, None),
)


def test_errors_appear_only_with_source_and_are_absolute_differences() -> None:
    (without,) = decode(LATER_BAR, artifact(), source=None)
    assert all(v.error is None for v in without.values)
    (decoded,) = decode(LATER_BAR, artifact(), source=[LATER_SOURCE])
    assert [v.error for v in decoded.values] == [0.125, 0.375, None]
    assert [dataclasses.replace(v, error=None) for v in decoded.values] == list(without.values)


@pytest.mark.parametrize(
    "source",
    [
        [LATER_SOURCE, LATER_SOURCE],  # one source record per decoded bar
        [dataclasses.replace(LATER_SOURCE, conditioning=())],  # field absent from source
        [dataclasses.replace(LATER_SOURCE, conditioning=((MOM, c.FieldValue(VALUE, 0.5)),))],
        [
            _source(
                overnight_gap=c.FieldValue(VALUE, 0.0),
                body=c.FieldValue(VALUE, 0.0),
                momentum=c.FieldValue(WARM_UP, None),
            )
        ],  # session-first source for a later bar
    ],
)
def test_decode_refuses_a_source_that_does_not_match_the_tokens(
    source: list[c.BarFields],
) -> None:
    with pytest.raises(e.SchemaMismatch):
        decode(LATER_BAR, artifact(), source=source)


@pytest.mark.parametrize("tokens", [[], LATER_BAR[:2], [*LATER_BAR[:1], 999], SESSION_TOKENS[:-1]])
def test_decode_refuses_tokens_that_are_not_a_complete_valid_unit(tokens: list[int]) -> None:
    with pytest.raises(e.GrammarViolation):
        decode(tokens, artifact(), source=None)


UNREGISTERED_RULE = cast(c.DecodeRule, "UNIT-UNREGISTERED")  # deliberately not a member


@pytest.mark.parametrize(
    ("art", "error"),
    [
        (artifact(decode_rule=c.UNBOUND), e.UnboundSetting),
        (artifact(decode_rule=UNREGISTERED_RULE), e.UnsupportedSetting),
        (artifact(escape_precision=c.UNBOUND), e.UnboundSetting),
        (artifact(escape_precision=Decimal(0)), e.UnsupportedSetting),
        (artifact(bucket=c.UNBOUND), e.UnboundSetting),
    ],
)
def test_decode_refuses_unbound_or_unsupported_settings_before_work(
    art: c.MstArtifact, error: type[Exception]
) -> None:
    with pytest.raises(error):
        decode([999], art, source=None)  # invalid tokens: the settings refusal comes first
