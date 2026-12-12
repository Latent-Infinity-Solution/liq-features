"""UNIT tests for the FR-11 residual layer: exact integer codes at the declared precision.

Source-free: neutral normalized scalars, typed states and TEST-ONLY settings only. Residuals act
on scale-free normalized values, so no anchor or price level appears anywhere in this module.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Sequence
from decimal import Decimal

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import inversion

from .unit_builders.fr_23 import STEP, artifact, bound_config, record, typed, value, with_section

F = c.FieldId


def decoded(field_id: c.FieldId, representative: float | None) -> c.DecodedValue:
    if representative is None:
        return c.DecodedValue(
            field_id, c.AtomKind.ORDINARY, c.AtomState.VALUE, None, None, None, None
        )
    lower, upper = representative - 0.0625, representative + 0.0625  # UNIT bin bounds
    return c.DecodedValue(
        field_id, c.AtomKind.ORDINARY, c.AtomState.VALUE, representative, lower, upper, None
    )


def decoded_state(field_id: c.FieldId, status: c.AtomState) -> c.DecodedValue:
    return c.DecodedValue(field_id, c.AtomKind.STATE, status, None, None, None, None)


def decoded_bar(
    values: Sequence[c.DecodedValue], *, position: int = 0, bucket: int = 0
) -> c.DecodedBar:
    return c.DecodedBar(position, bucket, (), tuple(values), c.Tier.ATOM)


def spans_for(residuals: Sequence[c.BarResiduals]) -> list[c.BarSpan]:
    return [c.BarSpan(item.bar_start, 0, 1, c.Tier.ATOM) for item in residuals]  # UNIT offsets


def bar_fields(rec: c.PrimitiveRecord) -> c.BarFields:
    return c.BarFields(rec, (), False)


def by_field(bar: c.DecodedBar) -> dict[c.FieldId, c.DecodedValue]:
    return {item.field_id: item for item in bar.values}


def unit_record(gap: float, body: float, lower: float, offset: int = 0) -> c.PrimitiveRecord:
    return record(
        offset=offset,
        gap=value(gap),
        body=value(body),
        upper=value(0.0),
        lower=value(lower),
        volume=typed(c.AtomState.NO_TRADE),
    )


def unit_decoded(
    gap: float, body: float, lower: float, *, position: int = 0, bucket: int = 0
) -> c.DecodedBar:
    return decoded_bar(
        [
            decoded(F.INTRADAY_GAP, gap),
            decoded(F.BODY, body),
            decoded(F.UPPER_WICK, 0.0),
            decoded(F.LOWER_WICK, lower),
            decoded_state(F.VOLUME, c.AtomState.NO_TRADE),
            decoded(F.MOMENTUM, 0.5),  # conditioning value; never carries a residual
        ],
        position=position,
        bucket=bucket,
    )


@pytest.mark.parametrize(
    ("impl", "name"),
    [
        (inversion.compute_residuals, "compute_residuals"),
        (inversion.apply_residuals, "apply_residuals"),
    ],
)
def test_entry_point_signature_matches_the_contract(impl: object, name: str) -> None:
    assert callable(impl)
    expected = inspect.signature(getattr(c, name), eval_str=True)
    assert inspect.signature(impl, eval_str=True) == expected


def test_residuals_are_integer_codes_at_the_declared_precision() -> None:
    rec = unit_record(0.5, 0.375, 0.0)
    (residuals,) = inversion.compute_residuals(
        [bar_fields(rec)], [unit_decoded(0.5, 0.125, 0.25)], artifact(bound_config())
    )
    assert residuals.bar_start == rec.context.bar_start
    # UNIT hand values at 0.001: (0.375 - 0.125) / 0.001 = 250; (0.0 - 0.25) / 0.001 = -250.
    assert residuals.residuals == (
        (F.INTRADAY_GAP, 0),
        (F.BODY, 250),
        (F.UPPER_WICK, 0),
        (F.LOWER_WICK, -250),
    )
    assert all(type(code) is int for _, code in residuals.residuals)


@pytest.mark.parametrize(
    ("precision", "numbers"),
    [
        (STEP, (0.375, -0.5, 0.003)),
        (Decimal("0.01"), (0.1, -0.3, 0.07)),
    ],
)
def test_residual_layer_round_trips_primitive_values_exactly(
    precision: Decimal, numbers: tuple[float, float, float]
) -> None:
    bound = artifact(with_section(bound_config(), "decode", residual_precision=precision))
    source = unit_decoded(0.0, 0.0, 0.0)
    residuals = inversion.compute_residuals([bar_fields(unit_record(*numbers))], [source], bound)
    (restored,) = inversion.apply_residuals([source], residuals, bound, spans=spans_for(residuals))
    values = by_field(restored)
    for field_id, expected in zip((F.INTRADAY_GAP, F.BODY, F.LOWER_WICK), numbers, strict=True):
        exact = values[field_id]
        assert exact.representative == expected
        assert exact.lower == exact.upper == expected
        assert exact.error is None
        assert exact.kind is c.AtomKind.ORDINARY
    assert values[F.VOLUME] == decoded_state(F.VOLUME, c.AtomState.NO_TRADE)
    assert values[F.MOMENTUM] == decoded(F.MOMENTUM, 0.5)
    assert restored.position == source.position


@pytest.mark.parametrize(
    ("rule", "tie_steps"), [(c.RoundingRule.HALF_EVEN, 2), (c.RoundingRule.HALF_UP, 3)]
)
def test_off_grid_values_land_on_the_precision_grid_under_the_field_rounding_rule(
    rule: c.RoundingRule, tie_steps: int
) -> None:
    bound = artifact(bound_config(rule))
    source = unit_decoded(0.0, 0.0, 0.0)
    # UNIT: 0.1234 / 0.001 = 123.4 steps -> 123; 0.0025 is an exact 2.5-step tie.
    rec = unit_record(0.1234, 0.0025, 0.0)
    residuals = inversion.compute_residuals([bar_fields(rec)], [source], bound)
    assert dict(residuals[0].residuals)[F.BODY] == tie_steps
    (restored,) = inversion.apply_residuals([source], residuals, bound, spans=spans_for(residuals))
    assert by_field(restored)[F.INTRADAY_GAP].representative == 0.123


TENTH = Decimal("0.1")  # TEST-ONLY residual precision
SLOTS = (F.INTRADAY_GAP, F.BODY, F.LOWER_WICK)


def _round_trip(
    rule: c.RoundingRule, numbers: tuple[float, float, float], reps: tuple[float, float, float]
) -> tuple[c.BarResiduals, c.DecodedBar]:
    bound = artifact(with_section(bound_config(rule), "decode", residual_precision=TENTH))
    source = unit_decoded(*reps)
    residuals = inversion.compute_residuals([bar_fields(unit_record(*numbers))], [source], bound)
    (restored,) = inversion.apply_residuals([source], residuals, bound, spans=spans_for(residuals))
    return residuals[0], restored


@pytest.mark.parametrize("rule", list(c.RoundingRule))
@pytest.mark.parametrize(
    ("numbers", "reps"),
    [
        ((0.3, -0.3, 0.7), (0.0, 0.0, 0.0)),
        ((-1.1, 0.7, 1.1), (0.05, -0.05, 0.15)),  # off-grid decoded representatives
    ],
)
def test_on_grid_values_round_trip_losslessly_under_every_rounding_rule(
    rule: c.RoundingRule, numbers: tuple[float, float, float], reps: tuple[float, float, float]
) -> None:
    _, restored = _round_trip(rule, numbers, reps)
    values = by_field(restored)
    mismatches = [
        (field_id, values[field_id].representative, source)
        for field_id, source in zip(SLOTS, numbers, strict=True)
        if values[field_id].representative != source
    ]
    assert mismatches == []


@pytest.mark.parametrize("rule", list(c.RoundingRule))
def test_on_grid_codes_count_exact_steps_under_every_rounding_rule(rule: c.RoundingRule) -> None:
    # UNIT hand values at 0.1 with zero representatives: 0.3 -> 3, -0.3 -> -3, 0.7 -> 7 steps.
    residuals, _ = _round_trip(rule, (0.3, -0.3, 0.7), (0.0, 0.0, 0.0))
    assert dict(residuals.residuals) == {
        F.INTRADAY_GAP: 3,
        F.BODY: -3,
        F.UPPER_WICK: 0,
        F.LOWER_WICK: 7,
    }


@pytest.mark.parametrize(
    ("numbers", "steps"),
    [
        # UNIT 0.25, -0.25, 0.34 are 2.5, -2.5 and 3.4 steps at 0.1
        (
            (0.25, -0.25, 0.34),
            {
                c.RoundingRule.HALF_EVEN: (2, -2, 3),
                c.RoundingRule.HALF_UP: (3, -3, 3),
                c.RoundingRule.DOWN: (2, -2, 3),
                c.RoundingRule.FLOOR: (2, -3, 3),
                c.RoundingRule.CEILING: (3, -2, 4),
            },
        ),
        # UNIT 0.75, -0.34, 0.06 are 7.5, -3.4 and 0.6 steps at 0.1
        (
            (0.75, -0.34, 0.06),
            {
                c.RoundingRule.HALF_EVEN: (8, -3, 1),
                c.RoundingRule.HALF_UP: (8, -3, 1),
                c.RoundingRule.DOWN: (7, -3, 0),
                c.RoundingRule.FLOOR: (7, -4, 0),
                c.RoundingRule.CEILING: (8, -3, 1),
            },
        ),
    ],
)
@pytest.mark.parametrize("rule", list(c.RoundingRule))
def test_off_grid_values_land_on_the_rule_step_under_every_rounding_rule(
    rule: c.RoundingRule,
    numbers: tuple[float, float, float],
    steps: dict[c.RoundingRule, tuple[int, int, int]],
) -> None:
    residuals, restored = _round_trip(rule, numbers, (0.0, 0.0, 0.0))
    codes = dict(residuals.residuals)
    assert tuple(codes[field_id] for field_id in SLOTS) == steps[rule]
    values = by_field(restored)
    assert tuple(values[field_id].representative for field_id in SLOTS) == tuple(
        n / 10 for n in steps[rule]
    )


def test_the_largest_exact_step_count_round_trips_and_one_more_step_refuses() -> None:
    # UNIT: 999999999999.999 is 10**15 - 1 steps of 0.001 (15 significant digits).
    edge = 999999999999.999
    bound = artifact(bound_config(c.RoundingRule.FLOOR))  # STEP is 0.001
    source = unit_decoded(0.0, 0.0, 0.0)
    residuals = inversion.compute_residuals(
        [bar_fields(unit_record(edge, 0.0, 0.0))], [source], bound
    )
    (restored,) = inversion.apply_residuals([source], residuals, bound, spans=spans_for(residuals))
    assert by_field(restored)[F.INTRADAY_GAP].representative == edge
    beyond = unit_record(1e12, 0.0, 0.0)  # UNIT: exactly 10**15 steps
    with pytest.raises(e.SchemaMismatch, match="exact residual range"):
        inversion.compute_residuals([bar_fields(beyond)], [source], bound)


def test_a_residual_code_that_leaves_the_exact_range_refuses() -> None:
    bound = artifact(bound_config())
    codes = ((F.INTRADAY_GAP, 10**15), (F.BODY, 0), (F.UPPER_WICK, 0), (F.LOWER_WICK, 0))
    residuals = [c.BarResiduals(record().context.bar_start, codes)]
    with pytest.raises(e.SchemaMismatch, match="exact residual range"):
        inversion.apply_residuals(
            [unit_decoded(0.0, 0.0, 0.0)], residuals, bound, spans=spans_for(residuals)
        )


def _compute(bound: c.MstArtifact) -> object:
    rec = unit_record(0.5, 0.375, 0.0)
    return inversion.compute_residuals([bar_fields(rec)], [unit_decoded(0.5, 0.125, 0.25)], bound)


def _apply(bound: c.MstArtifact) -> object:
    codes = ((F.INTRADAY_GAP, 0), (F.BODY, 0), (F.UPPER_WICK, 0), (F.LOWER_WICK, 0))
    residuals = c.BarResiduals(unit_record(0, 0, 0).context.bar_start, codes)
    return inversion.apply_residuals(
        [unit_decoded(0.5, 0.125, 0.25)], [residuals], bound, spans=spans_for([residuals])
    )


ENTRY_POINTS = [pytest.param(_compute, id="compute"), pytest.param(_apply, id="apply")]


def _registry_with(field_id: c.FieldId, **atom_changes: object) -> c.MstConfig:
    config = bound_config()
    fields = c.require_bound(config.field_atom.fields, "fields")
    changed = tuple(
        spec
        if spec.field_id is not field_id
        else dataclasses.replace(spec, atom=dataclasses.replace(spec.atom, **atom_changes))
        for spec in fields
    )
    return with_section(config, "field_atom", fields=changed)


@pytest.mark.parametrize("call", ENTRY_POINTS)
@pytest.mark.parametrize(
    ("decode_changes", "error", "detail"),
    [
        ({"residual_layer": False, "residual_precision": None}, e.ArtifactIncompatible, "off"),
        ({"residual_layer": c.UNBOUND}, e.UnboundSetting, "decode.residual_layer"),
        ({"residual_precision": c.UNBOUND}, e.UnboundSetting, "decode.residual_precision"),
        ({"residual_precision": None}, e.UnsupportedSetting, "residual_precision"),
        ({"residual_precision": Decimal(0)}, e.UnsupportedSetting, "residual_precision"),
        ({"residual_precision": -STEP}, e.UnsupportedSetting, "residual_precision"),
        ({"residual_precision": Decimal("NaN")}, e.UnsupportedSetting, "residual_precision"),
        ({"residual_precision": Decimal("0.0009765625")}, e.UnsupportedSetting, "power of ten"),
        ({"residual_precision": Decimal("0.0025")}, e.UnsupportedSetting, "power of ten"),
        ({"residual_precision": Decimal("0.5")}, e.UnsupportedSetting, "power of ten"),
    ],
)
def test_residual_settings_refuse_before_any_work(
    call: Callable[[c.MstArtifact], object],
    decode_changes: dict[str, object],
    error: type[Exception],
    detail: str,
) -> None:
    with pytest.raises(error, match=detail):
        call(artifact(with_section(bound_config(), "decode", **decode_changes)))


@pytest.mark.parametrize("call", ENTRY_POINTS)
def test_residual_rounding_comes_from_a_bound_registry(
    call: Callable[[c.MstArtifact], object],
) -> None:
    unbound_registry = with_section(bound_config(), "field_atom", fields=c.UNBOUND)
    with pytest.raises(e.UnboundSetting, match=r"field_atom\.fields"):
        call(artifact(unbound_registry))
    unbound_rule = _registry_with(F.BODY, rounding_rule=c.UNBOUND)
    with pytest.raises(e.UnboundSetting, match=r"fields\[body\]\.atom\.rounding_rule"):
        call(artifact(unbound_rule))


@pytest.mark.parametrize("precision", [Decimal("1"), Decimal("1E+1"), Decimal("0.0010")])
def test_any_power_of_ten_residual_precision_is_accepted(precision: Decimal) -> None:
    bound = artifact(with_section(bound_config(), "decode", residual_precision=precision))
    assert inversion.compute_residuals([], [], bound) == ()


def test_settings_are_refused_before_alignment_is_examined() -> None:
    off = artifact(with_section(bound_config(), "decode", residual_layer=False))
    with pytest.raises(e.ArtifactIncompatible):
        inversion.compute_residuals([bar_fields(unit_record(0, 0, 0))], [], off)
    with pytest.raises(e.ArtifactIncompatible):
        inversion.apply_residuals(
            [], [c.BarResiduals(record().context.bar_start, ())], off, spans=[]
        )


@pytest.mark.parametrize(
    ("decoded_values", "config"),
    [
        pytest.param(None, None, id="length-mismatch"),
        pytest.param({F.BODY: None}, None, id="decoded-field-missing"),
        pytest.param({F.VOLUME: decoded_state(F.VOLUME, c.AtomState.MISSING)}, None, id="state"),
        pytest.param({F.BODY: decoded_state(F.BODY, c.AtomState.UNDEFINED)}, None, id="typed"),
        pytest.param({F.BODY: decoded(F.BODY, None)}, None, id="value-without-number"),
        pytest.param({}, "no-lower-wick", id="field-not-registered"),
    ],
)
def test_compute_residuals_refuses_a_decode_that_does_not_match_its_source(
    decoded_values: dict[c.FieldId, c.DecodedValue | None] | None, config: str | None
) -> None:
    registry = bound_config()
    if config is not None:
        fields = c.require_bound(registry.field_atom.fields, "fields")
        kept = tuple(spec for spec in fields if spec.field_id is not F.LOWER_WICK)
        registry = with_section(registry, "field_atom", fields=kept)
    source = unit_decoded(0.5, 0.125, 0.25)
    decoded_bars: list[c.DecodedBar] = []
    if decoded_values is not None:
        values = by_field(source)
        for field_id, item in decoded_values.items():
            values.pop(field_id)
            if item is not None:
                values[field_id] = item
        decoded_bars = [decoded_bar(list(values.values()))]
    with pytest.raises(e.SchemaMismatch):
        inversion.compute_residuals(
            [bar_fields(unit_record(0.5, 0.375, 0.0))], decoded_bars, artifact(registry)
        )


@pytest.mark.parametrize(
    "codes",
    [
        pytest.param(None, id="length-mismatch"),
        pytest.param(((F.INTRADAY_GAP, 0), (F.BODY, 0), (F.UPPER_WICK, 0)), id="missing"),
        pytest.param(
            ((F.INTRADAY_GAP, 0), (F.BODY, 0), (F.UPPER_WICK, 0), (F.LOWER_WICK, 0), (F.BODY, 1)),
            id="duplicate",
        ),
        pytest.param(
            ((F.INTRADAY_GAP, 0), (F.BODY, 0), (F.UPPER_WICK, 0), (F.LOWER_WICK, 0), (F.VOLUME, 0)),
            id="typed-state",
        ),
        pytest.param(
            (
                (F.INTRADAY_GAP, 0),
                (F.BODY, 0),
                (F.UPPER_WICK, 0),
                (F.LOWER_WICK, 0),
                (F.MOMENTUM, 0),
            ),
            id="conditioning",
        ),
    ],
)
def test_apply_residuals_refuses_codes_that_do_not_cover_each_primitive_value_once(
    codes: tuple[tuple[c.FieldId, int], ...] | None,
) -> None:
    start = record().context.bar_start
    residuals = [] if codes is None else [c.BarResiduals(start, codes)]
    with pytest.raises(e.SchemaMismatch):
        inversion.apply_residuals(
            [unit_decoded(0.5, 0.125, 0.25)],
            residuals,
            artifact(bound_config()),
            spans=spans_for(residuals),
        )


def _two_bars() -> tuple[list[c.BarFields], list[c.DecodedBar]]:
    """UNIT: two neutral records five minutes apart, time buckets 0 and 1."""
    fields = [
        bar_fields(unit_record(0.5, 0.375, 0.0)),
        bar_fields(unit_record(0.25, 0.125, 0.0, offset=1)),
    ]
    decoded_bars = [unit_decoded(0.0, 0.0, 0.0), unit_decoded(0.0, 0.0, 0.0, position=1, bucket=1)]
    return fields, decoded_bars


def test_swapped_equal_length_residual_lists_refuse() -> None:
    bound = artifact(bound_config())
    fields, decoded_bars = _two_bars()
    residuals = inversion.compute_residuals(fields, decoded_bars, bound)
    spans = spans_for(residuals)
    restored = inversion.apply_residuals(decoded_bars, residuals, bound, spans=spans)
    assert [by_field(bar)[F.INTRADAY_GAP].representative for bar in restored] == [0.5, 0.25]
    with pytest.raises(e.SchemaMismatch, match="align"):
        inversion.apply_residuals(decoded_bars, residuals[::-1], bound, spans=spans)


@pytest.mark.parametrize("defect", ["spans-short", "position", "tier", "bar-start"])
def test_apply_residuals_refuses_misaligned_bars_before_applying_anything(defect: str) -> None:
    bound = artifact(bound_config())
    fields, decoded_bars = _two_bars()
    residuals = list(inversion.compute_residuals(fields, decoded_bars, bound))
    spans = spans_for(residuals)
    if defect == "spans-short":
        spans = spans[:1]
    elif defect == "position":
        decoded_bars = [decoded_bars[0], dataclasses.replace(decoded_bars[1], position=0)]
    elif defect == "tier":
        spans = [spans[0], dataclasses.replace(spans[1], tier=c.Tier.WHOLE_STATE)]
    else:
        residuals = [
            residuals[0],
            dataclasses.replace(residuals[1], bar_start=residuals[0].bar_start),
        ]
    with pytest.raises(e.SchemaMismatch, match="align"):
        inversion.apply_residuals(decoded_bars, residuals, bound, spans=spans)


@pytest.mark.parametrize("defect", ["position", "time-bucket", "swapped"])
def test_compute_residuals_refuses_decoded_bars_out_of_position_or_time_bucket(
    defect: str,
) -> None:
    fields, decoded_bars = _two_bars()
    first, second = decoded_bars
    if defect == "position":
        decoded_bars = [first, dataclasses.replace(second, position=2)]
    elif defect == "time-bucket":
        decoded_bars = [first, dataclasses.replace(second, time_bucket=2)]
    else:
        decoded_bars = [
            dataclasses.replace(second, position=0),
            dataclasses.replace(first, position=1),
        ]
    with pytest.raises(e.SchemaMismatch, match="align"):
        inversion.compute_residuals(fields, decoded_bars, artifact(bound_config()))


@pytest.mark.parametrize(
    ("minutes", "error"), [(c.UNBOUND, e.UnboundSetting), (0, e.UnsupportedSetting)]
)
def test_compute_residuals_needs_a_bound_positive_time_bucket(
    minutes: object, error: type[Exception]
) -> None:
    bound = artifact(with_section(bound_config(), "framing", time_bucket_minutes=minutes))
    with pytest.raises(error, match="time_bucket_minutes"):
        inversion.compute_residuals(*_two_bars(), bound)
