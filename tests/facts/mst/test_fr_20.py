"""UNIT tests for FR-20: no absolute price level, scale-free fields and dimensional declarations.

Invariance is shown by scaling identities on one neutral UNIT bar plus its explicit neutral
carried state: every price (or every volume) is multiplied by a common factor and the fields or
atoms must not change. No rescaled OHLCV fixture or bar series is used as evidence.
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from datetime import timedelta

import pytest

from liq.features.market_state_tokenizer import atoms, fields
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

from .unit_builders.fr_1 import (
    MINUTE,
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
    reference,
    spec,
    state,
    typed,
    value,
)
from .unit_builders.fr_4 import _alphabets


def _scaled(cfg: c.MstConfig, k: float, *, first: bool) -> c.FieldComputation:
    """One UNIT bar and its prior state with every price multiplied by ``k``."""
    item = bar(3.0 * k, 5.0 * k, 2.0 * k, 4.0 * k, 3.0, vwap=3.5 * k, first=first)  # UNIT
    carried = state(
        cfg,
        previous_close=(3.5 * k, PRIOR if first else SESSION),
        session_close=(2.5 * k, PRIOR),
        intraday=(0.5, 0.5),
        overnight=(0.25, 0.25),
        slots={(item.context.session_minute, PRIOR): 2.0},  # the bar's own slot
    )
    return compute(cfg, item, carried)


def _vwap_config() -> c.MstConfig:
    return config((*(spec(f) for f in REQUIRED_PRIMITIVES), spec(F.BAR_VWAP_OFFSET)))


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("k", [2.0**10, 2.0**-7])
def test_common_price_rescaling_leaves_every_primitive_unchanged(k: float, first: bool) -> None:
    cfg = _vwap_config()
    base, scaled = _scaled(cfg, 1.0, first=first), _scaled(cfg, k, first=first)
    assert base.fields == scaled.fields
    assert all(value.state is S.VALUE for _, value in base.fields[0].primitive.items())


@pytest.mark.parametrize("k", [1000.0, 3.0])
def test_decimal_price_rescaling_leaves_atoms_unchanged_at_declared_precision(k: float) -> None:
    cfg = config()
    alphabets = _alphabets()
    base = atoms.atomize(_scaled(cfg, 1.0, first=False).fields, alphabets, bind(cfg))
    scaled = atoms.atomize(_scaled(cfg, k, first=False).fields, alphabets, bind(cfg))
    assert [b.slots for b in base] == [b.slots for b in scaled]


def test_common_volume_rescaling_leaves_the_volume_primitive_unchanged() -> None:
    cfg = config()
    k = 2.0**8  # UNIT volume-unit change

    def volume(factor: float) -> c.FieldValue:
        carried = state(cfg, slots={(MINUTE, PRIOR): 2.0 * factor})
        return compute(cfg, bar(v=3.0 * factor), carried).fields[0].primitive.volume

    assert volume(1.0) == volume(k)
    assert volume(1.0).state is S.VALUE


@pytest.mark.parametrize("name", ["intraday_gap", "body", "upper_wick", "lower_wick"])
def test_a_zero_scale_denominator_is_typed_undefined(name: str) -> None:
    cfg = config()
    carried = state(cfg, previous_close=(1.0, SESSION), intraday=(0.0, 0.0))
    record = compute(cfg, bar(1.0, 2.0, 0.5, 1.5), carried).fields[0].primitive
    assert getattr(record, name) == typed(S.UNDEFINED)


def test_a_zero_volume_baseline_is_typed_undefined_without_an_additive_constant() -> None:
    cfg = config()
    carried = state(cfg, slots={(MINUTE, PRIOR): 0.0})
    record = compute(cfg, bar(v=1.0), carried).fields[0].primitive
    assert record.volume == typed(S.UNDEFINED)


def _net(item: c.FieldSpec) -> dict[int | None, tuple[int, int]]:
    totals: dict[int | None, list[int]] = defaultdict(lambda: [0, 0])
    for term in item.scaling:
        totals[term.log_group][0] += term.price_exponent
        totals[term.log_group][1] += term.volume_exponent
    return {group: (price, volume) for group, (price, volume) in totals.items()}


def test_every_reference_field_declares_zero_net_price_and_volume_exponents() -> None:
    for item in reference():
        assert item.scaling, item.field_id
        assert set(_net(item).values()) == {(0, 0)}, item.field_id


@pytest.mark.parametrize(
    ("field_id", "scaling", "prop"),
    [
        # a price difference divided by a dimensionless scale (F17)
        (F.BODY, (("C_t-O_t", 1, 0, None), ("sigma_in", 0, 0, None)), "scaling"),
        # a raw volume level
        (F.VOLUME, (("V_t", 0, 1, None),), "scaling"),
        # a logarithm of a dimensionful quantity
        (F.BODY, (("C_t", 1, 0, 0), ("sigma_in", 0, 0, None)), "scaling"),
        (F.VOLUME, (("V_t", 0, 1, 0), ("B_t", 0, -1, 1)), "scaling"),
    ],
)
def test_nonzero_net_exponents_and_dimensionful_logarithms_are_rejected(
    field_id: c.FieldId, scaling: tuple, prop: str
) -> None:
    terms = tuple(c.ScalingTerm(*term) for term in scaling)
    specs = tuple(spec(f, scaling=terms) if f is field_id else spec(f) for f in REQUIRED_PRIMITIVES)
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs))
    assert (caught.value.field, caught.value.prop) == (field_id.value, prop)


@pytest.mark.parametrize("field_id", [F.BODY, F.VOLUME])
def test_an_undeclared_zero_denominator_behavior_is_rejected(field_id: c.FieldId) -> None:
    specs = tuple(
        spec(f, zero_denominator_state=None) if f is field_id else spec(f)
        for f in REQUIRED_PRIMITIVES
    )
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs))
    assert (caught.value.field, caught.value.prop) == (field_id.value, "zero_denominator_state")


def test_volatility_standardization_is_a_separate_choice_from_scale_invariance() -> None:
    # A12/ER-18: an unstandardized primitive is still a scale-free log ratio.
    specs = tuple(
        spec(f, normalizer=c.Normalizer.NONE) if f is F.BODY else spec(f)
        for f in REQUIRED_PRIMITIVES
    )
    cfg = config(specs)
    carried = state(cfg, previous_close=(2.0, SESSION), intraday=(2.0, 2.0))
    record = compute(cfg, bar(2.0, 4.0, 2.0, 4.0), carried).fields[0].primitive
    assert record.body == value(math.log(4.0 / 2.0))
    assert record.upper_wick == value(math.log(4.0 / 4.0) / 2.0)


def test_a_relative_anchor_bar_computes_the_same_fields_as_an_observed_bar() -> None:
    # A reconstructed RELATIVE_ANCHOR bar has no source precision; field computation reads neither
    # the basis nor the precision, so the anchor path cannot change any field (FR-20, FR-23).
    cfg = config()
    carried = state(cfg, previous_close=(3.5, SESSION), intraday=(0.5, 0.5))
    observed = bar(3.0, 5.0, 2.0, 4.0)
    anchored = dataclasses.replace(
        observed, price_basis=c.PriceBasis.RELATIVE_ANCHOR, source_precision=None
    )
    assert compute(cfg, anchored, carried).fields == compute(cfg, observed, carried).fields


def test_one_call_with_mixed_price_bases_is_refused_before_any_bar_is_computed() -> None:
    # FR-20: fields are scale-free only within one price scale. A call mixing observed input
    # units with a relative anchor would emit a VALUE gap across two scales.
    cfg = config()
    observed = bar()  # UNIT neutral bar
    anchored = dataclasses.replace(
        bar(start=T0 + timedelta(minutes=5), minute=MINUTE + 5),  # the next slot, in order
        price_basis=c.PriceBasis.RELATIVE_ANCHOR,
        source_precision=None,
    )
    for bars in ((observed, anchored), (anchored, observed)):
        with pytest.raises(e.SchemaMismatch, match="price_basis"):
            fields.compute_fields(bars, bind(cfg), state=None, daily_context=())
    unbound = dataclasses.replace(cfg, calendar=c.UNBOUND)
    with pytest.raises(e.UnboundSetting):  # the settings refusals still come first
        fields.compute_fields((observed, anchored), bind(unbound), state=None, daily_context=())
