"""UNIT tests for the FR-1 declarative field registry.

Source-free: neutral scalars, typed states, neutral UTC timestamps and TEST-ONLY settings only.
No OHLCV, price, volume or bar-shaped series is constructed; each observed-bar record is a single
neutral UNIT bar. Shared UNIT builders live in ``unit_builders/fr_1.py``.
"""

from __future__ import annotations

import dataclasses
import inspect
from decimal import Decimal

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import fields

from .unit_builders.fr_1 import REQUIRED_PRIMITIVES, F, S, bar, compute, config, reference

# --- local helpers ------------------------------------------------------------------------


def replace_spec(
    specs: tuple[c.FieldSpec, ...], field_id: c.FieldId, **changes: object
) -> tuple[c.FieldSpec, ...]:
    return tuple(
        dataclasses.replace(item, **changes) if item.field_id is field_id else item
        for item in specs
    )


# --- signatures ---------------------------------------------------------------------------

FIELD_ENTRY_POINTS = (
    "reference_field_specs",
    "validate_registry",
    "render_registry",
    "compute_fields",
    "next_priors",
)


@pytest.mark.parametrize("name", FIELD_ENTRY_POINTS)
def test_field_entry_points_match_the_contract_signatures(name: str) -> None:
    implemented = inspect.signature(getattr(fields, name), eval_str=True)
    assert implemented == inspect.signature(getattr(c, name), eval_str=True)


# --- reference registry -------------------------------------------------------------------

_TEXT_PROPERTIES = (
    "formula",
    "units",
    "information_cutoff",
    "information_horizon",
    "representation_rationale",
    "lookback",
    "warm_up",
)
_COLLECTION_PROPERTIES = ("inputs", "scaling", "typed_states")


def test_reference_registry_declares_every_field_once_in_declaration_order() -> None:
    assert tuple(item.field_id for item in reference()) == tuple(c.FieldId)


def test_reference_registry_declares_every_fr1_property() -> None:
    for item in reference():
        for name in (*_TEXT_PROPERTIES, *_COLLECTION_PROPERTIES):
            assert getattr(item, name), (item.field_id, name)
        assert S.VALUE not in item.typed_states, item.field_id
        if item.membership is c.SchemaMembership.PRIMITIVE:
            assert item.inverse, item.field_id
        else:
            assert item.inverse is None, item.field_id
            assert item.reproduced_from, item.field_id
        # The reference declares atom choices but binds none of them: no defaults.
        assert len(c.unbound_settings(item.atom, "atom")) == len(dataclasses.fields(c.AtomSettings))


def test_reference_registry_assigns_fr2_categories_and_schema_membership() -> None:
    specs = {item.field_id: item for item in reference()}
    primitives = (*REQUIRED_PRIMITIVES, F.BAR_VWAP_OFFSET)
    quotes = (F.RELATIVE_SPREAD, F.TOP_OF_BOOK_IMBALANCE, F.MID_CHANGE)
    for field_id in primitives:
        assert specs[field_id].category is c.FieldCategory.PRIMITIVE
    for field_id in quotes:
        assert specs[field_id].category is c.FieldCategory.MICROSTRUCTURE
        assert c.DataPrerequisite.QUOTES in specs[field_id].prerequisites
    for field_id in (*primitives, *quotes):
        assert specs[field_id].membership is c.SchemaMembership.PRIMITIVE
    for field_id in set(c.FieldId) - {*primitives, *quotes}:
        assert specs[field_id].category is c.FieldCategory(field_id.value)
        assert specs[field_id].membership is c.SchemaMembership.CONDITIONING
    assert c.DataPrerequisite.CONSOLIDATED_VOLUME in specs[F.VOLUME].prerequisites
    assert c.DataPrerequisite.BAR_VWAP_OR_NOTIONAL in specs[F.BAR_VWAP_OFFSET].prerequisites
    assert c.DataPrerequisite.BAR_VWAP_OR_NOTIONAL in specs[F.VOLUME_WEIGHTED_ANCHOR].prerequisites
    htf = specs[F.HIGHER_TIMEFRAME_CONTEXT].prerequisites
    assert c.DataPrerequisite.COMPLETED_SESSION_CLOSES in htf
    assert c.DataPrerequisite.REGIME_SOURCE in specs[F.REGIME].prerequisites


def test_reference_registry_records_the_fixed_standard_indicator_parameters() -> None:
    specs = {item.field_id: dict(item.parameters) for item in reference()}
    d = Decimal
    assert specs[F.VOLATILITY_STATE] == {"atr_period": d(14)}
    assert specs[F.TREND_DIRECTION] == {"ema_period": d(20), "atr_period": d(14)}
    assert specs[F.TREND_STRENGTH] == {"adx_period": d(14)}
    assert specs[F.MOMENTUM] == {"rsi_period": d(14)}
    assert specs[F.RANGE_POSITION] == {"bollinger_period": d(20), "bollinger_width": d(2)}
    assert specs[F.VOLUME_WEIGHTED_ANCHOR] == {"atr_period": d(14)}
    assert specs[F.HIGHER_TIMEFRAME_CONTEXT] == {"sma_sessions": d(50)}
    for field_id in (*REQUIRED_PRIMITIVES, F.BAR_VWAP_OFFSET):
        assert specs[field_id] == {}


# --- validation ---------------------------------------------------------------------------


def test_validate_registry_accepts_the_reference_declarations() -> None:
    specs = reference()
    assert fields.validate_registry(config(specs, disabled=frozenset())) is None
    ohlcv_only = tuple(s for s in specs if s.category is not c.FieldCategory.MICROSTRUCTURE)
    assert fields.validate_registry(config(ohlcv_only)) is None


@pytest.mark.parametrize("name", (*_TEXT_PROPERTIES, *_COLLECTION_PROPERTIES))
def test_validate_registry_rejects_a_missing_property_by_field_and_name(name: str) -> None:
    empty = {"inputs": (), "scaling": (), "typed_states": frozenset()}.get(name, "")
    specs = replace_spec(reference(), F.BODY, **{name: empty})
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs, disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == ("body", name)


@pytest.mark.parametrize(
    ("field_id", "name", "changed"),
    [
        (F.BODY, "inverse", None),
        (F.BODY, "inverse", ""),
        (F.TREND_STRENGTH, "reproduced_from", ()),
    ],
)
def test_validate_registry_requires_primitive_inverses_and_derived_reproduction(
    field_id: c.FieldId, name: str, changed: object
) -> None:
    specs = replace_spec(reference(), field_id, **{name: changed})
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs, disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == (field_id.value, name)


@pytest.mark.parametrize(
    ("field_id", "name", "changed"),
    [
        (F.BODY, "category", c.FieldCategory.MOMENTUM),
        (F.BODY, "membership", c.SchemaMembership.CONDITIONING),
        (F.MOMENTUM, "membership", c.SchemaMembership.PRIMITIVE),
        (F.INTRADAY_GAP, "presence", c.PresencePredicate.EVERY_BAR),
        (F.OVERNIGHT_GAP, "presence", c.PresencePredicate.NON_SESSION_FIRST),
        (F.BODY, "presence", c.PresencePredicate.SESSION_FIRST_ONLY),
        (F.OVERNIGHT_GAP, "normalizer", c.Normalizer.INTRADAY_SCALE),
        (F.BODY, "normalizer", c.Normalizer.OVERNIGHT_SCALE),
        (F.VOLUME, "normalizer", c.Normalizer.NONE),
        (F.BODY, "typed_states", frozenset({S.VALUE, S.UNDEFINED})),
        (F.BODY, "zero_denominator_state", S.NO_TRADE),
    ],
)
def test_validate_registry_rejects_declarations_contradicting_the_registered_computation(
    field_id: c.FieldId, name: str, changed: object
) -> None:
    specs = replace_spec(reference(), field_id, **{name: changed})
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs, disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == (field_id.value, name)


def test_validate_registry_rejects_a_duplicate_field() -> None:
    specs = reference()
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config((*specs, specs[2]), disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == ("body", "field_id")


def test_validate_registry_refuses_an_unbound_registry() -> None:
    for name, path in (
        ("fields", "field_atom.fields"),
        ("disabled_categories", "field_atom.disabled_categories"),
    ):
        cfg = config()
        cfg = dataclasses.replace(
            cfg, field_atom=dataclasses.replace(cfg.field_atom, **{name: c.UNBOUND})
        )
        with pytest.raises(e.UnboundSetting) as caught:
            fields.validate_registry(cfg)
        assert caught.value.settings == (path,)


def test_the_primitive_record_cannot_be_disabled() -> None:
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(disabled=frozenset(c.FieldCategory)))
    assert (caught.value.field, caught.value.prop) == ("primitive", "disabled_categories")


@pytest.mark.parametrize("field_id", REQUIRED_PRIMITIVES)
def test_removing_a_required_primitive_is_rejected(field_id: c.FieldId) -> None:
    specs = tuple(s for s in reference() if s.field_id is not field_id)
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs, disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == (field_id.value, "field_id")


@pytest.mark.parametrize(
    "category", [cat for cat in c.FieldCategory if cat is not c.FieldCategory.PRIMITIVE]
)
def test_disabling_any_single_conditioning_category_is_valid(category: c.FieldCategory) -> None:
    specs = tuple(s for s in reference() if s.category is not category)
    assert fields.validate_registry(config(specs, disabled=frozenset({category}))) is None


def test_every_category_is_enabled_or_explicitly_disabled() -> None:
    specs = tuple(s for s in reference() if s.category is not c.FieldCategory.MOMENTUM)
    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(config(specs, disabled=frozenset()))
    assert (caught.value.field, caught.value.prop) == ("momentum", "disabled_categories")

    with pytest.raises(e.RegistryViolation) as caught:
        fields.validate_registry(
            config(reference(), disabled=frozenset({c.FieldCategory.MOMENTUM}))
        )
    assert (caught.value.field, caught.value.prop) == ("momentum", "category")


def test_reference_atom_choices_stay_unbound_and_refuse_computation() -> None:
    cfg = config(tuple(s for s in reference() if s.category is c.FieldCategory.PRIMITIVE))
    with pytest.raises(e.UnboundSetting) as caught:
        compute(cfg, bar())
    assert "field_atom.fields[intraday_gap].atom.comparison_precision" in caught.value.settings


# --- rendering ----------------------------------------------------------------------------


def test_render_registry_renders_every_field_and_property_deterministically() -> None:
    specs = reference()
    text = fields.render_registry(specs)
    assert text == fields.render_registry(specs)
    sections = text.split("\n## ")[1:]
    assert [section.split("\n", 1)[0] for section in sections] == [f.value for f in c.FieldId]
    names = [f.name for f in dataclasses.fields(c.FieldSpec) if f.name not in ("field_id", "atom")]
    for section, item in zip(sections, specs, strict=True):
        for name in names:
            assert f"- {name}:" in section, (item.field_id, name)
        for atom in dataclasses.fields(c.AtomSettings):
            assert f"- atom.{atom.name}: UNBOUND" in section, (item.field_id, atom.name)
        assert item.formula in section
        assert item.units in section
