"""UNIT tests for the shared market-state codec contract.

Source-free: only neutral scalars, typed states, neutral UTC timestamps and TEST-ONLY setting
values appear here. No OHLCV, price, volume or bar-shaped series is constructed.
"""

from __future__ import annotations

import dataclasses
import decimal
import hashlib
import inspect
import json
import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import get_type_hints

import pytest

import liq.features.market_state_tokenizer as package
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

T0 = datetime(2000, 1, 3, 0, 0, tzinfo=UTC)  # UNIT neutral timestamp
NEUTRAL_SHA = "0" * 64  # UNIT neutral digest

STUB_NAMES = (
    "reference_field_specs",
    "validate_registry",
    "render_registry",
    "compute_fields",
    "next_priors",
    "fit_alphabets",
    "atomize",
    "fit_vocabulary",
    "build_grammar",
    "encode",
    "validate_tokens",
    "decode",
    "us_equity_regular_session",
    "declared_calendar_profiles",
    "artifact_payload",
    "save_artifact",
    "load_artifact",
    "require_compatible",
    "render_artifact_listing",
    "serialize_state",
    "deserialize_state",
    "invert_primitives",
    "compute_residuals",
    "apply_residuals",
    "recompute_and_encode",
    "rollout_step",
)

HMM_STUB_NAMES = ("emission_log_likelihoods", "filter_regime", "fit_regime_hmm")
HMM_HELPERS = {
    "unbound_regime_hmm_settings",
    "regime_hmm_parameters_sha256",
    "regime_filter_state_entry",
    "regime_filter_state_from_entry",
}
HMM_SETTING_NAMES = (
    "n_states",
    "emission_family",
    "fit_max_iterations",
    "fit_tolerance",
    "variance_floor",
)
# Recorded before the regime-HMM additions; RegimeHmmSettings stays out of MstConfig.
UNBOUND_CONFIG_SHA256 = "c651f40a76839e2c57da93f6ac5949a8ec18fe03078f54103357d5c0d8b9d5b4"


def _context(**overrides: object) -> c.BarContext:
    values: dict[str, object] = {
        "symbol": "UNIT",
        "calendar_id": "UNIT-CAL",
        "bar_start": T0,
        "bar_end": T0 + timedelta(minutes=5),
        "available_at": T0 + timedelta(minutes=5),
        "session_date": date(2000, 1, 3),
        "previous_session_date": date(1999, 12, 31),  # UNIT label
        "session_minute": 0,
        "session_first": False,
        "session_last": False,
        "early_close": False,
    }
    values.update(overrides)
    return c.BarContext(**values)  # type: ignore[arg-type]


UNAVAILABLE = c.FieldValue(c.AtomState.UNAVAILABLE, None)


def _primitive(*, session_first: bool, intraday: bool, overnight: bool) -> c.PrimitiveRecord:
    return c.PrimitiveRecord(
        context=_context(session_first=session_first),
        intraday_gap=UNAVAILABLE if intraday else None,
        overnight_gap=UNAVAILABLE if overnight else None,
        body=UNAVAILABLE,
        upper_wick=UNAVAILABLE,
        lower_wick=UNAVAILABLE,
        volume=UNAVAILABLE,
        bar_vwap_offset=None,
        relative_spread=None,
        top_of_book_imbalance=None,
        mid_change=None,
        halt_transition=None,
    )


def _atom_settings() -> c.AtomSettings:
    u = c.UNBOUND
    return c.AtomSettings(u, u, u, u, u, u, u, u, u)


def _field_spec(field_id: c.FieldId) -> c.FieldSpec:
    return c.FieldSpec(
        field_id=field_id,
        category=c.FieldCategory.PRIMITIVE,
        membership=c.SchemaMembership.PRIMITIVE,
        inputs=(c.InputSeries.OPEN, c.InputSeries.CLOSE),
        prerequisites=frozenset(),
        formula="UNIT",
        units="dimensionless",
        scaling=(c.ScalingTerm("UNIT", 0, 0, None),),
        normalizer=c.Normalizer.NONE,
        information_cutoff="UNIT",
        information_horizon="UNIT",
        representation=c.Representation.LEVEL,
        representation_rationale="UNIT",
        lookback="UNIT",
        parameters=(),
        presence=c.PresencePredicate.EVERY_BAR,
        typed_states=frozenset({c.AtomState.MISSING}),
        zero_denominator_state=None,
        warm_up="UNIT",
        inverse=None,
        reproduced_from=(),
        carried_state=(),
        atom=_atom_settings(),
    )


def _bound_resource_limits() -> c.ResourceLimits:
    return c.ResourceLimits(1, 1, 1, 1)  # TEST-ONLY


def _bound_receipts(config: c.MstConfig) -> c.ExternalReceipts:
    return c.ExternalReceipts(
        c.config_sha256(config), NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA, NEUTRAL_SHA
    )


# --- module shape -------------------------------------------------------------------------


def test_contract_module_imports_no_io_or_dataframe_modules() -> None:
    imported = {value.__name__ for value in vars(c).values() if isinstance(value, ModuleType)}
    assert imported <= {"dataclasses", "hashlib", "json", "math"}


def test_contract_module_exposes_exactly_the_declared_entry_point_stubs() -> None:
    functions = {
        name
        for name, value in vars(c).items()
        if inspect.isfunction(value) and value.__module__ == c.__name__ and not name.startswith("_")
    }
    helpers = {
        "require_bound",
        "unbound_settings",
        "unbound_config",
        "unbound_receipts",
        "canonical_json",
        "config_sha256",
        "section_sha256",
        "require_settings",
    }
    assert functions == helpers | set(STUB_NAMES) | HMM_HELPERS | set(HMM_STUB_NAMES)


def _contract_dataclasses() -> list[type]:
    return [
        value
        for value in vars(c).values()
        if isinstance(value, type) and dataclasses.is_dataclass(value)
    ]


def test_every_contract_dataclass_is_frozen_and_defaults_only_the_off_settings() -> None:
    # The only defaults are off settings that keep constructions predating them working.
    defaulted = {
        ("AtomSettings", "min_bin_width"): Decimal(0),
        ("FieldAtomSettings", "volatility_state_min_prior_bars"): 0,
        ("FieldAtomSettings", "cross_gap_differences"): "span",
    }
    classes = _contract_dataclasses()
    assert len(classes) > 40
    for cls in classes:
        assert cls.__dataclass_params__.frozen, cls.__name__  # ty: ignore[unresolved-attribute]
        for item in dataclasses.fields(cls):
            expected = defaulted.get((cls.__name__, item.name), dataclasses.MISSING)
            assert type(item.default) is type(expected), (cls.__name__, item.name)
            assert item.default == expected, (cls.__name__, item.name)
            assert item.default_factory is dataclasses.MISSING, (cls.__name__, item.name)


@pytest.mark.parametrize(
    ("instance", "attribute"),
    [
        (c.unbound_config(), "vocabulary"),
        (c.unbound_receipts(), "bound_config_sha256"),
        (UNAVAILABLE, "state"),
        (_context(), "symbol"),
        (c.Atom(c.FieldId.BODY, 0), "index"),
    ],
)
def test_contract_instances_are_immutable(instance: object, attribute: str) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, attribute, None)


# --- UNBOUND semantics --------------------------------------------------------------------


def test_require_bound_refuses_unbound_and_returns_bound_values() -> None:
    with pytest.raises(e.UnboundSetting) as caught:
        c.require_bound(c.UNBOUND, "vocabulary.k")
    assert caught.value.settings == ("vocabulary.k",)
    assert "vocabulary.k" in str(caught.value)
    assert c.require_bound(7, "vocabulary.k") == 7  # TEST-ONLY


def test_unbound_config_leaves_every_research_choice_unbound() -> None:
    paths = set(c.unbound_settings(c.unbound_config(), "config"))
    for expected in (
        "config.purpose",
        "config.reference_id",
        "config.calendar",
        "config.field_atom.dtype",
        "config.field_atom.intraday_scale.lookback",
        "config.field_atom.overnight_scale.initialization",
        "config.field_atom.mid_scale.estimator",
        "config.field_atom.volume_baseline.sessions",
        "config.field_atom.causal_state_initialization",
        "config.field_atom.regime_source",
        "config.field_atom.fields",
        "config.vocabulary.k",
        "config.vocabulary.frequency_objective",
        "config.vocabulary.adjacency_rule",
        "config.framing.time_bucket_minutes",
        "config.framing.emit_symbol_identity",
        "config.framing.segmentation_rule",
        "config.decode.decode_rule",
        "config.decode.residual_precision",
        "config.state.resample_cap",
        "config.resource_limits.max_fit_candidates",
    ):
        assert expected in paths
    assert len(paths) == 45


def test_unbound_settings_names_field_and_property_inside_the_registry() -> None:
    config = c.unbound_config()
    fields = (_field_spec(c.FieldId.BODY),)
    config = dataclasses.replace(
        config, field_atom=dataclasses.replace(config.field_atom, fields=fields)
    )
    paths = c.unbound_settings(config.field_atom, "field_atom")
    assert "field_atom.fields[body].atom.comparison_precision" in paths
    assert "field_atom.fields[body].atom.escape_precision" in paths
    assert "field_atom.fields" not in paths


def test_unbound_settings_labels_plain_tuple_items_by_index() -> None:
    assert c.unbound_settings((1, c.UNBOUND), "x") == ("x[1]",)
    assert c.unbound_settings(None, "x") == ()
    assert c.unbound_settings(c.FieldValue, "x") == ()


def test_require_settings_refuses_unbound_receipts_first() -> None:
    binding = c.ConfigBinding(c.unbound_config(), c.unbound_receipts())
    with pytest.raises(e.UnboundSetting) as caught:
        c.require_settings(binding, "vocabulary")
    assert caught.value.settings[0] == "external_receipts.bound_config_sha256"
    assert len(caught.value.settings) == 6


def test_require_settings_refuses_mismatched_config_identity() -> None:
    config = c.unbound_config()
    receipts = dataclasses.replace(_bound_receipts(config), bound_config_sha256=NEUTRAL_SHA)
    with pytest.raises(e.ConfigMismatch):
        c.require_settings(c.ConfigBinding(config, receipts), "vocabulary")


def test_require_settings_refuses_unbound_section_and_resource_limits() -> None:
    config = c.unbound_config()
    binding = c.ConfigBinding(config, _bound_receipts(config))
    with pytest.raises(e.UnboundSetting) as caught:
        c.require_settings(binding, "vocabulary")
    assert caught.value.settings[0] == "vocabulary.k"

    config = dataclasses.replace(
        config,
        vocabulary=c.VocabularySettings(
            7, c.MergeObjective.FREQUENCY_MERGE, "t", 7, c.ExhaustionPolicy.REFUSE, "a"
        ),  # TEST-ONLY
    )
    binding = c.ConfigBinding(config, _bound_receipts(config))
    with pytest.raises(e.UnboundSetting) as caught:
        c.require_settings(binding, "vocabulary")
    assert caught.value.settings == (
        "resource_limits.max_wall_seconds",
        "resource_limits.max_memory_bytes",
        "resource_limits.max_rows_inspected",
        "resource_limits.max_fit_candidates",
    )


def test_require_settings_accepts_bound_sections_and_ignores_unrequested_ones() -> None:
    config = dataclasses.replace(
        c.unbound_config(),
        vocabulary=c.VocabularySettings(
            7, c.MergeObjective.FREQUENCY_MERGE, "t", 7, c.ExhaustionPolicy.REFUSE, "a"
        ),  # TEST-ONLY
        resource_limits=_bound_resource_limits(),
    )
    binding = c.ConfigBinding(config, _bound_receipts(config))
    assert c.require_settings(binding, "vocabulary") is None
    with pytest.raises(e.UnboundSetting):
        c.require_settings(binding, "vocabulary", "framing")


# --- config identity ----------------------------------------------------------------------


def test_config_hash_is_deterministic_across_equal_instances() -> None:
    first = c.config_sha256(c.unbound_config())
    assert first == c.config_sha256(c.unbound_config())
    assert len(first) == 64
    assert int(first, 16) >= 0


def test_config_hash_is_sensitive_to_each_binding() -> None:
    base = c.unbound_config()
    bound_k = dataclasses.replace(
        base,
        vocabulary=dataclasses.replace(base.vocabulary, k=7),  # TEST-ONLY
    )
    other_k = dataclasses.replace(
        base,
        vocabulary=dataclasses.replace(base.vocabulary, k=8),  # TEST-ONLY
    )
    literal = dataclasses.replace(base, reference_id="UNBOUND")
    hashes = {c.config_sha256(item) for item in (base, bound_k, other_k, literal)}
    assert len(hashes) == 4


def test_section_hash_changes_only_for_the_changed_section() -> None:
    base = c.unbound_config()
    changed = dataclasses.replace(
        base,
        vocabulary=dataclasses.replace(base.vocabulary, k=7),  # TEST-ONLY
    )
    assert c.section_sha256(base, "vocabulary") != c.section_sha256(changed, "vocabulary")
    assert c.section_sha256(base, "field_atom") == c.section_sha256(changed, "field_atom")


def test_config_hash_ignores_frozenset_construction_order() -> None:
    base = c.unbound_config()
    members = list(c.FieldCategory)

    def with_disabled(order: list[c.FieldCategory]) -> str:
        field_atom = dataclasses.replace(base.field_atom, disabled_categories=frozenset(order))
        return c.config_sha256(dataclasses.replace(base, field_atom=field_atom))

    assert with_disabled(members) == with_disabled(list(reversed(members)))


def test_canonical_json_tags_non_json_values_and_is_compact() -> None:
    payload = (c.UNBOUND, Decimal("1E-9"), T0, date(2000, 1, 3), None, True, 1, 0.5, "s")
    decoded = json.loads(c.canonical_json(payload))
    assert decoded == [
        {"$unbound": True},
        {"$decimal": "1E-9"},
        {"$datetime": "2000-01-03T00:00:00+00:00"},
        {"$date": "2000-01-03"},
        None,
        True,
        1,
        0.5,
        "s",
    ]
    assert c.canonical_json(c.Atom(c.FieldId.BODY, 0)) == b'{"field_id":"body","index":0}'


def test_canonical_json_refuses_ambiguous_values() -> None:
    with pytest.raises(e.SchemaMismatch):
        c.canonical_json(datetime(2000, 1, 3))  # UNIT naive on purpose
    with pytest.raises(e.SchemaMismatch):
        c.canonical_json(datetime(2000, 1, 3, tzinfo=timezone(timedelta(hours=1))))
    with pytest.raises(TypeError):
        c.canonical_json([1])
    with pytest.raises(TypeError):
        c.canonical_json({"a": 1})
    with pytest.raises(ValueError):
        c.canonical_json(float("nan"))


# --- record invariants --------------------------------------------------------------------


def test_bar_context_requires_utc_and_ordered_clock() -> None:
    assert _context().bar_start == T0
    with pytest.raises(e.SchemaMismatch):
        _context(bar_start=datetime(2000, 1, 3))  # UNIT naive on purpose
    with pytest.raises(e.SchemaMismatch):
        _context(bar_end=T0)
    with pytest.raises(e.SchemaMismatch):
        _context(available_at=T0 + timedelta(minutes=4))
    with pytest.raises(e.SchemaMismatch):
        _context(session_minute=-1)


@pytest.mark.parametrize(
    "overrides",
    [
        {"session_minute": 5.0},
        {"session_minute": True},
        {"session_minute": 0.0, "session_first": True},
        {"session_minute": "5"},
    ],
    ids=["float", "bool", "float-session-first", "str"],
)  # UNIT ill-typed minutes on purpose
def test_session_minute_must_be_an_exact_int(overrides: dict[str, object]) -> None:
    with pytest.raises(e.SchemaMismatch, match="session_minute must be an int"):
        _context(**overrides)


@pytest.mark.parametrize("minute", [0, 5, -5], ids=["0", "5", "-5"])  # UNIT session minutes
def test_exact_int_minutes_keep_the_sign_check(minute: int) -> None:
    if minute < 0:
        with pytest.raises(e.SchemaMismatch, match="session_minute must be non-negative"):
            _context(session_minute=minute)
    else:
        assert _context(session_minute=minute).session_minute == minute


def test_field_value_carries_a_number_only_in_value_state() -> None:
    assert c.FieldValue(c.AtomState.VALUE, 0.0).value == 0.0
    assert UNAVAILABLE.value is None
    with pytest.raises(e.SchemaMismatch):
        c.FieldValue(c.AtomState.VALUE, None)
    with pytest.raises(e.SchemaMismatch):
        c.FieldValue(c.AtomState.MISSING, 0.0)
    with pytest.raises(e.SchemaMismatch):
        c.FieldValue(c.AtomState.VALUE, float("inf"))


def test_primitive_record_holds_exactly_one_scoped_gap() -> None:
    first = _primitive(session_first=True, intraday=False, overnight=True)
    later = _primitive(session_first=False, intraday=True, overnight=False)
    assert [f for f, _ in first.items()][:2] == [c.FieldId.OVERNIGHT_GAP, c.FieldId.BODY]
    assert [f for f, _ in later.items()] == [
        c.FieldId.INTRADAY_GAP,
        c.FieldId.BODY,
        c.FieldId.UPPER_WICK,
        c.FieldId.LOWER_WICK,
        c.FieldId.VOLUME,
    ]
    for session_first, intraday, overnight in (
        (True, True, True),
        (True, True, False),
        (True, False, False),
        (False, False, True),
        (False, True, True),
        (False, False, False),
    ):
        with pytest.raises(e.SchemaMismatch):
            _primitive(session_first=session_first, intraday=intraday, overnight=overnight)


def test_alphabet_entries_enforce_positive_width_and_typed_states() -> None:
    assert c.OrdinaryBin(0, 0.0, 1.0, 0.5).representative == 0.5
    for lower, upper, representative in ((0.0, 0.0, 0.0), (0.0, 1.0, 2.0), (1.0, 0.0, 0.5)):
        with pytest.raises(e.SchemaMismatch):
            c.OrdinaryBin(0, lower, upper, representative)
    assert c.StateAtom(1, c.AtomState.WARM_UP).state is c.AtomState.WARM_UP
    with pytest.raises(e.SchemaMismatch):
        c.StateAtom(1, c.AtomState.VALUE)


def test_typed_states_cover_fr4_and_distinguish_absence_from_zero() -> None:
    assert {s.value for s in c.AtomState} == {
        "value",
        "missing",
        "no_trade",
        "warm_up",
        "uninitialized",
        "undefined",
        "invalid",
        "unavailable",
    }


def test_rounding_rules_name_decimal_rounding_modes() -> None:
    for rule in c.RoundingRule:
        assert getattr(decimal, rule.value) == rule.value


def test_reserved_token_layout_blocks_are_disjoint_and_ordered() -> None:
    specials = sorted(int(token) for token in c.SpecialToken)
    assert specials == list(range(len(specials)))
    assert specials[-1] < c.ESCAPE_DIGIT_BASE
    assert c.ESCAPE_DIGIT_BASE + 10 <= c.DAY_OF_WEEK_BASE
    assert c.DAY_OF_WEEK_BASE + 7 <= c.TIME_OF_DAY_BASE
    assert c.TIME_OF_DAY_BASE + c.TIME_OF_DAY_CAPACITY <= c.RESERVED_TOKEN_COUNT
    assert c.TIME_OF_DAY_CAPACITY * 5 == 24 * 60
    assert c.Tier.WHOLE_STATE < c.Tier.PARTIAL_STATE < c.Tier.ATOM


# --- entry-point stubs and errors ---------------------------------------------------------


@pytest.mark.parametrize("name", STUB_NAMES + HMM_STUB_NAMES)
def test_entry_point_stubs_raise_codec_unavailable(name: str) -> None:
    assert hasattr(c, name), name
    stub = getattr(c, name)
    positional: list[None] = []
    keywords: dict[str, None] = {}
    for parameter in inspect.signature(stub).parameters.values():
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            keywords[parameter.name] = None
        else:
            positional.append(None)
    with pytest.raises(e.CodecUnavailable, match=name):
        stub(*positional, **keywords)


def test_stub_signatures_resolve_against_contract_names() -> None:
    for name in STUB_NAMES + HMM_STUB_NAMES:
        assert hasattr(c, name), name
        signature = inspect.signature(getattr(c, name), eval_str=True)
        assert signature.return_annotation is not inspect.Signature.empty


ERROR_NAMES = (
    "MarketStateCodecError",
    "CodecUnavailable",
    "UnboundSetting",
    "ConfigMismatch",
    "UnsupportedSetting",
    "RegistryViolation",
    "SchemaMismatch",
    "CalendarMismatch",
    "GrammarViolation",
    "ArtifactIncompatible",
    "FitWindowViolation",
    "AtomBudgetExceeded",
    "CandidateExhausted",
    "IncoherentInversion",
    "ResourceLimitExceeded",
    "DegenerateModel",
    "PriorUnavailable",
    "ResampleCapExhausted",
)


def test_typed_refusals_share_the_codec_error_root_and_are_exported() -> None:
    for name in ERROR_NAMES:
        assert hasattr(e, name), name
        error = getattr(e, name)
        assert issubclass(error, e.MarketStateCodecError)
        assert getattr(package, name) is error
    assert set(package.__all__) == set(ERROR_NAMES)


def test_registry_violation_names_field_and_property() -> None:
    error = e.RegistryViolation("body", "scaling", "nonzero net price exponent")
    assert (error.field, error.prop) == ("body", "scaling")
    assert str(error) == "body.scaling: nonzero net price exponent"


# --- regime HMM contract (FR-5) -----------------------------------------------------------
# TEST-ONLY rational tables and UNIT scalars; no fit, no observation series.

HMM_RECORDS = (
    "EmissionFamily",
    "RegimeHmmSettings",
    "RegimeHmmParameters",
    "RegimeFilterState",
    "RegimeFilterResult",
    "RegimeHmmFit",
)


def _assert_hmm_declared() -> None:
    missing = [name for name in (*HMM_RECORDS, *HMM_HELPERS) if not hasattr(c, name)]
    assert not missing, missing


def _hmm_parameters(**overrides: object) -> c.RegimeHmmParameters:
    values: dict[str, object] = {
        "family": c.EmissionFamily.DIAGONAL_GAUSSIAN,
        "n_states": 2,
        "dimension": 1,
        "initial": (1.0, 0.0),
        "transition": ((0.5, 0.5), (0.0, 1.0)),
        "means": ((0.0,), (1.0,)),
        "variances": ((1.0,), (2.0,)),
    }  # TEST-ONLY
    values.update(overrides)
    return c.RegimeHmmParameters(**values)  # type: ignore[arg-type]


def test_emission_family_declares_only_diagonal_gaussian() -> None:
    _assert_hmm_declared()
    assert [member.value for member in c.EmissionFamily] == ["diagonal_gaussian"]


def test_regime_hmm_records_are_frozen_without_defaults() -> None:
    _assert_hmm_declared()
    for name in HMM_RECORDS[1:]:
        cls = getattr(c, name)
        assert cls.__dataclass_params__.frozen, name
        for item in dataclasses.fields(cls):
            assert item.default is dataclasses.MISSING, (name, item.name)
            assert item.default_factory is dataclasses.MISSING, (name, item.name)
    assert [f.name for f in dataclasses.fields(c.RegimeFilterResult)] == [
        "probabilities",
        "log_evidence",
        "state",
    ]
    assert [f.name for f in dataclasses.fields(c.RegimeHmmFit)] == [
        "parameters",
        "iterations",
        "converged",
        "log_likelihood_trace",
        "start_parameters_sha256",
        "settings_sha256",
    ]


def test_regime_hmm_settings_template_is_all_unbound() -> None:
    _assert_hmm_declared()
    assert tuple(f.name for f in dataclasses.fields(c.RegimeHmmSettings)) == HMM_SETTING_NAMES
    template = c.unbound_regime_hmm_settings()
    assert c.unbound_settings(template, "regime_hmm") == tuple(
        f"regime_hmm.{name}" for name in HMM_SETTING_NAMES
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(template, "n_states", 2)  # noqa: B010 - frozen check on purpose


def _without_off_settings(field_atom: dict) -> None:
    """Drop the default-off ``volatility_state_min_prior_bars`` and ``cross_gap_differences``,
    which add only their own keys."""
    assert field_atom.pop("volatility_state_min_prior_bars") == 0
    assert field_atom.pop("cross_gap_differences") == "span"


def _sha256_of(payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def test_regime_hmm_settings_stay_outside_mst_config() -> None:
    _assert_hmm_declared()
    payload = json.loads(c.canonical_json(c.unbound_config()))
    _without_off_settings(payload["field_atom"])
    assert _sha256_of(payload) == UNBOUND_CONFIG_SHA256
    for cls in (c.MstConfig, c.FieldAtomSettings):
        for item in dataclasses.fields(cls):
            assert "RegimeHmm" not in str(item.type), (cls.__name__, item.name)
            assert "EmissionFamily" not in str(item.type), (cls.__name__, item.name)


def test_regime_hmm_parameter_identity_covers_family_shapes_and_every_parameter() -> None:
    _assert_hmm_declared()
    base = _hmm_parameters()
    digest = c.regime_hmm_parameters_sha256(base)
    assert digest == hashlib.sha256(c.canonical_json(base)).hexdigest()
    assert digest == c.regime_hmm_parameters_sha256(_hmm_parameters())
    decoded = json.loads(c.canonical_json(base))
    assert set(decoded) == {f.name for f in dataclasses.fields(c.RegimeHmmParameters)}
    assert decoded["family"] == "diagonal_gaussian"
    assert decoded["transition"][1][0] == 0.0  # structural zero is exactly 0.0
    variants = (
        {"n_states": 3},
        {"dimension": 2},
        {"initial": (0.5, 0.5)},
        {"transition": ((0.5, 0.5), (0.25, 0.75))},
        {"means": ((0.0,), (2.0,))},
        {"variances": ((1.0,), (3.0,))},
    )  # TEST-ONLY
    digests = {digest} | {c.regime_hmm_parameters_sha256(_hmm_parameters(**v)) for v in variants}
    assert len(digests) == len(variants) + 1
    with pytest.raises(ValueError):
        c.regime_hmm_parameters_sha256(_hmm_parameters(variances=((float("inf"),), (1.0,))))


def test_regime_filter_state_maps_to_a_regime_filter_state_entry_and_back() -> None:
    _assert_hmm_declared()
    digest = c.regime_hmm_parameters_sha256(_hmm_parameters())
    log_filtered = (math.log(0.25), math.log(0.75), float("-inf"))  # TEST-ONLY scalar edges
    state = c.RegimeFilterState(digest, log_filtered)
    entry = c.regime_filter_state_entry(state)
    assert entry == c.StateEntry(
        c.StateComponent.REGIME_FILTER,
        digest,
        c.AtomState.VALUE,
        (1.0, math.log(0.25), 1.0, math.log(0.75), 0.0, 0.0),
        2,
    )
    assert all(math.isfinite(value) for value in entry.values)
    assert c.canonical_json(entry)
    restored = c.regime_filter_state_from_entry(entry)
    assert [value.hex() for value in restored.log_filtered] == [v.hex() for v in log_filtered]  # ty: ignore[unresolved-attribute]
    for change in (
        {"component": c.StateComponent.EMA},
        {"status": c.AtomState.UNAVAILABLE},
        {"eligible_count": 3},
    ):
        with pytest.raises(e.SchemaMismatch):
            c.regime_filter_state_from_entry(dataclasses.replace(entry, **change))  # type: ignore[arg-type]


def _regime_filter_entry() -> c.StateEntry:
    digest = "0" * 64  # UNIT neutral digest
    state = c.RegimeFilterState(digest, (math.log(0.25), math.log(0.75), float("-inf")))
    return c.regime_filter_state_entry(state)  # TEST-ONLY scalar edges


_NOT_WRITTEN = {
    "component-ema": lambda en: dataclasses.replace(en, component=c.StateComponent.EMA),
    "status-unavailable": lambda en: dataclasses.replace(en, status=c.AtomState.UNAVAILABLE),
    "eligible-3": lambda en: dataclasses.replace(en, eligible_count=3),
    "flag-2": lambda en: dataclasses.replace(en, values=(2.0, 0.0, *en.values[2:])),
    "unreachable-with-value": lambda en: dataclasses.replace(en, values=(*en.values[:4], 0.0, 5.0)),
    "reachable-minus-inf": lambda en: dataclasses.replace(
        en, values=(*en.values[:4], 1.0, float("-inf")), eligible_count=3
    ),
    "reachable-nan": lambda en: dataclasses.replace(en, values=(1.0, math.nan, *en.values[2:])),
    "reachable-plus-inf": lambda en: dataclasses.replace(
        en, values=(1.0, math.inf, *en.values[2:])
    ),
    "odd-arity": lambda en: dataclasses.replace(en, values=en.values[:-1]),
}  # UNIT malformed entries on purpose


@pytest.mark.parametrize("name", list(_NOT_WRITTEN))
def test_regime_filter_entry_refuses_what_it_would_not_write(name: str) -> None:
    with pytest.raises(e.SchemaMismatch):
        c.regime_filter_state_from_entry(_NOT_WRITTEN[name](_regime_filter_entry()))


@pytest.mark.parametrize("value", [math.nan, math.inf], ids=["nan", "plus-inf"])
def test_regime_filter_state_entry_refuses_non_finite_states(value: float) -> None:
    with pytest.raises(e.SchemaMismatch, match="must be finite or -inf"):
        c.regime_filter_state_entry(c.RegimeFilterState("0" * 64, (0.0, value)))  # UNIT


def test_regime_hmm_stub_signatures_are_the_signatures_of_record() -> None:
    _assert_hmm_declared()
    shapes = {
        name: [(p.name, p.kind) for p in inspect.signature(getattr(c, name)).parameters.values()]
        for name in HMM_STUB_NAMES
    }
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert shapes == {
        "emission_log_likelihoods": [
            ("observations", positional),
            ("parameters", positional),
            ("settings", positional),
        ],
        "filter_regime": [
            ("log_likelihoods", positional),
            ("parameters", positional),
            ("settings", positional),
            ("state", inspect.Parameter.KEYWORD_ONLY),
        ],
        "fit_regime_hmm": [
            ("observations", positional),
            ("start", positional),
            ("settings", positional),
        ],
    }


# --- contract version; v2 records, entry points and conventions ---------------------------
# UNIT neutral single records only; no series of any kind.


def test_contract_version_is_seven() -> None:
    assert c.CONTRACT_VERSION == "mst-codec-contract/7"


# --- contract v6: the calendar's session-minute bound ---------------------------------------


def _calendar_profile(bound: object) -> c.CalendarProfile:
    return c.CalendarProfile(
        "UNIT-CAL",
        c.CalendarKind.REGULAR_SESSION,
        "UTC",
        5,
        "UNIT",
        frozenset(),
        False,
        bound,  # ty: ignore[invalid-argument-type]
    )  # UNIT profile


@pytest.mark.parametrize("bound", [385, None], ids=["385", "none"])  # UNIT bounds
def test_calendar_profile_declares_a_session_minute_bound(bound: int | None) -> None:
    assert [f.name for f in dataclasses.fields(c.CalendarProfile)][-1] == "max_session_minute"
    assert _calendar_profile(bound).max_session_minute == bound


@pytest.mark.parametrize(
    "bound", [True, -1, "385", 385.0], ids=["bool", "negative", "str", "float"]
)  # UNIT ill-typed bounds on purpose
def test_max_session_minute_must_be_none_or_a_non_negative_int(bound: object) -> None:
    with pytest.raises(
        e.SchemaMismatch, match="max_session_minute must be None or a non-negative int"
    ):
        _calendar_profile(bound)


def test_calendar_digest_binds_the_session_minute_bound() -> None:
    base = c.unbound_config()

    def digest(bound: int | None) -> str:
        config = dataclasses.replace(base, calendar=_calendar_profile(bound))
        return c.section_sha256(config, "calendar")

    assert digest(385) != digest(384)
    assert digest(385) != digest(None)


# --- contract v5: session-clock identity and carried-state identity -----------------------

# Every top-level section digest of the unbound template, recorded before the v5 additions.
TOP_LEVEL_SECTION_SHA256 = {
    "purpose": "e4f04fe266e2e6aa9ff8551b2fc27807405b566487ece19543639d128ec0870f",
    "reference_id": "e4f04fe266e2e6aa9ff8551b2fc27807405b566487ece19543639d128ec0870f",
    "calendar": "e4f04fe266e2e6aa9ff8551b2fc27807405b566487ece19543639d128ec0870f",
    "field_atom": "f1e604fdf7545cd46dcd1e7bb84a5571685ffae3d501b85bc9bb1f8eaf0f9399",
    "vocabulary": "39bb63d5c2c68895198ba068eef3760733da318c839f2db73a77b5cbc1cff208",
    "framing": "61ae533082b17a653c31ef1946d3a14c496faacad993b472fa334b31da7fab0d",
    "decode": "ff3170cbe2f6efab4df771665041cb3fda442ff2e92a254744b74d2d28fa9305",
    "state": "853b2b7223e43f037355470ddaa29f08209494e67e4d72ba892d6b092d14af1f",
    "resource_limits": "b7807594f3c4762e464f7a85fde7dd61290f014fc972e1e357c8ce6f3fdd4ea9",
}


def test_top_level_section_digests_are_unchanged() -> None:
    config = c.unbound_config()
    assert [f.name for f in dataclasses.fields(c.MstConfig)] == list(TOP_LEVEL_SECTION_SHA256)
    for name, digest in TOP_LEVEL_SECTION_SHA256.items():
        payload = json.loads(c.canonical_json(getattr(config, name)))
        if name == "field_atom":
            _without_off_settings(payload)
        assert _sha256_of(payload) == digest, name


def test_bar_context_carries_the_previous_session_date_after_the_session_date() -> None:
    names = [f.name for f in dataclasses.fields(c.BarContext)]
    assert names[names.index("session_date") + 1] == "previous_session_date"
    assert _context().previous_session_date == date(1999, 12, 31)


@pytest.mark.parametrize(
    "previous",
    [date(2000, 1, 3), date(2000, 1, 4)],
    ids=["equal", "after"],
)  # UNIT dates
def test_previous_session_date_must_precede_the_session_date(previous: date) -> None:
    with pytest.raises(e.SchemaMismatch, match="previous_session_date must precede session_date"):
        _context(previous_session_date=previous)


@pytest.mark.parametrize(
    "overrides",
    [
        {"session_date": datetime(2000, 1, 3, tzinfo=UTC)},
        {"previous_session_date": datetime(1999, 12, 31, tzinfo=UTC)},
        {"previous_session_date": None},
    ],
    ids=["session-datetime", "previous-datetime", "previous-none"],
)  # UNIT ill-typed dates on purpose
def test_session_dates_must_be_exact_dates(overrides: dict[str, object]) -> None:
    with pytest.raises(e.SchemaMismatch, match="session dates must be dates, not datetimes"):
        _context(**overrides)


def test_the_contract_checks_only_the_previous_session_order() -> None:
    context = _context(previous_session_date=date(1999, 12, 28))  # UNIT gap in the dates
    assert context.previous_session_date == date(1999, 12, 28)


def test_carried_state_binds_calendar_and_session_carry_digests() -> None:
    assert [f.name for f in dataclasses.fields(c.CarriedState)] == [
        "schema_version",
        "symbol",
        "field_atom_sha256",
        "calendar_sha256",
        "session_carry_sha256",
        "through",
        "entries",
    ]


def test_section_digest_accepts_a_dotted_sub_setting() -> None:
    config = c.unbound_config()
    assert (
        c.section_sha256(config, "state.session_carry")
        == hashlib.sha256(c.canonical_json(config.state.session_carry)).hexdigest()
    )


def test_session_carry_digest_sees_what_the_field_atom_digest_cannot() -> None:
    base = c.unbound_config()
    carried = dataclasses.replace(
        base,
        state=dataclasses.replace(base.state, session_carry=frozenset({c.StateComponent.EMA})),
    )  # TEST-ONLY
    assert c.section_sha256(base, "field_atom") == c.section_sha256(carried, "field_atom")
    assert c.section_sha256(base, "state.session_carry") != c.section_sha256(
        carried, "state.session_carry"
    )


# --- contract v4: the resample cap and the bounded artifact load --------------------------


def test_resample_cap_exhaustion_is_a_counted_resource_refusal() -> None:
    assert hasattr(e, "ResampleCapExhausted")
    assert e.ResampleCapExhausted.__bases__ == (e.ResourceLimitExceeded,)
    assert e.ResampleCapExhausted.__doc__ == (
        "Every draw up to the bound resample cap was invalid; no bar is returned (FR-12, RI-38)."
    )
    parameters = inspect.signature(e.ResampleCapExhausted.__init__, eval_str=True).parameters
    assert [(p.name, p.annotation) for p in parameters.values()][1:] == [
        ("cap", int),
        ("invalid_samples", int),
        ("resamples", int),
    ]
    error = e.ResampleCapExhausted(2, 3, 2)  # TEST-ONLY cap and counts
    assert (error.cap, error.invalid_samples, error.resamples) == (2, 3, 2)
    assert str(error) == "state.resample_cap=2: 3 invalid samples, 2 resamples; no bar is returned"


def test_rollout_step_reports_counts_without_a_cap_exhausted_field() -> None:
    assert [f.name for f in dataclasses.fields(c.RolloutStep)] == [
        "token_ids",
        "bar",
        "computation",
        "invalid_samples",
        "resamples",
        "derived_disagreements",
    ]
    assert c.RolloutStep.__doc__ == (
        "FR-12 reference step; invalid samples are counted, never silently discarded. An "
        "exhausted resample cap raises ResampleCapExhausted; no step is returned."
    )


def test_load_artifact_takes_a_required_keyword_byte_bound() -> None:
    signature = inspect.signature(c.load_artifact, eval_str=True)
    keyword = inspect.Parameter.KEYWORD_ONLY
    assert [(p.name, p.kind, p.annotation) for p in signature.parameters.values()] == [
        ("path", inspect.Parameter.POSITIONAL_OR_KEYWORD, Path),
        ("expected", keyword, c.ArtifactId),
        ("max_bytes", keyword, int),
    ]
    assert all(p.default is inspect.Parameter.empty for p in signature.parameters.values())
    assert signature.return_annotation is c.MstArtifact
    assert _doc(c.load_artifact) == (
        "Reload, refusing a max_bytes that is not a positive int (UnsupportedSetting) before any "
        "file access, a file larger than max_bytes before its content is read "
        "(ResourceLimitExceeded), and a version or payload-hash mismatch (ArtifactIncompatible)."
    )


# --- contract v3: session_first requires session_minute 0 ---------------------------------


@pytest.mark.parametrize("minute", [1, 5, 390])  # UNIT session minutes
def test_a_session_first_bar_off_the_session_origin_refuses(minute: int) -> None:
    with pytest.raises(e.SchemaMismatch, match="session origin"):
        _context(session_first=True, session_minute=minute)


def test_only_the_session_first_direction_is_enforced() -> None:
    assert _context(session_first=True, session_minute=0).session_first
    assert _context(session_first=False, session_minute=0).session_minute == 0  # converse open
    assert _context(session_first=False, session_minute=5).session_minute == 5  # UNIT
    source = inspect.getsource(c.BarContext)
    assert (
        "session_minute: int  # minutes from this session's open on the liq-data session clock "
        "to bar_start; the session-first bar is at 0\n"
    ) in source


def test_artifact_listing_stub_is_the_signature_of_record() -> None:
    assert hasattr(c, "render_artifact_listing")
    signature = inspect.signature(c.render_artifact_listing, eval_str=True)
    assert [(p.name, p.kind, p.annotation) for p in signature.parameters.values()] == [
        ("artifact", inspect.Parameter.POSITIONAL_OR_KEYWORD, c.MstArtifact)
    ]
    assert signature.return_annotation is str
    assert c.render_artifact_listing.__doc__ == (
        "Human-readable token-ID / tier / atoms / fit-count / rank listing of "
        "``artifact.vocabulary`` (IF-2); derived, never part of the payload hash."
    )


def test_prior_unavailable_derives_from_the_root_and_carries_name_and_state() -> None:
    assert hasattr(e, "PriorUnavailable")
    assert e.PriorUnavailable.__bases__ == (e.MarketStateCodecError,)
    assert not issubclass(e.PriorUnavailable, e.SchemaMismatch)
    parameters = inspect.signature(e.PriorUnavailable.__init__, eval_str=True).parameters
    assert [(p.name, p.annotation) for p in parameters.values()][1:] == [
        ("name", str),
        ("state", str),
    ]
    error = e.PriorUnavailable("previous_close", c.AtomState.UNAVAILABLE)
    assert error.name == "previous_close"
    assert error.state is c.AtomState.UNAVAILABLE
    assert "previous_close" in str(error)
    assert "unavailable" in str(error)


def test_halt_transition_lives_only_on_the_primitive_record() -> None:
    names = [f.name for f in dataclasses.fields(c.PrimitiveRecord)]
    assert names[-1] == "halt_transition"
    assert get_type_hints(c.PrimitiveRecord)["halt_transition"] == c.HaltTransition | None
    assert "halt_transition" not in {f.name for f in dataclasses.fields(c.BarFields)}
    halted = dataclasses.replace(
        _primitive(session_first=False, intraday=True, overnight=False),
        halt_transition=c.HaltTransition.HALT,
    )
    assert halted.halt_transition is c.HaltTransition.HALT
    assert c.FieldId.INTRADAY_GAP in dict(halted.items())


def test_as_traded_price_basis_has_a_distinct_wire_value() -> None:
    assert c.PriceBasis("as_traded") is c.PriceBasis.AS_TRADED
    assert json.dumps(c.PriceBasis.AS_TRADED) == '"as_traded"'


def _observed(basis: c.PriceBasis, precision: Decimal | None) -> c.ObservedBar:
    """One neutral UNIT record (never a series); only basis and precision vary."""
    return c.ObservedBar(_context(), 1.0, 1.0, 1.0, 1.0, 1.0, None, None, basis, precision, "UNIT")


def test_source_precision_is_absent_exactly_on_the_relative_anchor_path() -> None:
    assert get_type_hints(c.ObservedBar)["source_precision"] == Decimal | None
    assert _observed(c.PriceBasis.RELATIVE_ANCHOR, None).source_precision is None
    for basis in (c.PriceBasis.SPLIT_ADJUSTED_PRICE_RETURN, c.PriceBasis.UNVERIFIED_RAW):
        assert _observed(basis, Decimal("1E-4")).source_precision == Decimal("1E-4")  # UNIT


@pytest.mark.parametrize(
    ("basis", "precision"),
    [
        (c.PriceBasis.RELATIVE_ANCHOR, Decimal("1E-4")),  # UNIT
        (c.PriceBasis.RELATIVE_ANCHOR, Decimal(0)),
        (c.PriceBasis.UNVERIFIED_RAW, None),
        (c.PriceBasis.SPLIT_ADJUSTED_PRICE_RETURN, None),
        (c.PriceBasis.UNVERIFIED_RAW, Decimal(0)),  # the retired sentinel
        (c.PriceBasis.SPLIT_ADJUSTED_PRICE_RETURN, Decimal("-1E-4")),  # UNIT
    ],
)
def test_source_precision_refuses_basis_disagreement_and_non_positive_values(
    basis: c.PriceBasis, precision: Decimal | None
) -> None:
    with pytest.raises(e.SchemaMismatch):
        _observed(basis, precision)


@pytest.mark.parametrize(
    "precision",
    [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity")],
    ids=["nan", "snan", "inf", "-inf"],
)
@pytest.mark.parametrize(
    "basis", [c.PriceBasis.SPLIT_ADJUSTED_PRICE_RETURN, c.PriceBasis.UNVERIFIED_RAW]
)
def test_source_precision_refuses_non_finite_values_before_the_sign_test(
    basis: c.PriceBasis, precision: Decimal
) -> None:
    with pytest.raises(e.SchemaMismatch):
        _observed(basis, precision)


def test_state_entry_and_decoded_bar_carry_the_ruled_wording() -> None:
    text = _doc(c.StateEntry)
    assert text.startswith(
        "One carried-state item. Values are in the units of the bars that produced them (see "
        "the module docstring). ``eligible_count`` is component-specific; for REGIME_FILTER it "
        "is the provisional reachable-state count until integrated carried-state wiring binds it."
    )
    assert "Price-valued entries use the relative anchor path" not in text
    source = inspect.getsource(c.DecodedBar)
    assert "position: int  # ordinal within the decoded unit (one SEQUENCE or BAR)\n" in source


def test_carried_state_schema_version_is_a_contract_constant() -> None:
    assert getattr(c, "STATE_SCHEMA_VERSION", None) == "mst-carried-state/1"


def test_residual_entry_points_are_the_signatures_of_record() -> None:
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    apply = inspect.signature(c.apply_residuals, eval_str=True)
    assert [(p.name, p.kind) for p in apply.parameters.values()] == [
        ("decoded", positional),
        ("residuals", positional),
        ("artifact", positional),
        ("spans", inspect.Parameter.KEYWORD_ONLY),
    ]
    assert apply.parameters["spans"].annotation == Sequence[c.BarSpan]
    assert apply.return_annotation == tuple[c.DecodedBar, ...]
    compute = inspect.signature(c.compute_residuals, eval_str=True)
    assert [(p.name, p.kind) for p in compute.parameters.values()] == [
        ("fields", positional),
        ("decoded", positional),
        ("artifact", positional),
    ]
    assert [f.name for f in dataclasses.fields(c.DecodedBar)] == [
        "position",
        "time_bucket",
        "controls",
        "values",
        "tier",
    ]  # DecodedBar is unchanged


def test_fit_window_accepts_an_ordered_utc_window() -> None:
    assert c.FitWindow(T0, T0 + timedelta(days=1)).end == T0 + timedelta(days=1)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2000, 1, 3), T0 + timedelta(days=1)),  # UNIT naive on purpose
        (T0, datetime(2000, 1, 4)),  # UNIT naive on purpose
        (T0, (T0 + timedelta(days=1)).astimezone(timezone(timedelta(hours=1)))),
        (T0, T0),
        (T0 + timedelta(days=1), T0),
    ],
)
def test_fit_window_refuses_non_utc_or_non_increasing_ends(start: datetime, end: datetime) -> None:
    with pytest.raises(e.SchemaMismatch):
        c.FitWindow(start, end)


def _doc(value: object) -> str:
    return " ".join((value.__doc__ or "").split())


def test_module_docstring_states_the_carried_state_units_convention() -> None:
    text = _doc(c)
    assert (
        "Carried state is in the units of the bars that produced it: input units for observed "
        "bars, the arbitrary relative anchor for reconstructed bars; it never enters a token, "
        "bin edge, artifact payload or decode output"
    ) in text
    assert "Price-dimensioned carried state" not in text


_RESIDUAL_CONVENTION = (
    "Residual codes quantize at ``decode.residual_precision`` under each field's bound "
    "``atom.rounding_rule``."
)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("BarResiduals", _RESIDUAL_CONVENTION),
        ("DecodeSettings", _RESIDUAL_CONVENTION),
        (
            "DecodeSettings",
            "``residual_precision`` is a bound power of ten iff ``residual_layer`` is True.",
        ),
        (
            "EscapedValue",
            "code = round(c / escape_precision) to an integer under the field's "
            "``rounding_rule``, where c is the value canonicalized to ``comparison_precision``; "
            "escape_precision is a power of ten; |c − code·p| < p under every rule "
            "(≤ p/2 under HALF_*); decode bounds are stated for c",
        ),
        (
            "BarContext",
            "``early_close`` is a session-level flag from the liq-data session clock, True on "
            "every bar of a known early-close session. The marker is emitted only on that "
            "session's observed ``session_last`` bar, and the flag is never inferred from "
            "absent rows.",
        ),
        (
            "DecodedValue",
            "``error`` = |representative − source| in normalized units. It is None without "
            "``source`` or for typed states, and a state disagreement refuses.",
        ),
        (
            "decode",
            "``decode`` input is exactly one complete SEQUENCE or BAR; anything else is "
            "``GrammarViolation``, and ``position`` is the ordinal within the unit.",
        ),
        ("BarGrammar", "``BarGrammar.version`` is written only by ``build_grammar``."),
        (
            "MstArtifact",
            "``MstArtifact.grammar`` must equal ``build_grammar`` output, otherwise "
            "``ArtifactIncompatible``.",
        ),
        (
            "apply_residuals",
            "Before applying anything it refuses ``SchemaMismatch`` unless the lengths are "
            "equal, ``decoded[i].position == i``, ``decoded[i].tier == spans[i].tier`` and "
            "``residuals[i].bar_start == spans[i].bar_start``.",
        ),
        (
            "compute_residuals",
            "Refuses unless the lengths are equal, the positions are 0..n−1 and "
            "``decoded[i].time_bucket == fields[i].primitive.context.session_minute // "
            "framing.time_bucket_minutes``.",
        ),
        (
            "BarContext",
            "``previous_session_date`` is the session clock's session immediately before "
            "``session_date``, whether or not it had bars, so a session with no bars is "
            "detectable. The contract checks only these two dates' types and order; whoever "
            "builds a context checks ``session_minute``, minute 0 iff session-first, and "
            "``previous_session_date`` against the liq-data session clock.",
        ),
        (
            "CarriedState",
            "The three digests bind every configuration input that shapes the entries. "
            "Implementations refuse any entry outside the documented layout and value domain; "
            "consistency between entries holds only for state that ``compute_fields`` wrote and "
            "is not re-checked.",
        ),
        ("compute_fields", "(ConfigMismatch)"),
        ("next_priors", "(ConfigMismatch)"),
        ("deserialize_state", "calendar or session_carry identity"),
        (
            "CalendarProfile",
            "``max_session_minute`` bounds the session-minute domain: the largest "
            "``session_minute`` a bar can have, which is the longest session on "
            "``session_clock_id`` minus ``bar_minutes``. The domain is every int from 0 to it. "
            "None declares no domain, and anything that needs the domain refuses it "
            "(UnsupportedSetting).",
        ),
        (
            "regime_filter_state_entry",
            "``(1.0, log probability)`` if reachable and ``(0.0, 0.0)`` if unreachable (-inf), so "
            "every carried value is finite. Refuses NaN or +inf (SchemaMismatch).",
        ),
        (
            "regime_filter_state_from_entry",
            "refuses any entry that it would not write (SchemaMismatch).",
        ),
        (
            "build_grammar",
            "Refuses (UnsupportedSetting) a calendar with no ``max_session_minute``, and a time "
            "bucket for which ``max_session_minute // time_bucket_minutes`` reaches "
            "TIME_OF_DAY_CAPACITY.",
        ),
    ],
)
def test_ruled_conventions_are_documented_on_the_contract(name: str, text: str) -> None:
    assert text in _doc(getattr(c, name))
