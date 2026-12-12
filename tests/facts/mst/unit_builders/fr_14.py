"""UNIT builders shared with other FR test modules, moved verbatim from ``test_fr_14``."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from liq.features.market_state_tokenizer import contracts as c

T0 = datetime(2000, 1, 3, tzinfo=UTC)  # UNIT neutral timestamp
SHA = "0" * 64  # UNIT neutral digest
VERSION = "unit-artifact/1"  # UNIT artifact version
STATES = [c.AtomState.MISSING, c.AtomState.WARM_UP]
UNIT_CALENDAR = c.CalendarProfile(
    profile_id="UNIT-CAL",
    kind=c.CalendarKind.REGULAR_SESSION,
    exchange_timezone="UTC",
    bar_minutes=5,
    session_clock_id="UNIT-CLOCK",
    unavailable_prerequisites=frozenset(
        {c.DataPrerequisite.QUOTES, c.DataPrerequisite.REGIME_SOURCE}
    ),
    metadata_only=False,
    max_session_minute=55,  # TEST-ONLY: a one-hour UNIT session of five-minute bars
)

type Order = Callable[[list[Any]], list[Any]]


def _same(items: list[Any]) -> list[Any]:
    return items


def _field_spec(order: Order) -> c.FieldSpec:
    return c.FieldSpec(
        field_id=c.FieldId.BODY,
        category=c.FieldCategory.PRIMITIVE,
        membership=c.SchemaMembership.PRIMITIVE,
        inputs=(c.InputSeries.OPEN, c.InputSeries.CLOSE),
        prerequisites=frozenset(
            order([c.DataPrerequisite.CONSOLIDATED_VOLUME, c.DataPrerequisite.QUOTES])
        ),
        formula="UNIT",
        units="dimensionless",
        scaling=(c.ScalingTerm("UNIT", 1, 0, 0), c.ScalingTerm("UNIT", -1, 0, 0)),
        normalizer=c.Normalizer.INTRADAY_SCALE,
        information_cutoff="UNIT",
        information_horizon="UNIT",
        representation=c.Representation.LEVEL,
        representation_rationale="UNIT",
        lookback="UNIT",
        parameters=(("unit-parameter", Decimal("2")),),  # TEST-ONLY
        presence=c.PresencePredicate.EVERY_BAR,
        typed_states=frozenset(order(STATES)),
        zero_denominator_state=c.AtomState.UNDEFINED,
        warm_up="UNIT",
        inverse="UNIT",
        reproduced_from=(c.FieldId.BODY,),
        carried_state=(c.StateComponent.INTRADAY_SCALE,),
        atom=c.AtomSettings(
            comparison_precision=Decimal("0.001"),  # TEST-ONLY
            rounding_rule=c.RoundingRule.HALF_EVEN,  # TEST-ONLY
            tie_equality=c.EdgeInclusivity.LEFT_CLOSED,  # TEST-ONLY
            point_mass_share_threshold=Decimal("0.25"),  # TEST-ONLY
            tail_quantile=c.UNBOUND,
            atom_budget_ordinary=2,  # TEST-ONLY
            atom_budget_point_mass=1,  # TEST-ONLY
            atom_budget_typed_state=1,  # TEST-ONLY
            escape_precision=Decimal("0.01"),  # TEST-ONLY
        ),
    )


def neutral_config(
    calendar: c.Bindable[c.CalendarProfile] = UNIT_CALENDAR, order: Order = _same
) -> c.MstConfig:
    """A TEST-ONLY configuration; vocabulary and state stay UNBOUND on purpose."""
    base = c.unbound_config()
    field_atom = dataclasses.replace(
        base.field_atom,
        dtype=c.NumericDtype.FLOAT64,  # TEST-ONLY
        mid_scale=None,
        disabled_categories=frozenset(
            order([c.FieldCategory.MICROSTRUCTURE, c.FieldCategory.REGIME])
        ),
        fields=(_field_spec(order),),
    )
    return dataclasses.replace(
        base,
        purpose=c.Purpose.DEV_SMOKE_ONLY,
        reference_id="UNIT-REF",
        calendar=calendar,
        field_atom=field_atom,
        framing=c.FramingSettings(5, False, c.SegmentationRule.LONGEST_MATCH),  # TEST-ONLY
        decode=c.DecodeSettings(c.DecodeRule.REFERENCE_UNIFORM, True, Decimal("0.0001")),
        resource_limits=c.ResourceLimits(1, 1, 1, 1),  # TEST-ONLY
    )


def neutral_provenance(revision: str = "UNIT-REV-A") -> c.ArtifactProvenance:
    return c.ArtifactProvenance(
        repository_revisions=(("liq-features", revision),),
        dirty_source_sha256=(("UNIT-FILE", SHA),),
        backend_versions=(("UNIT-BACKEND", "UNIT-VERSION"),),
        exclusions_sha256=SHA,
        split_guard_identity="UNIT-GUARD",
    )


def neutral_artifact(
    *,
    calendar: c.Bindable[c.CalendarProfile] = UNIT_CALENDAR,
    provenance: c.ArtifactProvenance | None = None,
    order: Order = _same,
) -> c.MstArtifact:
    """A UNIT artifact touching every contract value kind the payload must carry."""
    base = c.RESERVED_TOKEN_COUNT
    alphabet = c.FieldAlphabet(
        field_id=c.FieldId.BODY,
        entries=(
            c.OrdinaryBin(0, -1.0, 0.0, -0.5),  # UNIT neutral scalars
            c.OrdinaryBin(1, 0.0, 1.0, 0.5),
            c.PointMassAtom(2, 0.0),
            c.StateAtom(3, c.AtomState.MISSING),
        ),
        fit_escape_counts=(0, 1),
        empty_bins=(1,),
        candidate_exhausted=False,
    )
    atoms = tuple(
        c.VocabularyEntry(base + i, (c.Atom(c.FieldId.BODY, i),), c.Tier.ATOM, 1, i, None)
        for i in range(4)
    )
    learned = c.VocabularyEntry(
        base + 4,
        (c.Atom(c.FieldId.BODY, 0), c.Atom(c.FieldId.BODY, 1)),
        c.Tier.PARTIAL_STATE,
        2,
        4,
        0.25,
    )
    return c.MstArtifact(
        artifact_version=VERSION,
        tokenizer_id="unit-tokenizer",
        config=neutral_config(calendar, order),
        corpus_manifest_sha256=SHA,
        fit_window=c.FitWindow(T0, T0 + timedelta(days=1)),
        price_basis=c.PriceBasis.RELATIVE_ANCHOR,
        alphabets=(alphabet,),
        fitted_parameters=(c.FittedParameter("unit-parameter", (0.5, -0.5)),),
        vocabulary=c.Vocabulary(base + 5, base + 5, False, (*atoms, learned)),
        grammar=c.BarGrammar(
            "unit-grammar/1",
            (
                c.FieldRule(
                    c.FieldId.BODY, c.PresencePredicate.EVERY_BAR, frozenset(order(STATES)), True
                ),
            ),
            5,
            False,
            c.RegimePlacement.IN_STATE,
        ),
        state_schema_version=c.STATE_SCHEMA_VERSION,
        provenance=provenance or neutral_provenance(),
    )
