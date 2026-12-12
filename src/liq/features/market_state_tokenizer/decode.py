"""Bin-level decode with bounds and source-checked errors (FR-11).

Ordinary bins decode to their bounds and, under REFERENCE_UNIFORM, the uniform mean (bin
midpoint) or, under POINT_REPRESENTATIVE, the fitted representative. Point masses decode as
the exact point, typed states as themselves with no number, and an escape ``code`` to
``code * escape_precision`` with bounds of one precision unit either side (FR-4: "within the
field's stated precision"). With ``source``, each numeric value also reports
``|representative - source value|``; a source whose fields or states differ is refused.

``token_ids`` is one complete sequence (it starts with SEQ_START) or one complete bar.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from decimal import Decimal

from .contracts import (
    Atom,
    AtomKind,
    AtomState,
    BarFields,
    DecodedBar,
    DecodedValue,
    DecodeRule,
    EscapedValue,
    FieldId,
    FieldValue,
    GrammarStatus,
    GrammarUnit,
    MstArtifact,
    OrdinaryBin,
    PointMassAtom,
    SpecialToken,
    require_bound,
)
from .errors import GrammarViolation, SchemaMismatch, UnsupportedSetting
from .grammar import CodecTables, parse, prepare

VALUE = AtomState.VALUE


def decode(
    token_ids: Sequence[int], artifact: MstArtifact, *, source: Sequence[BarFields] | None
) -> tuple[DecodedBar, ...]:
    """Decode a sequence to values, bounds and (with ``source``) errors (FR-11)."""
    tables = prepare(artifact, "decode")
    rule = require_bound(artifact.config.decode.decode_rule, "decode.decode_rule")
    uniform = rule == DecodeRule.REFERENCE_UNIFORM
    if not uniform and rule != DecodeRule.POINT_REPRESENTATIVE:
        raise UnsupportedSetting(f"decode.decode_rule={rule}")
    precision: dict[FieldId, Decimal] = {}
    escapable = {r.field_id for r in tables.first_plan + tables.later_plan if r.escapable}
    for spec in require_bound(artifact.config.field_atom.fields, "field_atom.fields"):
        if spec.field_id in escapable:
            path = f"field_atom.fields[{spec.field_id.value}].atom.escape_precision"
            precision[spec.field_id] = require_bound(spec.atom.escape_precision, path)
            if precision[spec.field_id] <= 0:
                raise UnsupportedSetting(f"{path} must be positive")
    starts_sequence = len(token_ids) > 0 and token_ids[0] == SpecialToken.SEQ_START
    unit = GrammarUnit.SEQUENCE if starts_sequence else GrammarUnit.BAR
    parsed, verdict = parse(token_ids, tables, unit)
    if verdict.status is not GrammarStatus.VALID:
        raise GrammarViolation(f"{verdict.status.value} at {verdict.position}: {verdict.reason}")
    if source is not None and len(source) != len(parsed):
        raise SchemaMismatch(f"{len(source)} source records for {len(parsed)} decoded bars")
    decoded: list[DecodedBar] = []
    for position, bar in enumerate(parsed):
        observed = None if source is None else _field_values(source[position])
        values = tuple(
            _with_error(_bin_value(slot, tables, uniform, precision), observed)
            for slot in bar.slots
        )
        decoded.append(DecodedBar(position, bar.time_bucket, bar.controls, values, bar.tier))
    return tuple(decoded)


def _field_values(fields: BarFields) -> dict[FieldId, FieldValue]:
    return dict(fields.primitive.items()) | dict(fields.conditioning)


def _bin_value(
    slot: Atom | EscapedValue,
    tables: CodecTables,
    uniform: bool,
    precision: Mapping[FieldId, Decimal],
) -> DecodedValue:
    field = slot.field_id
    if isinstance(slot, EscapedValue):
        step = precision[field]
        value = slot.code * step
        return DecodedValue(
            field,
            AtomKind.ESCAPE,
            VALUE,
            float(value),
            float(value - step),
            float(value + step),
            None,
        )
    entry = tables.alphabets[field].entries[slot.index]
    if isinstance(entry, OrdinaryBin):
        mean = (entry.lower + entry.upper) / 2 if uniform else entry.representative
        return DecodedValue(field, AtomKind.ORDINARY, VALUE, mean, entry.lower, entry.upper, None)
    if isinstance(entry, PointMassAtom):
        point = entry.value
        return DecodedValue(field, AtomKind.POINT_MASS, VALUE, point, point, point, None)
    return DecodedValue(field, AtomKind.STATE, entry.state, None, None, None, None)


def _with_error(value: DecodedValue, observed: Mapping[FieldId, FieldValue] | None) -> DecodedValue:
    if observed is None:
        return value
    truth = observed.get(value.field_id)
    if truth is None or truth.state is not value.state:
        raise SchemaMismatch(f"source {value.field_id} does not match the decoded {value.state}")
    if value.representative is None or truth.value is None:
        return value
    return dataclasses.replace(value, error=abs(value.representative - truth.value))
