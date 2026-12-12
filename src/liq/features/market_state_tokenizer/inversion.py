"""Coherent primitive inversion and the exact residual layer (FR-11, FR-23).

Inversion runs the FR-2 primitive formulas backwards onto a relative price path anchored at the
carried prior close, so no absolute level is introduced. Residuals are integer multiples of the
artifact's ``decode.residual_precision``, rounded under each primitive's registered rule.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from decimal import Decimal

from .contracts import (
    AtomState,
    BarFields,
    BarPriors,
    BarResiduals,
    BarSpan,
    DecodedBar,
    DecodedValue,
    FieldId,
    FieldValue,
    MstArtifact,
    ObservedBar,
    PriceBasis,
    PrimitiveRecord,
    RoundingRule,
    SchemaMembership,
    require_bound,
)
from .errors import (
    ArtifactIncompatible,
    IncoherentInversion,
    PriorUnavailable,
    SchemaMismatch,
    UnsupportedSetting,
)

INVERSION_SOURCE_ID = "mst-primitive-inversion"
_QUOTE_FIELDS = frozenset(
    {FieldId.RELATIVE_SPREAD, FieldId.TOP_OF_BOOK_IMBALANCE, FieldId.MID_CHANGE}
)


def _number(item: FieldValue, name: str) -> float:
    if item.value is None:
        raise PriorUnavailable(name, item.state)
    return item.value


def _positive(item: FieldValue, name: str) -> float:
    number = _number(item, name)
    if number <= 0:
        raise SchemaMismatch(f"{name} must be positive to anchor or scale the inversion")
    return number


def _scaled(base: float, normalized: float, scale: float) -> float:
    try:
        return base * math.exp(normalized * scale)
    except OverflowError:
        raise IncoherentInversion("reconstruction overflows") from None


def invert_primitives(record: PrimitiveRecord, priors: BarPriors) -> ObservedBar:
    """Coherent inversion onto the relative path; raises IncoherentInversion, never clips.

    Only the scoped gap is inverted: the overnight gap against the prior completed-session close
    and overnight scale on session-first bars, otherwise the intraday gap against the prior
    close. A typed or non-positive prior that this bar needs refuses; it is never zero-filled.
    """
    values = dict(record.items())
    if values.keys() & _QUOTE_FIELDS:
        raise SchemaMismatch("quote primitives have no ObservedBar inverse")
    sigma = _positive(priors.intraday_scale, "intraday_scale")
    if record.context.session_first:
        anchor = _positive(priors.previous_session_close, "previous_session_close")
        gap_id, gap_scale = (
            FieldId.OVERNIGHT_GAP,
            _positive(priors.overnight_scale, "overnight_scale"),
        )
    else:
        anchor = _positive(priors.previous_close, "previous_close")
        gap_id, gap_scale = FieldId.INTRADAY_GAP, sigma
    open_ = _scaled(anchor, _number(values[gap_id], gap_id), gap_scale)
    close = _scaled(open_, _number(values[FieldId.BODY], FieldId.BODY), sigma)
    upper = _number(values[FieldId.UPPER_WICK], FieldId.UPPER_WICK)
    high = _scaled(max(open_, close), upper, sigma)
    low = _scaled(
        min(open_, close), -_number(values[FieldId.LOWER_WICK], FieldId.LOWER_WICK), sigma
    )
    offset = values.get(FieldId.BAR_VWAP_OFFSET)
    vwap = None if offset is None or offset.value is None else _scaled(close, offset.value, sigma)
    volume_item = values[FieldId.VOLUME]
    volume = (
        0.0  # NO_TRADE is an observed zero volume
        if volume_item.state is AtomState.NO_TRADE
        else _scaled(
            _positive(priors.volume_baseline, "volume_baseline"),
            _number(volume_item, FieldId.VOLUME),
            1.0,
        )
    )
    prices = (open_, high, low, close) if vwap is None else (open_, high, low, close, vwap)
    if not all(0.0 < price < math.inf for price in prices) or volume == math.inf:
        raise IncoherentInversion("reconstruction is not a finite positive path")
    if not low <= min(open_, close) <= max(open_, close) <= high:
        raise IncoherentInversion("primitives violate H >= max(O, C) and L <= min(O, C)")
    if vwap is not None and not low <= vwap <= high:
        raise IncoherentInversion("bar VWAP lies outside [L, H]")
    return ObservedBar(
        context=record.context,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        bar_vwap=vwap,
        halt_transition=record.halt_transition,
        price_basis=PriceBasis.RELATIVE_ANCHOR,
        source_precision=None,  # no source rounding on a reconstructed path
        source_id=INVERSION_SOURCE_ID,
    )


def _residual_contract(artifact: MstArtifact) -> tuple[Decimal, dict[FieldId, RoundingRule]]:
    """Refuse before any work unless the artifact declares an enabled, bound residual layer."""
    decode = artifact.config.decode
    if not require_bound(decode.residual_layer, "decode.residual_layer"):
        raise ArtifactIncompatible("the artifact's residual layer is off")
    precision = require_bound(decode.residual_precision, "decode.residual_precision")
    # A positive power of ten normalizes to sign 0 and the single digit 1.
    if (
        precision is None
        or not precision.is_finite()
        or precision.normalize().as_tuple()[:2] != (0, (1,))
    ):
        raise UnsupportedSetting("decode.residual_precision must be a positive power of ten")
    specs = require_bound(artifact.config.field_atom.fields, "field_atom.fields")
    rules = {
        spec.field_id: require_bound(
            spec.atom.rounding_rule, f"field_atom.fields[{spec.field_id.value}].atom.rounding_rule"
        )
        for spec in specs
        if spec.membership is SchemaMembership.PRIMITIVE
    }
    return precision, rules


_EXACT_STEPS = 10**15  # binary64 round-trips every decimal of at most 15 significant digits


def _in_range(steps: int) -> int:
    if abs(steps) >= _EXACT_STEPS:
        raise SchemaMismatch("value lies outside the exact residual range (|steps| >= 10**15)")
    return steps


def _steps(number: float, precision: Decimal, rule: RoundingRule) -> int:
    # repr is the shortest decimal that round-trips the float, so 0.3 is on the 0.1 grid; the
    # exact binary expansion (0.2999...) would sit one step low under FLOOR/DOWN/CEILING.
    # A power-of-ten precision only shifts the exponent, so this division is exact.
    return _in_range(
        int((Decimal(repr(number)) / precision).to_integral_value(rounding=rule.value))
    )


def compute_residuals(
    fields: Sequence[BarFields], decoded: Sequence[DecodedBar], artifact: MstArtifact
) -> tuple[BarResiduals, ...]:
    """Integer residual codes taking each decoded primitive value to its source (FR-11).

    ``decoded[i]`` must sit at position ``i`` in the time bucket of ``fields[i]``. Typed
    states carry no residual and must decode as the same state.
    """
    precision, rules = _residual_contract(artifact)
    minutes = require_bound(
        artifact.config.framing.time_bucket_minutes, "framing.time_bucket_minutes"
    )
    if minutes <= 0:
        raise UnsupportedSetting("framing.time_bucket_minutes must be positive")
    if len(fields) != len(decoded) or any(
        bar.position != index or bar.time_bucket != row.primitive.context.session_minute // minutes
        for index, (row, bar) in enumerate(zip(fields, decoded, strict=True))
    ):
        raise SchemaMismatch("decoded bars must align with fields by position and time bucket")
    out = []
    for bar, decoded_bar in zip(fields, decoded, strict=True):
        got = {item.field_id: item for item in decoded_bar.values}
        codes = []
        for field_id, source in bar.primitive.items():
            item = got.get(field_id)
            if (
                item is None
                or field_id not in rules
                or item.state is not source.state
                or (item.representative is None) != (source.value is None)
            ):
                raise SchemaMismatch(f"{field_id.value}: decoded value does not match its source")
            if source.value is not None and item.representative is not None:
                rule = rules[field_id]
                code = _steps(source.value, precision, rule) - _steps(
                    item.representative, precision, rule
                )
                codes.append((field_id, code))
        out.append(BarResiduals(bar.primitive.context.bar_start, tuple(codes)))
    return tuple(out)


def _exact(
    item: DecodedValue,
    codes: dict[FieldId, int],
    precision: Decimal,
    rules: dict[FieldId, RoundingRule],
) -> DecodedValue:
    if item.field_id not in codes or item.representative is None:
        return item
    steps = _in_range(
        _steps(item.representative, precision, rules[item.field_id]) + codes[item.field_id]
    )
    exact = float(steps * precision)
    return dataclasses.replace(item, representative=exact, lower=exact, upper=exact, error=None)


def apply_residuals(
    decoded: Sequence[DecodedBar],
    residuals: Sequence[BarResiduals],
    artifact: MstArtifact,
    *,
    spans: Sequence[BarSpan],
) -> tuple[DecodedBar, ...]:
    """Replace each decoded primitive value by its exact residual-precision value (FR-11).

    Before applying anything, bar ``i`` must have position ``i``, the tier of ``spans[i]`` and a
    residual for ``spans[i].bar_start``. Every decoded primitive with a number needs exactly
    one residual; other values are unchanged. The exact value is a point, so its bounds collapse
    to it and its source error is unknown.
    """
    precision, rules = _residual_contract(artifact)
    if not len(decoded) == len(residuals) == len(spans) or any(
        bar.position != index or bar.tier != span.tier or row.bar_start != span.bar_start
        for index, (bar, row, span) in enumerate(zip(decoded, residuals, spans, strict=True))
    ):
        raise SchemaMismatch(
            "decoded bars, residuals and spans must align by position, tier and bar_start"
        )
    out = []
    for bar, bar_residuals in zip(decoded, residuals, strict=True):
        numeric = sorted(
            item.field_id
            for item in bar.values
            if item.field_id in rules and item.representative is not None
        )
        if sorted(field_id for field_id, _ in bar_residuals.residuals) != numeric:
            raise SchemaMismatch("residuals must cover each decoded primitive value exactly once")
        codes = dict(bar_residuals.residuals)
        values = tuple(_exact(item, codes, precision, rules) for item in bar.values)
        out.append(dataclasses.replace(bar, values=values))
    return tuple(out)
