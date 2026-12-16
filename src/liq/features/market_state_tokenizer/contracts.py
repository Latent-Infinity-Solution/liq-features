"""Shared typed contract for the public market-state codec.

Only declarations live here: settings with an explicit UNBOUND sentinel, records exchanged
between codec modules, the reserved token layout and entry-point signatures. Every
entry-point stub raises :class:`CodecUnavailable`; implementing modules define functions
with the identical name and signature.

Conventions binding on every implementation:

* All datetimes are timezone-aware UTC. A record is keyed by canonical symbol and UTC bar
  start, with an explicit bar end and availability time.
* One market-state record is exactly one observed five-minute regular-session bar. Missing
  source bars are exclusions upstream, never fabricated records; there is no cross-bar merge.
* No token, bin edge or decode output carries an absolute price level. Carried state is in
  the units of the bars that produced it: input units for observed bars, the arbitrary
  relative anchor for reconstructed bars; it never enters a token, bin edge, artifact payload
  or decode output.
* Numeric values are canonicalized to the field's ``comparison_precision`` under its
  ``rounding_rule`` before bin assignment; two values are equal iff their canonical forms are.
* Typed states never pass through numeric escapes, and a typed state never supplies a
  missing market observation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from typing import Final

from .errors import CodecUnavailable, ConfigMismatch, SchemaMismatch, UnboundSetting

CONTRACT_VERSION: Final = "mst-codec-contract/7"
STATE_SCHEMA_VERSION: Final = "mst-carried-state/1"


# --- UNBOUND sentinel -------------------------------------------------------------------


class Unbound(Enum):
    """Marks a research or engineering choice that has not been bound."""

    UNBOUND = "UNBOUND"


UNBOUND: Final = Unbound.UNBOUND

type Bindable[T] = T | Unbound


def require_bound[T](value: Bindable[T], setting: str) -> T:
    """Return a bound value or raise :class:`UnboundSetting` naming ``setting``."""
    if isinstance(value, Unbound):
        raise UnboundSetting((setting,))
    return value


def unbound_settings(value: object, path: str) -> tuple[str, ...]:
    """Return dotted paths of every UNBOUND leaf under ``value``.

    Field specs inside tuples are labelled by field id so errors name the field and property.
    """
    if isinstance(value, Unbound):
        return (path,)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        found: list[str] = []
        for item in dataclasses.fields(value):
            found.extend(unbound_settings(getattr(value, item.name), f"{path}.{item.name}"))
        return tuple(found)
    if isinstance(value, tuple):
        found = []
        for index, item in enumerate(value):
            label = item.field_id.value if isinstance(item, FieldSpec) else str(index)
            found.extend(unbound_settings(item, f"{path}[{label}]"))
        return tuple(found)
    return ()


# --- Enumerations -----------------------------------------------------------------------


class Purpose(StrEnum):
    """Declared use of a configuration; the codec never upgrades it."""

    DEV_SMOKE_ONLY = "DEV_SMOKE_ONLY"
    CITABLE = "CITABLE"


class FieldId(StrEnum):
    """Every registered field (FR-2). Primitive members come first."""

    INTRADAY_GAP = "intraday_gap"
    OVERNIGHT_GAP = "overnight_gap"
    BODY = "body"
    UPPER_WICK = "upper_wick"
    LOWER_WICK = "lower_wick"
    VOLUME = "volume"
    BAR_VWAP_OFFSET = "bar_vwap_offset"
    RELATIVE_SPREAD = "relative_spread"
    TOP_OF_BOOK_IMBALANCE = "top_of_book_imbalance"
    MID_CHANGE = "mid_change"
    VOLATILITY_LEVEL = "volatility_level"
    VOLATILITY_STATE = "volatility_state"
    TREND_DIRECTION = "trend_direction"
    TREND_STRENGTH = "trend_strength"
    MOMENTUM = "momentum"
    RANGE_POSITION = "range_position"
    VOLUME_WEIGHTED_ANCHOR = "volume_weighted_anchor"
    HIGHER_TIMEFRAME_CONTEXT = "higher_timeframe_context"
    REGIME = "regime"


class FieldCategory(StrEnum):
    """FR-2 categories; MICROSTRUCTURE joins the primitive record under REF-QUOTE-1."""

    PRIMITIVE = "primitive"
    MICROSTRUCTURE = "microstructure"
    VOLATILITY_LEVEL = "volatility_level"
    VOLATILITY_STATE = "volatility_state"
    TREND_DIRECTION = "trend_direction"
    TREND_STRENGTH = "trend_strength"
    MOMENTUM = "momentum"
    RANGE_POSITION = "range_position"
    VOLUME_WEIGHTED_ANCHOR = "volume_weighted_anchor"
    HIGHER_TIMEFRAME_CONTEXT = "higher_timeframe_context"
    REGIME = "regime"


class SchemaMembership(StrEnum):
    PRIMITIVE = "primitive"
    CONDITIONING = "conditioning"


class InputSeries(StrEnum):
    OPEN = "open"
    HIGH = "high"
    LOW = "low"
    CLOSE = "close"
    VOLUME = "volume"
    BAR_VWAP = "bar_vwap"
    BID = "bid"
    ASK = "ask"
    BID_SIZE = "bid_size"
    ASK_SIZE = "ask_size"
    DAILY_CLOSE = "daily_close"


class DataPrerequisite(StrEnum):
    CONSOLIDATED_VOLUME = "consolidated_volume"
    BAR_VWAP_OR_NOTIONAL = "bar_vwap_or_notional"
    QUOTES = "quotes"
    COMPLETED_SESSION_CLOSES = "completed_session_closes"
    REGIME_SOURCE = "regime_source"


class Normalizer(StrEnum):
    NONE = "none"
    INTRADAY_SCALE = "intraday_scale"
    OVERNIGHT_SCALE = "overnight_scale"
    MID_SCALE = "mid_scale"
    SLOT_VOLUME_BASELINE = "slot_volume_baseline"
    ATR = "atr"


class Representation(StrEnum):
    LEVEL = "level"
    DELTA = "delta"


class PresencePredicate(StrEnum):
    """When a field occupies a slot in a bar; the two gap predicates are mutually exclusive."""

    EVERY_BAR = "every_bar"
    NON_SESSION_FIRST = "non_session_first"
    SESSION_FIRST_ONLY = "session_first_only"


class AtomState(StrEnum):
    """FR-4 typed states. Only VALUE carries a number."""

    VALUE = "value"
    MISSING = "missing"  # optional source observation absent
    NO_TRADE = "no_trade"  # observed zero volume
    WARM_UP = "warm_up"  # indicator window not yet filled
    UNINITIALIZED = "uninitialized"  # carried scale/baseline has no causal initialization yet
    UNDEFINED = "undefined"  # raw-input zero with undefined transform (zero denominator)
    INVALID = "invalid"  # e.g. crossed quote
    UNAVAILABLE = "unavailable"  # no admitted source for this field/category


class AtomKind(StrEnum):
    ORDINARY = "ordinary"
    POINT_MASS = "point_mass"
    STATE = "state"
    ESCAPE = "escape"


class RoundingRule(StrEnum):
    """Values equal the :mod:`decimal` rounding constants."""

    HALF_EVEN = "ROUND_HALF_EVEN"
    HALF_UP = "ROUND_HALF_UP"
    DOWN = "ROUND_DOWN"
    FLOOR = "ROUND_FLOOR"
    CEILING = "ROUND_CEILING"


class EdgeInclusivity(StrEnum):
    """Bin-edge tie convention: ``[lower, upper)`` or ``(lower, upper]``."""

    LEFT_CLOSED = "left_closed"
    RIGHT_CLOSED = "right_closed"


class NumericDtype(StrEnum):
    FLOAT64 = "float64"
    FLOAT32 = "float32"


class RegimeSource(StrEnum):
    NONE = "none"
    RULE_BASED = "rule_based"
    FILTERED_HMM = "filtered_hmm"


class RegimePlacement(StrEnum):
    IN_STATE = "in_state"
    CONTROL_TOKEN = "control_token"


class MergeObjective(StrEnum):
    FREQUENCY_MERGE = "frequency_merge"
    CORPUS_LIKELIHOOD_PRUNING = "corpus_likelihood_pruning"


class ExhaustionPolicy(StrEnum):
    REPORT_ACHIEVED_SIZE = "report_achieved_size"
    REFUSE = "refuse"


class SegmentationRule(StrEnum):
    RANK_ORDERED_MERGE_REPLAY = "rank_ordered_merge_replay"
    LONGEST_MATCH = "longest_match"


class DecodeRule(StrEnum):
    """REFERENCE_UNIFORM: uniform within ordinary bins, exact point masses (FR-11)."""

    REFERENCE_UNIFORM = "reference_uniform"
    POINT_REPRESENTATIVE = "point_representative"


class Tier(IntEnum):
    """Per-bar tier: WHOLE_STATE if one learned token covers every slot, PARTIAL_STATE if any
    multi-atom piece is used, otherwise ATOM."""

    WHOLE_STATE = 1
    PARTIAL_STATE = 2
    ATOM = 3


class GrammarStatus(StrEnum):
    VALID = "valid"
    INCOMPLETE_PREFIX = "incomplete_prefix"
    INVALID = "invalid"


class GrammarUnit(StrEnum):
    BAR = "bar"
    SEQUENCE = "sequence"


class CalendarKind(StrEnum):
    REGULAR_SESSION = "regular_session"
    TWENTY_FOUR_FIVE = "24x5"
    TWENTY_FOUR_SEVEN = "24x7"


class PriceBasis(StrEnum):
    SPLIT_ADJUSTED_PRICE_RETURN = "split_adjusted_price_return"  # RI-16 reference basis
    PROVIDER_ADJUSTED_AS_STORED = "provider_adjusted_as_stored"
    UNVERIFIED_RAW = "unverified_raw"  # DEV_SMOKE_ONLY with explicit basis uncertainty
    RELATIVE_ANCHOR = "relative_anchor"  # reconstructed path with an arbitrary anchor
    AS_TRADED = "as_traded"  # historical transaction prices without corporate-action adjustments


class HaltTransition(StrEnum):
    HALT = "halt"
    RESUME = "resume"


class StateComponent(StrEnum):
    """FR-23 carried-state components. Inversion reads them only through :class:`BarPriors`."""

    PREVIOUS_CLOSE = "previous_close"
    PREVIOUS_SESSION_CLOSE = "previous_session_close"
    INTRADAY_SCALE = "intraday_scale"
    OVERNIGHT_SCALE = "overnight_scale"
    MID_SCALE = "mid_scale"
    SLOT_VOLUME_BASELINE = "slot_volume_baseline"
    EMA = "ema"
    ATR = "atr"
    RSI = "rsi"
    ADX = "adx"
    BOLLINGER = "bollinger"
    SESSION_VWAP = "session_vwap"
    PRIOR_SESSION_ATR_MEAN = "prior_session_atr_mean"
    DAILY_CLOSES = "daily_closes"
    REGIME_FILTER = "regime_filter"


class ExclusionReason(StrEnum):
    MISSING_REQUIRED_INPUT = "missing_required_input"
    INCOHERENT_OHLC = "incoherent_ohlc"


# --- Reserved token layout (FR-6) ---------------------------------------------------------


class SpecialToken(IntEnum):
    """Fixed IDs, identical across artifacts; never learned, merged or split.

    Numeric escape syntax: ``ESC [ESC_NEG] digit+ ESC_END`` where digits are
    ``ESCAPE_DIGIT_BASE + d`` (base 10, most significant first) and the value is the integer
    times the field's ``escape_precision``. The escaped field is the next uncovered slot.
    """

    PAD = 0
    SEQ_START = 1
    SEQ_END = 2
    ESC = 3
    ESC_END = 4
    ESC_NEG = 5
    END_OF_BAR = 6
    SESSION_OPEN = 7
    SESSION_CLOSE = 8
    EARLY_CLOSE = 9
    HALT = 10
    RESUME = 11
    REGIME_CHANGE = 12
    OVERNIGHT_GAP_RETIRED = 13  # retained, never emitted
    SYMBOL_IDENTITY = 14  # optional; off in references (RI-12)
    ASSET_US_EQUITY = 15
    TIMEFRAME_5M = 16
    # 17..31 reserved for further asset classes, resolutions and event tokens.


ESCAPE_DIGIT_BASE: Final = 32  # ten digit tokens, 32..41
DAY_OF_WEEK_BASE: Final = 48  # Monday=0 .. Sunday=6 from session_date.weekday()
TIME_OF_DAY_BASE: Final = 64  # + session_minute // time_bucket_minutes
TIME_OF_DAY_CAPACITY: Final = 288  # 24h of five-minute buckets
RESERVED_TOKEN_COUNT: Final = 512  # first atom token ID; K counts this whole range


# --- Settings -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScaleSettings:
    """One causal return-scale estimator (RI-23). Names are implementation-registered."""

    estimator: Bindable[str]
    lookback: Bindable[int]
    initialization: Bindable[str]
    session_boundary_rule: Bindable[str]  # template: *_scale_reset / *_scale_persistence
    zero_handling: Bindable[str]


@dataclass(frozen=True, slots=True)
class VolumeBaselineSettings:
    """Prior-session same-slot median baseline (RI-24)."""

    sessions: Bindable[int]
    min_eligible_slots: Bindable[int]
    early_close_rule: Bindable[str]


@dataclass(frozen=True, slots=True)
class AtomSettings:
    """Per-field atomization choices (FR-1/FR-4, RI-25); names follow the intent template.

    ``min_bin_width`` is the narrowest ordinary bin a fit keeps, in the field's own normalized
    units; the default 0 keeps the quantile edges as they are.
    """

    comparison_precision: Bindable[Decimal]
    rounding_rule: Bindable[RoundingRule]
    tie_equality: Bindable[EdgeInclusivity]
    point_mass_share_threshold: Bindable[Decimal]
    tail_quantile: Bindable[Decimal]
    atom_budget_ordinary: Bindable[int]
    atom_budget_point_mass: Bindable[int]
    atom_budget_typed_state: Bindable[int]
    escape_precision: Bindable[Decimal]
    min_bin_width: Bindable[Decimal] = Decimal(0)


@dataclass(frozen=True, slots=True)
class ScalingTerm:
    """One factor of a field's dimensional declaration (FR-1/FR-20).

    Terms sharing a ``log_group`` form one logarithm argument whose net exponents must be
    zero; terms with ``log_group=None`` multiply the output, whose net exponents must be zero.
    """

    term: str
    price_exponent: int
    volume_exponent: int
    log_group: int | None


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Declarative FR-1 field registry entry. Empty strings count as missing properties."""

    field_id: FieldId
    category: FieldCategory
    membership: SchemaMembership
    inputs: tuple[InputSeries, ...]
    prerequisites: frozenset[DataPrerequisite]
    formula: str
    units: str
    scaling: tuple[ScalingTerm, ...]
    normalizer: Normalizer
    information_cutoff: str
    information_horizon: str
    representation: Representation
    representation_rationale: str
    lookback: str
    parameters: tuple[tuple[str, Decimal], ...]  # fixed standard indicator values (FR-2)
    presence: PresencePredicate
    typed_states: frozenset[AtomState]  # non-VALUE states this field may emit
    zero_denominator_state: AtomState | None
    warm_up: str
    inverse: str | None  # primitive inverse transformation (FR-23); None for conditioning
    reproduced_from: tuple[FieldId, ...]  # primitives sufficient to recompute (FR-23)
    carried_state: tuple[StateComponent, ...]
    atom: AtomSettings


@dataclass(frozen=True, slots=True)
class FieldAtomSettings:
    """Template ``settings.field_atom`` plus the active registry.

    ``fields`` holds the enabled field specs in slot order; ``disabled_categories`` records
    explicitly disabled or unavailable categories. ``mid_scale`` is None unless quotes are
    admitted.

    ``volatility_state_min_prior_bars`` selects how the previous session's mean ATR, the
    ``volatility_state`` denominator, counts. The default 0 counts it only with contiguous bar
    coverage from that session's first to its last bar; n >= 1 counts the mean of its VALUE ATR
    bars once it has at least n of them, whatever the gaps.

    ``cross_gap_differences`` selects whether a one-bar difference spans a missing bar. The
    default ``"span"`` takes it against the previous observed bar of the session wherever that
    bar ended. ``"skip"`` takes none across a missing bar: when the session's previous observed
    bar did not end at this bar's start, the intraday gap is UNAVAILABLE, sigma_in appends no
    return, the ATR true range is H - L, and RSI and ADX take no step. ``"skip_primitives"``
    applies only the intraday-gap and sigma_in part and lets ATR, RSI and ADX span.
    """

    dtype: Bindable[NumericDtype]
    intraday_scale: ScaleSettings
    overnight_scale: ScaleSettings
    mid_scale: ScaleSettings | None
    volume_baseline: VolumeBaselineSettings
    causal_state_initialization: Bindable[str]
    regime_source: Bindable[RegimeSource]
    regime_placement: Bindable[RegimePlacement]
    disabled_categories: Bindable[frozenset[FieldCategory]]
    fields: Bindable[tuple[FieldSpec, ...]]
    volatility_state_min_prior_bars: Bindable[int] = 0
    cross_gap_differences: Bindable[str] = "span"


@dataclass(frozen=True, slots=True)
class VocabularySettings:
    """Template ``settings.vocabulary`` plus the FR-8 adjacency rule."""

    k: Bindable[int]
    frequency_objective: Bindable[MergeObjective]
    merge_tie_rule: Bindable[str]
    merge_budget: Bindable[int]
    candidate_exhaustion_policy: Bindable[ExhaustionPolicy]
    adjacency_rule: Bindable[str]


@dataclass(frozen=True, slots=True)
class FramingSettings:
    """FR-6/FR-10 framing; time buckets are RI-31, symbol identity is RI-12."""

    time_bucket_minutes: Bindable[int]
    emit_symbol_identity: Bindable[bool]
    segmentation_rule: Bindable[SegmentationRule]


@dataclass(frozen=True, slots=True)
class DecodeSettings:
    """FR-11 decode rule; ``residual_precision`` is None when the residual layer is off.

    Residual codes quantize at ``decode.residual_precision`` under each field's bound
    ``atom.rounding_rule``. ``residual_precision`` is a bound power of ten iff
    ``residual_layer`` is True.
    """

    decode_rule: Bindable[DecodeRule]
    residual_layer: Bindable[bool]
    residual_precision: Bindable[Decimal] | None


@dataclass(frozen=True, slots=True)
class StateSettings:
    """FR-12/FR-23 carry rules; ``resample_cap`` is RI-38."""

    session_carry: Bindable[frozenset[StateComponent]]
    resample_cap: Bindable[int]


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    max_wall_seconds: Bindable[int]
    max_memory_bytes: Bindable[int]
    max_rows_inspected: Bindable[int]
    max_fit_candidates: Bindable[int]


@dataclass(frozen=True, slots=True)
class CalendarProfile:
    """FR-21 calendar declaration. ``metadata_only`` profiles cannot be encoded yet.

    ``max_session_minute`` bounds the session-minute domain: the largest ``session_minute`` a
    bar can have, which is the longest session on ``session_clock_id`` minus ``bar_minutes``.
    The domain is every int from 0 to it. None declares no domain, and anything that needs the
    domain refuses it (UnsupportedSetting).
    """

    profile_id: str
    kind: CalendarKind
    exchange_timezone: str
    bar_minutes: int
    session_clock_id: str
    unavailable_prerequisites: frozenset[DataPrerequisite]
    metadata_only: bool
    max_session_minute: int | None

    def __post_init__(self) -> None:
        bound = self.max_session_minute
        if bound is not None and (type(bound) is not int or bound < 0):  # bool is not a bound
            raise SchemaMismatch("max_session_minute must be None or a non-negative int")


@dataclass(frozen=True, slots=True)
class MstConfig:
    """Complete codec configuration. No field has a default."""

    purpose: Bindable[Purpose]
    reference_id: Bindable[str]
    calendar: Bindable[CalendarProfile]
    field_atom: FieldAtomSettings
    vocabulary: VocabularySettings
    framing: FramingSettings
    decode: DecodeSettings
    state: StateSettings
    resource_limits: ResourceLimits


@dataclass(frozen=True, slots=True)
class ExternalReceipts:
    """Template ``settings.external_receipts``; held outside the hashed configuration."""

    bound_config_sha256: Bindable[str]
    independent_decision_sha256: Bindable[str]
    source_receipt_sha256: Bindable[str]
    guard_receipt_sha256: Bindable[str]
    source_availability_receipt_sha256: Bindable[str]
    prior_exposure_receipt_sha256: Bindable[str]


@dataclass(frozen=True, slots=True)
class ConfigBinding:
    config: MstConfig
    receipts: ExternalReceipts


def unbound_config() -> MstConfig:
    """Return a configuration whose every choice is UNBOUND."""
    u = UNBOUND
    return MstConfig(
        purpose=u,
        reference_id=u,
        calendar=u,
        field_atom=FieldAtomSettings(
            dtype=u,
            intraday_scale=ScaleSettings(u, u, u, u, u),
            overnight_scale=ScaleSettings(u, u, u, u, u),
            mid_scale=ScaleSettings(u, u, u, u, u),
            volume_baseline=VolumeBaselineSettings(u, u, u),
            causal_state_initialization=u,
            regime_source=u,
            regime_placement=u,
            disabled_categories=u,
            fields=u,
        ),
        vocabulary=VocabularySettings(u, u, u, u, u, u),
        framing=FramingSettings(u, u, u),
        decode=DecodeSettings(u, u, u),
        state=StateSettings(u, u),
        resource_limits=ResourceLimits(u, u, u, u),
    )


def unbound_receipts() -> ExternalReceipts:
    u = UNBOUND
    return ExternalReceipts(u, u, u, u, u, u)


# --- Canonical identity -------------------------------------------------------------------


def _is_utc(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() == timedelta(0)


def _canonical(value: object) -> object:
    if isinstance(value, Unbound):
        return {"$unbound": True}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return {"$decimal": str(value)}
    if isinstance(value, datetime):
        if not _is_utc(value):
            raise SchemaMismatch("datetime must be timezone-aware UTC")
        return {"$datetime": value.isoformat()}
    if isinstance(value, date):
        return {"$date": value.isoformat()}
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, frozenset):
        items = [_canonical(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, tuple):
        return [_canonical(item) for item in value]
    raise TypeError(f"not canonicalizable: {type(value).__name__}")


def canonical_json(value: object) -> bytes:
    """Deterministic JSON bytes for contract values (frozensets sorted, UNBOUND tagged)."""
    return json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def config_sha256(config: MstConfig) -> str:
    return hashlib.sha256(canonical_json(config)).hexdigest()


def section_sha256(config: MstConfig, section: str) -> str:
    """Hash one section or dotted sub-setting (e.g. ``"state.session_carry"``), so a consumer
    can pin only the settings it depends on."""
    value: object = config
    for name in section.split("."):
        value = getattr(value, name)
    return hashlib.sha256(canonical_json(value)).hexdigest()


def require_settings(binding: ConfigBinding, *sections: str) -> None:
    """Refuse before any computation unless receipts, identity and sections are bound.

    ``resource_limits`` is always required. Raises :class:`UnboundSetting` or
    :class:`ConfigMismatch`.
    """
    missing = unbound_settings(binding.receipts, "external_receipts")
    if missing:
        raise UnboundSetting(missing)
    if binding.receipts.bound_config_sha256 != config_sha256(binding.config):
        raise ConfigMismatch("bound_config_sha256 does not match the configuration")
    for section in (*sections, "resource_limits"):
        missing = unbound_settings(getattr(binding.config, section), section)
        if missing:
            raise UnboundSetting(missing)


# --- Observed input -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BarContext:
    """Identity and session clock of one observed five-minute bar.

    ``early_close`` is a session-level flag from the liq-data session clock, True on every bar
    of a known early-close session. The marker is emitted only on that session's observed
    ``session_last`` bar, and the flag is never inferred from absent rows.

    ``previous_session_date`` is the session clock's session immediately before
    ``session_date``, whether or not it had bars, so a session with no bars is detectable. The
    contract checks only these two dates' types and order; whoever builds a context checks
    ``session_minute``, minute 0 iff session-first, and ``previous_session_date`` against the
    liq-data session clock.
    """

    symbol: str
    calendar_id: str
    bar_start: datetime
    bar_end: datetime
    available_at: datetime
    session_date: date
    previous_session_date: date  # the clock's session immediately before session_date
    session_minute: int  # minutes from this session's open on the liq-data session clock to bar_start; the session-first bar is at 0
    session_first: bool
    session_last: bool
    early_close: bool

    def __post_init__(self) -> None:
        if not all(map(_is_utc, (self.bar_start, self.bar_end, self.available_at))):
            raise SchemaMismatch("bar timestamps must be timezone-aware UTC")
        if not self.bar_start < self.bar_end <= self.available_at:
            raise SchemaMismatch("require bar_start < bar_end <= available_at")
        if type(self.session_date) is not date or type(self.previous_session_date) is not date:
            raise SchemaMismatch("session dates must be dates, not datetimes")
        if not self.previous_session_date < self.session_date:
            raise SchemaMismatch("previous_session_date must precede session_date")
        if type(self.session_minute) is not int:  # bool, float or an int subclass: bad keys
            raise SchemaMismatch("session_minute must be an int")
        if self.session_minute < 0:
            raise SchemaMismatch("session_minute must be non-negative")
        if self.session_first and self.session_minute != 0:
            raise SchemaMismatch(
                "a session-first bar must start at the session origin (session_minute 0)"
            )


@dataclass(frozen=True, slots=True)
class ObservedBar:
    """An admitted canonical bar, or a reconstructed bar on a RELATIVE_ANCHOR path.

    ``source_precision`` is None exactly on the RELATIVE_ANCHOR path and positive otherwise.
    """

    context: BarContext
    open: float
    high: float
    low: float
    close: float
    volume: float
    bar_vwap: float | None  # actual source VWAP only; never a typical-price proxy
    halt_transition: HaltTransition | None
    price_basis: PriceBasis
    source_precision: Decimal | None
    source_id: str

    def __post_init__(self) -> None:
        if (self.source_precision is None) != (self.price_basis is PriceBasis.RELATIVE_ANCHOR):
            raise SchemaMismatch("source_precision is None exactly on the RELATIVE_ANCHOR path")
        if self.source_precision is not None and not (
            self.source_precision.is_finite() and self.source_precision > 0
        ):
            raise SchemaMismatch("source_precision must be finite and positive")


@dataclass(frozen=True, slots=True)
class DailyContextObservation:
    """Completed-session close eligibility for higher-timeframe context (FR-29)."""

    symbol: str
    session_date: date
    available_at: datetime
    close: float | None
    status: AtomState
    reason: str | None
    lineage_sha256: str


# --- Field values and carried state -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldValue:
    """A finite number iff ``state`` is VALUE; otherwise a typed state with no number."""

    state: AtomState
    value: float | None

    def __post_init__(self) -> None:
        if (self.state is AtomState.VALUE) != (self.value is not None):
            raise SchemaMismatch("value must be present exactly when state is VALUE")
        if self.value is not None and not math.isfinite(self.value):
            raise SchemaMismatch("field value must be finite")


@dataclass(frozen=True, slots=True)
class PrimitiveRecord:
    """FR-2 scale-free primitive record. ``None`` means the field is out of scope or disabled.

    Exactly one gap is present: ``overnight_gap`` on session-first bars, ``intraday_gap``
    otherwise.
    """

    context: BarContext
    intraday_gap: FieldValue | None
    overnight_gap: FieldValue | None
    body: FieldValue
    upper_wick: FieldValue
    lower_wick: FieldValue
    volume: FieldValue
    bar_vwap_offset: FieldValue | None
    relative_spread: FieldValue | None
    top_of_book_imbalance: FieldValue | None
    mid_change: FieldValue | None
    halt_transition: HaltTransition | None

    def __post_init__(self) -> None:
        first = self.context.session_first
        if (self.overnight_gap is not None) != first or (self.intraday_gap is not None) == first:
            raise SchemaMismatch("gap presence must match the session-first predicate")

    def items(self) -> tuple[tuple[FieldId, FieldValue], ...]:
        """Present primitives in FieldId declaration order."""
        pairs = (
            (FieldId.INTRADAY_GAP, self.intraday_gap),
            (FieldId.OVERNIGHT_GAP, self.overnight_gap),
            (FieldId.BODY, self.body),
            (FieldId.UPPER_WICK, self.upper_wick),
            (FieldId.LOWER_WICK, self.lower_wick),
            (FieldId.VOLUME, self.volume),
            (FieldId.BAR_VWAP_OFFSET, self.bar_vwap_offset),
            (FieldId.RELATIVE_SPREAD, self.relative_spread),
            (FieldId.TOP_OF_BOOK_IMBALANCE, self.top_of_book_imbalance),
            (FieldId.MID_CHANGE, self.mid_change),
        )
        return tuple((field_id, value) for field_id, value in pairs if value is not None)


@dataclass(frozen=True, slots=True)
class BarFields:
    primitive: PrimitiveRecord
    conditioning: tuple[tuple[FieldId, FieldValue], ...]  # enabled fields, slot order
    regime_change: bool  # emitted as a control only under CONTROL_TOKEN placement


@dataclass(frozen=True, slots=True)
class Exclusion:
    symbol: str
    bar_start: datetime
    reason: ExclusionReason
    detail: str


@dataclass(frozen=True, slots=True)
class StateEntry:
    """One carried-state item. Values are in the units of the bars that produced them (see the
    module docstring). ``eligible_count`` is component-specific; for REGIME_FILTER it is the
    provisional reachable-state count until integrated carried-state wiring binds it.

    ``key`` distinguishes sub-entries (for example a time-of-day slot) and is "" otherwise.
    ``status`` is VALUE, WARM_UP, UNINITIALIZED or UNAVAILABLE; unavailable history is never
    a numeric seed.
    """

    component: StateComponent
    key: str
    status: AtomState
    values: tuple[float, ...]
    eligible_count: int


@dataclass(frozen=True, slots=True)
class CarriedState:
    """Per-symbol causal state after the last incorporated bar (FR-23).

    The three digests bind every configuration input that shapes the entries. Implementations
    refuse any entry outside the documented layout and value domain; consistency between
    entries holds only for state that ``compute_fields`` wrote and is not re-checked.
    """

    schema_version: str
    symbol: str
    field_atom_sha256: str  # section_sha256(config, "field_atom")
    calendar_sha256: str  # section_sha256(config, "calendar")
    session_carry_sha256: str  # section_sha256(config, "state.session_carry")
    through: datetime | None  # bar_end of the last incorporated bar
    entries: tuple[StateEntry, ...]


@dataclass(frozen=True, slots=True)
class FieldComputation:
    fields: tuple[BarFields, ...]
    state: CarriedState
    exclusions: tuple[Exclusion, ...]


@dataclass(frozen=True, slots=True)
class BarPriors:
    """Causal values known before a bar, needed to invert its primitives (FR-23)."""

    previous_close: FieldValue
    previous_session_close: FieldValue
    intraday_scale: FieldValue
    overnight_scale: FieldValue
    volume_baseline: FieldValue


# --- Atoms --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OrdinaryBin:
    index: int
    lower: float
    upper: float
    representative: float

    def __post_init__(self) -> None:
        if not self.lower <= self.representative <= self.upper or self.lower >= self.upper:
            raise SchemaMismatch("ordinary bin needs positive width and an inner representative")


@dataclass(frozen=True, slots=True)
class PointMassAtom:
    index: int
    value: float


@dataclass(frozen=True, slots=True)
class StateAtom:
    index: int
    state: AtomState

    def __post_init__(self) -> None:
        if self.state is AtomState.VALUE:
            raise SchemaMismatch("a state atom cannot be VALUE")


type AlphabetEntry = OrdinaryBin | PointMassAtom | StateAtom


@dataclass(frozen=True, slots=True)
class FieldAlphabet:
    """Fit-only atom alphabet for one field. ``entries[i].index == i``.

    Values outside the outermost ordinary edges take the escape path; with no ordinary bin
    the field has no continuous/tail support.
    """

    field_id: FieldId
    entries: tuple[AlphabetEntry, ...]
    fit_escape_counts: tuple[int, int]  # (below, above) in the fit window
    empty_bins: tuple[int, ...]
    candidate_exhausted: bool


@dataclass(frozen=True, slots=True)
class Atom:
    field_id: FieldId
    index: int


@dataclass(frozen=True, slots=True)
class EscapedValue:
    """A value beyond the ordinary bins: ``code * escape_precision``.

    code = round(c / escape_precision) to an integer under the field's ``rounding_rule``, where
    c is the value canonicalized to ``comparison_precision``; escape_precision is a power of
    ten; |c − code·p| < p under every rule (≤ p/2 under HALF_*); decode bounds are stated for c.
    """

    field_id: FieldId
    code: int


@dataclass(frozen=True, slots=True)
class BarAtoms:
    context: BarContext
    halt_transition: HaltTransition | None
    regime_change: bool
    slots: tuple[Atom | EscapedValue, ...]  # present fields, slot order


# --- Vocabulary ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VocabularyEntry:
    """Atoms are ATOM-tier entries with one constituent; learned entries never span bars."""

    token_id: int
    atoms: tuple[Atom, ...]
    tier: Tier
    fit_count: int
    rank: int
    score: float | None


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """``achieved_size`` counts RESERVED_TOKEN_COUNT + atoms + learned entries."""

    requested_k: int
    achieved_size: int
    exhausted: bool
    entries: tuple[VocabularyEntry, ...]  # sorted by token_id


# --- Grammar, encoding and decoding -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldRule:
    field_id: FieldId
    presence: PresencePredicate
    states: frozenset[AtomState]
    escapable: bool


@dataclass(frozen=True, slots=True)
class BarGrammar:
    """FR-22 bar grammar: field rules in slot order plus the FR-6 control schedule.

    ``BarGrammar.version`` is written only by ``build_grammar``.
    """

    version: str
    field_rules: tuple[FieldRule, ...]
    time_bucket_minutes: int
    emit_symbol_identity: bool
    regime_placement: RegimePlacement


@dataclass(frozen=True, slots=True)
class GrammarVerdict:
    status: GrammarStatus
    reason: str | None
    position: int | None  # offending token offset


@dataclass(frozen=True, slots=True)
class BarSpan:
    """Token offsets ``[start, end)`` covering the bar's controls, state and END_OF_BAR."""

    bar_start: datetime
    start: int
    end: int
    tier: Tier


@dataclass(frozen=True, slots=True)
class EncodedSequence:
    """One per-symbol/session sequence. ``symbol`` is metadata, not a token."""

    symbol: str
    session_date: date
    tokenizer_id: str
    token_ids: tuple[int, ...]
    bars: tuple[BarSpan, ...]


@dataclass(frozen=True, slots=True)
class DecodedValue:
    """Typed states decode as themselves with no number; ``error`` needs the source (M-5).

    ``error`` = |representative − source| in normalized units. It is None without ``source`` or
    for typed states, and a state disagreement refuses.
    """

    field_id: FieldId
    kind: AtomKind
    state: AtomState
    representative: float | None
    lower: float | None
    upper: float | None
    error: float | None


@dataclass(frozen=True, slots=True)
class DecodedBar:
    position: int  # ordinal within the decoded unit (one SEQUENCE or BAR)
    time_bucket: int
    controls: tuple[SpecialToken, ...]
    values: tuple[DecodedValue, ...]
    tier: Tier


# --- Artifact -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FitWindow:
    """UTC ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if not (_is_utc(self.start) and _is_utc(self.end)) or not self.start < self.end:
            raise SchemaMismatch("fit window needs UTC ends with start < end")


@dataclass(frozen=True, slots=True)
class FittedParameter:
    name: str
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ArtifactProvenance:
    """Recorded with the artifact but excluded from the deterministic payload hash."""

    repository_revisions: tuple[tuple[str, str], ...]
    dirty_source_sha256: tuple[tuple[str, str], ...]
    backend_versions: tuple[tuple[str, str], ...]
    exclusions_sha256: str
    split_guard_identity: str


@dataclass(frozen=True, slots=True)
class MstArtifact:
    """FR-14 self-describing artifact; the special-token table is :class:`SpecialToken`.

    ``MstArtifact.grammar`` must equal ``build_grammar`` output, otherwise
    ``ArtifactIncompatible``.
    """

    artifact_version: str
    tokenizer_id: str
    config: MstConfig
    corpus_manifest_sha256: str
    fit_window: FitWindow
    price_basis: PriceBasis
    alphabets: tuple[FieldAlphabet, ...]
    fitted_parameters: tuple[FittedParameter, ...]
    vocabulary: Vocabulary
    grammar: BarGrammar
    state_schema_version: str
    provenance: ArtifactProvenance


@dataclass(frozen=True, slots=True)
class ArtifactId:
    artifact_version: str
    payload_sha256: str


# --- Residuals, replay and rollout --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BarResiduals:
    """Exact value = quantize(representative, residual_precision) + code * residual_precision.

    Residual codes quantize at ``decode.residual_precision`` under each field's bound
    ``atom.rounding_rule``.
    """

    bar_start: datetime
    residuals: tuple[tuple[FieldId, int], ...]


@dataclass(frozen=True, slots=True)
class ReplayResult:
    computation: FieldComputation
    sequences: tuple[EncodedSequence, ...]


@dataclass(frozen=True, slots=True)
class RolloutStep:
    """FR-12 reference step; invalid samples are counted, never silently discarded. An exhausted resample cap raises ResampleCapExhausted; no step is returned."""

    token_ids: tuple[int, ...]
    bar: ObservedBar
    computation: FieldComputation
    invalid_samples: int
    resamples: int
    derived_disagreements: tuple[FieldId, ...]


# --- Filtered-HMM regime source (FR-5) ----------------------------------------------------
# Standalone: RegimeHmmSettings is not part of MstConfig, so configuration hashes are unchanged.


class EmissionFamily(StrEnum):
    """Regime emission families; univariate is DIAGONAL_GAUSSIAN with dimension 1."""

    DIAGONAL_GAUSSIAN = "diagonal_gaussian"


@dataclass(frozen=True, slots=True)
class RegimeHmmSettings:
    """Filtered-HMM settings. ``variance_floor`` is a refusal threshold, never a clamp."""

    n_states: Bindable[int]
    emission_family: Bindable[EmissionFamily]
    fit_max_iterations: Bindable[int]
    fit_tolerance: Bindable[float]
    variance_floor: Bindable[float]


def unbound_regime_hmm_settings() -> RegimeHmmSettings:
    """Return regime-HMM settings whose every choice is UNBOUND."""
    u = UNBOUND
    return RegimeHmmSettings(u, u, u, u, u)


@dataclass(frozen=True, slots=True)
class RegimeHmmParameters:
    """Frozen filtered-HMM parameters as finite linear probabilities.

    ``initial[i]`` is P(S_0 = i) before y_0; ``transition[i][j]`` is P(S_t = j | S_t-1 = i).
    Structural zeros are exactly 0.0. ``means``/``variances`` are ``n_states`` x ``dimension``.
    """

    family: EmissionFamily
    n_states: int
    dimension: int
    initial: tuple[float, ...]
    transition: tuple[tuple[float, ...], ...]
    means: tuple[tuple[float, ...], ...]
    variances: tuple[tuple[float, ...], ...]


def regime_hmm_parameters_sha256(parameters: RegimeHmmParameters) -> str:
    """Identity over every field: family, shapes, initial, transition and emissions."""
    return hashlib.sha256(canonical_json(parameters)).hexdigest()


@dataclass(frozen=True, slots=True)
class RegimeFilterState:
    """Carried filter state after the last incorporated row (FR-23).

    ``log_filtered`` is the exact natural-log filtered vector; -inf marks an unreachable state.
    """

    parameters_sha256: str
    log_filtered: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RegimeFilterResult:
    """``probabilities[t]`` is P(S_t | y_0..y_t); ``log_evidence[t]`` is log p(y_t | y_0..y_t-1)."""

    probabilities: tuple[tuple[float, ...], ...]
    log_evidence: tuple[float, ...]
    state: RegimeFilterState


@dataclass(frozen=True, slots=True)
class RegimeHmmFit:
    """Fit-only result. ``log_likelihood_trace[i]`` is the fit-window log-likelihood after i
    iterations, so it holds ``iterations + 1`` values."""

    parameters: RegimeHmmParameters
    iterations: int
    converged: bool
    log_likelihood_trace: tuple[float, ...]
    start_parameters_sha256: str
    settings_sha256: str


def _reachable_count(log_filtered: tuple[float, ...]) -> int:
    return sum(value != -math.inf for value in log_filtered)


def regime_filter_state_entry(state: RegimeFilterState) -> StateEntry:
    """Carry as ``StateEntry(component=REGIME_FILTER)``: key is the parameter SHA-256,
    eligible_count the number of reachable states, and values one pair per state in order,
    ``(1.0, log probability)`` if reachable and ``(0.0, 0.0)`` if unreachable (-inf), so every
    carried value is finite. Refuses NaN or +inf (SchemaMismatch)."""
    values: list[float] = []
    for value in state.log_filtered:
        if value == -math.inf:
            values.extend((0.0, 0.0))
        elif math.isfinite(value):
            values.extend((1.0, value))
        else:
            raise SchemaMismatch("regime-filter log probabilities must be finite or -inf")
    return StateEntry(
        component=StateComponent.REGIME_FILTER,
        key=state.parameters_sha256,
        status=AtomState.VALUE,
        values=tuple(values),
        eligible_count=_reachable_count(state.log_filtered),
    )


def regime_filter_state_from_entry(entry: StateEntry) -> RegimeFilterState:
    """Inverse of :func:`regime_filter_state_entry`; refuses any entry that it would not write
    (SchemaMismatch)."""
    pairs = zip(entry.values[0::2], entry.values[1::2], strict=False)
    state = RegimeFilterState(
        entry.key, tuple(value if flag == 1.0 else -math.inf for flag, value in pairs)
    )
    if regime_filter_state_entry(state) != entry:
        raise SchemaMismatch("not a regime-filter state entry")
    return state


# --- Entry-point stubs --------------------------------------------------------------------
# Each stub is the signature of record. Implementations refuse UNBOUND/mismatched settings via
# require_settings before any computation.


def reference_field_specs() -> tuple[FieldSpec, ...]:
    """Declare every FR-2 field with UNBOUND atom settings."""
    raise CodecUnavailable("reference_field_specs")


def validate_registry(config: MstConfig) -> None:
    """Reject missing/incompatible declarations naming field and property (FR-1/FR-20)."""
    del config
    raise CodecUnavailable("validate_registry")


def render_registry(fields: Sequence[FieldSpec]) -> str:
    """Render the human-readable field specification (DEL-2)."""
    del fields
    raise CodecUnavailable("render_registry")


def compute_fields(
    bars: Sequence[ObservedBar],
    binding: ConfigBinding,
    *,
    state: CarriedState | None,
    daily_context: Sequence[DailyContextObservation],
) -> FieldComputation:
    """Causally compute one symbol's fields and carried state (FR-2/FR-3/FR-20/FR-23).

    Refuses carried state whose identity digests differ from the binding (ConfigMismatch)."""
    del bars, binding, state, daily_context
    raise CodecUnavailable("compute_fields")


def next_priors(context: BarContext, state: CarriedState, binding: ConfigBinding) -> BarPriors:
    """Return the causal priors for the bar described by ``context``.

    Refuses carried state whose identity digests differ from the binding (ConfigMismatch)."""
    del context, state, binding
    raise CodecUnavailable("next_priors")


def fit_alphabets(
    fields: Sequence[BarFields], binding: ConfigBinding, *, fit_window: FitWindow
) -> tuple[FieldAlphabet, ...]:
    """Fit-only point masses, strict quantile edges and escape tails (FR-4)."""
    del fields, binding, fit_window
    raise CodecUnavailable("fit_alphabets")


def atomize(
    fields: Sequence[BarFields], alphabets: Sequence[FieldAlphabet], binding: ConfigBinding
) -> tuple[BarAtoms, ...]:
    """Map field values to atoms, typed-state atoms or escapes (FR-4)."""
    del fields, alphabets, binding
    raise CodecUnavailable("atomize")


def fit_vocabulary(
    bars: Sequence[BarAtoms],
    alphabets: Sequence[FieldAlphabet],
    binding: ConfigBinding,
    *,
    fit_window: FitWindow,
) -> Vocabulary:
    """Learn whole/partial-state entries within bars under budget K (FR-7/FR-8)."""
    del bars, alphabets, binding, fit_window
    raise CodecUnavailable("fit_vocabulary")


def build_grammar(alphabets: Sequence[FieldAlphabet], binding: ConfigBinding) -> BarGrammar:
    """Derive the bar grammar from the registry, alphabets and framing (FR-22).

    Refuses (UnsupportedSetting) a calendar with no ``max_session_minute``, and a time bucket
    for which ``max_session_minute // time_bucket_minutes`` reaches TIME_OF_DAY_CAPACITY."""
    del alphabets, binding
    raise CodecUnavailable("build_grammar")


def encode(bars: Sequence[BarAtoms], artifact: MstArtifact) -> tuple[EncodedSequence, ...]:
    """Frame and segment bars deterministically with spans and tiers (FR-6/FR-9/FR-10).

    Refuses bars whose calendar_id differs from the artifact calendar (CalendarMismatch).
    """
    del bars, artifact
    raise CodecUnavailable("encode")


def validate_tokens(
    token_ids: Sequence[int], artifact: MstArtifact, *, unit: GrammarUnit
) -> GrammarVerdict:
    """Classify tokens as a valid unit, an incomplete prefix or invalid with a reason."""
    del token_ids, artifact, unit
    raise CodecUnavailable("validate_tokens")


def decode(
    token_ids: Sequence[int], artifact: MstArtifact, *, source: Sequence[BarFields] | None
) -> tuple[DecodedBar, ...]:
    """Decode a sequence to values, bounds and (with ``source``) errors (FR-11).

    ``decode`` input is exactly one complete SEQUENCE or BAR; anything else is
    ``GrammarViolation``, and ``position`` is the ordinal within the unit.
    """
    del token_ids, artifact, source
    raise CodecUnavailable("decode")


def us_equity_regular_session() -> CalendarProfile:
    """The v1 US-equity regular-session profile (FR-21)."""
    raise CodecUnavailable("us_equity_regular_session")


def declared_calendar_profiles() -> tuple[CalendarProfile, ...]:
    """Every declared profile, including metadata-only 24x5 and 24x7 (FR-21)."""
    raise CodecUnavailable("declared_calendar_profiles")


def artifact_payload(artifact: MstArtifact) -> bytes:
    """Deterministic payload bytes, excluding provenance (FR-14/NFR-1)."""
    del artifact
    raise CodecUnavailable("artifact_payload")


def save_artifact(artifact: MstArtifact, path: Path) -> ArtifactId:
    """Write once; refuse to overwrite an existing path."""
    del artifact, path
    raise CodecUnavailable("save_artifact")


def load_artifact(path: Path, *, expected: ArtifactId, max_bytes: int) -> MstArtifact:
    """Reload, refusing a max_bytes that is not a positive int (UnsupportedSetting) before any
    file access, a file larger than max_bytes before its content is read
    (ResourceLimitExceeded), and a version or payload-hash mismatch (ArtifactIncompatible)."""
    del path, expected, max_bytes
    raise CodecUnavailable("load_artifact")


def require_compatible(
    artifact: MstArtifact, *, calendar: CalendarProfile, config_sha256: str
) -> None:
    """Refuse a calendar (CalendarMismatch) or configuration (ConfigMismatch) mismatch."""
    del artifact, calendar, config_sha256
    raise CodecUnavailable("require_compatible")


def render_artifact_listing(artifact: MstArtifact) -> str:
    """Human-readable token-ID / tier / atoms / fit-count / rank listing of ``artifact.vocabulary`` (IF-2); derived, never part of the payload hash."""
    del artifact
    raise CodecUnavailable("render_artifact_listing")


def serialize_state(state: CarriedState) -> bytes:
    del state
    raise CodecUnavailable("serialize_state")


def deserialize_state(data: bytes, *, artifact: MstArtifact) -> CarriedState:
    """Restore state, refusing a schema, field_atom, calendar or session_carry identity
    mismatch (ArtifactIncompatible)."""
    del data, artifact
    raise CodecUnavailable("deserialize_state")


def invert_primitives(record: PrimitiveRecord, priors: BarPriors) -> ObservedBar:
    """Coherent inversion onto the relative path; raises IncoherentInversion, never clips."""
    del record, priors
    raise CodecUnavailable("invert_primitives")


def compute_residuals(
    fields: Sequence[BarFields], decoded: Sequence[DecodedBar], artifact: MstArtifact
) -> tuple[BarResiduals, ...]:
    """Refuses unless the lengths are equal, the positions are 0..n−1 and
    ``decoded[i].time_bucket == fields[i].primitive.context.session_minute //
    framing.time_bucket_minutes``."""
    del fields, decoded, artifact
    raise CodecUnavailable("compute_residuals")


def apply_residuals(
    decoded: Sequence[DecodedBar],
    residuals: Sequence[BarResiduals],
    artifact: MstArtifact,
    *,
    spans: Sequence[BarSpan],
) -> tuple[DecodedBar, ...]:
    """Before applying anything it refuses ``SchemaMismatch`` unless the lengths are equal,
    ``decoded[i].position == i``, ``decoded[i].tier == spans[i].tier`` and
    ``residuals[i].bar_start == spans[i].bar_start``."""
    del decoded, residuals, artifact, spans
    raise CodecUnavailable("apply_residuals")


def recompute_and_encode(
    records: Sequence[PrimitiveRecord],
    state: CarriedState,
    artifact: MstArtifact,
    binding: ConfigBinding,
) -> ReplayResult:
    """Invert, recompute derived fields from primitives and state, then re-encode (FR-12)."""
    del records, state, artifact, binding
    raise CodecUnavailable("recompute_and_encode")


def rollout_step(
    sample: Callable[[], Sequence[int]],
    context: BarContext,
    state: CarriedState,
    artifact: MstArtifact,
    binding: ConfigBinding,
) -> RolloutStep:
    """Sample one valid bar (resampling up to the cap), decode, recompute and re-encode."""
    del sample, context, state, artifact, binding
    raise CodecUnavailable("rollout_step")


def emission_log_likelihoods(
    observations: Sequence[Sequence[float]],
    parameters: RegimeHmmParameters,
    settings: RegimeHmmSettings,
) -> tuple[tuple[float, ...], ...]:
    """Per-row, per-state emission log-likelihoods, ``n`` x ``n_states`` (FR-5)."""
    del observations, parameters, settings
    raise CodecUnavailable("emission_log_likelihoods")


def filter_regime(
    log_likelihoods: Sequence[Sequence[float]],
    parameters: RegimeHmmParameters,
    settings: RegimeHmmSettings,
    *,
    state: RegimeFilterState | None,
) -> RegimeFilterResult:
    """Causal log-space forward filter over any finite/-inf table; ``state=None`` starts from
    ``parameters.initial`` (FR-5/FR-23)."""
    del log_likelihoods, parameters, settings, state
    raise CodecUnavailable("filter_regime")


def fit_regime_hmm(
    observations: Sequence[Sequence[float]],
    start: RegimeHmmParameters,
    settings: RegimeHmmSettings,
) -> RegimeHmmFit:
    """Fit-only Baum-Welch from explicit starting parameters over an explicit fit window."""
    del observations, start, settings
    raise CodecUnavailable("fit_regime_hmm")
