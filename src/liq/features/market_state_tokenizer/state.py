"""Versioned carried-state serialization and the composed FR-12 replay entry points.

``serialize_state`` emits canonical JSON ``[STATE_FORMAT, state]``; ``deserialize_state``
accepts only bytes that re-serialize identically and whose state schema and ``field_atom``,
``calendar`` and ``state.session_carry`` identities match the artifact. Unavailable history
stays a typed entry without numbers.

Replay and rollout follow the RI-4 reference procedure: sample one complete bar, decode its
primitive record, invert it against the carried priors, recompute every field from that bar and
the carried state alone, and re-encode it. An unavailable prior stops with PriorUnavailable and
is never zero-filled or resampled.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from datetime import datetime

from .atoms import atomize
from .contracts import (
    STATE_SCHEMA_VERSION,
    AtomState,
    BarContext,
    BarFields,
    CarriedState,
    ConfigBinding,
    DecodedBar,
    Exclusion,
    FieldComputation,
    FieldId,
    FieldValue,
    GrammarStatus,
    GrammarUnit,
    HaltTransition,
    MstArtifact,
    PrimitiveRecord,
    ReplayResult,
    RolloutStep,
    SchemaMembership,
    SpecialToken,
    StateComponent,
    StateEntry,
    canonical_json,
    config_sha256,
    require_bound,
    require_settings,
    section_sha256,
)
from .decode import decode
from .errors import (
    ArtifactIncompatible,
    ConfigMismatch,
    IncoherentInversion,
    ResampleCapExhausted,
    SchemaMismatch,
    UnsupportedSetting,
)
from .fields import compute_fields, next_priors
from .framing import encode
from .grammar import validate_tokens
from .inversion import invert_primitives

STATE_FORMAT = "mst-carried-state-json/1"  # envelope tag, distinct from STATE_SCHEMA_VERSION

# Whether a carried-state status may hold numbers; absent statuses are not carried state.
_HOLDS_NUMBERS = {
    AtomState.VALUE: True,
    AtomState.WARM_UP: True,
    AtomState.UNINITIALIZED: False,
    AtomState.UNAVAILABLE: False,
}


def _check_entries(state: CarriedState) -> None:
    for entry in state.entries:
        holds = _HOLDS_NUMBERS.get(entry.status)
        if (
            holds is None
            or (entry.values and not holds)
            or not all(map(math.isfinite, entry.values))
        ):
            raise SchemaMismatch(
                f"{entry.component.value}[{entry.key}]: {entry.status.value} entry cannot carry "
                f"{entry.values!r}; unavailable history is never a numeric seed"
            )


# Each CarriedState digest and the configuration section or sub-setting it binds.
_IDENTITIES = (
    ("field_atom_sha256", "field_atom"),
    ("calendar_sha256", "calendar"),
    ("session_carry_sha256", "state.session_carry"),
)


def _require_state_for(state: CarriedState, artifact: MstArtifact) -> None:
    if not state.schema_version == artifact.state_schema_version == STATE_SCHEMA_VERSION:
        raise ArtifactIncompatible(
            f"state schema {state.schema_version!r} / artifact {artifact.state_schema_version!r}"
            f" must both be {STATE_SCHEMA_VERSION!r}"
        )
    for digest, section in _IDENTITIES:
        if getattr(state, digest) != section_sha256(artifact.config, section):
            raise ArtifactIncompatible(f"state {digest} ({section}) differs from the artifact")


def _reject_constant(token: str) -> float:
    raise ValueError(f"non-finite constant {token}")


def serialize_state(state: CarriedState) -> bytes:
    _check_entries(state)
    return canonical_json((STATE_FORMAT, state))


def deserialize_state(data: bytes, *, artifact: MstArtifact) -> CarriedState:
    """Restore state, refusing a schema, field_atom, calendar or session_carry identity
    mismatch (ArtifactIncompatible).

    Malformed or non-canonical bytes raise ArtifactIncompatible; well-formed bytes that break a
    record invariant (a seeded unavailable entry, a non-UTC time) raise SchemaMismatch.
    """
    try:
        fmt, raw = json.loads(data, parse_constant=_reject_constant)
        if fmt != STATE_FORMAT:
            raise ArtifactIncompatible(f"state format {fmt!r} is not {STATE_FORMAT!r}")
        through = raw["through"]
        state = CarriedState(
            schema_version=str(raw["schema_version"]),
            symbol=str(raw["symbol"]),
            field_atom_sha256=str(raw["field_atom_sha256"]),
            calendar_sha256=str(raw["calendar_sha256"]),
            session_carry_sha256=str(raw["session_carry_sha256"]),
            through=None if through is None else datetime.fromisoformat(through["$datetime"]),
            entries=tuple(
                StateEntry(
                    component=StateComponent(entry["component"]),
                    key=str(entry["key"]),
                    status=AtomState(entry["status"]),
                    values=tuple(float(item) for item in entry["values"]),
                    eligible_count=int(entry["eligible_count"]),
                )
                for entry in raw["entries"]
            ),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise ArtifactIncompatible(f"malformed carried state: {exc}") from exc
    if serialize_state(state) != data:
        raise ArtifactIncompatible("carried state bytes are not canonical")
    _require_state_for(state, artifact)
    return state


def _require_replay_inputs(
    state: CarriedState, artifact: MstArtifact, binding: ConfigBinding
) -> None:
    require_settings(binding, "field_atom", "framing", "decode", "state")
    if config_sha256(artifact.config) != binding.receipts.bound_config_sha256:
        raise ConfigMismatch("the binding is not the artifact's configuration")
    _require_state_for(state, artifact)


def recompute_and_encode(
    records: Sequence[PrimitiveRecord],
    state: CarriedState,
    artifact: MstArtifact,
    binding: ConfigBinding,
) -> ReplayResult:
    """Invert, recompute derived fields from primitives and state, then re-encode (FR-12)."""
    _require_replay_inputs(state, artifact, binding)
    fields: list[BarFields] = []
    exclusions: list[Exclusion] = []
    carried = state
    for record in records:
        bar = invert_primitives(record, next_priors(record.context, carried, binding))
        step = compute_fields([bar], binding, state=carried, daily_context=())
        fields += step.fields
        exclusions += step.exclusions
        carried = step.state
    sequences = encode(atomize(fields, artifact.alphabets, binding), artifact)
    return ReplayResult(FieldComputation(tuple(fields), carried, tuple(exclusions)), sequences)


_HALTS = {SpecialToken.HALT: HaltTransition.HALT, SpecialToken.RESUME: HaltTransition.RESUME}


def _in_context(bar: DecodedBar, context: BarContext, minutes: int) -> bool:
    """The sampled bar's time bucket and boundary controls fit the bar it fills."""
    controls = set(bar.controls)
    return (
        bar.time_bucket == context.session_minute // minutes
        and (SpecialToken.SESSION_OPEN in controls) == context.session_first
        and (SpecialToken.SESSION_CLOSE in controls) == context.session_last
        and (SpecialToken.EARLY_CLOSE not in controls or context.early_close)
    )


def _sampled(
    tokens: tuple[int, ...], context: BarContext, artifact: MstArtifact, minutes: int
) -> tuple[DecodedBar, PrimitiveRecord] | None:
    """Decode one sampled bar to its primitive record, or None for an invalid sample."""
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in tokens):
        return None
    if validate_tokens(tokens, artifact, unit=GrammarUnit.BAR).status is not GrammarStatus.VALID:
        return None
    (bar,) = decode(tokens, artifact, source=None)
    if not _in_context(bar, context, minutes):
        return None
    try:
        values = {item.field_id: FieldValue(item.state, item.representative) for item in bar.values}
    except SchemaMismatch:  # an escape too large to be a finite value
        return None
    return bar, PrimitiveRecord(
        context=context,
        intraday_gap=values.get(FieldId.INTRADAY_GAP),
        overnight_gap=values.get(FieldId.OVERNIGHT_GAP),
        body=values[FieldId.BODY],
        upper_wick=values[FieldId.UPPER_WICK],
        lower_wick=values[FieldId.LOWER_WICK],
        volume=values[FieldId.VOLUME],
        bar_vwap_offset=values.get(FieldId.BAR_VWAP_OFFSET),
        relative_spread=values.get(FieldId.RELATIVE_SPREAD),
        top_of_book_imbalance=values.get(FieldId.TOP_OF_BOOK_IMBALANCE),
        mid_change=values.get(FieldId.MID_CHANGE),
        halt_transition=next((_HALTS[t] for t in bar.controls if t in _HALTS), None),
    )


def rollout_step(
    sample: Callable[[], Sequence[int]],
    context: BarContext,
    state: CarriedState,
    artifact: MstArtifact,
    binding: ConfigBinding,
) -> RolloutStep:
    """Sample one valid bar (resampling up to the cap), decode, recompute and re-encode.

    A sample is invalid when it is not a valid BAR, disagrees with ``context`` or inverts to an
    incoherent bar; it is counted and resampled. The returned tokens are the re-encoded bar, and
    derived (conditioning) atoms that the recomputation changed are reported (M-13a). An
    exhausted cap raises ResampleCapExhausted with its counts; no bar is fabricated.
    """
    _require_replay_inputs(state, artifact, binding)
    cap = binding.config.state.resample_cap
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
        raise UnsupportedSetting(f"state.resample_cap must be a non-negative integer: {cap!r}")
    minutes = require_bound(
        binding.config.framing.time_bucket_minutes, "framing.time_bucket_minutes"
    )
    specs = require_bound(binding.config.field_atom.fields, "field_atom.fields")
    derived = {spec.field_id for spec in specs if spec.membership is SchemaMembership.CONDITIONING}
    priors = next_priors(context, state, binding)  # refuses a mismatched context before sampling
    for drawn in range(cap + 1):
        sampled = _sampled(tuple(sample()), context, artifact, minutes)
        if sampled is None:
            continue
        decoded, record = sampled
        try:
            bar = invert_primitives(record, priors)
        except IncoherentInversion:
            continue
        computation = compute_fields([bar], binding, state=state, daily_context=())
        (sequence,) = encode(atomize(computation.fields, artifact.alphabets, binding), artifact)
        (span,) = sequence.bars
        tokens = sequence.token_ids[span.start : span.end]
        (again,) = decode(tokens, artifact, source=None)
        # A sampled REGIME_CHANGE that recomputation drops (or adds) is a regime disagreement.
        flipped = (SpecialToken.REGIME_CHANGE in decoded.controls) != (
            SpecialToken.REGIME_CHANGE in again.controls
        )
        changed = [
            mine.field_id
            for mine, recomputed in zip(decoded.values, again.values, strict=True)
            if mine.field_id in derived
            and (mine != recomputed or (flipped and mine.field_id is FieldId.REGIME))
        ]
        if flipped and FieldId.REGIME not in changed:  # the control is the regime's only carrier
            changed.append(FieldId.REGIME)
        return RolloutStep(tokens, bar, computation, drawn, drawn, tuple(changed))
    raise ResampleCapExhausted(cap, cap + 1, cap)
