"""Self-describing artifact persistence, reload and calendar refusal (FR-14, FR-21, NFR-1).

An artifact file holds two ASCII lines. Line one is the canonical payload: the artifact without
provenance, plus the contract schema it was written under. Its SHA-256 is the artifact
identity. Line two is the volatile provenance, recorded alongside but never hashed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import types
import typing
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Any, Final

from .contracts import (
    CONTRACT_VERSION,
    DAY_OF_WEEK_BASE,
    ESCAPE_DIGIT_BASE,
    RESERVED_TOKEN_COUNT,
    STATE_SCHEMA_VERSION,
    TIME_OF_DAY_BASE,
    TIME_OF_DAY_CAPACITY,
    UNBOUND,
    ArtifactId,
    BarContext,
    CalendarKind,
    CalendarProfile,
    CarriedState,
    DataPrerequisite,
    FieldValue,
    MstArtifact,
    PrimitiveRecord,
    SpecialToken,
    StateEntry,
    Unbound,
    canonical_json,
    require_bound,
)
from .contracts import config_sha256 as _config_sha256
from .errors import (
    ArtifactIncompatible,
    CalendarMismatch,
    ConfigMismatch,
    MarketStateCodecError,
    ResourceLimitExceeded,
    SchemaMismatch,
    UnsupportedSetting,
)

PAYLOAD_FORMAT: Final = "mst-artifact/1"

# --- Calendar profiles (FR-21) ------------------------------------------------------------

_US_EQUITY: Final = CalendarProfile(
    profile_id="us-equity-regular-session/1",
    kind=CalendarKind.REGULAR_SESSION,
    exchange_timezone="America/New_York",
    bar_minutes=5,  # TC-1
    session_clock_id="XNYS",  # the exchange_calendars code behind liq.data.session_clock
    unavailable_prerequisites=frozenset(),
    metadata_only=False,
    max_session_minute=385,  # XNYS 09:30-16:00 is 390 minutes; the last five-minute bar starts at 385
)
# Metadata only: encoding acceptance needs admitted real forex/crypto fixtures.
_FX_24X5: Final = CalendarProfile(
    profile_id="fx-24x5/1",
    kind=CalendarKind.TWENTY_FOUR_FIVE,
    exchange_timezone="America/New_York",
    bar_minutes=5,
    session_clock_id="FX-WEEK-NY1700",  # liq.data.fx_session week [Sun 17:00, Fri 17:00)
    unavailable_prerequisites=frozenset({DataPrerequisite.CONSOLIDATED_VOLUME}),
    metadata_only=True,
    max_session_minute=None,
)
_CRYPTO_24X7: Final = CalendarProfile(
    profile_id="crypto-24x7/1",
    kind=CalendarKind.TWENTY_FOUR_SEVEN,
    exchange_timezone="UTC",
    bar_minutes=5,
    session_clock_id="UTC-DAY",
    unavailable_prerequisites=frozenset({DataPrerequisite.CONSOLIDATED_VOLUME}),
    metadata_only=True,
    max_session_minute=None,
)


def us_equity_regular_session() -> CalendarProfile:
    """The v1 US-equity regular-session profile (FR-21)."""
    return _US_EQUITY


def declared_calendar_profiles() -> tuple[CalendarProfile, ...]:
    """Every declared profile, including metadata-only 24x5 and 24x7 (FR-21)."""
    return (_US_EQUITY, _FX_24X5, _CRYPTO_24X7)


# --- Payload ------------------------------------------------------------------------------

_SCHEMA: Final = {
    "contract_version": CONTRACT_VERSION,
    "special_tokens": {token.name: token.value for token in SpecialToken},
    "reserved_layout": {
        "escape_digit_base": ESCAPE_DIGIT_BASE,
        "day_of_week_base": DAY_OF_WEEK_BASE,
        "time_of_day_base": TIME_OF_DAY_BASE,
        "time_of_day_capacity": TIME_OF_DAY_CAPACITY,
        "reserved_token_count": RESERVED_TOKEN_COUNT,
    },
    "records": {
        record.__name__: [[item.name, str(item.type)] for item in dataclasses.fields(record)]
        for record in (PrimitiveRecord, BarContext, FieldValue, CarriedState, StateEntry)
    },
}


def _dump(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )


def artifact_payload(artifact: MstArtifact) -> bytes:
    """Deterministic payload bytes, excluding provenance (FR-14/NFR-1)."""
    try:
        body = json.loads(canonical_json(artifact))
    except (TypeError, ValueError) as exc:
        raise SchemaMismatch(f"artifact has no canonical form: {exc}") from exc
    del body["provenance"]
    return _dump({"format": PAYLOAD_FORMAT, "schema": _SCHEMA, "artifact": body})


# --- Typed decoding -----------------------------------------------------------------------


# The tagged forms contracts.canonical_json gives the non-JSON leaves an artifact holds.
_TAGGED: Final[dict[type, tuple[str, Callable[[str], object]]]] = {
    Decimal: ("$decimal", Decimal),
    datetime: ("$datetime", datetime.fromisoformat),
}


@cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _tagged(raw: Any, tag: str, path: str) -> str:
    if not (isinstance(raw, dict) and set(raw) == {tag} and isinstance(raw[tag], str)):
        raise ArtifactIncompatible(f"{path}: expected {{{tag!r}: str}}")
    return raw[tag]


def _decode(tp: Any, raw: Any, path: str) -> Any:
    """Rebuild a contract value from its canonical JSON form; raise ArtifactIncompatible."""
    origin = typing.get_origin(tp)
    if isinstance(origin, typing.TypeAliasType):  # Bindable[X]
        return _decode(origin.__value__[typing.get_args(tp)], raw, path)
    if isinstance(tp, typing.TypeAliasType):  # AlphabetEntry
        return _decode(tp.__value__, raw, path)
    if origin is typing.Union or origin is types.UnionType:
        for member in typing.get_args(tp):
            try:
                return _decode(member, raw, path)
            except ArtifactIncompatible:
                continue
        raise ArtifactIncompatible(f"{path}: matches no member of {tp}")
    if origin is tuple or origin is frozenset:
        if not isinstance(raw, list):
            raise ArtifactIncompatible(f"{path}: expected a list")
        args = typing.get_args(tp)
        if origin is frozenset or args[-1] is Ellipsis:
            items = [_decode(args[0], item, f"{path}[{i}]") for i, item in enumerate(raw)]
            return origin(items)
        if len(raw) != len(args):
            raise ArtifactIncompatible(f"{path}: expected {len(args)} items")
        return tuple(
            _decode(arg, item, f"{path}[{i}]")
            for i, (arg, item) in enumerate(zip(args, raw, strict=True))
        )
    if tp is type(None):
        if raw is not None:
            raise ArtifactIncompatible(f"{path}: expected null")
        return None
    if tp is Unbound:
        if raw != {"$unbound": True}:
            raise ArtifactIncompatible(f"{path}: expected UNBOUND")
        return UNBOUND
    if tp in _TAGGED:
        tag, parse = _TAGGED[tp]
        try:
            return parse(_tagged(raw, tag, path))
        except (ValueError, ArithmeticError) as exc:
            raise ArtifactIncompatible(f"{path}: {exc}") from exc
    if isinstance(tp, type) and issubclass(tp, Enum):
        try:
            return tp(raw)
        except ValueError as exc:
            raise ArtifactIncompatible(f"{path}: {exc}") from exc
    if tp in (str, int, float, bool):
        if type(raw) is not tp:
            raise ArtifactIncompatible(f"{path}: expected {tp.__name__}")
        return raw
    names = [item.name for item in dataclasses.fields(tp)]
    if not isinstance(raw, dict) or set(raw) != set(names):
        raise ArtifactIncompatible(f"{path}: expected an object with keys {sorted(names)}")
    hints = _hints(tp)
    values = {name: _decode(hints[name], raw[name], f"{path}.{name}") for name in names}
    try:
        return tp(**values)
    except MarketStateCodecError as exc:
        raise ArtifactIncompatible(f"{path}: {exc}") from exc


def _json(data: bytes, what: str) -> Any:
    try:
        return json.loads(data)
    except ValueError as exc:
        raise ArtifactIncompatible(f"artifact {what} is not JSON") from exc


def _reload(payload: bytes, provenance: bytes) -> MstArtifact:
    """Decode payload and provenance lines, refusing anything that is not canonical."""
    document = _json(payload, "payload")
    if not isinstance(document, dict) or set(document) != {"format", "schema", "artifact"}:
        raise ArtifactIncompatible("unrecognized artifact payload layout")
    if document["format"] != PAYLOAD_FORMAT:
        raise ArtifactIncompatible(f"unsupported artifact payload format {document['format']!r}")
    if document["schema"] != _SCHEMA:
        raise ArtifactIncompatible("artifact schema differs from this codec's contract schema")
    body = document["artifact"]
    if not isinstance(body, dict):
        raise ArtifactIncompatible("artifact: expected an object")
    raw = {**body, "provenance": _json(provenance, "provenance")}
    artifact = typing.cast(MstArtifact, _decode(MstArtifact, raw, "artifact"))
    if artifact.state_schema_version != STATE_SCHEMA_VERSION:
        raise ArtifactIncompatible(
            f"artifact state schema {artifact.state_schema_version!r} is not this codec's "
            f"{STATE_SCHEMA_VERSION!r}"
        )
    try:
        canonical = artifact_payload(artifact)
    except SchemaMismatch as exc:
        raise ArtifactIncompatible(f"artifact payload is not canonical: {exc}") from exc
    if canonical != payload:
        raise ArtifactIncompatible("artifact payload is not canonical")
    return artifact


# --- Persistence --------------------------------------------------------------------------


def save_artifact(artifact: MstArtifact, path: Path) -> ArtifactId:
    """Write once; refuse to overwrite an existing path."""
    payload = artifact_payload(artifact)
    provenance = canonical_json(artifact.provenance)
    try:
        _reload(payload, provenance)
    except ArtifactIncompatible as exc:
        raise SchemaMismatch(f"artifact would not reload exactly: {exc}") from exc
    # Crash-atomic, write-once publication: fsync a same-directory temp file, hard-link it into
    # place (link(2) never replaces an existing path or symlink), fsync the directory. The target
    # is either absent or complete; the temp file is always removed.
    descriptor, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload + b"\n" + provenance + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError as exc:
            raise ArtifactIncompatible(
                f"refusing to overwrite existing artifact path {path}"
            ) from exc
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temp)
    return ArtifactId(artifact.artifact_version, hashlib.sha256(payload).hexdigest())


def load_artifact(path: Path, *, expected: ArtifactId, max_bytes: int) -> MstArtifact:
    """Reload, refusing a max_bytes that is not a positive int (UnsupportedSetting) before any
    file access, a file larger than max_bytes before its content is read
    (ResourceLimitExceeded), and a version or payload-hash mismatch (ArtifactIncompatible)."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise UnsupportedSetting(f"max_bytes must be a positive int, not {max_bytes!r}")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > max_bytes:
            raise ResourceLimitExceeded(f"artifact file is {size} bytes; max_bytes is {max_bytes}")
        raw = stream.read(max_bytes + 1)  # the bound holds even if the file grew since fstat
    if len(raw) > max_bytes:
        raise ResourceLimitExceeded(f"artifact file exceeds max_bytes {max_bytes}")
    lines = raw.split(b"\n")
    if len(lines) != 3 or lines[2]:
        raise ArtifactIncompatible("artifact file layout must be a payload and a provenance line")
    payload, provenance = lines[0], lines[1]
    if hashlib.sha256(payload).hexdigest() != expected.payload_sha256:
        raise ArtifactIncompatible("payload hash differs from the expected artifact identity")
    artifact = _reload(payload, provenance)
    if artifact.artifact_version != expected.artifact_version:
        raise ArtifactIncompatible(
            f"artifact version {artifact.artifact_version!r} differs from the expected "
            f"{expected.artifact_version!r}"
        )
    return artifact


# --- Compatibility ------------------------------------------------------------------------


def require_compatible(
    artifact: MstArtifact, *, calendar: CalendarProfile, config_sha256: str
) -> None:
    """Refuse a calendar (CalendarMismatch) or configuration (ConfigMismatch) mismatch."""
    recorded = require_bound(artifact.config.calendar, "config.calendar")
    if calendar != recorded:
        raise CalendarMismatch(
            f"calendar {calendar.profile_id!r} differs from the artifact's recorded profile"
        )
    if calendar not in declared_calendar_profiles():
        raise CalendarMismatch(f"calendar {calendar.profile_id!r} is not a declared profile")
    if calendar.metadata_only:
        raise CalendarMismatch(f"calendar {calendar.profile_id!r} is metadata-only")
    if config_sha256 != _config_sha256(artifact.config):
        raise ConfigMismatch("configuration identity differs from the artifact's configuration")


# --- Listing (IF-2) -----------------------------------------------------------------------


def render_artifact_listing(artifact: MstArtifact) -> str:
    """Human-readable token-ID / tier / atoms / fit-count / rank listing of ``artifact.vocabulary`` (IF-2); derived, never part of the payload hash."""
    vocabulary = artifact.vocabulary
    header = (
        ("artifact_version", artifact.artifact_version),
        ("tokenizer_id", artifact.tokenizer_id),
        ("requested_k", vocabulary.requested_k),
        ("achieved_size", vocabulary.achieved_size),
        ("exhausted", vocabulary.exhausted),
    )
    # JSON-encoded header values escape tabs/newlines, so free text cannot forge rows.
    lines = ["# MST vocabulary listing (IF-2)"]
    lines += [f"{name}\t{json.dumps(value)}" for name, value in header]
    lines.append("token_id\ttier\tatoms\tfit_count\trank\tscore")
    lines += [
        "\t".join(
            (
                str(entry.token_id),
                entry.tier.name,
                " ".join(f"{atom.field_id.value}:{atom.index}" for atom in entry.atoms),
                str(entry.fit_count),
                str(entry.rank),
                json.dumps(entry.score),
            )
        )
        for entry in vocabulary.entries
    ]
    return "\n".join(lines) + "\n"
