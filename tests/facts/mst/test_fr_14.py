"""UNIT tests for FR-14 / IF-2 / NFR-1 self-describing artifact persistence and reload.

Source-free: neutral scalars, typed states, integer token ids and TEST-ONLY settings only. No
OHLCV, price, volume or bar-shaped series is constructed. Files are written only under
``tmp_path``.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import inspect
import json
import os
import stat
from collections.abc import Callable
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import IO, Any

import pytest

from liq.features.market_state_tokenizer import artifact as a
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

from .unit_builders.fr_14 import SHA, T0, VERSION, neutral_artifact, neutral_provenance

MAX_BYTES = 1 << 20  # TEST-ONLY engineering load bound, far above any UNIT artifact


def _reversed(items: list[Any]) -> list[Any]:
    return list(reversed(items))


def with_naive_datetime(artifact: c.MstArtifact) -> c.MstArtifact:
    """Deliberate invalid-input injection: a fit window whose start is naive.

    Since contract v2 ``FitWindow`` refuses naive ends at construction, so the naive start is
    set on a valid instance with ``object.__setattr__``. That way a naive datetime still reaches
    ``artifact_payload``'s own canonical-form refusal.
    """
    window = c.FitWindow(T0, T0 + timedelta(days=1))
    object.__setattr__(window, "start", datetime(2000, 1, 3))  # UNIT naive on purpose
    return dataclasses.replace(artifact, fit_window=window)


def canonical_dump(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )


def _document(artifact: c.MstArtifact) -> dict[str, Any]:
    return json.loads(a.artifact_payload(artifact))


# --- signatures ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "artifact_payload",
        "save_artifact",
        "load_artifact",
        "require_compatible",
        "render_artifact_listing",
    ],
)
def test_entry_points_match_the_contract_signatures(name: str) -> None:
    implemented = inspect.signature(getattr(a, name), eval_str=True)
    assert implemented == inspect.signature(getattr(c, name), eval_str=True)


# --- payload determinism and provenance exclusion (NFR-1) --------------------------------


def test_payload_is_deterministic_across_equal_constructions() -> None:
    first = a.artifact_payload(neutral_artifact())
    assert first == a.artifact_payload(neutral_artifact())
    assert first == a.artifact_payload(neutral_artifact(order=_reversed))
    assert first.isascii()
    assert b"\n" not in first


def test_payload_excludes_volatile_provenance() -> None:
    one = neutral_artifact(provenance=neutral_provenance("UNIT-REV-A"))
    two = neutral_artifact(provenance=neutral_provenance("UNIT-REV-B"))
    assert one != two
    assert a.artifact_payload(one) == a.artifact_payload(two)
    assert b"UNIT-REV-A" not in a.artifact_payload(one)
    assert b"UNIT-GUARD" not in a.artifact_payload(one)
    assert "provenance" not in _document(one)["artifact"]


@pytest.mark.parametrize(
    "refit",
    [
        lambda x: dataclasses.replace(x, fitted_parameters=()),
        lambda x: dataclasses.replace(x, fit_window=c.FitWindow(T0, T0 + timedelta(days=2))),
        lambda x: dataclasses.replace(x, corpus_manifest_sha256="1" * 64),
        lambda x: dataclasses.replace(
            x, vocabulary=dataclasses.replace(x.vocabulary, exhausted=True)
        ),
        lambda x: dataclasses.replace(x, config=dataclasses.replace(x.config, reference_id="R")),
    ],
)
def test_any_refit_content_change_changes_the_payload(
    refit: Callable[[c.MstArtifact], c.MstArtifact],
) -> None:
    artifact = neutral_artifact()
    assert a.artifact_payload(refit(artifact)) != a.artifact_payload(artifact)


@pytest.mark.parametrize(
    "broken",
    [
        with_naive_datetime,
        lambda x: dataclasses.replace(
            x, fitted_parameters=(c.FittedParameter("unit", (float("nan"),)),)
        ),
        lambda x: dataclasses.replace(x, alphabets=list(x.alphabets)),
    ],
    ids=["naive-datetime", "non-finite", "non-canonical-container"],
)
def test_payload_refuses_values_without_a_canonical_form(
    broken: Callable[[c.MstArtifact], c.MstArtifact],
) -> None:
    with pytest.raises(e.SchemaMismatch):
        a.artifact_payload(broken(neutral_artifact()))


# --- self-description (FR-14 / IF-2) ------------------------------------------------------


def test_payload_is_self_describing() -> None:
    artifact = neutral_artifact()
    document = _document(artifact)
    assert set(document) == {"format", "schema", "artifact"}
    assert isinstance(document["format"], str)
    assert document["format"]

    schema = document["schema"]
    assert schema["contract_version"] == c.CONTRACT_VERSION
    assert schema["special_tokens"] == {token.name: int(token) for token in c.SpecialToken}
    assert schema["reserved_layout"] == {
        "escape_digit_base": c.ESCAPE_DIGIT_BASE,
        "day_of_week_base": c.DAY_OF_WEEK_BASE,
        "time_of_day_base": c.TIME_OF_DAY_BASE,
        "time_of_day_capacity": c.TIME_OF_DAY_CAPACITY,
        "reserved_token_count": c.RESERVED_TOKEN_COUNT,
    }
    for record in (c.PrimitiveRecord, c.CarriedState, c.StateEntry, c.BarContext, c.FieldValue):
        names = [name for name, _ in schema["records"][record.__name__]]
        assert names == [item.name for item in dataclasses.fields(record)]

    body = document["artifact"]
    config = body["config"]
    assert body["artifact_version"] == VERSION
    assert body["tokenizer_id"] == "unit-tokenizer"
    assert body["corpus_manifest_sha256"] == SHA
    assert body["price_basis"] == "relative_anchor"
    assert body["fit_window"] == {
        "start": {"$datetime": "2000-01-03T00:00:00+00:00"},
        "end": {"$datetime": "2000-01-04T00:00:00+00:00"},
    }
    assert body["state_schema_version"] == c.STATE_SCHEMA_VERSION
    assert body["grammar"]["version"] == "unit-grammar/1"
    assert body["fitted_parameters"] == [{"name": "unit-parameter", "values": [0.5, -0.5]}]
    assert body["alphabets"][0]["entries"][0] == {
        "index": 0,
        "lower": -1.0,
        "upper": 0.0,
        "representative": -0.5,
    }
    assert config["reference_id"] == "UNIT-REF"
    assert config["calendar"]["profile_id"] == "UNIT-CAL"
    assert config["decode"]["decode_rule"] == "reference_uniform"
    assert config["framing"]["segmentation_rule"] == "longest_match"
    assert config["field_atom"]["fields"][0]["atom"]["comparison_precision"] == {
        "$decimal": "0.001"
    }
    assert config["vocabulary"]["k"] == {"$unbound": True}
    learned = body["vocabulary"]["entries"][4]
    assert learned == {
        "token_id": c.RESERVED_TOKEN_COUNT + 4,
        "atoms": [{"field_id": "body", "index": 0}, {"field_id": "body", "index": 1}],
        "tier": int(c.Tier.PARTIAL_STATE),
        "fit_count": 2,
        "rank": 4,
        "score": 0.25,
    }


# --- write-once persistence ---------------------------------------------------------------


def test_save_returns_the_payload_identity_and_writes_payload_then_provenance(
    tmp_path: Path,
) -> None:
    artifact = neutral_artifact()
    path = tmp_path / "unit.mst"
    identity = a.save_artifact(artifact, path)
    payload = a.artifact_payload(artifact)
    assert identity == c.ArtifactId(VERSION, hashlib.sha256(payload).hexdigest())
    first, second, tail = path.read_bytes().split(b"\n")
    assert first == payload
    assert json.loads(second) == json.loads(c.canonical_json(artifact.provenance))
    assert tail == b""


def test_save_with_only_provenance_changed_keeps_the_identity(tmp_path: Path) -> None:
    one = a.save_artifact(neutral_artifact(), tmp_path / "one.mst")
    two = a.save_artifact(
        neutral_artifact(provenance=neutral_provenance("UNIT-REV-B")), tmp_path / "two.mst"
    )
    assert one == two


def test_save_refuses_to_overwrite_and_leaves_the_file_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "unit.mst"
    a.save_artifact(neutral_artifact(), path)
    before = path.read_bytes()
    for again in (neutral_artifact(), neutral_artifact(provenance=neutral_provenance("B"))):
        with pytest.raises(e.ArtifactIncompatible) as caught:
            a.save_artifact(again, path)
        assert isinstance(caught.value.__cause__, FileExistsError)
    assert path.read_bytes() == before
    assert _names(tmp_path) == ["unit.mst"]


def test_save_refuses_a_symlinked_target(tmp_path: Path) -> None:
    target = tmp_path / "target.mst"
    link = tmp_path / "link.mst"
    link.symlink_to(target)
    with pytest.raises(e.ArtifactIncompatible):
        a.save_artifact(neutral_artifact(), link)
    assert not target.exists()
    assert _names(tmp_path) == ["link.mst"]


def test_save_refuses_an_artifact_that_would_not_reload_exactly(tmp_path: Path) -> None:
    path = tmp_path / "unit.mst"
    broken = dataclasses.replace(
        neutral_artifact(),
        fitted_parameters=(c.FittedParameter("unit", (1,)),),  # an int where JSON needs a float
    )
    with pytest.raises(e.SchemaMismatch):
        a.save_artifact(broken, path)
    assert _names(tmp_path) == []


def test_save_refuses_a_payload_without_a_canonical_form_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "unit.mst"
    with pytest.raises(e.SchemaMismatch):
        a.save_artifact(with_naive_datetime(neutral_artifact()), path)
    assert _names(tmp_path) == []


def test_save_refuses_a_state_schema_this_codec_does_not_carry(tmp_path: Path) -> None:
    path = tmp_path / "unit.mst"
    other = dataclasses.replace(neutral_artifact(), state_schema_version="unit-state/0")
    with pytest.raises(e.SchemaMismatch, match="state schema"):
        a.save_artifact(other, path)
    assert _names(tmp_path) == []


# --- crash-atomic publication ------------------------------------------------------------


def _names(directory: Path) -> list[str]:
    return sorted(item.name for item in directory.iterdir())


def _kind(fd: int) -> str:
    return "dir-fsync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file-fsync"


def _instrument(monkeypatch: pytest.MonkeyPatch, events: list[tuple[str, ...]], fail: str) -> None:
    """Record each fsync (file or directory) and link as save runs it; fail at step ``fail``."""
    fsync, link = os.fsync, os.link

    def step(name: str, *detail: str) -> None:
        events.append((name, *detail))
        if name == fail:
            raise OSError(errno.EIO, f"UNIT injected {name} failure")

    def recording_fsync(fd: int) -> None:
        step(_kind(fd))
        fsync(fd)

    def recording_link(source: str | Path, target: str | Path, **options: Any) -> None:
        step("link", str(Path(source).parent), Path(source).name, str(target))
        link(source, target, **options)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "link", recording_link)


def test_save_publishes_an_fsynced_same_directory_temp_file_by_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, ...]] = []
    _instrument(monkeypatch, events, fail="none")
    path = tmp_path / "unit.mst"
    identity = a.save_artifact(neutral_artifact(), path)
    assert [event[0] for event in events] == ["file-fsync", "link", "dir-fsync"]
    _, source_directory, source_name, target = events[1]
    assert source_directory == str(tmp_path)
    assert source_name != "unit.mst"
    assert target == str(path)
    assert _names(tmp_path) == ["unit.mst"]
    assert a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES) == neutral_artifact()


@pytest.mark.parametrize("fail", ["file-fsync", "link"])
def test_a_save_failing_before_publication_leaves_no_target_and_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: str
) -> None:
    _instrument(monkeypatch, [], fail=fail)
    with pytest.raises(OSError, match="UNIT injected"):
        a.save_artifact(neutral_artifact(), tmp_path / "unit.mst")
    assert _names(tmp_path) == []


def test_a_save_failing_after_publication_leaves_the_complete_artifact_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _instrument(monkeypatch, [], fail="dir-fsync")
    path = tmp_path / "unit.mst"
    with pytest.raises(OSError, match="UNIT injected"):
        a.save_artifact(neutral_artifact(), path)
    assert _names(tmp_path) == ["unit.mst"]
    payload = a.artifact_payload(neutral_artifact())
    identity = c.ArtifactId(VERSION, hashlib.sha256(payload).hexdigest())
    assert a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES) == neutral_artifact()


# --- compatible reload --------------------------------------------------------------------


def test_compatible_reload_reproduces_the_artifact_payload_and_identity(tmp_path: Path) -> None:
    artifact = neutral_artifact()
    identity = a.save_artifact(artifact, tmp_path / "unit.mst")
    loaded = a.load_artifact(tmp_path / "unit.mst", expected=identity, max_bytes=MAX_BYTES)
    assert loaded == artifact
    assert a.artifact_payload(loaded) == a.artifact_payload(artifact)
    assert loaded.provenance == artifact.provenance
    assert a.save_artifact(loaded, tmp_path / "again.mst") == identity
    first = (tmp_path / "unit.mst").read_bytes()
    assert (tmp_path / "again.mst").read_bytes() == first


def test_reload_keeps_unbound_settings_unbound_and_typed(tmp_path: Path) -> None:
    artifact = neutral_artifact(calendar=c.UNBOUND)
    identity = a.save_artifact(artifact, tmp_path / "unit.mst")
    loaded = a.load_artifact(tmp_path / "unit.mst", expected=identity, max_bytes=MAX_BYTES)
    assert loaded.config.calendar is c.UNBOUND
    assert loaded.config.vocabulary.k is c.UNBOUND
    assert loaded.config.field_atom.mid_scale is None
    assert c.unbound_settings(loaded.config, "config") == c.unbound_settings(
        artifact.config, "config"
    )
    entries = loaded.alphabets[0].entries
    assert [type(entry) for entry in entries] == [
        c.OrdinaryBin,
        c.OrdinaryBin,
        c.PointMassAtom,
        c.StateAtom,
    ]
    assert loaded.vocabulary.entries[0].tier is c.Tier.ATOM
    fields = c.require_bound(loaded.config.field_atom.fields, "field_atom.fields")
    assert fields[0].parameters == (("unit-parameter", Decimal("2")),)
    assert loaded.config.field_atom.disabled_categories == frozenset(
        {c.FieldCategory.MICROSTRUCTURE, c.FieldCategory.REGIME}
    )
    assert c.config_sha256(loaded.config) == c.config_sha256(artifact.config)


# --- refusals on reload -------------------------------------------------------------------


def saved_artifact(tmp_path: Path) -> tuple[Path, c.ArtifactId]:
    path = tmp_path / "unit.mst"
    return path, a.save_artifact(neutral_artifact(), path)


def test_reload_refuses_a_payload_hash_mismatch(tmp_path: Path) -> None:
    path, identity = saved_artifact(tmp_path)
    with pytest.raises(e.ArtifactIncompatible, match="hash"):
        a.load_artifact(
            path,
            expected=dataclasses.replace(identity, payload_sha256="1" * 64),
            max_bytes=MAX_BYTES,
        )


def test_reload_refuses_tampered_payload_bytes(tmp_path: Path) -> None:
    path, identity = saved_artifact(tmp_path)
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"UNIT-REF", b"UNIT-REG", 1))
    with pytest.raises(e.ArtifactIncompatible, match="hash"):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


def test_reload_refuses_an_artifact_version_mismatch(tmp_path: Path) -> None:
    path, identity = saved_artifact(tmp_path)
    with pytest.raises(e.ArtifactIncompatible, match="version"):
        a.load_artifact(
            path,
            expected=dataclasses.replace(identity, artifact_version="unit/2"),
            max_bytes=MAX_BYTES,
        )


_DELETE = object()


def _rewrite(path: Path, keys: tuple[str | int, ...], value: object) -> c.ArtifactId:
    """Replace one payload member, keep the payload canonical and return its true identity."""
    payload, provenance, _ = path.read_bytes().split(b"\n")
    document = json.loads(payload)
    parent = document
    for key in keys[:-1]:
        parent = parent[key]
    if value is _DELETE:
        del parent[keys[-1]]
    else:
        parent[keys[-1]] = value
    rewritten = canonical_dump(document)
    path.write_bytes(rewritten + b"\n" + provenance + b"\n")
    return c.ArtifactId(VERSION, hashlib.sha256(rewritten).hexdigest())


def test_rewrite_control_reloads_when_the_member_is_unchanged(
    tmp_path: Path,
) -> None:
    path, identity = saved_artifact(tmp_path)
    assert _rewrite(path, ("artifact", "tokenizer_id"), "unit-tokenizer") == identity
    assert a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES) == neutral_artifact()


@pytest.mark.parametrize(
    ("keys", "value", "fragment"),
    [
        (("schema", "contract_version"), "mst-codec-contract/0", "schema"),
        (("schema", "special_tokens", "ESC"), 99, "schema"),
        (("schema", "reserved_layout", "reserved_token_count"), 256, "schema"),
        (("schema", "records", "CarriedState"), [], "schema"),
        (("format",), "mst-artifact/0", "format"),
        (("artifact", "state_schema_version"), "unit-state/0", "state schema"),
        (("schema",), _DELETE, "layout"),
    ],
)
def test_reload_refuses_a_schema_or_format_mismatch(
    tmp_path: Path, keys: tuple[str, ...], value: object, fragment: str
) -> None:
    path, _ = saved_artifact(tmp_path)
    identity = _rewrite(path, keys, value)
    with pytest.raises(e.ArtifactIncompatible, match=fragment):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


@pytest.mark.parametrize(
    ("keys", "value", "fragment"),
    [
        (("artifact",), [], "artifact: expected an object"),
        (("artifact", "artifact_version"), 7, "artifact_version"),
        (("artifact", "fit_window", "start"), {"$datetime": "UNIT"}, "fit_window"),
        (("artifact", "fit_window", "start"), "2000-01-03T00:00:00+00:00", "fit_window"),
        (("artifact", "fit_window", "start"), {"$datetime": "2000-01-03T00:00:00"}, "UTC"),
        (("artifact", "config", "field_atom", "fields", 0, "parameters", 0), ["p"], "fields"),
        (
            ("artifact", "config", "field_atom", "fields", 0, "parameters", 0, 1),
            {"$decimal": "UNIT"},
            "fields",
        ),
        (("artifact", "price_basis"), "UNIT", "price_basis"),
        (("artifact", "alphabets", 0, "entries", 0, "upper"), -1.0, "entries"),
        (("artifact", "alphabets", 0, "fit_escape_counts"), [0], "fit_escape_counts"),
        (("artifact", "alphabets"), {"UNIT": 0}, "alphabets"),
        (("artifact", "vocabulary", "entries", 4, "score"), "UNIT", "score"),
        (("artifact", "vocabulary"), [], "vocabulary"),
        (("artifact", "vocabulary", "unit_extra"), 0, "vocabulary"),
        (("artifact", "grammar", "field_rules", 0, "states"), "missing", "states"),
        (("artifact", "config", "calendar"), {"$unbound": False}, "calendar"),
        (("artifact", "config", "calendar", "metadata_only"), 1, "calendar"),
        (("artifact", "config", "decode", "residual_precision"), 5, "residual_precision"),
        (("artifact", "config", "field_atom", "mid_scale"), 5, "mid_scale"),
        (("artifact", "fitted_parameters", 0, "values", 0), 1, "fitted_parameters"),
        (("artifact", "vocabulary", "entries", 0, "tier"), True, "canonical"),
        (("artifact", "provenance"), {}, "canonical"),
    ],
)
def test_reload_refuses_an_ill_typed_or_non_canonical_payload(
    tmp_path: Path, keys: tuple[str | int, ...], value: object, fragment: str
) -> None:
    path, _ = saved_artifact(tmp_path)
    identity = _rewrite(path, keys, value)
    with pytest.raises(e.ArtifactIncompatible, match=fragment):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


def test_reload_refuses_a_non_finite_payload_token(tmp_path: Path) -> None:
    path, _ = saved_artifact(tmp_path)
    payload, provenance, _ = path.read_bytes().split(b"\n")
    assert payload.count(b'"values":[0.5,-0.5]') == 1
    nan = payload.replace(b'"values":[0.5,-0.5]', b'"values":[NaN,-0.5]')
    path.write_bytes(nan + b"\n" + provenance + b"\n")
    identity = c.ArtifactId(VERSION, hashlib.sha256(nan).hexdigest())
    with pytest.raises(e.ArtifactIncompatible, match="canonical"):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


def test_reload_refuses_non_canonical_payload_formatting(
    tmp_path: Path,
) -> None:
    path, _ = saved_artifact(tmp_path)
    payload, provenance, _ = path.read_bytes().split(b"\n")
    spaced = json.dumps(json.loads(payload), sort_keys=True).encode("ascii")
    path.write_bytes(spaced + b"\n" + provenance + b"\n")
    identity = c.ArtifactId(VERSION, hashlib.sha256(spaced).hexdigest())
    with pytest.raises(e.ArtifactIncompatible, match="canonical"):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        (b"", "layout"),
        (b"{}", "layout"),
        (b"{}\n{}\n{}\n", "layout"),
        (b"{}\n{}\nUNIT", "layout"),
        (b"UNIT\n{}\n", "JSON"),
        (b"[]\n{}\n", "layout"),
        (b"\xff\n{}\n", "JSON"),
    ],
)
def test_reload_refuses_a_malformed_file(tmp_path: Path, raw: bytes, fragment: str) -> None:
    path = tmp_path / "unit.mst"
    path.write_bytes(raw)
    identity = c.ArtifactId(VERSION, hashlib.sha256(raw.split(b"\n")[0]).hexdigest())
    with pytest.raises(e.ArtifactIncompatible, match=fragment):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


@pytest.mark.parametrize(
    ("provenance", "fragment"),
    [(b"UNIT", "JSON"), (b'{"UNIT":0}', "provenance"), (b"[]", "provenance")],
)
def test_reload_refuses_malformed_provenance(
    tmp_path: Path, provenance: bytes, fragment: str
) -> None:
    path, identity = saved_artifact(tmp_path)
    payload = path.read_bytes().split(b"\n")[0]
    path.write_bytes(payload + b"\n" + provenance + b"\n")
    with pytest.raises(e.ArtifactIncompatible, match=fragment):
        a.load_artifact(path, expected=identity, max_bytes=MAX_BYTES)


# --- bounded load: a required keyword byte bound ------------------------------------------


@pytest.mark.parametrize("max_bytes", [True, False, 0, -1, 1.5, "64", None])
def test_load_refuses_a_bound_that_is_not_a_positive_int_before_any_file_access(
    tmp_path: Path, max_bytes: Any
) -> None:
    absent = tmp_path / "absent.mst"  # opening it would raise FileNotFoundError, an OSError
    with pytest.raises(e.UnsupportedSetting, match="max_bytes"):
        a.load_artifact(absent, expected=c.ArtifactId(VERSION, SHA), max_bytes=max_bytes)


def test_load_accepts_a_file_of_exactly_max_bytes(tmp_path: Path) -> None:
    path, identity = saved_artifact(tmp_path)
    size = path.stat().st_size
    assert a.load_artifact(path, expected=identity, max_bytes=size) == neutral_artifact()


def test_load_refuses_a_file_over_max_bytes_before_parsing_its_content(tmp_path: Path) -> None:
    path, identity = saved_artifact(tmp_path)
    with pytest.raises(e.ResourceLimitExceeded):
        a.load_artifact(path, expected=identity, max_bytes=path.stat().st_size - 1)
    body = b"UNIT not an artifact"  # parsing it would refuse with ArtifactIncompatible instead
    malformed = tmp_path / "malformed.mst"
    malformed.write_bytes(body)
    with pytest.raises(e.ResourceLimitExceeded):
        a.load_artifact(malformed, expected=identity, max_bytes=len(body) - 1)


def test_load_bounds_the_read_when_fstat_under_reports_the_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, identity = saved_artifact(tmp_path)
    size = path.stat().st_size
    fstat = os.fstat
    descriptors: list[object] = []

    def under_reporting_fstat(fd: int) -> os.stat_result:
        descriptors.append(fd)
        real = fstat(fd)
        return os.stat_result((*real[: stat.ST_SIZE], 0, *real[stat.ST_SIZE + 1 : 10]))

    monkeypatch.setattr(os, "fstat", under_reporting_fstat)
    with pytest.raises(e.ResourceLimitExceeded):
        a.load_artifact(path, expected=identity, max_bytes=size - 1)
    assert descriptors
    assert all(isinstance(fd, int) for fd in descriptors)


class _ReadSpy:
    """The opened artifact file, recording the size of every read request."""

    def __init__(self, stream: IO[bytes]) -> None:
        self.stream = stream
        self.reads: list[int] = []

    def __enter__(self) -> _ReadSpy:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stream.close()

    def fileno(self) -> int:
        return self.stream.fileno()

    def read(self, size: int = -1) -> bytes:
        self.reads.append(size)
        return self.stream.read(size)


def test_load_checks_the_size_before_reading_and_caps_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, identity = saved_artifact(tmp_path)
    size = path.stat().st_size
    opened: list[_ReadSpy] = []
    real_open = Path.open

    def spying_open(self: Path, *args: Any, **kwargs: Any) -> _ReadSpy:
        opened.append(_ReadSpy(real_open(self, *args, **kwargs)))
        return opened[-1]

    monkeypatch.setattr(Path, "open", spying_open)
    with pytest.raises(e.ResourceLimitExceeded):
        a.load_artifact(path, expected=identity, max_bytes=size - 1)
    assert [spy.reads for spy in opened] == [[]]  # opened once, nothing read
    assert a.load_artifact(path, expected=identity, max_bytes=size) == neutral_artifact()
    assert [spy.reads for spy in opened] == [[], [size + 1]]  # one read, capped at max_bytes + 1


# --- configuration compatibility ----------------------------------------------------------


def test_require_compatible_accepts_the_recorded_configuration_identity() -> None:
    artifact = neutral_artifact(calendar=a.us_equity_regular_session())
    calendar = a.us_equity_regular_session()
    assert (
        a.require_compatible(
            artifact, calendar=calendar, config_sha256=c.config_sha256(artifact.config)
        )
        is None
    )


def test_require_compatible_refuses_a_configuration_mismatch() -> None:
    artifact = neutral_artifact(calendar=a.us_equity_regular_session())
    changed = dataclasses.replace(artifact.config, reference_id="UNIT-OTHER")
    for identity in (SHA, c.config_sha256(changed)):
        with pytest.raises(e.ConfigMismatch):
            a.require_compatible(
                artifact, calendar=a.us_equity_regular_session(), config_sha256=identity
            )


# --- IF-2 listing -------------------------------------------------------------------------

# Hand-derived from neutral_artifact(): four ATOM entries for body atoms 0..3, then one learned
# PARTIAL_STATE entry over body atoms 0 and 1.
EXPECTED_LISTING = (
    "# MST vocabulary listing (IF-2)\n"
    'artifact_version\t"unit-artifact/1"\n'
    'tokenizer_id\t"unit-tokenizer"\n'
    "requested_k\t517\n"
    "achieved_size\t517\n"
    "exhausted\tfalse\n"
    "token_id\ttier\tatoms\tfit_count\trank\tscore\n"
    "512\tATOM\tbody:0\t1\t0\tnull\n"
    "513\tATOM\tbody:1\t1\t1\tnull\n"
    "514\tATOM\tbody:2\t1\t2\tnull\n"
    "515\tATOM\tbody:3\t1\t3\tnull\n"
    "516\tPARTIAL_STATE\tbody:0 body:1\t2\t4\t0.25\n"
)


def test_listing_shows_id_tier_atoms_count_rank_and_score_per_entry() -> None:
    assert a.render_artifact_listing(neutral_artifact()) == EXPECTED_LISTING


def test_listing_is_deterministic_and_outside_the_payload() -> None:
    listing = a.render_artifact_listing(neutral_artifact())
    assert listing == a.render_artifact_listing(neutral_artifact(order=_reversed))
    assert listing == a.render_artifact_listing(
        neutral_artifact(provenance=neutral_provenance("UNIT-REV-B"))
    )
    assert b"vocabulary listing" not in a.artifact_payload(neutral_artifact())


def test_listing_follows_vocabulary_changes() -> None:
    artifact = neutral_artifact()
    entries = artifact.vocabulary.entries
    reranked = dataclasses.replace(entries[4], rank=9, fit_count=3, score=None)
    changed = dataclasses.replace(
        artifact, vocabulary=dataclasses.replace(artifact.vocabulary, entries=entries[:4])
    )
    assert a.render_artifact_listing(changed).splitlines() == EXPECTED_LISTING.splitlines()[:-1]
    changed = dataclasses.replace(
        artifact,
        vocabulary=dataclasses.replace(artifact.vocabulary, entries=(*entries[:4], reranked)),
    )
    last = a.render_artifact_listing(changed).splitlines()[-1]
    assert last == "516\tPARTIAL_STATE\tbody:0 body:1\t3\t9\tnull"


def test_listing_escapes_header_text_so_rows_cannot_be_injected() -> None:
    artifact = dataclasses.replace(neutral_artifact(), tokenizer_id="unit\n516\tATOM\t")
    lines = a.render_artifact_listing(artifact).splitlines()
    assert len(lines) == len(EXPECTED_LISTING.splitlines())
    assert lines[2] == 'tokenizer_id\t"unit\\n516\\tATOM\\t"'
