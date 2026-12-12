"""UNIT tests for FR-21 declared market-calendar profiles and calendar refusal.

Source-free: profiles are metadata only; no financial series is constructed for any profile.
24x5/24x7 encoding acceptance needs admitted real fixtures and is not claimed here.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path

import pytest

from liq.features.market_state_tokenizer import artifact as a
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

from .unit_builders.fr_14 import SHA, UNIT_CALENDAR, neutral_artifact


@pytest.mark.parametrize("name", ["us_equity_regular_session", "declared_calendar_profiles"])
def test_calendar_entry_points_match_the_contract_signatures(name: str) -> None:
    implemented = inspect.signature(getattr(a, name), eval_str=True)
    assert implemented == inspect.signature(getattr(c, name), eval_str=True)


def _by_kind(kind: c.CalendarKind) -> c.CalendarProfile:
    (profile,) = [p for p in a.declared_calendar_profiles() if p.kind is kind]
    return profile


# --- declared profiles --------------------------------------------------------------------


def test_v1_ships_the_encodable_us_equity_regular_session_profile() -> None:
    profile = a.us_equity_regular_session()
    assert profile == a.us_equity_regular_session()
    assert profile.kind is c.CalendarKind.REGULAR_SESSION
    assert profile.metadata_only is False
    assert profile.bar_minutes == 5  # TC-1 five-minute bars
    assert profile.exchange_timezone == "America/New_York"
    assert profile.session_clock_id == "XNYS"  # liq-data's exchange_calendars session clock
    assert profile.unavailable_prerequisites == frozenset()
    assert profile.profile_id


def test_declared_profiles_add_metadata_only_24x5_and_24x7() -> None:
    profiles = a.declared_calendar_profiles()
    assert isinstance(profiles, tuple)
    assert profiles == a.declared_calendar_profiles()
    assert profiles[0] == a.us_equity_regular_session()
    assert sorted(p.kind.value for p in profiles) == sorted(k.value for k in c.CalendarKind)
    assert len({p.profile_id for p in profiles}) == len(profiles)
    for kind in (c.CalendarKind.TWENTY_FOUR_FIVE, c.CalendarKind.TWENTY_FOUR_SEVEN):
        profile = _by_kind(kind)
        assert profile.metadata_only is True
        assert profile.bar_minutes == 5
        assert profile.profile_id and profile.exchange_timezone and profile.session_clock_id


def test_24x5_profile_declares_absent_consolidated_volume_explicitly() -> None:
    profile = _by_kind(c.CalendarKind.TWENTY_FOUR_FIVE)
    assert c.DataPrerequisite.CONSOLIDATED_VOLUME in profile.unavailable_prerequisites


def test_us_equity_profile_bounds_the_session_minute_domain() -> None:
    # XNYS 09:30-16:00 is 390 minutes, so the last five-minute bar starts at minute 385.
    assert a.us_equity_regular_session().max_session_minute == 385


@pytest.mark.parametrize(
    "kind",
    [c.CalendarKind.TWENTY_FOUR_FIVE, c.CalendarKind.TWENTY_FOUR_SEVEN],
    ids=["24x5", "24x7"],
)
def test_metadata_only_profiles_declare_no_session_minute_domain(
    kind: c.CalendarKind,
) -> None:
    assert _by_kind(kind).max_session_minute is None


# --- the artifact records its calendar ----------------------------------------------------


@pytest.mark.parametrize("kind", list(c.CalendarKind))
def test_artifact_records_and_reloads_its_calendar_profile(
    tmp_path: Path, kind: c.CalendarKind
) -> None:
    profile = _by_kind(kind)
    artifact = neutral_artifact(calendar=profile)
    recorded = json.loads(a.artifact_payload(artifact))["artifact"]["config"]["calendar"]
    assert recorded == json.loads(c.canonical_json(profile))
    assert recorded["unavailable_prerequisites"] == sorted(
        p.value for p in profile.unavailable_prerequisites
    )
    identity = a.save_artifact(artifact, tmp_path / "unit.mst")
    bound = 1 << 20  # TEST-ONLY engineering load bound
    loaded = a.load_artifact(tmp_path / "unit.mst", expected=identity, max_bytes=bound)
    assert loaded.config.calendar == profile


# --- calendar refusal ---------------------------------------------------------------------


def _check(artifact: c.MstArtifact, calendar: c.CalendarProfile) -> None:
    a.require_compatible(
        artifact, calendar=calendar, config_sha256=c.config_sha256(artifact.config)
    )


def test_require_compatible_accepts_the_recorded_us_equity_profile() -> None:
    profile = a.us_equity_regular_session()
    _check(neutral_artifact(calendar=profile), profile)


# One UNIT change per CalendarProfile field; a new contract field fails the lookup below.
CHANGES: dict[str, object] = {
    "profile_id": "UNIT-OTHER",
    "kind": c.CalendarKind.TWENTY_FOUR_SEVEN,
    "exchange_timezone": "UTC",
    "bar_minutes": 1,  # TEST-ONLY
    "session_clock_id": "UNIT-CLOCK",
    "unavailable_prerequisites": frozenset({c.DataPrerequisite.QUOTES}),
    "metadata_only": True,
    "max_session_minute": 384,  # TEST-ONLY
}


@pytest.mark.parametrize("name", [item.name for item in dataclasses.fields(c.CalendarProfile)])
def test_require_compatible_refuses_any_calendar_difference(name: str) -> None:
    profile = a.us_equity_regular_session()
    other = dataclasses.replace(profile, **{name: CHANGES[name]})
    assert other != profile
    with pytest.raises(e.CalendarMismatch):
        _check(neutral_artifact(calendar=profile), other)


def test_require_compatible_refuses_another_declared_profile() -> None:
    artifact = neutral_artifact(calendar=a.us_equity_regular_session())
    for profile in a.declared_calendar_profiles()[1:]:
        with pytest.raises(e.CalendarMismatch):
            _check(artifact, profile)


def test_require_compatible_refuses_an_undeclared_profile_even_when_recorded() -> None:
    with pytest.raises(e.CalendarMismatch, match="declared"):
        _check(neutral_artifact(calendar=UNIT_CALENDAR), UNIT_CALENDAR)


@pytest.mark.parametrize(
    "kind", [c.CalendarKind.TWENTY_FOUR_FIVE, c.CalendarKind.TWENTY_FOUR_SEVEN]
)
def test_require_compatible_refuses_metadata_only_profiles(kind: c.CalendarKind) -> None:
    profile = _by_kind(kind)
    with pytest.raises(e.CalendarMismatch, match="metadata-only"):
        _check(neutral_artifact(calendar=profile), profile)


def test_require_compatible_refuses_an_unbound_recorded_calendar() -> None:
    with pytest.raises(e.UnboundSetting) as caught:
        _check(neutral_artifact(calendar=c.UNBOUND), a.us_equity_regular_session())
    assert caught.value.settings == ("config.calendar",)


def test_calendar_refusal_precedes_configuration_refusal() -> None:
    artifact = neutral_artifact(calendar=a.us_equity_regular_session())
    other = a.declared_calendar_profiles()[1]
    with pytest.raises(e.CalendarMismatch):
        a.require_compatible(artifact, calendar=other, config_sha256=SHA)
