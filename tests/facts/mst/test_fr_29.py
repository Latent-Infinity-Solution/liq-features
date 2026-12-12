"""UNIT tests for the daily-context adapter (liq-data report -> DailyContextObservation).

Source-free: the liq-data report is built directly from neutral UTC timestamps, session dates,
bucket counts and neutral digests; it carries no price. Bar contexts are single neutral UNIT
records. The adapter enforces the converse session-first rule (a bar at its session's origin is
the session-first bar) and the context's previous-session date against the report's session clock.
"""

from __future__ import annotations

import dataclasses
import re
from datetime import datetime, timedelta

import pytest

from liq.data.market_state_tokenizer import ContextReason, SessionEligibility, UnavailableContext
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import daily_context, fields
from liq.features.market_state_tokenizer import errors as e

from .unit_builders.fr_1 import (
    CLOCK_PREVIOUS,
    EARLIER,
    PRIOR,
    REQUIRED_PRIMITIVES,
    SESSION,
    T0,
    F,
    S,
    bar,
    bind,
    config,
    context,
    spec,
)

SESSION_LENGTH = timedelta(hours=6, minutes=30)  # UNIT neutral session clock
CUTOFF = T0 + timedelta(minutes=30)  # UNIT: during SESSION, after PRIOR closed


def _session(day, open_: datetime, reasons: tuple[ContextReason, ...] = ()) -> SessionEligibility:
    available = 0 if reasons else 78
    previous = CLOCK_PREVIOUS[day]  # the UNIT clock's previous session
    return SessionEligibility(day, previous, open_, open_ + SESSION_LENGTH, 78, available, reasons)


SESSIONS = (
    _session(PRIOR, T0 - timedelta(days=3)),
    _session(SESSION, T0, (ContextReason.SESSION_NOT_COMPLETED,)),
)


def _report(**changes: object) -> UnavailableContext:
    report = UnavailableContext(
        receipt_sha256="a" * 64,
        settings_sha256="b" * 64,
        clock_id="UNIT-CLOCK",
        cutoff=CUTOFF,
        sessions=SESSIONS,
        eligible_sessions=1,
        reason=ContextReason.INSUFFICIENT_HISTORY,
    )  # UNIT
    return dataclasses.replace(report, **changes)


def _adapt(
    report: UnavailableContext | None = None, contexts: tuple[c.BarContext, ...] = ()
) -> tuple[c.DailyContextObservation, ...]:
    report = _report() if report is None else report
    return daily_context.daily_context_observations(report, symbol="UNIT", contexts=contexts)


def test_each_reported_session_becomes_one_typed_unavailable_observation() -> None:
    observations = _adapt()
    assert [
        (o.symbol, o.session_date, o.available_at, o.close, o.status, o.reason)
        for o in observations
    ] == [
        ("UNIT", PRIOR, CUTOFF, None, S.UNAVAILABLE, "insufficient_history"),
        ("UNIT", SESSION, CUTOFF, None, S.UNAVAILABLE, "session_not_completed"),
    ]
    digests = [o.lineage_sha256 for o in observations]
    assert all(len(d) == 64 and int(d, 16) >= 0 for d in digests)
    assert len(set(digests)) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"receipt_sha256": "c" * 64},
        {"settings_sha256": "c" * 64},
        {"clock_id": "OTHER-CLOCK"},
        {"cutoff": CUTOFF + timedelta(minutes=5)},
    ],
)
def test_lineage_binds_the_report_identity(changes: dict[str, object]) -> None:
    # FR-29: the session clock, source-finality cutoff and input identities are recorded.
    base = [o.lineage_sha256 for o in _adapt()]
    assert base == [o.lineage_sha256 for o in _adapt()]
    assert all(
        a != b
        for a, b in zip(base, (o.lineage_sha256 for o in _adapt(_report(**changes))), strict=True)
    )


def test_contexts_on_the_report_clock_are_accepted() -> None:
    contexts = (
        context(first=True, start=T0),  # the session origin, minute 0
        context(minute=5, start=T0 + timedelta(minutes=5)),
    )
    assert len(_adapt(contexts=contexts)) == 2


@pytest.mark.parametrize(
    "bad",
    [
        context(first=False, minute=0, start=T0),  # the converse rule: the origin bar is first
        context(minute=5, start=T0 + timedelta(minutes=10)),  # minute disagrees with the clock
        context(minute=5, start=T0 - timedelta(minutes=5)),  # before the session open
        context(minute=5, start=T0 + timedelta(minutes=5, seconds=30)),  # off the minute grid
        context(minute=5, start=T0 + timedelta(minutes=5), session=PRIOR - timedelta(days=1)),
        context(minute=5, start=T0 + timedelta(minutes=5), symbol="OTHER"),
    ],
)
def test_contexts_off_the_report_clock_are_refused(bad: c.BarContext) -> None:
    with pytest.raises(e.SchemaMismatch):
        _adapt(contexts=(bad,))


def test_a_previous_session_date_off_the_report_clock_is_refused() -> None:
    # The report clock's session before SESSION is PRIOR; a context naming EARLIER would let a
    # stale close or mean through as the previous session's.
    wrong = context(minute=5, start=T0 + timedelta(minutes=5), previous=EARLIER)
    with pytest.raises(e.SchemaMismatch, match="previous_session_date"):
        _adapt(contexts=(wrong,))


def _htf_config() -> c.MstConfig:
    return config((*(spec(f) for f in REQUIRED_PRIMITIVES), spec(F.HIGHER_TIMEFRAME_CONTEXT)))


def test_compute_fields_consumes_adapter_output_and_keeps_context_unavailable() -> None:
    cfg = _htf_config()
    item = bar(start=T0 + timedelta(minutes=5), minute=5)
    observations = _adapt(contexts=(item.context,))
    result = _compute(cfg, item, observations)
    (only,) = result.fields
    assert only.conditioning == ((F.HIGHER_TIMEFRAME_CONTEXT, c.FieldValue(S.UNAVAILABLE, None)),)


def _compute(
    cfg: c.MstConfig, item: c.ObservedBar, observations: tuple[c.DailyContextObservation, ...]
) -> c.FieldComputation:
    return fields.compute_fields((item,), bind(cfg), state=None, daily_context=observations)


def test_compute_fields_refuses_another_symbols_daily_observation() -> None:
    (first, _) = _adapt()
    foreign = dataclasses.replace(first, symbol="OTHER")
    with pytest.raises(e.SchemaMismatch):
        _compute(_htf_config(), bar(), (foreign,))


# --- checks written after the implementation ----------------------------------------------


def test_the_converse_refusal_names_its_rule() -> None:
    message = "the session-origin bar must be session-first (converse of R11)"
    with pytest.raises(e.SchemaMismatch, match=re.escape(message)):
        _adapt(contexts=(context(first=False, minute=0, start=T0),))


@pytest.mark.parametrize(("status", "close"), [(S.VALUE, None), (S.UNAVAILABLE, 1.0)])
def test_either_half_of_a_positive_close_is_refused(
    status: c.AtomState, close: float | None
) -> None:
    # A VALUE status alone, or a close alone (UNIT neutral 1.0), is a positive daily context.
    (first, _) = _adapt()
    observation = dataclasses.replace(first, status=status, close=close)
    with pytest.raises(e.UnsupportedSetting, match="daily_context"):
        _compute(_htf_config(), bar(), (observation,))


# --- repeated session dates -------------------------------------------------------------


def test_a_report_that_repeats_a_session_date_is_refused() -> None:
    # The clock would collapse to the last entry and two observations would emit.
    repeated = (_session(SESSION, T0), _session(SESSION, T0 + timedelta(hours=1)))
    report = _report(sessions=repeated)
    with pytest.raises(e.SchemaMismatch, match="repeats a session date"):
        _adapt(report)
    with pytest.raises(e.SchemaMismatch, match="repeats a session date"):  # before the clock checks
        _adapt(report, contexts=(context(minute=5, start=T0 + timedelta(minutes=5)),))
