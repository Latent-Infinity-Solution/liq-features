"""Adapter from the liq-data daily-context report to contract context observations (FR-29).

liq-data reports completed-session eligibility as a typed unavailable context: it carries no
close or SMA value. Each reported session therefore becomes one UNAVAILABLE observation,
available at the report's cutoff, whose reason is the session's eligibility reason (or the
report's own reason for an eligible session) and whose lineage digest binds the input receipt,
context settings, session clock, cutoff and session bounds.

The adapter also checks every bar context it serves against that session clock: the context's
session is reported, its ``previous_session_date`` is the clock's previous session, its
``session_minute`` equals whole minutes from the session open to ``bar_start``, and a bar at
minute 0 is the session-first bar. The last rule is the converse of
the contract's session-first check (session-first implies minute 0), left by the contract to this
adapter.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import timedelta

from liq.data.market_state_tokenizer import UnavailableContext

from .contracts import AtomState, BarContext, DailyContextObservation, canonical_json
from .errors import SchemaMismatch

_MINUTE = timedelta(minutes=1)


def _check_clock(report: UnavailableContext, symbol: str, contexts: Sequence[BarContext]) -> None:
    clock = {session.session: session for session in report.sessions}
    for context in contexts:
        if context.symbol != symbol:
            raise SchemaMismatch("every context must belong to the report's symbol")
        if context.session_date not in clock:
            raise SchemaMismatch(f"session {context.session_date} is not in the report")
        session = clock[context.session_date]
        if context.previous_session_date != session.previous_session:
            raise SchemaMismatch("previous_session_date disagrees with the liq-data session clock")
        offset = context.bar_start - session.open
        if offset < timedelta(0) or offset % _MINUTE or offset // _MINUTE != context.session_minute:
            raise SchemaMismatch("session_minute disagrees with the liq-data session clock")
        if context.session_minute == 0 and not context.session_first:
            raise SchemaMismatch("the session-origin bar must be session-first (converse of R11)")


def daily_context_observations(
    report: UnavailableContext, *, symbol: str, contexts: Sequence[BarContext]
) -> tuple[DailyContextObservation, ...]:
    """Map a typed-unavailable report to one observation per session, after the clock checks."""
    days = [session.session for session in report.sessions]
    if len(set(days)) != len(days):  # the clock would collapse onto one of the repeats
        raise SchemaMismatch("the daily-context report repeats a session date")
    _check_clock(report, symbol, contexts)
    identity = (report.receipt_sha256, report.settings_sha256, report.clock_id, report.cutoff)
    return tuple(
        DailyContextObservation(
            symbol=symbol,
            session_date=session.session,
            available_at=report.cutoff,
            close=None,
            status=AtomState.UNAVAILABLE,
            reason=",".join(r.value for r in session.reasons) or report.reason.value,
            lineage_sha256=hashlib.sha256(
                canonical_json((*identity, session.session, session.open, session.close))
            ).hexdigest(),
        )
        for session in report.sessions
    )
