from dataclasses import replace
from datetime import date, timedelta

import pytest

from liq.features.market_state_tokenizer.contracts import (
    AtomState,
    CarriedState,
    StateComponent,
    StateEntry,
)
from liq.features.market_state_tokenizer.errors import SchemaMismatch
from liq.features.market_state_tokenizer.run_windows import (
    Opportunity,
    opportunities,
    state_at_run_start,
)

FULL = (True,) * 78
SHORT = (True,) * 42
EMPTY = (False,) * 78


def test_adjacent_return_count_is_strictly_prior_and_never_bridges_a_gap() -> None:
    broken = (True, True, False, True, True, True) + EMPTY[6:]
    first, second, third = opportunities((broken, FULL, FULL))
    assert first[:6] == (
        Opportunity(1, 0, 0),
        Opportunity(2, 0, 0),
        Opportunity(0, 1, 0),
        Opportunity(1, 1, 0),
        Opportunity(2, 1, 0),
        Opportunity(3, 2, 0),
    )
    assert second[0] == Opportunity(1, 3, 1)
    assert second[1] == Opportunity(2, 3, 1)
    assert second[2] == Opportunity(3, 4, 0)
    assert third[0] == Opportunity(1, 78, 2)
    assert not third[-1].ready


def test_same_slot_ages_out_on_the_twenty_first_prior_scheduled_date() -> None:
    tape = (FULL,) * 10 + (EMPTY,) * 9 + (SHORT, FULL, EMPTY, FULL)
    result = opportunities(tape)
    assert result[19][27] == Opportunity(28, 78, 10)
    assert result[20][41].prior_volumes == 11
    assert result[20][42].prior_volumes == 10
    assert result[21][42].prior_volumes == 10
    assert result[22][42].prior_volumes == 9
    assert result[22][41].ready and not result[22][42].ready
    assert result[:20] == opportunities(tape[:20])


def test_each_partition_and_every_new_run_start_with_empty_local_state() -> None:
    tape = (*((FULL,) * 10), (False,) + FULL[1:])
    latest = opportunities(tape)[-1]
    assert not latest[27].ready and latest[28].ready
    assert opportunities(tape[-1:])[0][28] == Opportunity(28, 26, 0)
    assert state_at_run_start(None, ()) is None


def test_projection_retains_only_scale_and_the_scheduled_slot_keys() -> None:
    days = tuple(date(2000, 1, 1) + timedelta(days=i) for i in range(22))

    def label(component: StateComponent, key: str = "") -> StateEntry:
        return StateEntry(component, key, AtomState.UNINITIALIZED, (), 0)

    volume = StateComponent.SLOT_VOLUME_BASELINE
    scale = label(StateComponent.INTRADAY_SCALE)
    keys = [label(volume, f"5@{day}") for day in days]
    entries = (
        scale,
        *keys,
        label(StateComponent.PREVIOUS_CLOSE, "old"),
        label(StateComponent.PREVIOUS_SESSION_CLOSE, "old"),
        label(StateComponent.OVERNIGHT_SCALE, "old"),
        label(StateComponent.ATR),
        label(StateComponent.ADX),
        label(StateComponent.EMA),
        label(StateComponent.RSI),
    )
    state = CarriedState("layout", "UNIT", "fields", "clock", "carry", None, entries)
    reset = state_at_run_start(state, days)
    assert reset is not None
    assert replace(reset, entries=entries) == state
    assert [e for e in reset.entries if e.component == volume] == keys[1:]
    assert [e for e in reset.entries if e.component != volume] == [
        scale,
        label(StateComponent.PREVIOUS_CLOSE),
        label(StateComponent.PREVIOUS_SESSION_CLOSE),
        label(StateComponent.OVERNIGHT_SCALE),
    ]
    for invalid in ((), days[:-1], tuple(reversed(days)), days + days[-1:]):
        with pytest.raises(SchemaMismatch):
            state_at_run_start(state, invalid)


@pytest.mark.parametrize("bad", [(True,) * 77, (False,) * 41, (1,) * 78])
def test_only_complete_schedule_tapes_are_accepted(bad: tuple[bool, ...]) -> None:
    with pytest.raises(SchemaMismatch):
        opportunities((bad,))
