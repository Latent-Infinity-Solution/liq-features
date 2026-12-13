from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from itertools import pairwise

from liq.features.market_state_tokenizer.contracts import (
    AtomState,
    CarriedState,
    StateComponent,
    StateEntry,
)
from liq.features.market_state_tokenizer.errors import SchemaMismatch

RETURN_WINDOW = 78
VOLUME_SESSIONS = 20
MIN_VOLUMES = 10
MIN_CONTIGUOUS = 28


@dataclass(frozen=True, slots=True)
class Opportunity:
    contiguous: int
    prior_returns: int
    prior_volumes: int

    @property
    def ready(self) -> bool:
        return (
            self.contiguous >= MIN_CONTIGUOUS
            and self.prior_returns == RETURN_WINDOW
            and self.prior_volumes >= MIN_VOLUMES
        )


def opportunities(days: Sequence[tuple[bool, ...]]) -> tuple[tuple[Opportunity, ...], ...]:
    """Count one symbol and partition. An empty session still takes its scheduled slots."""
    returns = 0
    volumes = [0] * 78
    result = []
    for index, day in enumerate(days):
        if len(day) not in (42, 78) or any(type(flag) is not bool for flag in day):
            raise SchemaMismatch("expected a complete scheduled availability tape")
        contiguous = 0
        windows = []
        for slot, admitted in enumerate(day):
            contiguous = contiguous + 1 if admitted else 0
            windows.append(Opportunity(contiguous, returns, volumes[slot]))
            if contiguous > 1:
                returns = min(RETURN_WINDOW, returns + 1)
        result.append(tuple(windows))
        for slot, admitted in enumerate(day):
            volumes[slot] += admitted
        if index >= VOLUME_SESSIONS:
            for slot, expired in enumerate(days[index - VOLUME_SESSIONS]):
                volumes[slot] -= expired
    return tuple(result)


def state_at_run_start(state: CarriedState | None, sessions: Sequence[date]) -> CarriedState | None:
    """Project a prior kernel result onto the scheduled partition through the new run's date."""
    if state is None:
        return None
    if not sessions or any(b <= a for a, b in pairwise(sessions)):
        raise SchemaMismatch("expected ordered partition dates through today")
    valid = {d.isoformat() for d in sessions}
    active = {d.isoformat() for d in sessions[-(VOLUME_SESSIONS + 1) :]}
    entries: list[StateEntry] = []
    for item in state.entries:
        if item.component in (
            StateComponent.PREVIOUS_CLOSE,
            StateComponent.PREVIOUS_SESSION_CLOSE,
            StateComponent.OVERNIGHT_SCALE,
        ):
            entries.append(StateEntry(item.component, "", AtomState.UNINITIALIZED, (), 0))
            continue
        if item.component == StateComponent.INTRADAY_SCALE:
            entries.append(item)
            continue
        if item.component == StateComponent.SLOT_VOLUME_BASELINE:
            day = item.key.partition("@")[2]
            if day not in valid:
                raise SchemaMismatch("volume state outside this partition or from a later date")
            if day in active:
                entries.append(item)
    return replace(state, entries=tuple(entries))
