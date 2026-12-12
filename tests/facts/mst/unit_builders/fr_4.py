"""UNIT builders shared with other FR test modules, moved verbatim from ``test_fr_4``."""

from __future__ import annotations

from liq.features.market_state_tokenizer import contracts as c

from .fr_1 import REQUIRED_PRIMITIVES, F, spec


def _states(field_id: c.FieldId, start: int) -> tuple[c.StateAtom, ...]:
    declared = spec(field_id).typed_states
    ordered = [state for state in c.AtomState if state in declared]
    return tuple(c.StateAtom(start + i, state) for i, state in enumerate(ordered))


BODY_STATES = _states(F.BODY, 5)  # WARM_UP, UNINITIALIZED, UNDEFINED at 5..7


BODY_ALPHABET = c.FieldAlphabet(
    F.BODY,
    (
        c.OrdinaryBin(0, 2.0, 6.0, 4.0),
        c.OrdinaryBin(1, 6.0, 10.0, 8.0),
        c.OrdinaryBin(2, 10.0, 14.0, 12.0),
        c.OrdinaryBin(3, 14.0, 18.0, 16.0),
        c.PointMassAtom(4, 0.0),
        *BODY_STATES,
    ),
    (0, 0),
    (),
    False,
)  # UNIT


def _alphabets() -> tuple[c.FieldAlphabet, ...]:
    return tuple(
        BODY_ALPHABET if f is F.BODY else c.FieldAlphabet(f, _states(f, 0), (0, 0), (), False)
        for f in REQUIRED_PRIMITIVES
    )
