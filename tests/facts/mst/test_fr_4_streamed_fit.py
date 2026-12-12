"""FR-4 alphabets fitted chunk by chunk are byte-identical to the all-in-memory fit.

Every number here is a made-up UNIT number, not market data.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from liq.features.market_state_tokenizer import artifact as a
from liq.features.market_state_tokenizer import atoms
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

from .test_fr_4 import EVEN, SPREAD, UNINIT, WINDOW, _config_with_body, bar_fields
from .unit_builders.fr_1 import (
    REQUIRED_PRIMITIVES,
    T0,
    F,
    S,
    bind,
    config,
    context,
    spec,
    typed,
    value,
)
from .unit_builders.fr_14 import neutral_artifact


def _numeric_bar(n: int, *, first: bool) -> c.BarFields:
    """Every active primitive numeric (or typed every fifth bar), keyed off ``n``."""
    number = float(n % 17) - 8.0 + (n % 3) * 0.25

    def slot(field_id: c.FieldId, offset: float) -> c.FieldValue:
        return typed(S.UNDEFINED) if n % 5 == 4 else value(number * offset)

    record = c.PrimitiveRecord(
        context(first=first, symbol=f"UNIT{n // 60}", start=T0 + timedelta(minutes=5 * (n % 200))),
        intraday_gap=None if first else slot(F.INTRADAY_GAP, 0.5),
        overnight_gap=slot(F.OVERNIGHT_GAP, 2.0) if first else None,
        body=slot(F.BODY, 1.0),
        upper_wick=value(abs(number)),
        lower_wick=slot(F.LOWER_WICK, -1.5),
        volume=UNINIT if n % 7 == 0 else value(float(n % 11)),
        bar_vwap_offset=None,
        relative_spread=None,
        top_of_book_imbalance=None,
        mid_change=None,
        halt_transition=None,
    )
    return c.BarFields(record, (), False)


_ZEROS = [value(0.0)] * 6 + [value(1e-7), value(-2e-7)]  # -2e-7 canonicalizes to -0.0
_TAPES: dict[str, tuple[list[c.BarFields], c.MstConfig, bool]] = {
    # name: (records, config, holds both signs of a canonical zero in one field)
    "masses-tails-typed": (
        [bar_fields(v) for v in (*_ZEROS, *(value(float(i)) for i in range(1, 21)))]
        + [bar_fields(typed(S.UNDEFINED))] * 6,
        config(),
        True,
    ),
    "right-closed": (
        [bar_fields(value(float(i))) for i in range(1, 21)],
        _config_with_body(tie_equality=c.EdgeInclusivity.RIGHT_CLOSED),
        False,
    ),
    "coincident-edges": (
        [bar_fields(value(v)) for v in (1.0, *[2.0] * 7, 3.0, 4.0)],
        _config_with_body(point_mass_share_threshold=Decimal("1")),
        False,
    ),
    "point-mass-only": ([bar_fields(value(0.0))] * 4, config(), False),
    "typed-only": ([bar_fields(UNINIT), bar_fields(typed(S.UNDEFINED))], config(), False),
    "merged-width": (
        [bar_fields(value(n)) for n in (*SPREAD, *[-5.0] * 4)] + [bar_fields(typed(S.UNDEFINED))],
        _config_with_body(min_bin_width=Decimal(1)),
        False,
    ),
    "even-budget-five": (
        [bar_fields(value(n)) for n in EVEN],
        _config_with_body(min_bin_width=Decimal(8), atom_budget_ordinary=5),
        False,
    ),
    "every-primitive": (
        [_numeric_bar(n, first=n % 13 == 0) for n in range(240)],
        config(),
        False,
    ),
}


def _chunkings(records: list[c.BarFields]) -> dict[str, list[list[c.BarFields]]]:
    per_symbol: dict[str, list[c.BarFields]] = {}
    for record in records:
        per_symbol.setdefault(record.primitive.context.symbol, []).append(record)
    thirds = max(1, len(records) // 3)
    return {
        "one-chunk": [records],
        "one-record-per-chunk": [[record] for record in records],
        "uneven-with-empties": [
            [],
            *(records[i : i + thirds] for i in range(0, len(records), thirds)),
            [],
        ],
        "one-symbol-per-chunk": list(per_symbol.values()),  # each symbol's records are contiguous
    }


def _streamed(
    chunks: Sequence[Sequence[c.BarFields]], cfg: c.MstConfig
) -> tuple[c.FieldAlphabet, ...]:
    fit = atoms.AlphabetFit(bind(cfg), fit_window=_window())
    for chunk in chunks:
        fit.add(chunk)
    return fit.finish()


def _window() -> c.FitWindow:
    return c.FitWindow(WINDOW.start, WINDOW.start + timedelta(days=1))


def _bytes(alphabets: tuple[c.FieldAlphabet, ...]) -> bytes:
    return c.canonical_json(alphabets)


@pytest.mark.parametrize("tape", sorted(_TAPES))
def test_streamed_chunks_in_record_order_reproduce_the_fit_byte_for_byte(tape: str) -> None:
    records, cfg, _ = _TAPES[tape]
    expected = atoms.fit_alphabets(records, bind(cfg), fit_window=_window())
    for name, chunks in _chunkings(records).items():
        assert [r for chunk in chunks for r in chunk] == records, name
        got = _streamed(chunks, cfg)
        assert got == expected, name
        assert _bytes(got) == _bytes(expected), name


@pytest.mark.parametrize(
    "tape", sorted(name for name, (*_, signed) in _TAPES.items() if not signed)
)
def test_without_mixed_signed_zeros_chunk_order_does_not_matter(tape: str) -> None:
    records, cfg, _ = _TAPES[tape]
    expected = _bytes(atoms.fit_alphabets(records, bind(cfg), fit_window=_window()))
    per_symbol: dict[str, list[c.BarFields]] = {}
    for record in records:
        per_symbol.setdefault(record.primitive.context.symbol, []).append(record)
    groups = list(per_symbol.values())
    for chunks in (groups, groups[::-1], [[r] for r in reversed(records)]):
        assert _bytes(_streamed(chunks, cfg)) == expected


def test_record_order_reaches_the_bytes_only_through_the_sign_of_a_canonical_zero() -> None:
    records, cfg, _ = _TAPES["masses-tails-typed"]
    forward = _streamed([records], cfg)
    backward = _streamed([records[::-1]], cfg)
    assert forward == backward  # -0.0 == 0.0, so the alphabets compare equal ...
    assert _bytes(forward) != _bytes(backward)  # ... but the first-seen zero's sign is kept
    masses = [x for x in backward[2].entries if isinstance(x, c.PointMassAtom)]
    assert [str(m.value) for m in masses] == ["-0.0"]


def test_the_saved_artifact_bytes_are_identical(tmp_path: Path) -> None:
    records, cfg, _ = _TAPES["every-primitive"]
    whole = atoms.fit_alphabets(records, bind(cfg), fit_window=_window())
    streamed = _streamed([[r] for r in records], cfg)
    paths = []
    for name, alphabets in (("whole", whole), ("streamed", streamed)):
        artifact = dataclasses.replace(neutral_artifact(), config=cfg, alphabets=alphabets)
        path = tmp_path / f"{name}.mst"
        a.save_artifact(artifact, path)
        paths.append(path)
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_finish_is_repeatable_and_more_chunks_extend_the_population() -> None:
    records, cfg, _ = _TAPES["every-primitive"]
    fit = atoms.AlphabetFit(bind(cfg), fit_window=_window())
    fit.add(records[:100])
    assert _bytes(fit.finish()) == _bytes(fit.finish())
    assert fit.finish() == atoms.fit_alphabets(records[:100], bind(cfg), fit_window=_window())
    fit.add(records[100:])
    assert _bytes(fit.finish()) == _bytes(
        atoms.fit_alphabets(records, bind(cfg), fit_window=_window())
    )


def test_an_empty_stream_fits_like_an_empty_record_list() -> None:
    cfg = config()
    expected = atoms.fit_alphabets([], bind(cfg), fit_window=_window())
    assert _bytes(atoms.AlphabetFit(bind(cfg), fit_window=_window()).finish()) == _bytes(expected)


def test_a_refused_chunk_leaves_the_accumulated_population_unchanged() -> None:
    cfg = config((*(spec(f) for f in REQUIRED_PRIMITIVES), spec(F.REGIME)))
    records = [
        bar_fields(value(float(i)), conditioning=((F.REGIME, value(float(i) / 2)),))
        for i in range(30)
    ]
    fit = atoms.AlphabetFit(bind(cfg), fit_window=_window())
    fit.add(records[:20])
    before = _bytes(fit.finish())
    late = dataclasses.replace(
        records[0],
        primitive=dataclasses.replace(
            records[0].primitive, context=context(start=T0 + timedelta(days=2))
        ),
    )
    with pytest.raises(e.FitWindowViolation):
        fit.add([*records[20:], late])  # the window is checked before any value is taken
    no_regime = bar_fields(value(99.0))
    with pytest.raises(e.SchemaMismatch):
        fit.add([*records[20:], no_regime])  # the slot fails after earlier bars were read
    assert _bytes(fit.finish()) == before
    fit.add(records[20:])
    assert _bytes(fit.finish()) == _bytes(
        atoms.fit_alphabets(records, bind(cfg), fit_window=_window())
    )


def test_the_accumulator_refuses_settings_like_the_fit() -> None:
    cfg = _config_with_body(atom_budget_point_mass=c.UNBOUND)
    with pytest.raises(e.UnboundSetting):
        atoms.AlphabetFit(bind(cfg), fit_window=_window())
    fit = atoms.AlphabetFit(bind(config()), fit_window=_window())
    fit.add([bar_fields(value(float(v))) for v in (0, 0, 1, 1, 2, 2, 3, 3)])  # four masses
    with pytest.raises(e.AtomBudgetExceeded):
        fit.finish()
