"""UNIT tests for FR-4 finite atom alphabets, typed states and numeric escapes.

Fit inputs are neutral dimensionless field values attached to one neutral UNIT bar context;
they are numeric identities, not a price, volume or bar series. Settings are TEST-ONLY.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import itertools
import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import pytest

from liq.features.market_state_tokenizer import artifact as a
from liq.features.market_state_tokenizer import atoms
from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e

from .unit_builders.fr_1 import (
    NEUTRAL_SHA,
    REQUIRED_PRIMITIVES,
    T0,
    F,
    S,
    atom_settings,
    bind,
    config,
    context,
    spec,
    typed,
    value,
)
from .unit_builders.fr_4 import BODY_STATES, _alphabets, _states
from .unit_builders.fr_14 import neutral_artifact

WINDOW = c.FitWindow(T0, T0 + timedelta(days=1))  # UNIT
UNINIT = typed(S.UNINITIALIZED)


def bar_fields(
    body: c.FieldValue = UNINIT,
    *,
    first: bool = False,
    conditioning: tuple[tuple[c.FieldId, c.FieldValue], ...] = (),
    halt: c.HaltTransition | None = None,
) -> c.BarFields:
    record = c.PrimitiveRecord(
        context(first=first),
        intraday_gap=None if first else UNINIT,
        overnight_gap=UNINIT if first else None,
        body=body,
        upper_wick=UNINIT,
        lower_wick=UNINIT,
        volume=UNINIT,
        bar_vwap_offset=None,
        relative_spread=None,
        top_of_book_imbalance=None,
        mid_change=None,
        halt_transition=halt,
    )
    return c.BarFields(record, conditioning, False)


def _config_with_body(**atom: object) -> c.MstConfig:
    specs = tuple(
        spec(f, atom=atom_settings(**atom)) if f is F.BODY else spec(f) for f in REQUIRED_PRIMITIVES
    )
    return config(specs)


def _fit(values: list[c.FieldValue], cfg: c.MstConfig | None = None) -> c.FieldAlphabet:
    cfg = config() if cfg is None else cfg
    alphabets = atoms.fit_alphabets(
        [bar_fields(item) for item in values], bind(cfg), fit_window=WINDOW
    )
    assert [a.field_id for a in alphabets] == list(REQUIRED_PRIMITIVES)
    return alphabets[2]


@pytest.mark.parametrize("name", ["fit_alphabets", "atomize"])
def test_atom_entry_points_match_the_contract_signatures(name: str) -> None:
    implemented = inspect.signature(getattr(atoms, name), eval_str=True)
    assert implemented == inspect.signature(getattr(c, name), eval_str=True)


def test_canonical_meaning_does_not_use_the_clipping_storage_quantizer() -> None:
    modules = {item.__name__ for item in vars(atoms).values() if isinstance(item, ModuleType)}
    assert not any(name.endswith("quantization") for name in modules)


# --- fitting ------------------------------------------------------------------------------


def test_fit_dedicates_point_masses_and_cuts_strict_tail_quantile_edges() -> None:
    # UNIT numeric identity: eight canonical zeros (two differ below the 1E-6 precision) and
    # the integers 1..20; six typed records must not enter the numeric population.
    zeros = [value(0.0)] * 6 + [value(1e-7), value(-2e-7)]
    rest = [value(float(i)) for i in range(1, 21)]
    alphabet = _fit(zeros + rest + [typed(S.UNDEFINED)] * 6)
    # zero share 8/28 >= 0.25; inverted-CDF quantiles of 1..20 at 0.1, 0.3, ..., 0.9
    assert alphabet.entries == (
        c.OrdinaryBin(0, 2.0, 6.0, 4.0),
        c.OrdinaryBin(1, 6.0, 10.0, 8.0),
        c.OrdinaryBin(2, 10.0, 14.0, 12.0),
        c.OrdinaryBin(3, 14.0, 18.0, 16.0),
        c.PointMassAtom(4, 0.0),
        *BODY_STATES,
    )
    assert alphabet.fit_escape_counts == (1, 3)  # [2, 18): 1 below, 18..20 at or above
    assert alphabet.empty_bins == ()
    assert alphabet.candidate_exhausted is False
    assert [entry.index for entry in alphabet.entries] == list(range(len(alphabet.entries)))


def test_right_closed_ties_move_the_escape_boundary_to_the_lower_edge() -> None:
    cfg = _config_with_body(tie_equality=c.EdgeInclusivity.RIGHT_CLOSED)
    alphabet = _fit([value(float(i)) for i in range(1, 21)], cfg)
    assert alphabet.fit_escape_counts == (2, 2)  # (2, 18]: 1..2 below, 19..20 above


def test_coincident_candidate_edges_collapse_and_report_the_achieved_alphabet() -> None:
    cfg = _config_with_body(point_mass_share_threshold=Decimal("1"))
    alphabet = _fit([value(v) for v in (1.0, *[2.0] * 7, 3.0, 4.0)], cfg)
    ordinary = [entry for entry in alphabet.entries if isinstance(entry, c.OrdinaryBin)]
    assert ordinary == [c.OrdinaryBin(0, 1.0, 2.0, 1.5), c.OrdinaryBin(1, 2.0, 3.0, 2.5)]
    assert not any(isinstance(entry, c.PointMassAtom) for entry in alphabet.entries)
    assert alphabet.candidate_exhausted is True
    assert alphabet.fit_escape_counts == (0, 2)
    assert alphabet.empty_bins == ()


def test_a_point_mass_only_field_has_no_continuous_or_tail_support() -> None:
    alphabet = _fit([value(0.0)] * 4)
    assert alphabet.entries == (c.PointMassAtom(0, 0.0), *_states(F.BODY, 1))
    assert alphabet.fit_escape_counts == (0, 0)
    assert alphabet.candidate_exhausted is True
    typed_only = _fit([UNINIT])
    assert typed_only.entries == _states(F.BODY, 0)


def test_typed_only_fields_get_one_atom_per_declared_state() -> None:
    alphabets = atoms.fit_alphabets([bar_fields()], bind(config()), fit_window=WINDOW)
    for alphabet in alphabets:
        assert alphabet.entries == _states(alphabet.field_id, 0)


def test_dedicated_masses_beyond_the_budget_are_rejected_not_truncated() -> None:
    values = [value(float(v)) for v in (0, 0, 1, 1, 2, 2, 3, 3)]  # four masses at share 0.25
    with pytest.raises(e.AtomBudgetExceeded):
        _fit(values)
    with pytest.raises(e.AtomBudgetExceeded):
        _fit([UNINIT], _config_with_body(atom_budget_typed_state=2))


@pytest.mark.parametrize(
    ("name", "unsupported"),
    [
        ("comparison_precision", Decimal("0.5")),
        ("comparison_precision", Decimal("0")),
        ("comparison_precision", Decimal("-1E-3")),
        ("comparison_precision", Decimal("NaN")),
        ("comparison_precision", 0.001),
        ("escape_precision", Decimal("0.25")),
        ("rounding_rule", "ROUND_HALF_EVEN"),
        ("tie_equality", "left_closed"),
        ("point_mass_share_threshold", Decimal("0")),
        ("point_mass_share_threshold", Decimal("1.5")),
        ("tail_quantile", Decimal("0")),
        ("tail_quantile", Decimal("0.5")),
        ("tail_quantile", Decimal("Infinity")),
        ("atom_budget_ordinary", 0),
        ("atom_budget_point_mass", -1),
        ("atom_budget_typed_state", True),
        ("min_bin_width", Decimal("-0.01")),
        ("min_bin_width", Decimal("NaN")),
        ("min_bin_width", Decimal("Infinity")),
        ("min_bin_width", 0.5),
    ],
)
def test_unsupported_precision_and_budget_declarations_are_rejected(
    name: str, unsupported: object
) -> None:
    cfg = _config_with_body(**{name: unsupported})
    with pytest.raises(e.UnsupportedSetting, match=rf"fields\[body\]\.atom\.{name}"):
        atoms.fit_alphabets([bar_fields()], bind(cfg), fit_window=WINDOW)
    with pytest.raises(e.UnsupportedSetting, match=name):
        atoms.atomize([bar_fields()], (), bind(cfg))


def test_atom_entry_points_refuse_unbound_or_mismatched_settings_before_computation() -> None:
    cfg = _config_with_body(atom_budget_point_mass=c.UNBOUND)
    outside = c.FitWindow(T0 + timedelta(days=1), T0 + timedelta(days=2))
    with pytest.raises(e.UnboundSetting) as caught:
        atoms.fit_alphabets([bar_fields()], bind(cfg), fit_window=outside)
    assert caught.value.settings == ("field_atom.fields[body].atom.atom_budget_point_mass",)
    with pytest.raises(e.UnboundSetting):
        atoms.atomize([bar_fields()], (), bind(cfg))
    good = config()
    mismatched = dataclasses.replace(
        bind(good),
        receipts=dataclasses.replace(bind(good).receipts, bound_config_sha256=NEUTRAL_SHA),
    )
    with pytest.raises(e.ConfigMismatch):
        atoms.fit_alphabets([bar_fields()], mismatched, fit_window=outside)
    with pytest.raises(e.ConfigMismatch):
        atoms.atomize([bar_fields()], (), mismatched)


# --- atomization --------------------------------------------------------------------------


def _body_slot(body: c.FieldValue, cfg: c.MstConfig | None = None) -> c.Atom | c.EscapedValue:
    cfg = config() if cfg is None else cfg
    (only,) = atoms.atomize([bar_fields(body)], _alphabets(), bind(cfg))
    return only.slots[1]  # slot order: intraday_gap, body, ...


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        (0.0, c.Atom(F.BODY, 4)),
        (4e-7, c.Atom(F.BODY, 4)),  # canonical zero at 1E-6
        (2.0, c.Atom(F.BODY, 0)),
        (5.9999996, c.Atom(F.BODY, 1)),  # canonicalized to 6 before bin assignment
        (17.9999, c.Atom(F.BODY, 3)),
        (18.0, c.EscapedValue(F.BODY, 18000)),
        (1.9, c.EscapedValue(F.BODY, 1900)),
        (-1.2345, c.EscapedValue(F.BODY, -1234)),  # half-even at the 1E-3 escape precision
    ],
)
def test_numeric_values_map_to_masses_bins_or_escapes(
    number: float, expected: c.Atom | c.EscapedValue
) -> None:
    assert _body_slot(value(number)) == expected


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        (2.0, c.EscapedValue(F.BODY, 2000)),
        (6.0, c.Atom(F.BODY, 0)),
        (18.0, c.Atom(F.BODY, 3)),
    ],
)
def test_right_closed_bins_assign_edge_values_downward(
    number: float, expected: c.Atom | c.EscapedValue
) -> None:
    cfg = _config_with_body(tie_equality=c.EdgeInclusivity.RIGHT_CLOSED)
    assert _body_slot(value(number), cfg) == expected


def test_escape_codes_preserve_numeric_extremes_without_clipping() -> None:
    extreme = 1e300  # UNIT numeric identity
    slot = _body_slot(value(extreme))
    assert isinstance(slot, c.EscapedValue)
    assert slot.code == int(extreme) * 1000  # code * 1E-3 is exactly the value
    negative = _body_slot(value(-extreme))
    assert negative == c.EscapedValue(F.BODY, -slot.code)


def test_typed_states_are_distinct_atoms_that_never_escape() -> None:
    assert _body_slot(typed(S.WARM_UP)) == c.Atom(F.BODY, 5)
    assert _body_slot(typed(S.UNINITIALIZED)) == c.Atom(F.BODY, 6)
    assert _body_slot(typed(S.UNDEFINED)) == c.Atom(F.BODY, 7)
    assert _body_slot(value(0.0)) == c.Atom(F.BODY, 4)  # a genuine zero is the numeric mass
    with pytest.raises(e.SchemaMismatch):
        _body_slot(typed(S.NO_TRADE))  # undeclared for this field


def test_atomize_keeps_slot_order_scope_and_bar_metadata() -> None:
    later = bar_fields(halt=c.HaltTransition.RESUME)
    first = bar_fields(first=True)
    out = atoms.atomize([later, first], _alphabets(), bind(config()))
    assert [b.context for b in out] == [later.primitive.context, first.primitive.context]
    assert [[slot.field_id for slot in b.slots] for b in out] == [
        [F.INTRADAY_GAP, F.BODY, F.UPPER_WICK, F.LOWER_WICK, F.VOLUME],
        [F.OVERNIGHT_GAP, F.BODY, F.UPPER_WICK, F.LOWER_WICK, F.VOLUME],
    ]
    # The halt transition is read from the primitive record, its single source.
    assert [b.halt_transition for b in out] == [c.HaltTransition.RESUME, None]
    assert all(b.regime_change is False for b in out)


def test_atomize_requires_one_alphabet_per_enabled_field_in_slot_order() -> None:
    alphabets = _alphabets()
    for wrong in (alphabets[:-1], (*alphabets[1:], alphabets[0])):
        with pytest.raises(e.SchemaMismatch):
            atoms.atomize([bar_fields()], wrong, bind(config()))


def test_an_active_slot_without_a_value_is_refused() -> None:
    cfg = config((*(spec(f) for f in REQUIRED_PRIMITIVES), spec(F.REGIME)))
    alphabets = (*_alphabets(), c.FieldAlphabet(F.REGIME, _states(F.REGIME, 0), (0, 0), (), False))
    regime = ((F.REGIME, typed(S.UNAVAILABLE)),)
    (out,) = atoms.atomize([bar_fields(conditioning=regime)], alphabets, bind(cfg))
    assert out.slots[-1] == c.Atom(F.REGIME, 0)
    with pytest.raises(e.SchemaMismatch):
        atoms.atomize([bar_fields()], alphabets, bind(cfg))


# --- minimum ordinary-bin width -----------------------------------------------------------
# Every number below is a made-up UNIT number, not market data.

# Default budget 4 and tail 0.1 put edges at 0, 4, 4.5, 5 and 10: two central bins 0.5 wide.
SPREAD = [0.0, 1.0, 4.0, 4.25, 4.5, 4.75, 5.0, 7.0, 10.0, 11.0]
# Budget 5 and tail 0.1 put edges at 2, 6, 10, 14, 18 and 22: five bins 4 wide.
EVEN = [float(i) for i in range(25)]
# SHA-256 of the UNIT artifact body's canonical JSON before the width setting existed.
PRE_WIDTH_BODY_SHA256 = "674a867f554fbd7c236bd0a480080cd249a361037cef728c235e2d7c259dc58d"


def _width_fit(numbers: list[float], width: Decimal, **atom: object) -> c.FieldAlphabet:
    return _fit([value(n) for n in numbers], _config_with_body(min_bin_width=width, **atom))


def _ordinary(alphabet: c.FieldAlphabet) -> list[c.OrdinaryBin]:
    return [entry for entry in alphabet.entries if isinstance(entry, c.OrdinaryBin)]


def _edges_of(alphabet: c.FieldAlphabet) -> list[float]:
    ordinary = _ordinary(alphabet)
    return [entry.lower for entry in ordinary] + [ordinary[-1].upper]


def test_the_width_is_the_last_atom_setting_and_defaults_to_off() -> None:
    names = [item.name for item in dataclasses.fields(c.AtomSettings)]
    assert names[-1] == "min_bin_width"
    nine = c.AtomSettings(*(c.UNBOUND,) * (len(names) - 1))  # a construction without it
    assert nine.min_bin_width == Decimal(0)


def test_a_zero_width_keeps_the_quantile_alphabet() -> None:
    alphabet = _width_fit(SPREAD, Decimal(0))
    assert alphabet == _fit([value(n) for n in SPREAD])
    assert _ordinary(alphabet) == [
        c.OrdinaryBin(0, 0.0, 4.0, 2.0),
        c.OrdinaryBin(1, 4.0, 4.5, 4.25),
        c.OrdinaryBin(2, 4.5, 5.0, 4.75),
        c.OrdinaryBin(3, 5.0, 10.0, 7.5),
    ]
    assert alphabet.fit_escape_counts == (0, 2)
    assert alphabet.candidate_exhausted is False


def test_a_zero_width_adds_only_its_own_key_to_the_artifact_payload() -> None:
    body = json.loads(a.artifact_payload(neutral_artifact()))["artifact"]
    # The default-off volatility_state_min_prior_bars and cross_gap_differences likewise add
    # only their own keys.
    assert body["config"]["field_atom"].pop("volatility_state_min_prior_bars") == 0
    assert body["config"]["field_atom"].pop("cross_gap_differences") == "span"
    for item in body["config"]["field_atom"]["fields"]:
        assert item["atom"].pop("min_bin_width") == {"$decimal": "0"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == PRE_WIDTH_BODY_SHA256


def test_narrow_central_bins_merge_while_tails_masses_and_states_stay() -> None:
    numbers = [*SPREAD, *[-5.0] * 4]  # -5 is a point mass at share 4/14
    alphabet = _fit([*(value(n) for n in numbers), typed(S.UNDEFINED)], _width(Decimal(1)))
    # Both central bins are 0.5 wide; the lower one joins its narrower right neighbour.
    assert alphabet.entries == (
        c.OrdinaryBin(0, 0.0, 4.0, 2.0),
        c.OrdinaryBin(1, 4.0, 5.0, 4.5),
        c.OrdinaryBin(2, 5.0, 10.0, 7.5),
        c.PointMassAtom(3, -5.0),
        *_states(F.BODY, 4),
    )
    assert alphabet.fit_escape_counts == (0, 2)  # 10 and 11 at or above the kept upper tail
    assert alphabet.empty_bins == ()
    assert alphabet.candidate_exhausted is True


def _width(width: Decimal, **atom: object) -> c.MstConfig:
    return _config_with_body(min_bin_width=width, **atom)


@pytest.mark.parametrize(
    ("numbers", "budget", "width", "edges"),
    [
        # five equal bins: the lowest-index one merges first (highest-first gives 2, 14, 22)
        (EVEN, 5, Decimal(8), [2.0, 10.0, 22.0]),
        # widths 2, 1, 2, 2: the 1-wide bin joins its left neighbour (right gives 0, 2, 5, 7)
        ([0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, Decimal("1.5"), [0, 3, 5, 7]),
        # widths 2, 3, 1, 3: the narrowest short bin goes first (first-short gives 0, 5, 9)
        ([0.0, 1.0, 2.0, 3.0, 5.0, 5.5, 6.0, 7.0, 9.0, 10.0], 4, Decimal("2.5"), [0, 6, 9]),
    ],
    ids=["narrowest-tie-lowest-index", "neighbour-tie-left", "narrowest-first"],
)
def test_merging_breaks_ties_deterministically(
    numbers: list[float], budget: int, width: Decimal, edges: list[float]
) -> None:
    alphabet = _width_fit(numbers, width, atom_budget_ordinary=budget)
    assert _edges_of(alphabet) == edges
    assert [entry.representative for entry in _ordinary(alphabet)] == [
        lower / 2 + upper / 2 for lower, upper in itertools.pairwise(edges)
    ]
    assert [entry.index for entry in alphabet.entries] == list(range(len(alphabet.entries)))
    assert alphabet == _width_fit(numbers, width, atom_budget_ordinary=budget)


@pytest.mark.parametrize("width", ["0.5", "4", "4.5", "8", "13", "20", "21"])
def test_no_ordinary_bin_is_narrower_than_the_width_unless_one_bin_remains(width: str) -> None:
    alphabet = _width_fit(EVEN, Decimal(width), atom_budget_ordinary=5)
    ordinary = _ordinary(alphabet)
    assert (ordinary[0].lower, ordinary[-1].upper) == (2.0, 22.0)  # the tails never move
    assert all(x.upper == y.lower for x, y in itertools.pairwise(ordinary))
    assert len(ordinary) == 1 or all(b.upper - b.lower >= Decimal(width) for b in ordinary)
    assert alphabet.candidate_exhausted is (len(ordinary) < 5)


def test_atomize_escapes_and_empty_bins_follow_the_merged_edges() -> None:
    cfg = _width(Decimal(1))
    fit_bars = [bar_fields(value(n)) for n in SPREAD]
    alphabets = atoms.fit_alphabets(fit_bars, bind(cfg), fit_window=WINDOW)
    probe = [-0.5, 0.0, 3.999, 4.5, 4.999, 5.0, 9.999, 10.0]
    out = atoms.atomize([bar_fields(value(n)) for n in probe], alphabets, bind(cfg))
    assert [bar.slots[1] for bar in out] == [
        c.EscapedValue(F.BODY, -500),
        c.Atom(F.BODY, 0),
        c.Atom(F.BODY, 0),
        c.Atom(F.BODY, 1),  # 4.5 was an edge before the merge
        c.Atom(F.BODY, 1),
        c.Atom(F.BODY, 2),
        c.Atom(F.BODY, 2),
        c.EscapedValue(F.BODY, 10000),
    ]
    body = alphabets[2]
    slots = [bar.slots[1] for bar in atoms.atomize(fit_bars, alphabets, bind(cfg))]
    escaped = [slot for slot in slots if isinstance(slot, c.EscapedValue)]
    assert len(escaped) == sum(body.fit_escape_counts) == 2
    hit = {slot.index for slot in slots if isinstance(slot, c.Atom)}
    assert hit == {entry.index for entry in _ordinary(body)} - set(body.empty_bins)


def _with_width(artifact: c.MstArtifact, width: Decimal) -> c.MstArtifact:
    field_atom = artifact.config.field_atom
    specs = tuple(
        dataclasses.replace(item, atom=dataclasses.replace(item.atom, min_bin_width=width))
        for item in c.require_bound(field_atom.fields, "field_atom.fields")
    )
    widened = dataclasses.replace(field_atom, fields=specs)
    return dataclasses.replace(
        artifact, config=dataclasses.replace(artifact.config, field_atom=widened)
    )


def test_the_width_is_hashed_and_round_trips_through_a_saved_artifact(tmp_path: Path) -> None:
    base = neutral_artifact()
    widened = _with_width(base, Decimal("0.025"))
    assert c.config_sha256(widened.config) != c.config_sha256(base.config)
    assert c.section_sha256(widened.config, "field_atom") != c.section_sha256(
        base.config, "field_atom"
    )
    path = tmp_path / "unit.mst"
    loaded = a.load_artifact(path, expected=a.save_artifact(widened, path), max_bytes=1 << 20)
    assert loaded == widened
    (item,) = c.require_bound(loaded.config.field_atom.fields, "field_atom.fields")
    assert str(item.atom.min_bin_width) == "0.025"
