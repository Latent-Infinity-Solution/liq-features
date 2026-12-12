"""Fit-only finite atom alphabets with typed states and numeric escapes (FR-4).

Numeric values are canonicalized to the field's ``comparison_precision`` under its
``rounding_rule`` before anything else; two values are equal iff their canonical forms are.
Fitting, in order: canonical observations whose share meets ``point_mass_share_threshold`` get
one dedicated point mass each; the remaining values take inverted-CDF quantile edges from
``tail_quantile`` to ``1 - tail_quantile`` at ``atom_budget_ordinary`` equal steps, coincident
edges collapse, bins narrower than ``min_bin_width`` merge (the outer edges never move), and
values beyond the outer edges take the escape path. Budgets are never truncated, and nothing
here clips a value or reuses the storage quantizer.
"""

from __future__ import annotations

import itertools
import math
from array import array
from collections import Counter
from collections.abc import Iterator, Sequence
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, Context, Decimal
from fractions import Fraction
from typing import NamedTuple

from .contracts import (
    Atom,
    AtomState,
    BarAtoms,
    BarFields,
    ConfigBinding,
    EdgeInclusivity,
    EscapedValue,
    FieldAlphabet,
    FieldSpec,
    FieldValue,
    FitWindow,
    OrdinaryBin,
    PointMassAtom,
    PresencePredicate,
    RoundingRule,
    StateAtom,
    require_bound,
)
from .errors import AtomBudgetExceeded, FitWindowViolation, SchemaMismatch
from .fields import bound_registry

# Exact decimal arithmetic: quantization never rounds to a context precision or overflows.
_EXACT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)
_UNIT = Decimal(1)


class _Rules(NamedTuple):
    """A field's bound atom settings (validated by the registry before use)."""

    comparison_precision: Decimal
    rounding_rule: RoundingRule
    tie_equality: EdgeInclusivity
    point_mass_share_threshold: Decimal
    tail_quantile: Decimal
    atom_budget_ordinary: int
    atom_budget_point_mass: int
    atom_budget_typed_state: int
    escape_precision: Decimal
    min_bin_width: Decimal


def _rules(item: FieldSpec) -> _Rules:
    atom = item.atom
    path = f"field_atom.fields[{item.field_id.value}].atom."
    return _Rules(*(require_bound(getattr(atom, name), path + name) for name in _Rules._fields))


def _canonical(number: float, rules: _Rules) -> Decimal:
    return Decimal(number).quantize(
        rules.comparison_precision, rounding=rules.rounding_rule.value, context=_EXACT
    )


def _inside(number: float, entry: OrdinaryBin, left_closed: bool) -> bool:
    if left_closed:
        return entry.lower <= number < entry.upper
    return entry.lower < number <= entry.upper


def _slots(bar: BarFields, specs: tuple[FieldSpec, ...]) -> Iterator[tuple[FieldSpec, FieldValue]]:
    """Each active slot's value in slot order; the inactive gap predicate is skipped."""
    present = dict((*bar.primitive.items(), *bar.conditioning))
    first = bar.primitive.context.session_first
    inactive = (
        PresencePredicate.NON_SESSION_FIRST if first else PresencePredicate.SESSION_FIRST_ONLY
    )
    for item in specs:
        if item.presence is inactive:
            continue
        found = present.get(item.field_id)
        if found is None:
            raise SchemaMismatch(f"{item.field_id.value} has no value in an active slot")
        yield item, found


def _edges(rest: list[float], tail: Fraction, bins: int) -> list[float]:
    """Inverted-CDF quantiles of sorted ``rest`` at tail, ..., 1 - tail; ties collapse."""
    if not rest:
        return []
    steps = (tail + (1 - 2 * tail) * Fraction(j, bins) for j in range(bins + 1))
    return sorted({rest[math.ceil(q * len(rest)) - 1] for q in steps})


def _merge(edges: list[float], width: Fraction) -> list[float]:
    """Drop interior edges until every bin spans ``width`` or one bin remains: the narrowest
    short bin (lowest index on ties) joins its narrower neighbour (the left one on ties)."""
    while len(edges) > 2:
        spans = [Fraction(upper) - Fraction(lower) for lower, upper in itertools.pairwise(edges)]
        narrow = min(range(len(spans)), key=spans.__getitem__)
        if spans[narrow] >= width:
            break
        last = len(spans) - 1
        left = narrow > 0 and (narrow == last or spans[narrow - 1] <= spans[narrow + 1])
        del edges[narrow if left else narrow + 1]
    return edges


def _fit(item: FieldSpec, rules: _Rules, values: list[float]) -> FieldAlphabet:
    name = item.field_id.value
    share = Fraction(rules.point_mass_share_threshold)
    counts = Counter(values)
    masses = sorted(v for v, k in counts.items() if Fraction(k, len(values)) >= share)
    states = [state for state in AtomState if state in item.typed_states]
    for kind, used, budget in (
        ("point-mass", len(masses), rules.atom_budget_point_mass),
        ("typed-state", len(states), rules.atom_budget_typed_state),
    ):
        if used > budget:
            raise AtomBudgetExceeded(
                f"{name}: {used} {kind} atoms exceed the bound budget {budget}"
            )
    mass_set = set(masses)
    rest = sorted(v for v in values if v not in mass_set)
    edges = _edges(rest, Fraction(rules.tail_quantile), rules.atom_budget_ordinary)
    if rules.min_bin_width > 0:
        edges = _merge(edges, Fraction(rules.min_bin_width))
    bins = [
        OrdinaryBin(i, lower, upper, lower / 2 + upper / 2)
        for i, (lower, upper) in enumerate(itertools.pairwise(edges))
    ]
    left = rules.tie_equality is EdgeInclusivity.LEFT_CLOSED
    hit = {b.index for v in rest for b in bins if _inside(v, b, left)}
    below = sum(1 for v in rest if v < edges[0] or (not left and v == edges[0]))
    above = sum(1 for v in rest if v > edges[-1] or (left and v == edges[-1]))
    start = len(bins) + len(masses)
    return FieldAlphabet(
        field_id=item.field_id,
        entries=(
            *bins,
            *(PointMassAtom(len(bins) + i, mass) for i, mass in enumerate(masses)),
            *(StateAtom(start + i, state) for i, state in enumerate(states)),
        ),
        fit_escape_counts=(below, above),
        empty_bins=tuple(b.index for b in bins if b.index not in hit),
        candidate_exhausted=len(bins) < rules.atom_budget_ordinary,
    )


class AlphabetFit:
    """:func:`fit_alphabets` over records added chunk by chunk (e.g. one symbol at a time).

    Retains one float64 per numeric observation per field (8 bytes, in ``array('d')``) and
    nothing per record: typed states never enter the fit. ``finish`` equals
    ``fit_alphabets`` on the concatenation of every added chunk, byte for byte. The fit
    depends on record order only through the sign of a canonical zero (the first-seen zero
    names a point mass; a stable sort orders ``-0.0`` and ``0.0`` within the tail edges), so
    add chunks in the order the records would be concatenated. A refused chunk adds nothing.
    """

    def __init__(self, binding: ConfigBinding, *, fit_window: FitWindow) -> None:
        self._specs = bound_registry(binding)
        self._window = fit_window
        self._rules = {item.field_id: _rules(item) for item in self._specs}
        self._samples = {item.field_id: array("d") for item in self._specs}

    def add(self, fields: Sequence[BarFields]) -> None:
        """Add fit-window records; every bar's window is checked before any value is taken."""
        start, end = self._window.start, self._window.end  # FitWindow: UTC and start < end
        for bar in fields:
            context = bar.primitive.context
            if not (start <= context.bar_start and context.bar_end <= end):
                raise FitWindowViolation(f"{context.symbol} bar {context.bar_start.isoformat()}")
        staged = {field_id: array("d") for field_id in self._samples}
        for bar in fields:
            for item, found in _slots(bar, self._specs):
                if found.value is not None:
                    canonical = _canonical(found.value, self._rules[item.field_id])
                    staged[item.field_id].append(float(canonical))
        for field_id, values in staged.items():
            self._samples[field_id].extend(values)

    def finish(self) -> tuple[FieldAlphabet, ...]:
        """The alphabets of everything added so far; the accumulator is left unchanged."""
        return tuple(
            _fit(item, self._rules[item.field_id], self._samples[item.field_id].tolist())
            for item in self._specs
        )


def fit_alphabets(
    fields: Sequence[BarFields], binding: ConfigBinding, *, fit_window: FitWindow
) -> tuple[FieldAlphabet, ...]:
    """Fit-only point masses, strict quantile edges and escape tails (FR-4)."""
    fit = AlphabetFit(binding, fit_window=fit_window)
    fit.add(fields)
    return fit.finish()


def _atom(
    item: FieldSpec, found: FieldValue, alphabet: FieldAlphabet, rules: _Rules
) -> Atom | EscapedValue:
    entries = alphabet.entries
    if found.value is None:
        index = next(
            (e.index for e in entries if isinstance(e, StateAtom) and e.state is found.state),
            None,
        )
        if index is None:
            raise SchemaMismatch(f"{item.field_id.value} has no atom for {found.state.value}")
        return Atom(item.field_id, index)
    exact = _canonical(found.value, rules)
    number = float(exact)
    left = rules.tie_equality is EdgeInclusivity.LEFT_CLOSED
    matches = itertools.chain(  # dedicated masses take precedence over the bin they sit in
        (e.index for e in entries if isinstance(e, PointMassAtom) and e.value == number),
        (e.index for e in entries if isinstance(e, OrdinaryBin) and _inside(number, e, left)),
    )
    index = next(matches, None)
    if index is not None:
        return Atom(item.field_id, index)
    scaled = exact.scaleb(-rules.escape_precision.adjusted(), _EXACT)
    code = scaled.quantize(_UNIT, rounding=rules.rounding_rule.value, context=_EXACT)
    return EscapedValue(item.field_id, int(code))


def atomize(
    fields: Sequence[BarFields], alphabets: Sequence[FieldAlphabet], binding: ConfigBinding
) -> tuple[BarAtoms, ...]:
    """Map field values to atoms, typed-state atoms or escapes (FR-4)."""
    specs = bound_registry(binding)
    if tuple(a.field_id for a in alphabets) != tuple(item.field_id for item in specs):
        raise SchemaMismatch("alphabets must match the enabled fields in slot order")
    resolved = {item.field_id: (a, _rules(item)) for item, a in zip(specs, alphabets, strict=True)}
    return tuple(
        BarAtoms(
            bar.primitive.context,
            bar.primitive.halt_transition,
            bar.regime_change,
            tuple(
                _atom(item, found, *resolved[item.field_id]) for item, found in _slots(bar, specs)
            ),
        )
        for bar in fields
    )
