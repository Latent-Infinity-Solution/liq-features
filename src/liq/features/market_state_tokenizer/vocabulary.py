"""Minimal frequency-merge vocabulary (FR-7/FR-8).

Every alphabet atom gets a token after the reserved range. Learned entries are merges of two
adjacent pieces of one bar in slot order (``slot_order_contiguous``): an escaped value splits a
bar into separate runs and never merges, and control/special tokens are not slots, so no entry
spans a bar or session boundary or absorbs an escape or special token.

Each round counts every adjacent piece pair by its concatenated atom-token tuple, skipping
tuples that already are entries, and merges the most frequent one left to right in every run.
Equal counts resolve to the lexicographically smallest token-id tuple
(``lexicographic_token_ids``), so the result does not depend on bar order.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import pairwise

from .contracts import (
    RESERVED_TOKEN_COUNT,
    Atom,
    BarAtoms,
    ConfigBinding,
    EscapedValue,
    ExhaustionPolicy,
    FieldAlphabet,
    FitWindow,
    MergeObjective,
    Tier,
    Vocabulary,
    VocabularyEntry,
    require_bound,
    require_settings,
)
from .errors import (
    AtomBudgetExceeded,
    CandidateExhausted,
    FitWindowViolation,
    ResourceLimitExceeded,
    SchemaMismatch,
    UnsupportedSetting,
)

type Piece = tuple[int, ...]  # atom token IDs, slot order


def fit_vocabulary(
    bars: Sequence[BarAtoms],
    alphabets: Sequence[FieldAlphabet],
    binding: ConfigBinding,
    *,
    fit_window: FitWindow,
) -> Vocabulary:
    """Learn whole/partial-state entries within bars under budget K (FR-7/FR-8)."""
    require_settings(binding, "vocabulary")
    settings = binding.config.vocabulary
    limits = binding.config.resource_limits
    k = require_bound(settings.k, "vocabulary.k")
    objective = require_bound(settings.frequency_objective, "vocabulary.frequency_objective")
    tie_rule = require_bound(settings.merge_tie_rule, "vocabulary.merge_tie_rule")
    adjacency = require_bound(settings.adjacency_rule, "vocabulary.adjacency_rule")
    merge_budget = require_bound(settings.merge_budget, "vocabulary.merge_budget")
    policy = require_bound(
        settings.candidate_exhaustion_policy, "vocabulary.candidate_exhaustion_policy"
    )
    max_rows = require_bound(limits.max_rows_inspected, "resource_limits.max_rows_inspected")
    max_candidates = require_bound(limits.max_fit_candidates, "resource_limits.max_fit_candidates")
    if objective is not MergeObjective.FREQUENCY_MERGE:
        raise UnsupportedSetting(f"vocabulary.frequency_objective={objective.value}")
    if tie_rule != "lexicographic_token_ids":
        raise UnsupportedSetting(f"vocabulary.merge_tie_rule={tie_rule}")
    if adjacency != "slot_order_contiguous":
        raise UnsupportedSetting(f"vocabulary.adjacency_rule={adjacency}")

    atoms = [Atom(a.field_id, entry.index) for a in alphabets for entry in a.entries]
    token_of = {atom: RESERVED_TOKEN_COUNT + n for n, atom in enumerate(atoms)}
    if len(token_of) != len(atoms):
        raise SchemaMismatch("alphabets declare an atom twice")
    base = RESERVED_TOKEN_COUNT + len(atoms)
    if k < base:
        raise AtomBudgetExceeded(f"k={k} is below reserved range plus atoms ({base})")
    if len(bars) > max_rows:
        raise ResourceLimitExceeded(f"{len(bars)} bars exceed max_rows_inspected={max_rows}")

    runs: list[tuple[list[Piece], bool]] = []  # (pieces, run spans the whole bar)
    occurrences: Counter[int] = Counter()
    for bar in bars:
        if not (
            fit_window.start <= bar.context.bar_start and bar.context.bar_end <= fit_window.end
        ):
            raise FitWindowViolation(f"bar {bar.context.bar_start.isoformat()} is outside the fit")
        bar_runs: list[list[Piece]] = [[]]
        for slot in bar.slots:
            if isinstance(slot, EscapedValue):
                bar_runs.append([])
            elif slot in token_of:
                bar_runs[-1].append((token_of[slot],))
                occurrences[token_of[slot]] += 1
            else:
                raise SchemaMismatch(f"atom {slot.field_id.value}[{slot.index}] is not declared")
        runs.extend((pieces, len(bar_runs) == 1) for pieces in bar_runs)

    known: set[Piece] = {(token,) for token in token_of.values()}
    learned: list[VocabularyEntry] = []
    exhausted = False
    # Pair counts are kept incrementally: a merge recounts only the runs that hold it.
    counts: Counter[Piece] = Counter()
    holders: defaultdict[Piece, set[int]] = defaultdict(set)
    for index, (pieces, _) in enumerate(runs):
        for left, right in pairwise(pieces):
            counts[left + right] += 1
            holders[left + right].add(index)
    while base + len(learned) < k:
        pairs = {piece: n for piece, n in counts.items() if n > 0 and piece not in known}
        if len(pairs) > max_candidates:
            raise ResourceLimitExceeded(f"{len(pairs)} candidates exceed max_fit_candidates")
        if not pairs:
            if policy is ExhaustionPolicy.REFUSE:
                raise CandidateExhausted(f"achieved {base + len(learned)} of k={k}")
            exhausted = True
            break
        if len(learned) == merge_budget:
            raise ResourceLimitExceeded(f"merge_budget={merge_budget} spent before k={k}")
        best = min(pairs, key=lambda piece: (-pairs[piece], piece))
        applied, whole = 0, False
        for index in sorted(holders.pop(best)):
            pieces, spans_bar = runs[index]
            for left, right in pairwise(pieces):
                counts[left + right] -= 1
            applied += _merge(pieces, best)
            for left, right in pairwise(pieces):
                counts[left + right] += 1
                holders[left + right].add(index)
            whole = whole or (spans_bar and pieces == [best])
        known.add(best)
        learned.append(
            VocabularyEntry(
                token_id=base + len(learned),
                atoms=tuple(atoms[token - RESERVED_TOKEN_COUNT] for token in best),
                tier=Tier.WHOLE_STATE if whole else Tier.PARTIAL_STATE,
                fit_count=applied,
                rank=len(learned) + 1,
                score=float(pairs[best]),
            )
        )

    atom_entries = [
        VocabularyEntry(token, (atom,), Tier.ATOM, occurrences[token], 0, None)
        for atom, token in token_of.items()
    ]
    return Vocabulary(k, base + len(learned), exhausted, (*atom_entries, *learned))


def _merge(pieces: list[Piece], target: Piece) -> int:
    """Merge adjacent pairs concatenating to ``target`` left to right, in place."""
    merged: list[Piece] = []
    count = 0
    for piece in pieces:
        if merged and merged[-1] + piece == target:
            merged[-1] = target
            count += 1
        else:
            merged.append(piece)
    pieces[:] = merged
    return count
