"""TEST-ONLY known-answer references for the regime filtered HMM (FR-5).

These references use only the model definition.

* ``initial[i]`` is P(S_0 = i) before y_0, ``transition[i][j]`` is P(S_t = j | S_t-1 = i) and
  ``rows[t][k]`` is the emission likelihood p(y_t | S_t = k);
* a path's joint weight is ``initial[s_0] * rows[0][s_0] * prod transition[s_t-1][s_t] * rows[t][s_t]``.

Every function accepts exact ``Fraction`` values (rational tables) or floats (closed-form
densities). Inputs are hand-chosen UNIT tables, never market data.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from decimal import Decimal, localcontext
from fractions import Fraction

type Vector[N] = Sequence[N]
type Matrix[N] = Sequence[Sequence[N]]


def _weight[N: (Fraction, float)](
    path: tuple[int, ...], initial: Vector[N], transition: Matrix[N], rows: Matrix[N]
) -> N:
    weight = initial[path[0]] * rows[0][path[0]]
    for previous, current, row in zip(path, path[1:], rows[1:], strict=False):
        weight = weight * transition[previous][current] * row[current]
    return weight


def posterior[N: (Fraction, float)](
    initial: Vector[N], transition: Matrix[N], rows: Matrix[N], t: int
) -> tuple[list[N], N]:
    """P(S_t = k | rows) and the joint evidence p(rows), by enumerating every state path."""
    zero = initial[0] * 0
    marginal = [zero] * len(initial)
    for path in itertools.product(range(len(initial)), repeat=len(rows)):
        marginal[path[t]] += _weight(path, initial, transition, rows)
    evidence = sum(marginal, zero)
    return [value / evidence for value in marginal], evidence


def enumerate_filter[N: (Fraction, float)](
    initial: Vector[N], transition: Matrix[N], rows: Matrix[N]
) -> list[tuple[list[N], N]]:
    """Filtered P(S_t | y_0..y_t) with evidence p(y_0..y_t), for every t."""
    return [posterior(initial, transition, rows[: t + 1], t) for t in range(len(rows))]


def enumerate_prediction[N: (Fraction, float)](
    initial: Vector[N], transition: Matrix[N], rows: Matrix[N], t: int
) -> list[N]:
    """One-step prediction P(S_t | y_0..y_t-1): the rows before t, then a row of ones."""
    ones = [initial[0] * 0 + 1] * len(initial)
    return posterior(initial, transition, [*rows[:t], ones], t)[0]


def enumerate_smoother[N: (Fraction, float)](
    initial: Vector[N], transition: Matrix[N], rows: Matrix[N], t: int, through: int
) -> list[N]:
    """Smoothed P(S_t | y_0..y_through) for ``through >= t``."""
    return posterior(initial, transition, rows[: through + 1], t)[0]


def forward[N: (Fraction, float)](
    initial: Vector[N], transition: Matrix[N], rows: Matrix[N]
) -> tuple[list[list[N]], list[N]]:
    """Forward recursion: filtered vectors and per-step normalizers p(y_t | y_0..y_t-1)."""
    states = range(len(initial))
    zero = initial[0] * 0
    filtered: list[list[N]] = []
    normalizers: list[N] = []
    predicted = list(initial)
    for t, row in enumerate(rows):
        if t:
            previous = filtered[-1]
            predicted = [
                sum((previous[i] * transition[i][j] for i in states), zero) for j in states
            ]
        joint = [p * likelihood for p, likelihood in zip(predicted, row, strict=True)]
        normalizer = sum(joint, zero)
        filtered.append([value / normalizer for value in joint])
        normalizers.append(normalizer)
    return filtered, normalizers


def expected_counts[N: (Fraction, float)](
    initial: Vector[N], transition: Matrix[N], rows: Matrix[N]
) -> tuple[list[list[N]], list[list[list[N]]], N]:
    """Posterior P(S_t = k | all rows), P(S_t = i, S_t+1 = j | all rows) and the evidence."""
    states, n = len(initial), len(rows)
    zero = initial[0] * 0
    gamma = [[zero] * states for _ in range(n)]
    xi = [[[zero] * states for _ in range(states)] for _ in range(n - 1)]
    evidence = zero
    for path in itertools.product(range(states), repeat=n):
        weight = _weight(path, initial, transition, rows)
        evidence += weight
        for t, state in enumerate(path):
            gamma[t][state] += weight
        for t in range(n - 1):
            xi[t][path[t]][path[t + 1]] += weight
    gamma = [[value / evidence for value in row] for row in gamma]
    xi = [[[value / evidence for value in row] for row in block] for block in xi]
    return gamma, xi, evidence


def log_sum(values: Sequence[Fraction]) -> float:
    """sum(log v) over exact positive rationals, accumulated at 60 significant digits."""
    with localcontext() as context:
        context.prec = 60
        total = sum(
            ((Decimal(v.numerator) / Decimal(v.denominator)).ln() for v in values), Decimal(0)
        )
        return float(total)
