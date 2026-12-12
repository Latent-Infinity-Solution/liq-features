"""UNIT tests for the FR-12 reference replay and rollout entry points (RI-4).

Replay and rollout compose the integrated FIELD and GRAMMAR functions. Expected tokens come
from the FR-6/FR-22 bar layout and the test's own UNIT vocabulary, or from equality with direct
encoding of the same record; never from FIELD or GRAMMAR output used as its own oracle.
Source-free: TEST-ONLY settings, one neutral record or token bar per step, explicit carried
state, and a sampler that replays UNIT integer token sequences.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import pytest

from liq.features.market_state_tokenizer import contracts as c
from liq.features.market_state_tokenizer import errors as e
from liq.features.market_state_tokenizer import state
from liq.features.market_state_tokenizer.atoms import atomize
from liq.features.market_state_tokenizer.fields import reference_field_specs
from liq.features.market_state_tokenizer.framing import encode
from liq.features.market_state_tokenizer.grammar import build_grammar

from .unit_builders.fr_23 import (
    CODEC_CASES,
    IDENTITY_CHANGES,
    NEUTRAL_SHA,
    PRIOR,
    UNAVAILABLE,
    artifact,
    atom_token,
    binding,
    bound_config,
    carried,
    codec_alphabets,
    codec_artifact,
    codec_config,
    codec_context,
    codec_record,
    codec_state,
    codec_tokens,
    context,
    record,
    sample_entries,
    typed,
    with_section,
)

F, T = c.FieldId, c.SpecialToken

type Call = Callable[[c.CarriedState, c.MstArtifact, c.ConfigBinding], object]


class Sampler:
    """Replays UNIT token samples in order, repeating the last, and counts draws."""

    def __init__(self, *samples: Sequence[int]) -> None:
        self.samples = samples or ((),)
        self.calls = 0

    def __call__(self) -> Sequence[int]:
        self.calls += 1
        return self.samples[min(self.calls, len(self.samples)) - 1]


def _cases(sampler: Sampler) -> dict[str, Call]:
    return {
        "recompute_and_encode": lambda carry, bound, bind: state.recompute_and_encode(
            (record(),), carry, bound, bind
        ),
        "rollout_step": lambda carry, bound, bind: state.rollout_step(
            sampler, context(), carry, bound, bind
        ),
    }


NAMES = ["recompute_and_encode", "rollout_step"]


def _run(name: str, carry: c.CarriedState, bound: c.MstArtifact, bind: c.ConfigBinding) -> None:
    sampler = Sampler()
    try:
        _cases(sampler)[name](carry, bound, bind)
    finally:
        assert sampler.calls == 0


@pytest.mark.parametrize("name", NAMES)
def test_entry_point_signature_matches_the_contract(name: str) -> None:
    expected = inspect.signature(getattr(c, name), eval_str=True)
    assert inspect.signature(getattr(state, name), eval_str=True) == expected


@pytest.mark.parametrize("name", NAMES)
def test_unbound_settings_refuse_before_any_sampling_or_recompute(name: str) -> None:
    bound = artifact(bound_config())
    unbound = c.ConfigBinding(c.unbound_config(), c.unbound_receipts())
    with pytest.raises(e.UnboundSetting):
        _run(name, carried(bound, sample_entries()), bound, unbound)

    config = with_section(bound_config(), "state", resample_cap=c.UNBOUND)
    bound = artifact(config)
    with pytest.raises(e.UnboundSetting, match=r"state\.resample_cap"):
        _run(name, carried(bound, sample_entries()), bound, binding(config))


@pytest.mark.parametrize("name", NAMES)
def test_a_binding_that_is_not_the_artifact_configuration_refuses(name: str) -> None:
    config = bound_config()
    bound = artifact(config)
    carry = carried(bound, sample_entries())
    receipts = dataclasses.replace(binding(config).receipts, bound_config_sha256=NEUTRAL_SHA)
    forged = c.ConfigBinding(config, receipts)
    with pytest.raises(e.ConfigMismatch):
        _run(name, carry, bound, forged)
    other = binding(bound_config(c.RoundingRule.HALF_UP))
    with pytest.raises(e.ConfigMismatch, match="artifact"):
        _run(name, carry, bound, other)


@pytest.mark.parametrize("name", NAMES)
def test_carried_state_from_another_artifact_refuses(name: str) -> None:
    config = bound_config()
    bound = artifact(config)
    elsewhere = artifact(config, state_schema_version="UNIT-STATE/2")
    with pytest.raises(e.ArtifactIncompatible, match="schema"):
        _run(name, carried(elsewhere, sample_entries()), bound, binding(config))
    unit_schema = artifact(config, state_schema_version="UNIT-STATE/1")
    with pytest.raises(e.ArtifactIncompatible, match="schema"):
        _run(name, carried(unit_schema, sample_entries()), unit_schema, binding(config))
    other_fields = artifact(bound_config(c.RoundingRule.HALF_UP))
    with pytest.raises(e.ArtifactIncompatible, match="field_atom"):
        _run(name, carried(other_fields, sample_entries()), bound, binding(config))


# --- RI-4 replay ---------------------------------------------------------------------------

HEADER = [T.SEQ_START, T.ASSET_US_EQUITY, T.TIMEFRAME_5M, c.DAY_OF_WEEK_BASE + 0]  # Monday


def bar_tokens(
    session_first: bool = False,
    halt: c.HaltTransition | None = None,
    *,
    controls: Sequence[int] = (),
    regime: c.AtomState = UNAVAILABLE,
    bucket: int | None = None,
) -> list[int]:
    """FR-6/FR-22 layout of the UNIT codec bar whose every primitive sits in the [-1, 1) bin."""
    flags = [T.SESSION_OPEN] if session_first else []
    flags += {None: [], c.HaltTransition.HALT: [T.HALT], c.HaltTransition.RESUME: [T.RESUME]}[halt]
    gap = F.OVERNIGHT_GAP if session_first else F.INTRADAY_GAP
    slots = [atom_token(f) for f in (gap, F.BODY, F.UPPER_WICK, F.LOWER_WICK, F.VOLUME)]
    time = c.TIME_OF_DAY_BASE + ((0 if session_first else 1) if bucket is None else bucket)
    return [time, *flags, *controls, *slots, atom_token(F.REGIME, regime), T.END_OF_BAR]


@pytest.mark.parametrize(("session_first", "halt"), CODEC_CASES)
def test_replay_re_encodes_the_record_exactly_as_direct_encoding_does(
    session_first: bool, halt: c.HaltTransition | None
) -> None:
    config = codec_config()
    bound, bind = codec_artifact(config), binding(config)
    rec = codec_record(session_first=session_first, halt=halt)
    result = state.recompute_and_encode(
        (rec,), codec_state(config, session_first=session_first), bound, bind
    )
    (sequence,) = result.sequences
    assert list(sequence.token_ids) == [*HEADER, *bar_tokens(session_first, halt), T.SEQ_END]
    direct = c.BarFields(rec, ((F.REGIME, typed(UNAVAILABLE)),), False)
    assert result.sequences == encode(atomize([direct], bound.alphabets, bind), bound)


def test_an_empty_replay_returns_the_carried_state_unchanged() -> None:
    config = codec_config()
    carry = codec_state(config)
    result = state.recompute_and_encode((), carry, codec_artifact(config), binding(config))
    assert result == c.ReplayResult(c.FieldComputation((), carry, ()), ())


# --- RI-4 rollout ---------------------------------------------------------------------------


def _step(
    sampler: Sampler,
    *,
    session_first: bool = False,
    cap: int = 1,
    stale_close: bool = False,
    **flags: bool,
) -> c.RolloutStep:
    config = codec_config(cap)
    carry = codec_state(config, session_first=session_first, stale_close=stale_close)
    when = codec_context(session_first=session_first, **flags)
    return state.rollout_step(sampler, when, carry, codec_artifact(config), binding(config))


@pytest.mark.parametrize(("session_first", "halt"), CODEC_CASES)
def test_a_valid_sample_is_decoded_recomputed_and_re_encoded(
    session_first: bool, halt: c.HaltTransition | None
) -> None:
    tokens = bar_tokens(session_first, halt)
    sampler = Sampler(tokens)
    step = _step(sampler, session_first=session_first)
    assert sampler.calls == 1
    assert list(step.token_ids) == tokens  # a self-consistent sample re-encodes to itself
    assert (step.invalid_samples, step.resamples) == (0, 0)
    assert step.derived_disagreements == ()
    bar = step.bar
    assert bar.price_basis is c.PriceBasis.RELATIVE_ANCHOR
    assert bar.halt_transition is halt
    # Every bin decodes to its uniform midpoint 0 (FR-11), so the path stays on its anchor 1.0.
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume) == (1.0, 1.0, 1.0, 1.0, 1.0)
    assert step.computation.state.through == bar.context.bar_end
    (fields,) = step.computation.fields
    assert fields.primitive.halt_transition is halt


def _escape(code: str) -> list[int]:
    sign = [T.ESC_NEG] if code.startswith("-") else []
    return [T.ESC, *sign, *(c.ESCAPE_DIGIT_BASE + int(d) for d in code.lstrip("-")), T.ESC_END]


def _swap(tokens: list[int], old: int, new: list[int]) -> list[int]:
    at = tokens.index(old)
    return [*tokens[:at], *new, *tokens[at + 1 :]]


LATER = bar_tokens()
INVALID_LATER = {
    "empty": [],
    "no-end-of-bar": LATER[:-1],
    "not-a-state-piece": _swap(LATER, atom_token(F.BODY), [17]),
    "float-copy-of-a-valid-bar": [float(token) for token in LATER],
    "regime-change-in-state": bar_tokens(controls=[T.REGIME_CHANGE]),
    "wrong-time-bucket": bar_tokens(bucket=2),
    "session-close-on-a-non-last-bar": bar_tokens(controls=[T.SESSION_CLOSE]),
    "incoherent-negative-upper-wick": _swap(LATER, atom_token(F.UPPER_WICK), _escape("-5")),
    "non-finite-body-escape": _swap(LATER, atom_token(F.BODY), _escape("9" * 400)),
}


@pytest.mark.parametrize("bad", INVALID_LATER.values(), ids=INVALID_LATER.keys())
def test_an_invalid_sample_is_counted_and_resampled(bad: list[int]) -> None:
    sampler = Sampler(bad, LATER)
    step = _step(sampler)
    assert sampler.calls == 2
    assert (step.invalid_samples, step.resamples) == (1, 1)
    assert list(step.token_ids) == LATER


@pytest.mark.parametrize(
    ("flags", "bad", "good"),
    [
        pytest.param(
            {"session_first": True},
            bar_tokens(bucket=0),
            bar_tokens(True),
            id="session-first-bar-without-session-open",
        ),
        pytest.param(
            {"session_last": True},
            LATER,
            bar_tokens(controls=[T.SESSION_CLOSE]),
            id="session-last-bar-without-session-close",
        ),
        pytest.param(
            {"session_last": True, "early_close": False},
            bar_tokens(controls=[T.SESSION_CLOSE, T.EARLY_CLOSE]),
            bar_tokens(controls=[T.SESSION_CLOSE]),
            id="early-close-on-a-normal-session",
        ),
    ],
)
def test_a_sample_that_disagrees_with_the_bar_context_is_invalid(
    flags: dict[str, bool], bad: list[int], good: list[int]
) -> None:
    sampler = Sampler(bad, good)
    step = _step(sampler, **flags)
    assert (sampler.calls, step.invalid_samples, step.resamples) == (2, 1, 1)
    assert list(step.token_ids) == good


def test_an_exhausted_resample_cap_refuses_with_its_counts_and_never_returns_a_bar() -> None:
    sampler = Sampler([])
    with pytest.raises(e.ResampleCapExhausted) as caught:
        _step(sampler, cap=2)
    exhausted = caught.value
    assert (exhausted.cap, exhausted.invalid_samples, exhausted.resamples) == (2, 3, 2)
    assert sampler.calls == 3


def test_derived_atoms_that_disagree_with_recomputation_are_reported_then_repaired() -> None:
    sampled = bar_tokens(regime=c.AtomState.WARM_UP)
    step = _step(Sampler(sampled))
    assert step.derived_disagreements == (F.REGIME,)  # M-13a, before repair
    assert list(step.token_ids) == LATER  # the re-encoded bar carries the recomputed atom
    (fields,) = step.computation.fields
    assert fields.conditioning == ((F.REGIME, typed(UNAVAILABLE)),)


def test_a_requantized_primitive_is_repaired_but_is_not_a_derived_disagreement() -> None:
    # UNIT: body escape 5 x 0.001 = 0.005 recomputes into the [-1, 1) bin.
    sampled = _swap(LATER, atom_token(F.BODY), _escape("5"))
    step = _step(Sampler(sampled))
    assert step.derived_disagreements == ()  # M-13a counts derived atoms only
    assert list(step.token_ids) == LATER


def test_an_unavailable_prior_stops_the_step_instead_of_resampling() -> None:
    sampler = Sampler(LATER)
    with pytest.raises(e.PriorUnavailable) as caught:
        _step(sampler, stale_close=True, cap=3)
    assert (caught.value.name, caught.value.state) == ("previous_close", UNAVAILABLE)
    assert sampler.calls == 1


@pytest.mark.parametrize("cap", [-1, True])
def test_a_resample_cap_that_is_not_a_count_refuses_before_sampling(cap: int) -> None:
    sampler = Sampler(LATER)
    with pytest.raises(e.UnsupportedSetting, match="resample_cap"):
        _step(sampler, cap=cap)
    assert sampler.calls == 0


# --- a sampled regime control under CONTROL_TOKEN placement (M-13a) ------------------------


PRIMS = (F.INTRADAY_GAP, F.OVERNIGHT_GAP, F.BODY, F.UPPER_WICK, F.LOWER_WICK, F.VOLUME)
HTF = F.HIGHER_TIMEFRAME_CONTEXT


def _control_token(
    order: tuple[c.FieldId, ...],
) -> tuple[c.MstConfig, c.MstArtifact, dict[tuple[c.FieldId, int], int]]:
    """The UNIT codec under CONTROL_TOKEN placement with slot ``order``; codec token IDs kept."""
    base = codec_config()
    atom = c.require_bound(base.field_atom.fields, "fields")[0].atom
    reference = {spec.field_id: spec for spec in reference_field_specs()}
    fields = tuple(dataclasses.replace(reference[f], atom=atom) for f in order)
    config = with_section(
        base,
        "field_atom",
        regime_placement=c.RegimePlacement.CONTROL_TOKEN,
        fields=fields,
        disabled_categories=frozenset(c.FieldCategory) - {spec.category for spec in fields},
    )
    codec = {alphabet.field_id: alphabet for alphabet in codec_alphabets()}
    alphabets = tuple(
        codec[f]
        if f in codec
        else c.FieldAlphabet(
            f,
            tuple(c.StateAtom(i, s) for i, s in enumerate(sorted(reference[f].typed_states))),
            (0, 0),
            (),
            False,
        )
        for f in order
    )
    known = codec_tokens()
    atoms = [(a.field_id, entry.index) for a in alphabets for entry in a.entries]
    fresh = [item for item in atoms if item not in known]
    ids = known | {item: c.RESERVED_TOKEN_COUNT + len(known) + i for i, item in enumerate(fresh)}
    entries = tuple(
        c.VocabularyEntry(ids[item], (c.Atom(*item),), c.Tier.ATOM, 0, ids[item], None)
        for item in sorted(atoms, key=ids.__getitem__)
    )
    size = c.RESERVED_TOKEN_COUNT + len(entries)
    bound = dataclasses.replace(
        codec_artifact(base),
        config=config,
        alphabets=alphabets,
        vocabulary=c.Vocabulary(size, size, False, entries),
        grammar=build_grammar(alphabets, binding(config)),
    )
    return config, bound, ids


def _control_step(order: tuple[c.FieldId, ...], sampled: list[int]) -> c.RolloutStep:
    config, bound, _ = _control_token(order)
    carry = codec_state(config)
    return state.rollout_step(Sampler(sampled), codec_context(), carry, bound, binding(config))


def _htf_token(status: c.AtomState) -> int:
    _, bound, ids = _control_token((*PRIMS, F.REGIME, HTF))
    (alphabet,) = (a for a in bound.alphabets if a.field_id is HTF)
    (index,) = (
        e.index for e in alphabet.entries if isinstance(e, c.StateAtom) and e.state is status
    )
    return ids[(HTF, index)]


@pytest.mark.parametrize(
    "regime", [UNAVAILABLE, c.AtomState.WARM_UP], ids=["control-only", "control-and-atom"]
)
def test_a_dropped_regime_control_is_reported_once_as_a_derived_disagreement(
    regime: c.AtomState,
) -> None:
    sampled = bar_tokens(controls=[T.REGIME_CHANGE], regime=regime)
    step = _control_step((*PRIMS, F.REGIME), sampled)
    assert step.derived_disagreements == (F.REGIME,)  # reported before repair, once
    assert list(step.token_ids) == LATER  # FIELD has no regime source, so no REGIME_CHANGE


def test_a_regime_control_without_a_regime_slot_is_still_reported() -> None:
    regime_atom = atom_token(F.REGIME, UNAVAILABLE)
    sampled = [t for t in bar_tokens(controls=[T.REGIME_CHANGE]) if t != regime_atom]
    step = _control_step(PRIMS, sampled)
    assert step.derived_disagreements == (F.REGIME,)
    assert list(step.token_ids) == [t for t in LATER if t != regime_atom]


def test_an_unchanged_regime_under_control_token_placement_reports_nothing() -> None:
    step = _control_step((*PRIMS, F.REGIME), LATER)
    assert step.derived_disagreements == ()
    assert list(step.token_ids) == LATER


def test_regime_and_other_derived_disagreements_are_reported_in_slot_order() -> None:
    sampled = [*bar_tokens(controls=[T.REGIME_CHANGE])[:-1], _htf_token(c.AtomState.WARM_UP)]
    step = _control_step((*PRIMS, F.REGIME, HTF), [*sampled, T.END_OF_BAR])
    assert step.derived_disagreements == (F.REGIME, HTF)  # regime's slot precedes HTF's
    assert list(step.token_ids) == [*LATER[:-1], _htf_token(UNAVAILABLE), T.END_OF_BAR]


# --- configuration identity and an unobserved prior session ---------------------------------


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("section", "changes", "digest"), IDENTITY_CHANGES)
def test_carried_state_under_another_calendar_or_session_carry_refuses(
    name: str, section: str, changes: dict[str, object], digest: str
) -> None:
    config = bound_config()
    elsewhere = artifact(with_section(config, section, **changes))
    with pytest.raises(e.ArtifactIncompatible, match=digest):
        _run(name, carried(elsewhere, sample_entries()), artifact(config), binding(config))


def _after_an_unobserved_session(config: c.MstConfig) -> c.CarriedState:
    """Session-first carried state whose last observed session is 1999-12-30 (UNIT).

    The context's clock names 1999-12-31 as the prior session, which had no bars, so no
    completed-session close is available for the overnight gap.
    """
    carry = codec_state(config, session_first=True)
    skipped, observed = PRIOR.isoformat(), "1999-12-30"
    entries = tuple(
        dataclasses.replace(entry, key=entry.key.replace(skipped, observed))
        for entry in carry.entries
    )
    through = datetime(1999, 12, 30, 21, 0, tzinfo=UTC)
    return dataclasses.replace(carry, through=through, entries=entries)


def test_replay_after_an_unobserved_session_stops_with_no_session_close() -> None:
    config = codec_config()
    carry = _after_an_unobserved_session(config)
    with pytest.raises(e.PriorUnavailable) as caught:
        state.recompute_and_encode(
            (codec_record(session_first=True),), carry, codec_artifact(config), binding(config)
        )
    assert (caught.value.name, caught.value.state) == ("previous_session_close", UNAVAILABLE)


def test_rollout_after_an_unobserved_session_stops_instead_of_resampling() -> None:
    config = codec_config(3)
    sampler = Sampler(bar_tokens(True))
    with pytest.raises(e.PriorUnavailable) as caught:
        state.rollout_step(
            sampler,
            codec_context(session_first=True),
            _after_an_unobserved_session(config),
            codec_artifact(config),
            binding(config),
        )
    assert (caught.value.name, caught.value.state) == ("previous_session_close", UNAVAILABLE)
    assert sampler.calls == 1  # never resampled
