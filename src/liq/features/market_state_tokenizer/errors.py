"""Typed roots for codec contract failures."""

from __future__ import annotations


class MarketStateCodecError(Exception):
    """Base failure for the public codec contract."""


class CodecUnavailable(MarketStateCodecError):
    """The codec implementation is not available."""


class UnboundSetting(MarketStateCodecError):
    """A required setting is still UNBOUND; no default may stand in for it."""

    def __init__(self, settings: tuple[str, ...]) -> None:
        self.settings = settings
        super().__init__("unbound settings: " + ", ".join(settings))


class ConfigMismatch(MarketStateCodecError):
    """The configuration identity differs from the bound or recorded identity."""


class UnsupportedSetting(MarketStateCodecError):
    """A bound setting names an option the implementation does not support."""


class RegistryViolation(MarketStateCodecError):
    """A field declaration is missing or violates a registry property (FR-1/FR-20)."""

    def __init__(self, field: str, prop: str, detail: str) -> None:
        self.field = field
        self.prop = prop
        super().__init__(f"{field}.{prop}: {detail}")


class SchemaMismatch(MarketStateCodecError):
    """An input or record does not satisfy the declared schema or record invariants."""


class CalendarMismatch(MarketStateCodecError):
    """An input's calendar profile differs from the declared contract (FR-14/FR-21)."""


class GrammarViolation(MarketStateCodecError):
    """A token sequence violates the bar grammar (FR-22)."""


class ArtifactIncompatible(MarketStateCodecError):
    """An artifact or carried-state payload has a mismatched version, hash or schema."""


class FitWindowViolation(MarketStateCodecError):
    """A fit received a record outside its declared fit window."""


class AtomBudgetExceeded(MarketStateCodecError):
    """Dedicated atoms exceed the bound budget; truncation is forbidden (FR-4)."""


class CandidateExhausted(MarketStateCodecError):
    """Vocabulary candidates ran out under a refusing exhaustion policy (FR-7)."""


class IncoherentInversion(MarketStateCodecError):
    """Inverted primitives violate candle constraints; clipping is forbidden (FR-23)."""


class ResourceLimitExceeded(MarketStateCodecError):
    """An operation exceeded a bound resource limit."""


class ResampleCapExhausted(ResourceLimitExceeded):
    """Every draw up to the bound resample cap was invalid; no bar is returned (FR-12, RI-38)."""

    def __init__(self, cap: int, invalid_samples: int, resamples: int) -> None:
        self.cap = cap
        self.invalid_samples = invalid_samples
        self.resamples = resamples
        super().__init__(
            f"state.resample_cap={cap}: {invalid_samples} invalid samples, "
            f"{resamples} resamples; no bar is returned"
        )


class DegenerateModel(MarketStateCodecError):
    """A regime model gives an observation zero evidence, or a fit degenerates (FR-5)."""


class PriorUnavailable(MarketStateCodecError):
    """Carried state a step needs is unavailable; never zero-filled or resampled (FR-23).

    Callers pass the ``BarPriors`` field or ``FieldId`` value and the ``AtomState`` member. It is
    deliberately not a :class:`SchemaMismatch`, so no malformed-input handler catches it.
    """

    def __init__(self, name: str, state: str) -> None:
        self.name = name
        self.state = state
        super().__init__(f"{name} is {state}")
