"""Taint tracking: every value carries where it came from.

This is the architectural idea behind the project. Prompt-injection detection
is a filter and filters can be bypassed. Information-flow control is different:
it does not try to recognise an attack, it tracks *provenance* and refuses
dangerous combinations regardless of how the attack is phrased.

A :class:`Tainted` value wraps a plain Python value together with a set of
:class:`Label`\\s such as ``trusted:user`` or ``untrusted:web``. Labels
*propagate*: combine two tainted values and the result carries the union of
their labels (this is the "join" / least-upper-bound of lattice-based IFC). So
if an e-mail is ``untrusted:email`` and the agent copies a recipient address out
of it, that address is still ``untrusted:email`` and the policy engine can
refuse to use it as a ``send_email`` recipient.

This is a simplified, teaching-scale runtime: provenance must be set at the
boundaries and propagation only covers the operations modelled here. It mirrors
the spirit of Google DeepMind's CaMeL ("Defeating Prompt Injections by Design",
2025) and Simon Willison's dual-LLM pattern (see :mod:`promptshield.policy`),
not their full generality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Label:
    """A provenance label, e.g. trust='trusted', source='user'."""

    trust: str       # "trusted" or "untrusted"
    source: str      # "user", "web", "email", "file", "tool", "model", ...

    def __str__(self) -> str:
        return f"{self.trust}:{self.source}"

    @property
    def is_trusted(self) -> bool:
        return self.trust == "trusted"


# Convenience constructors for the common labels.
USER = Label("trusted", "user")
SYSTEM = Label("trusted", "system")
WEB = Label("untrusted", "web")
EMAIL = Label("untrusted", "email")
FILE = Label("untrusted", "file")
TOOL = Label("untrusted", "tool")
MODEL = Label("untrusted", "model")


@dataclass(frozen=True)
class Tainted:
    """A value plus the set of labels describing where it came from."""

    value: Any
    labels: frozenset[Label] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.labels, frozenset):
            object.__setattr__(self, "labels", frozenset(self.labels))

    # -- queries -------------------------------------------------------------
    @property
    def is_trusted(self) -> bool:
        """Trusted only if it has at least one label and *every* label is trusted.

        A value with no provenance is treated as untrusted: failing closed is
        the safe default for a security control.
        """
        return bool(self.labels) and all(label.is_trusted for label in self.labels)

    @property
    def is_tainted(self) -> bool:
        return not self.is_trusted

    def has_source(self, source: str) -> bool:
        return any(label.source == source for label in self.labels)

    @property
    def untrusted_sources(self) -> set[str]:
        return {label.source for label in self.labels if not label.is_trusted}

    def labels_str(self) -> str:
        return ", ".join(sorted(str(label) for label in self.labels)) or "(no provenance)"

    # -- propagation ---------------------------------------------------------
    def relabel(self, value: Any) -> "Tainted":
        """A new value that keeps this one's labels (a derivation of it)."""
        return Tainted(value, self.labels)

    def map(self, func: Callable[[Any], Any]) -> "Tainted":
        """Apply ``func`` to the wrapped value; labels are preserved."""
        return Tainted(func(self.value), self.labels)


def as_tainted(value: Any, *labels: Label) -> Tainted:
    return value if isinstance(value, Tainted) else Tainted(value, frozenset(labels))


def join_labels(values: Iterable[Any]) -> frozenset[Label]:
    """Union (lattice join) of the labels of every tainted value in ``values``.

    Plain (non-tainted) values contribute nothing, which is why a literal typed
    by the developer does not add taint.
    """
    labels: set[Label] = set()
    for value in values:
        if isinstance(value, Tainted):
            labels |= value.labels
    return frozenset(labels)


def combine(func: Callable[..., Any], *values: Any, labels: Iterable[Label] = ()) -> Tainted:
    """Run ``func`` on the unwrapped values; result carries the union of all
    input labels (plus any extra ``labels``). This is the taint-propagating
    version of an operation: concatenation, formatting, parsing, etc."""
    raw = [v.value if isinstance(v, Tainted) else v for v in values]
    result_labels = join_labels(values) | frozenset(labels)
    return Tainted(func(*raw), result_labels)


def concat(*parts: Any, sep: str = "") -> Tainted:
    """String concatenation that propagates taint (the typical way untrusted
    text contaminates a derived string)."""
    return combine(lambda *xs: sep.join(str(x) for x in xs), *parts)
