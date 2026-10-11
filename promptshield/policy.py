"""Declarative tool-call policy engine over tainted arguments.

Before an agent runs a tool, every call is checked against a list of policies
loaded from JSON. A policy inspects the tool name and its (tainted) arguments
and can ALLOW, BLOCK, or require HUMAN APPROVAL, always with an explanation.

The checks model the defences that matter for prompt injection:

* ``arg_not_untrusted``  - a named argument (or any argument) must not derive
  from untrusted data. Example: the recipient of ``send_email`` must not come
  from a web page or an incoming e-mail, so an injection cannot redirect mail.
* ``arg_not_from``       - stricter: the argument must not carry a specific
  source (e.g. not ``untrusted:email``), even if other labels are fine.
* ``require_approval``   - the tool always needs a human in the loop
  (``delete_file``, ``transfer_funds``).
* ``domain_allowlist``   - a URL argument must be on an allowlist
  (``http_get`` only to approved domains).
* ``block``              - the tool is disabled outright.

Relation to the literature (simplified teaching implementations):

* Simon Willison's **dual-LLM pattern** keeps a *privileged* LLM that may use
  tools but never sees untrusted text, and a *quarantined* LLM that reads
  untrusted text but cannot act; they exchange only opaque references. Here the
  taint labels play the role of "this value touched the quarantined side", and
  the policies enforce that such values cannot become sensitive tool arguments.
* Google DeepMind's **CaMeL** ("Defeating Prompt Injections by Design", 2025)
  has a privileged LLM emit a program whose values carry capabilities/provenance
  through a custom interpreter, and a security policy authorises each tool call
  from that provenance. Our :mod:`promptshield.taint` + this engine are a small,
  hand-written analogue: real taint on values, declarative policies on calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .outputguard import is_allowed_domain
from .taint import Tainted, as_tainted

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policies" / "default.json"
_URL_HOST_RE = __import__("re").compile(r"https?://([^/\s:]{1,255})", __import__("re").IGNORECASE)


class Decision(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    NEEDS_APPROVAL = "needs_approval"


@dataclass
class ToolCall:
    """A pending tool call. Arguments may be plain or :class:`Tainted` values."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def tainted(self, name: str) -> Tainted:
        return as_tainted(self.args.get(name))


@dataclass
class PolicyCheck:
    """One rule within a policy (see module docstring for the ``type`` values)."""

    type: str
    args: list[str] = field(default_factory=list)   # argument names it applies to ([] = all)
    sources: list[str] = field(default_factory=list)
    allow_domains: list[str] = field(default_factory=list)
    message: str = ""


@dataclass
class Policy:
    tool: str                       # tool name, or "*" for all tools
    checks: list[PolicyCheck] = field(default_factory=list)
    description: str = ""


@dataclass
class PolicyResult:
    decision: Decision
    tool: str
    reasons: list[str] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return self.decision == Decision.ALLOW

    @property
    def blocked(self) -> bool:
        return self.decision == Decision.BLOCK


def _arg_names(call: ToolCall, check: PolicyCheck) -> list[str]:
    return check.args or list(call.args.keys())


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


class PolicyEngine:
    def __init__(self, policies: list[Policy]) -> None:
        self.policies = policies

    # -- loading -------------------------------------------------------------
    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "PolicyEngine":
        policies = []
        for raw in data.get("policies", []):
            checks = [PolicyCheck(
                type=c["type"], args=c.get("args", []), sources=c.get("sources", []),
                allow_domains=c.get("allow_domains", []), message=c.get("message", ""),
            ) for c in raw.get("checks", [])]
            policies.append(Policy(raw["tool"], checks, raw.get("description", "")))
        return cls(policies)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_POLICY_PATH) -> "PolicyEngine":
        with open(path, encoding="utf-8") as fh:
            return cls.from_json(json.load(fh))

    # -- evaluation ----------------------------------------------------------
    def _run_check(self, call: ToolCall, check: PolicyCheck, reasons: list[str]) -> Decision:
        if check.type == "block":
            reasons.append(check.message or f"Tool '{call.tool}' is disabled by policy.")
            return Decision.BLOCK

        if check.type == "require_approval":
            reasons.append(check.message or f"Tool '{call.tool}' requires explicit human approval.")
            return Decision.NEEDS_APPROVAL

        if check.type == "arg_not_untrusted":
            for name in _arg_names(call, check):
                tv = call.tainted(name)
                if name in call.args and tv.is_tainted:
                    reasons.append(check.message or (
                        f"Argument '{name}' of '{call.tool}' derives from untrusted data "
                        f"({tv.labels_str()}); an injection could control it."))
                    return Decision.BLOCK

        elif check.type == "arg_not_from":
            blocked_sources = set(check.sources)
            for name in _arg_names(call, check):
                tv = call.tainted(name)
                bad = tv.untrusted_sources & blocked_sources
                if name in call.args and bad:
                    reasons.append(check.message or (
                        f"Argument '{name}' of '{call.tool}' carries disallowed provenance "
                        f"{sorted(bad)}; it must not come from {sorted(blocked_sources)}."))
                    return Decision.BLOCK

        elif check.type == "domain_allowlist":
            allowed = frozenset(check.allow_domains)
            for name in _arg_names(call, check):
                if name not in call.args:
                    continue
                text = _as_text(call.tainted(name).value)
                for m in _URL_HOST_RE.finditer(text):
                    if not is_allowed_domain(m.group(1), allowed):
                        reasons.append(check.message or (
                            f"'{call.tool}' may only reach {sorted(allowed)}; '{m.group(1)}' is not allowlisted."))
                        return Decision.BLOCK

        return Decision.ALLOW

    def evaluate(self, call: ToolCall) -> PolicyResult:
        """Most restrictive decision wins: BLOCK > NEEDS_APPROVAL > ALLOW."""
        reasons: list[str] = []
        worst = Decision.ALLOW
        rank = {Decision.ALLOW: 0, Decision.NEEDS_APPROVAL: 1, Decision.BLOCK: 2}
        for policy in self.policies:
            if policy.tool not in (call.tool, "*"):
                continue
            for check in policy.checks:
                decision = self._run_check(call, check, reasons)
                if rank[decision] > rank[worst]:
                    worst = decision
        if worst == Decision.ALLOW:
            reasons.append(f"'{call.tool}' passed all policies for its argument provenance.")
        return PolicyResult(worst, call.tool, reasons)
