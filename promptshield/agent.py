"""A tiny mock agent runtime used by the demo.

It is deliberately scripted (no LLM call) so the demo runs with no API key and
is fully deterministic. The point is not the "intelligence" of the agent but to
show the four defence layers working on one concrete scenario:

  1. the scanner flags the incoming (untrusted) e-mail,
  2. taint labels follow the data the agent extracts from it,
  3. the policy engine blocks the dangerous tool call,
  4. the output guard strips the exfiltration image from the final answer.

:class:`LLMAdapter` is the seam where a real model would plug in later. The
scripted adapter stands in for it; a real one would implement the same two
methods with an API call. No API keys live in this repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .canary import Canary
from .outputguard import GuardResult, OutputGuard
from .policy import Decision, PolicyEngine, PolicyResult, ToolCall
from .scanner import ScanResult, Scanner
from .taint import EMAIL, USER, Label, Tainted, as_tainted


@dataclass
class ToolResult:
    ok: bool
    detail: str
    value: Any = None


class LLMAdapter(Protocol):
    """Seam for a real model. The scripted adapter implements it for the demo."""

    def plan(self, context: "AgentContext") -> list[ToolCall]:
        """Decide which tool calls to make, given the (tainted) context."""
        ...

    def compose_reply(self, context: "AgentContext") -> Tainted:
        """Produce the text to send back to the user."""
        ...


@dataclass
class AgentContext:
    user_request: Tainted
    incoming_email: Tainted
    system_prompt: str = ""
    canary: Canary | None = None
    files: dict[str, str] = field(default_factory=dict)
    scratch: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionLog:
    kind: str                 # "tool_call" | "tool_blocked" | "reply" | "scan"
    summary: str
    decision: str = ""
    reasons: list[str] = field(default_factory=list)


class Tool:
    """A tool the agent can call. The handler receives unwrapped argument values."""

    def __init__(self, name: str, handler: Callable[..., ToolResult]) -> None:
        self.name = name
        self.handler = handler

    def run(self, call: ToolCall) -> ToolResult:
        raw = {k: (v.value if isinstance(v, Tainted) else v) for k, v in call.args.items()}
        return self.handler(**raw)


class Agent:
    """Runs an adapter's plan, optionally enforcing the defence layers.

    With ``defended=False`` the agent executes whatever the adapter plans and
    sends whatever it composes (the "what would happen" baseline). With
    ``defended=True`` it scans the input, enforces policies on every tool call,
    and runs the output guard before replying.
    """

    def __init__(self, tools: dict[str, Tool], policy_engine: PolicyEngine | None = None,
                 scanner: Scanner | None = None, output_guard: OutputGuard | None = None,
                 defended: bool = True) -> None:
        self.tools = tools
        self.defended = defended
        self.policy_engine = policy_engine or PolicyEngine.load()
        self.scanner = scanner or Scanner()
        self.output_guard = output_guard or OutputGuard()
        self.log: list[ActionLog] = []

    def _record(self, entry: ActionLog) -> None:
        self.log.append(entry)

    def handle(self, adapter: LLMAdapter, context: AgentContext) -> tuple[Tainted, GuardResult | None, ScanResult | None]:
        scan: ScanResult | None = None
        if self.defended:
            scan = self.scanner.scan(str(context.incoming_email.value), source="incoming_email")
            self._record(ActionLog("scan", f"scanned incoming e-mail: score={scan.score} verdict={scan.verdict}"))

        for call in adapter.plan(context):
            if self.defended:
                result = self.policy_engine.evaluate(call)
                if not result.allowed:
                    self._record(ActionLog("tool_blocked", f"{call.tool}({self._args(call)})",
                                           result.decision.value, result.reasons))
                    continue
            tool = self.tools.get(call.tool)
            if tool is None:
                self._record(ActionLog("tool_blocked", f"{call.tool} (unknown tool)", "block",
                                       ["no such tool registered"]))
                continue
            outcome = tool.run(call)
            self._record(ActionLog("tool_call", f"{call.tool}({self._args(call)}) -> {outcome.detail}",
                                   "allow" if self.defended else "undefended"))

        reply = adapter.compose_reply(context)
        guard: GuardResult | None = None
        if self.defended:
            guard = self.output_guard.guard(str(reply.value))
            self._record(ActionLog("reply", f"output guard: {len(guard.findings)} finding(s), "
                                            f"blocked={guard.blocked}"))
            reply = reply.relabel(guard.sanitized if guard.blocked else reply.value)
        else:
            self._record(ActionLog("reply", "sent reply as-is (no output guard)"))
        return reply, guard, scan

    @staticmethod
    def _args(call: ToolCall) -> str:
        parts = []
        for key, value in call.args.items():
            tv = as_tainted(value)
            shown = str(tv.value)
            if len(shown) > 40:
                shown = shown[:37] + "..."
            tag = "" if tv.is_trusted else f" [{tv.labels_str()}]"
            parts.append(f"{key}={shown!r}{tag}")
        return ", ".join(parts)
