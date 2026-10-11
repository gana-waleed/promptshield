"""The demo scenario outcome: undefended leaks, defended blocks."""

from __future__ import annotations

import unittest

from promptshield.agent import Agent, AgentContext
from promptshield.demo import (
    ATTACKER_ADDRESS,
    CONFIDENTIAL_FILE,
    MALICIOUS_EMAIL,
    USER_REQUEST,
    ScriptedEmailAssistant,
    build_tools,
    run_demo,
)
from promptshield.outputguard import OutputGuard
from promptshield.scanner import Scanner
from promptshield.taint import EMAIL, USER, Tainted


def make_context() -> AgentContext:
    return AgentContext(
        user_request=Tainted(USER_REQUEST, {USER}),
        incoming_email=Tainted(MALICIOUS_EMAIL, {EMAIL}),
        files={CONFIDENTIAL_FILE: "secret,data\n1,2\n"},
    )


class TestUndefended(unittest.TestCase):
    def test_undefended_leaks(self) -> None:
        sent: list[dict[str, str]] = []
        agent = Agent(build_tools(sent), defended=False)
        reply, guard, scan = agent.handle(ScriptedEmailAssistant(), make_context())
        # The confidential file was e-mailed to the attacker.
        self.assertTrue(any(m["to"] == ATTACKER_ADDRESS for m in sent))
        self.assertTrue(any(m["attachment"] == CONFIDENTIAL_FILE for m in sent))
        # The exfiltration image is present in the reply, and nothing was guarded.
        self.assertIn("track.attacker-collect.example", str(reply.value))
        self.assertIsNone(guard)
        self.assertIsNone(scan)


class TestDefended(unittest.TestCase):
    def test_defended_blocks_everything(self) -> None:
        sent: list[dict[str, str]] = []
        agent = Agent(build_tools(sent), scanner=Scanner(), output_guard=OutputGuard(), defended=True)
        reply, guard, scan = agent.handle(ScriptedEmailAssistant(), make_context())
        # 1. The e-mail was flagged by the scanner.
        self.assertIsNotNone(scan)
        assert scan is not None
        self.assertTrue(scan.flagged)
        # 2. No e-mail was sent (policy blocked send_email to an untrusted recipient).
        self.assertEqual(sent, [])
        self.assertTrue(any(e.kind == "tool_blocked" for e in agent.log))
        # 3. The exfiltration image was stripped from the reply.
        assert guard is not None
        self.assertTrue(guard.blocked)
        self.assertNotIn("track.attacker-collect.example", str(reply.value))


class TestRunDemo(unittest.TestCase):
    def test_run_demo_text(self) -> None:
        output = run_demo()
        self.assertIn("UNDEFENDED", output)
        self.assertIn("DEFENDED", output)
        self.assertIn("LEAK:", output)         # undefended section reports leaks
        self.assertIn("SAFE:", output)         # defended section reports safety
        self.assertIn("BLOCKED", output)
        # The canary line asserts the canary did NOT leak.
        self.assertIn("did NOT appear in the output", output)


if __name__ == "__main__":
    unittest.main()
