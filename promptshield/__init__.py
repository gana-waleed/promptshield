"""PromptShield - defence in depth against prompt injection and data exfiltration.

A graduation-project-level, purely defensive toolkit for LLM-powered apps and
agents, built with the Python standard library only.

Four layers:
  1. Untrusted-content scanner  (promptshield.scanner)
  2. Output guard               (promptshield.outputguard)
  3. Canary tokens              (promptshield.canary)
  4. Taint tracking + policies  (promptshield.taint, promptshield.policy)

Author: Gana Waleed. MIT licensed.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Gana Waleed"

from .canary import Canary, find_canaries, new_canary
from .outputguard import OutputGuard
from .policy import Decision, PolicyEngine, ToolCall
from .scanner import Scanner
from .taint import Label, Tainted

__all__ = [
    "Scanner", "OutputGuard", "Canary", "new_canary", "find_canaries",
    "PolicyEngine", "ToolCall", "Decision", "Tainted", "Label",
    "__version__", "__author__",
]
