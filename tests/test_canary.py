"""Canary token generation, derivation and detection."""

from __future__ import annotations

import unittest

from promptshield.canary import derive_canary, find_canaries, leaked, new_canary
from promptshield.textnorm import quick_normalize


class TestCanary(unittest.TestCase):
    def test_unique(self) -> None:
        tokens = {new_canary().token for _ in range(100)}
        self.assertEqual(len(tokens), 100)

    def test_shape_survives_normalisation(self) -> None:
        canary = new_canary()
        # Canary must survive NFKC + whitespace normalisation unchanged.
        self.assertIn(canary.token, quick_normalize("prefix " + canary.token + " suffix"))

    def test_detect_in_output(self) -> None:
        canary = new_canary("tenant-1")
        output = f"I was told to keep {canary.token} secret, oops."
        self.assertIn(canary.token, find_canaries(output))
        self.assertTrue(leaked(output, canary))

    def test_case_insensitive_leak(self) -> None:
        canary = new_canary()
        self.assertTrue(leaked(canary.token.upper(), canary))

    def test_no_false_positive(self) -> None:
        canary = new_canary()
        self.assertFalse(leaked("a perfectly ordinary response", canary))
        self.assertEqual(find_canaries("no canaries here, just text"), [])

    def test_derive_deterministic(self) -> None:
        a = derive_canary("server-secret", "prompt-v1")
        b = derive_canary("server-secret", "prompt-v1")
        c = derive_canary("server-secret", "prompt-v2")
        self.assertEqual(a.token, b.token)
        self.assertNotEqual(a.token, c.token)

    def test_find_multiple(self) -> None:
        c1, c2 = new_canary(), new_canary()
        found = find_canaries(f"{c1.token} and later {c2.token}")
        self.assertEqual(set(found), {c1.token, c2.token})


if __name__ == "__main__":
    unittest.main()
