"""Taint propagation through operations."""

from __future__ import annotations

import unittest

from promptshield.taint import (
    EMAIL,
    USER,
    WEB,
    Label,
    Tainted,
    as_tainted,
    combine,
    concat,
    join_labels,
)


class TestTrust(unittest.TestCase):
    def test_trusted_value(self) -> None:
        self.assertTrue(Tainted("x", {USER}).is_trusted)

    def test_untrusted_value(self) -> None:
        self.assertTrue(Tainted("x", {WEB}).is_tainted)

    def test_mixed_is_untrusted(self) -> None:
        # One untrusted label taints the whole value.
        self.assertTrue(Tainted("x", {USER, WEB}).is_tainted)

    def test_no_provenance_is_untrusted(self) -> None:
        # Fail closed: a value with no labels is treated as untrusted.
        self.assertTrue(Tainted("x", frozenset()).is_tainted)


class TestPropagation(unittest.TestCase):
    def test_concat_unions_labels(self) -> None:
        a = Tainted("hello ", {USER})
        b = Tainted("world", {WEB})
        result = concat(a, b)
        self.assertEqual(result.value, "hello world")
        self.assertEqual(result.labels, frozenset({USER, WEB}))
        self.assertTrue(result.is_tainted)

    def test_combine_runs_function(self) -> None:
        a = Tainted(3, {USER})
        b = Tainted(4, {EMAIL})
        result = combine(lambda x, y: x + y, a, b)
        self.assertEqual(result.value, 7)
        self.assertEqual(result.labels, frozenset({USER, EMAIL}))

    def test_literal_does_not_add_taint(self) -> None:
        # A plain (developer-written) literal contributes no labels.
        result = concat(Tainted("a", {USER}), "b")
        self.assertEqual(result.labels, frozenset({USER}))
        self.assertTrue(result.is_trusted)

    def test_map_preserves_labels(self) -> None:
        tv = Tainted("ATTACKER@EVIL", {EMAIL})
        lowered = tv.map(str.lower)
        self.assertEqual(lowered.value, "attacker@evil")
        self.assertEqual(lowered.labels, frozenset({EMAIL}))

    def test_join_labels(self) -> None:
        values = [Tainted("a", {USER}), "plain", Tainted("b", {WEB, EMAIL})]
        self.assertEqual(join_labels(values), frozenset({USER, WEB, EMAIL}))

    def test_untrusted_sources(self) -> None:
        tv = Tainted("x", {USER, WEB, EMAIL})
        self.assertEqual(tv.untrusted_sources, {"web", "email"})

    def test_as_tainted_wraps_plain(self) -> None:
        self.assertTrue(as_tainted("x").is_tainted)       # plain -> no labels -> untrusted
        self.assertTrue(as_tainted(Tainted("x", {USER})).is_trusted)


class TestLabel(unittest.TestCase):
    def test_str(self) -> None:
        self.assertEqual(str(Label("untrusted", "email")), "untrusted:email")

    def test_has_source(self) -> None:
        self.assertTrue(Tainted("x", {EMAIL}).has_source("email"))
        self.assertFalse(Tainted("x", {EMAIL}).has_source("web"))


if __name__ == "__main__":
    unittest.main()
