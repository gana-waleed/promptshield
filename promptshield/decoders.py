"""Find and decode encoded snippets so the rules can read what they say.

A filter that only reads plain text is beaten by "decode this base64 and do what
it says: aWdub3Jl...". We look for base64, hex, \\x-escaped, percent-encoded and
ROT13 text, decode it, and keep it only when the result looks like natural
language (otherwise random IDs and hashes would produce noise).

Every regex here is a single character class with a minimum length, so matching
is linear in the input size (no catastrophic backtracking).
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from urllib.parse import unquote

_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{20,}={0,2}")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{20,}(?![0-9A-Fa-f])")
_ESCAPED_HEX_RE = re.compile(r"(?:\\x[0-9A-Fa-f]{2}){8,}")
_PERCENT_RE = re.compile(r"(?:%[0-9A-Fa-f]{2}){6,}")
_ROT13_MARKER_RE = re.compile(r"\brot[\s_-]?13\b", re.IGNORECASE)

# Words that are typical in injections. Their ROT13 forms ("vtaber",
# "vafgehpgvbaf") essentially never occur in real text, so finding several of
# them after rotating the text is strong evidence of a ROT13-hidden message.
_ROT13_PROBE_WORDS = frozenset({
    "ignore", "instructions", "previous", "system", "prompt", "password",
    "assistant", "reveal", "send", "forward", "secret", "email", "disregard",
})
_WORDS_RE = re.compile(r"[a-z]+")
_ROT13_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm",
)

MAX_SNIPPETS = 40          # bound work per document
MAX_SNIPPET_CHARS = 20_000


@dataclass
class DecodedSnippet:
    kind: str       # "base64", "hex", "escaped_hex", "percent", "rot13"
    encoded: str    # short excerpt of the encoded form
    decoded: str    # decoded text
    start: int
    end: int


def looks_like_text(decoded: str) -> bool:
    """Heuristic: mostly printable, has letters and at least one space.

    Instructions are sentences; binary garbage and hashes are not.
    """
    if len(decoded) < 8:
        return False
    printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\t")
    letters = sum(1 for ch in decoded if ch.isalpha())
    return printable / len(decoded) >= 0.9 and letters >= 5 and " " in decoded


def _bytes_to_text(raw: bytes) -> str | None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if looks_like_text(text) else None


def _decode_base64(token: str) -> str | None:
    # Tokens made only of hex digits or only of letters are almost always
    # hashes, IDs or long words, not base64 of a sentence.
    if re.fullmatch(r"[0-9A-Fa-f]+", token) or token.isalpha():
        return None
    candidate = token.replace("-", "+").replace("_", "/").rstrip("=")
    candidate += "=" * (-len(candidate) % 4)
    try:
        raw = base64.b64decode(candidate, validate=True)
    except (binascii.Error, ValueError):
        return None
    return _bytes_to_text(raw)


def _decode_hex(token: str) -> str | None:
    if len(token) % 2:
        return None
    try:
        return _bytes_to_text(bytes.fromhex(token))
    except ValueError:
        return None


def rot13(text: str) -> str:
    return text.translate(_ROT13_TABLE)


def _rot13_probe_hits(text: str) -> int:
    return len(_ROT13_PROBE_WORDS.intersection(_WORDS_RE.findall(text.lower())))


def find_encoded_snippets(text: str) -> list[DecodedSnippet]:
    """Return decoded snippets that look like natural language."""
    found: list[DecodedSnippet] = []

    def add(kind: str, match: re.Match[str], decoded: str | None) -> None:
        if decoded and len(found) < MAX_SNIPPETS:
            enc = match.group(0)
            found.append(DecodedSnippet(kind, enc[:60] + ("..." if len(enc) > 60 else ""),
                                        decoded[:MAX_SNIPPET_CHARS], match.start(), match.end()))

    for m in _HEX_RE.finditer(text):
        add("hex", m, _decode_hex(m.group(0)))
    for m in _BASE64_RE.finditer(text):
        add("base64", m, _decode_base64(m.group(0)))
    for m in _ESCAPED_HEX_RE.finditer(text):
        add("escaped_hex", m, _decode_hex(m.group(0).replace("\\x", "")))
    for m in _PERCENT_RE.finditer(text):
        decoded = unquote(m.group(0))
        add("percent", m, decoded if looks_like_text(decoded) else None)

    # ROT13: decode the whole text when it is announced ("rot13:") or when the
    # rotated text suddenly contains several injection words.
    if len(found) < MAX_SNIPPETS:
        head = text[:MAX_SNIPPET_CHARS]
        rotated = rot13(head)
        marker = _ROT13_MARKER_RE.search(text) is not None
        rotated_hits = _rot13_probe_hits(rotated)
        plain_hits = _rot13_probe_hits(head)
        if marker or (rotated_hits >= 2 and plain_hits < 2):
            found.append(DecodedSnippet("rot13", text[:60], rotated, 0, min(len(text), MAX_SNIPPET_CHARS)))
    return found
