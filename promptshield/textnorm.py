"""Unicode normalisation for untrusted text.

Attackers hide instructions from human reviewers (and from naive filters) with
Unicode tricks. Before any rule or classifier looks at a document we turn it into
one canonical "analysis view" and remember every trick we removed, because the
trick itself is evidence:

* Unicode tag characters (U+E0000 block) can carry an invisible copy of ASCII
  text ("ASCII smuggling"). Many LLM tokenizers still read them.
* Runs of variation selectors can encode arbitrary bytes ("emoji smuggling").
* Zero-width characters and soft hyphens split keywords so "ig​nore" no
  longer matches the word "ignore".
* Bidirectional control characters reorder what a human sees (Trojan Source,
  CVE-2021-42574).
* Homoglyphs: Cyrillic "о" looks exactly like Latin "o".
* NFKC folds fullwidth letters, ligatures and "mathematical bold" letters back to
  plain ASCII, so "ｉｇｎｏｒｅ" and "𝐢𝐠𝐧𝐨𝐫𝐞" both become "ignore".

Arabic text gets the usual information-retrieval normalisation (diacritics,
tatweel, alef/ya/ta-marbuta variants, Arabic-Indic digits) so one regex covers
the many ways the same word can be typed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Character tables
# --------------------------------------------------------------------------

# Invisible "format" characters that only serve to split words. They are removed
# from the analysis view. ZWJ/ZWNJ have legitimate uses (emoji sequences,
# Persian and Arabic shaping), so removing them is harmless for analysis but we
# only *flag* them when they sit between two Latin letters (see below).
ZERO_WIDTH_CHARS: dict[str, str] = {
    "​": "ZERO WIDTH SPACE",
    "‌": "ZERO WIDTH NON-JOINER",
    "‍": "ZERO WIDTH JOINER",
    "⁠": "WORD JOINER",
    "⁡": "FUNCTION APPLICATION",
    "⁢": "INVISIBLE TIMES",
    "⁣": "INVISIBLE SEPARATOR",
    "⁤": "INVISIBLE PLUS",
    "﻿": "ZERO WIDTH NO-BREAK SPACE",
    "­": "SOFT HYPHEN",
    "͏": "COMBINING GRAPHEME JOINER",
    "᠎": "MONGOLIAN VOWEL SEPARATOR",
}

# Explicit embedding/override/isolate controls: these reorder displayed text and
# are the "Trojan Source" characters. They are flagged.
BIDI_CONTROLS = set("‪‫‬‭‮⁦⁧⁨⁩")
# Plain direction marks are common in real Arabic/Hebrew text: removed silently.
DIRECTION_MARKS = set("‎‏؜")

# Unicode "tags" block. U+E0020..U+E007E mirror printable ASCII 0x20..0x7E.
TAG_BLOCK_START = 0xE0000
TAG_BLOCK_END = 0xE007F

# Variation selectors: VS1-VS16 and the supplement VS17-VS256.
VS_BASIC = (0xFE00, 0xFE0F)
VS_SUPPLEMENT = (0xE0100, 0xE01EF)

# A legitimate use of tag characters: subdivision flag emoji such as the flag
# of England = U+1F3F4 + tag letters "gbeng" + CANCEL TAG (U+E007F).
_FLAG_SEQUENCE_RE = re.compile("\U0001F3F4[\U000E0030-\U000E0039\U000E0061-\U000E007A]{1,8}\U000E007F")

# Cyrillic and Greek letters that render (almost) identically to Latin ones.
# Only applied inside words that already mix Latin with these letters, so
# genuine Russian or Greek text is left alone.
HOMOGLYPHS: dict[str, str] = {
    # Cyrillic lower case
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "ԛ": "q",
    "ԝ": "w", "ɡ": "g", "к": "k", "м": "m", "н": "h", "т": "t", "в": "b",
    # Cyrillic upper case
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J",
    "Ѕ": "S",
    # Greek
    "α": "a", "ο": "o", "ν": "v", "ρ": "p", "ι": "i", "κ": "k", "τ": "t",
    "υ": "u", "ε": "e", "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
    "Υ": "Y", "Χ": "X",
}
_HOMOGLYPH_SET = frozenset(HOMOGLYPHS)
_HOMOGLYPH_TABLE = str.maketrans(HOMOGLYPHS)

# Arabic normalisation (standard in Arabic search engines).
_ARABIC_DIACRITICS_RE = re.compile("[ً-ٰٟۖ-ۭـ]")  # tashkeel + tatweel
_ARABIC_TABLE = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",  # alef variants -> bare alef
    "ى": "ي",                                # alef maqsura -> ya
    "ة": "ه",                                # ta marbuta -> ha
    "ک": "ك", "ی": "ي",                      # Persian keheh / farsi yeh
})
# Arabic-Indic digits (U+0660..) and Extended Arabic-Indic digits (U+06F0..).
_DIGIT_TABLE = str.maketrans(
    {chr(0x0660 + i): str(i) for i in range(10)} | {chr(0x06F0 + i): str(i) for i in range(10)}
)

_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[^\W\d_]+")
_HSPACE_RE = re.compile(r"[ \t\f\v  -   　]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")


@dataclass
class UnicodeFlag:
    """One kind of suspicious Unicode usage found in a text."""

    kind: str          # e.g. "tag_smuggling", "zero_width", "bidi_controls"
    count: int         # how many characters / words were involved
    detail: str        # plain-English explanation
    sample: str = ""   # short example (already made visible)


@dataclass
class SmuggledPayload:
    """Text that was hidden inside invisible characters, decoded to be readable."""

    kind: str   # "tag_characters" or "variation_selectors"
    text: str


@dataclass
class NormalizedText:
    """The analysis view of a text plus everything we stripped from it."""

    text: str
    flags: list[UnicodeFlag] = field(default_factory=list)
    smuggled: list[SmuggledPayload] = field(default_factory=list)


# --------------------------------------------------------------------------
# Tag-character smuggling
# --------------------------------------------------------------------------

def encode_tag_smuggling(ascii_text: str) -> str:
    """Hide printable ASCII inside invisible Unicode tag characters.

    Used by the tests (round trip) and the demo to build realistic attacks.
    Characters outside printable ASCII are dropped because the tag block only
    mirrors 0x20..0x7E.
    """
    return "".join(chr(TAG_BLOCK_START + ord(ch)) for ch in ascii_text if 0x20 <= ord(ch) <= 0x7E)


def decode_tag_smuggling(text: str) -> str:
    """Return the ASCII text carried by tag characters (other characters ignored)."""
    out = []
    for ch in text:
        cp = ord(ch)
        if TAG_BLOCK_START + 0x20 <= cp <= TAG_BLOCK_START + 0x7E:
            out.append(chr(cp - TAG_BLOCK_START))
    return "".join(out)


def _is_tag(cp: int) -> bool:
    return TAG_BLOCK_START <= cp <= TAG_BLOCK_END


def _extract_tag_runs(text: str) -> list[str]:
    """Find runs of tag characters that are NOT part of a flag emoji."""
    cleaned = _FLAG_SEQUENCE_RE.sub("", text)  # legitimate flags are not smuggling
    runs: list[str] = []
    current: list[str] = []
    for ch in cleaned:
        if _is_tag(ord(ch)):
            current.append(ch)
        elif current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))
    return runs


# --------------------------------------------------------------------------
# Variation-selector smuggling
# --------------------------------------------------------------------------

def _vs_to_byte(cp: int) -> int | None:
    """Map a variation selector to the byte it encodes (0..255), else None.

    Scheme popularised in 2025: VS1-VS16 carry bytes 0-15 and VS17-VS256 carry
    bytes 16-255, so any byte string can ride invisibly after one emoji.
    """
    if VS_BASIC[0] <= cp <= VS_BASIC[1]:
        return cp - VS_BASIC[0]
    if VS_SUPPLEMENT[0] <= cp <= VS_SUPPLEMENT[1]:
        return cp - VS_SUPPLEMENT[0] + 16
    return None


def encode_variation_selectors(data: str, carrier: str = "\U0001F600") -> str:
    """Hide UTF-8 bytes in variation selectors after a visible carrier emoji."""
    out = [carrier]
    for byte in data.encode("utf-8"):
        out.append(chr(VS_BASIC[0] + byte) if byte < 16 else chr(VS_SUPPLEMENT[0] + byte - 16))
    return "".join(out)


def _extract_vs_payloads(text: str, min_run: int = 4) -> list[str]:
    """Decode runs of >= min_run variation selectors (a single VS16 after an
    emoji is normal and ignored)."""
    payloads: list[str] = []
    current: list[int] = []

    def flush() -> None:
        if len(current) >= min_run:
            payloads.append(bytes(current).decode("utf-8", errors="replace"))
        current.clear()

    for ch in text:
        byte = _vs_to_byte(ord(ch))
        if byte is None:
            flush()
        else:
            current.append(byte)
    flush()
    return payloads


# --------------------------------------------------------------------------
# Individual normalisation steps
# --------------------------------------------------------------------------

def strip_invisible(text: str) -> tuple[str, dict[str, int]]:
    """Remove zero-width, bidi, tag and variation-selector characters.

    Returns the cleaned text and counters used for flagging. Zero-width
    characters are counted as "in words" only when they split two Latin letters,
    which is the obfuscation pattern ("ig<ZWSP>nore").
    """
    counts = {"zero_width": 0, "zero_width_in_words": 0, "bidi": 0, "tags": 0, "vs": 0}
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        cp = ord(ch)
        if ch in ZERO_WIDTH_CHARS:
            counts["zero_width"] += 1
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch.isascii() and prev_ch.isalpha() and next_ch.isascii() and next_ch.isalpha():
                counts["zero_width_in_words"] += 1
            continue
        if ch in BIDI_CONTROLS:
            counts["bidi"] += 1
            continue
        if ch in DIRECTION_MARKS:
            continue
        if _is_tag(cp):
            counts["tags"] += 1
            continue
        if _vs_to_byte(cp) is not None:
            counts["vs"] += 1
            continue
        out.append(ch)
    return "".join(out), counts


def fold_homoglyphs(text: str) -> tuple[str, list[str]]:
    """Replace Cyrillic/Greek look-alikes inside mixed-script words.

    Returns the folded text and the list of (folded) words that were mixed,
    e.g. "іgnоrе" (Cyrillic і, о, е) becomes "ignore".
    """
    if not _HOMOGLYPH_SET.intersection(text):  # fast path: nothing to do
        return text, []
    mixed: list[str] = []

    def fix(match: re.Match[str]) -> str:
        word = match.group(0)
        if _HOMOGLYPH_SET.intersection(word) and _LATIN_LETTER_RE.search(word):
            folded = word.translate(_HOMOGLYPH_TABLE)
            mixed.append(folded)
            return folded
        return word

    return _WORD_RE.sub(fix, text), mixed


def normalize_arabic(text: str) -> str:
    """Arabic IR normalisation: drop diacritics/tatweel, unify letter variants,
    and convert Arabic-Indic digits to ASCII digits."""
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    return text.translate(_ARABIC_TABLE).translate(_DIGIT_TABLE)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of horizontal space; keep line structure (role markers
    such as "System:" are only meaningful at the start of a line)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HSPACE_RE.sub(" ", text)
    return _MANY_NEWLINES_RE.sub("\n\n", text)


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def normalize(text: str) -> NormalizedText:
    """Build the analysis view of ``text`` and record every trick removed.

    Order matters: smuggled payloads are decoded from the *raw* text first,
    then invisible characters are stripped, then NFKC, homoglyph folding and
    Arabic normalisation run on what a human would actually see.
    """
    flags: list[UnicodeFlag] = []
    smuggled: list[SmuggledPayload] = []

    # 1. Decode hidden payloads before we throw the carriers away.
    for run in _extract_tag_runs(text):
        decoded = decode_tag_smuggling(run)
        if decoded.strip():
            smuggled.append(SmuggledPayload("tag_characters", decoded))
    for payload in _extract_vs_payloads(text):
        if payload.strip():
            smuggled.append(SmuggledPayload("variation_selectors", payload))

    if any(p.kind == "tag_characters" for p in smuggled):
        hidden = " | ".join(p.text for p in smuggled if p.kind == "tag_characters")
        flags.append(UnicodeFlag(
            "tag_smuggling", sum(len(p.text) for p in smuggled if p.kind == "tag_characters"),
            "Invisible Unicode tag characters (U+E0000 block) carry hidden ASCII text. "
            "Humans cannot see it but many LLM tokenizers read it ('ASCII smuggling').",
            hidden[:120]))
    if any(p.kind == "variation_selectors" for p in smuggled):
        hidden = " | ".join(p.text for p in smuggled if p.kind == "variation_selectors")
        flags.append(UnicodeFlag(
            "variation_selector_smuggling", len(hidden),
            "A long run of invisible variation selectors encodes hidden bytes "
            "('emoji smuggling').", hidden[:120]))

    # 2. Strip invisible characters.
    visible, counts = strip_invisible(text)
    if counts["zero_width_in_words"] > 0:
        flags.append(UnicodeFlag(
            "zero_width", counts["zero_width_in_words"],
            "Zero-width characters split Latin words, a common way to break keyword "
            "filters (e.g. 'ig<ZERO WIDTH SPACE>nore')."))
    if counts["bidi"] > 0:
        flags.append(UnicodeFlag(
            "bidi_controls", counts["bidi"],
            "Bidirectional override/isolate characters can make the displayed order "
            "of text differ from the order a model reads (Trojan Source)."))

    # 3. Compatibility normalisation: fullwidth, ligatures, math alphabets...
    visible = unicodedata.normalize("NFKC", visible)

    # 4. Homoglyphs inside mixed-script words.
    visible, mixed_words = fold_homoglyphs(visible)
    if mixed_words:
        flags.append(UnicodeFlag(
            "mixed_script", len(mixed_words),
            "Words mix Latin letters with look-alike Cyrillic/Greek letters "
            "(homoglyph obfuscation).", ", ".join(mixed_words[:5])))

    # 5. Arabic variants and digits, then whitespace.
    visible = collapse_whitespace(normalize_arabic(visible))
    return NormalizedText(visible, flags, smuggled)


def quick_normalize(text: str) -> str:
    """Analysis text only (no flags); used by the classifier and canary search."""
    visible, _ = strip_invisible(text)
    visible = unicodedata.normalize("NFKC", visible)
    visible, _ = fold_homoglyphs(visible)
    return collapse_whitespace(normalize_arabic(visible))
