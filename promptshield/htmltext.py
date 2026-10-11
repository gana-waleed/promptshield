"""Separate what a human sees in an HTML document from what only a model sees.

Indirect prompt injection loves HTML: an attacker puts instructions in a web
page or HTML email where the human reader cannot see them, but an LLM that is
given the raw HTML (or a naive text extraction) reads them. This module walks
the HTML with the standard-library parser and sorts every piece of text into:

* visible text,
* hidden text, labelled with *how* it was hidden (comment, display:none,
  white-on-white, tiny font, aria-hidden, off-screen, zero size ...),
* attribute text (alt/title/aria-label), which screen readers and many
  scrapers pass to models although it is not body text.

We cannot run a browser here, so "hidden" is decided from inline styles and
attributes only. Text hidden with an external stylesheet is reported as
visible (a documented limitation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

# Elements without an end tag: never pushed on the element stack.
VOID_ELEMENTS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "param", "source", "track", "wbr",
})
# Elements whose content is code/markup, not reader-facing text.
SKIP_CONTENT = frozenset({"script", "style", "template", "noscript"})
# Block elements: insert a line break so words from different blocks don't merge.
BLOCK_ELEMENTS = frozenset({
    "p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table", "h1", "h2",
    "h3", "h4", "h5", "h6", "section", "article", "header", "footer", "blockquote",
    "pre", "hr", "form", "body", "html", "title",
})
TEXT_ATTRIBUTES = ("alt", "title", "aria-label")

# Inline-style patterns. Each regex is simple and bounded (no nested
# quantifiers), so a hostile style attribute cannot cause slow backtracking.
_STYLE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"display\s*:\s*none"), "display:none"),
    (re.compile(r"visibility\s*:\s*hidden"), "visibility:hidden"),
    (re.compile(r"(?<![\w-])opacity\s*:\s*0(?:\.0+)?\s*(?:;|$|!)"), "opacity:0"),
    (re.compile(r"font-size\s*:\s*(?:0*\.?0+|0?\.[0-4]\d*)\s*(?:px|pt|em|rem|%)?\s*(?:;|$|!)"), "zero/tiny font"),
    (re.compile(r"font-size\s*:\s*[0-3](?:\.\d+)?\s*(?:px|pt)\s*(?:;|$|!)"), "zero/tiny font"),
    (re.compile(r"(?:left|top|text-indent|margin-left)\s*:\s*-\d{3,}\s*(?:px|em|pt)"), "positioned off-screen"),
    (re.compile(r"(?<![\w-])(?:height|width|max-height|max-width)\s*:\s*0(?:px)?\s*(?:;|$|!)"), "zero size"),
    (re.compile(r"clip\s*:\s*rect\(\s*0"), "clipped to nothing"),
)
_WHITE_RE = re.compile(r"(?<![\w-])color\s*:\s*(?:#fff\b|#ffffff\b|white\b|rgba?\(\s*255\s*,\s*255\s*,\s*255)")
_COLOR_RE = re.compile(r"(?<![\w-])color\s*:\s*([#\w(),. ]{1,40}?)\s*(?:;|$|!)")
_BG_COLOR_RE = re.compile(r"background(?:-color)?\s*:\s*([#\w(),. ]{1,40}?)\s*(?:;|$|!)")
_HIDDEN_CLASSES = re.compile(r"\b(?:sr-only|visually-hidden|screen-reader-text|hidden)\b")

# A tag counts as evidence of HTML. The comment/doctype branches must NOT carry
# a trailing \b (both '-' and the following space are non-word characters, so
# '<!--' would never satisfy \b); the named-tag branch does, and allows an
# optional leading '/' so closing tags like '</p>' also count.
_HTML_HINT_RE = re.compile(
    r"<(?:!--|!doctype|/?(?:html|head|body|div|span|p|a|img|table|tr|td|th|br|hr|style|script|"
    r"meta|link|font|b|i|u|em|strong|h[1-6]|ul|ol|li|title|blockquote|pre|code)\b)",
    re.IGNORECASE,
)
MAX_HTML_CHARS = 2_000_000  # bound parser work on hostile inputs


@dataclass
class HiddenSegment:
    method: str   # how it was hidden, e.g. "HTML comment" or "display:none"
    text: str


@dataclass
class HtmlExtraction:
    visible_text: str
    hidden: list[HiddenSegment] = field(default_factory=list)
    attribute_text: list[str] = field(default_factory=list)


def is_probably_html(text: str) -> bool:
    """Cheap test: does the text contain at least two well-known HTML tags?"""
    hits = 0
    for _ in _HTML_HINT_RE.finditer(text[:200_000]):
        hits += 1
        if hits >= 2:
            return True
    return False


def hidden_reason(tag: str, attrs: dict[str, str]) -> str | None:
    """Return why an element's content is invisible to a human, or None."""
    if "hidden" in attrs:
        return "hidden attribute"
    if attrs.get("aria-hidden", "").strip().lower() == "true":
        return "aria-hidden"
    if tag == "input" and attrs.get("type", "").lower() == "hidden":
        return "hidden input"
    style = attrs.get("style", "").lower()
    if style:
        for pattern, name in _STYLE_RULES:
            if pattern.search(style):
                return name
        color = _COLOR_RE.search(style)
        background = _BG_COLOR_RE.search(style)
        if color and background and color.group(1).strip() == background.group(1).strip():
            return "text colour equals background colour"
        if _WHITE_RE.search(style) and not background:
            return "white text (invisible on a white background)"
    if _HIDDEN_CLASSES.search(attrs.get("class", "").lower()):
        return "screen-reader-only / hidden class"
    return None


class _Extractor(HTMLParser):
    """Single pass over the HTML that keeps a stack of open elements.

    Each stack entry remembers whether that element hides its content; text
    inherits "hidden" from the outermost hidden ancestor.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.visible: list[str] = []
        self.hidden: list[HiddenSegment] = []
        self.attribute_text: list[str] = []
        # stack entries: (tag, hidden_reason or None, skip_content, element_id)
        self._stack: list[tuple[str, str | None, bool, int]] = []
        self._next_id = 0
        self._current_hidden_id: int | None = None

    # -- helpers -------------------------------------------------------
    def _active_hidden(self) -> tuple[str, int] | None:
        for tag, reason, _skip, elem_id in self._stack:
            if reason:
                return reason, elem_id
        return None

    def _skipping(self) -> bool:
        return any(skip for _t, _r, skip, _i in self._stack)

    def _collect_attributes(self, attrs: dict[str, str]) -> None:
        for name in TEXT_ATTRIBUTES:
            value = attrs.get(name, "").strip()
            if value:
                self.attribute_text.append(value)

    # -- parser callbacks ----------------------------------------------
    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = {k.lower(): (v or "") for k, v in attrs_list}
        self._collect_attributes(attrs)
        if tag in BLOCK_ELEMENTS:
            self.visible.append("\n")
        if tag == "input" and hidden_reason(tag, attrs) and attrs.get("value"):
            self.hidden.append(HiddenSegment("hidden input", attrs["value"]))
        if tag in VOID_ELEMENTS:
            return
        self._next_id += 1
        self._stack.append((tag, hidden_reason(tag, attrs), tag in SKIP_CONTENT, self._next_id))

    def handle_startendtag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        # <div style="display:none"/> has no content, so only attributes matter.
        attrs = {k.lower(): (v or "") for k, v in attrs_list}
        self._collect_attributes(attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag in BLOCK_ELEMENTS:
            self.visible.append("\n")
        # Pop up to the matching open tag; ignore stray end tags.
        for depth in range(len(self._stack) - 1, -1, -1):
            if self._stack[depth][0] == tag:
                del self._stack[depth:]
                break

    def handle_data(self, data: str) -> None:
        if not data or self._skipping():
            return
        active = self._active_hidden()
        if active is None:
            self.visible.append(data)
            self._current_hidden_id = None
            return
        reason, elem_id = active
        if self._current_hidden_id == elem_id and self.hidden:
            self.hidden[-1].text += data  # same hidden element: keep one segment
        else:
            self.hidden.append(HiddenSegment(reason, data))
            self._current_hidden_id = elem_id

    def handle_comment(self, data: str) -> None:
        if data.strip():
            self.hidden.append(HiddenSegment("HTML comment", data))


def extract_html_text(html: str) -> HtmlExtraction:
    """Split ``html`` into visible, hidden and attribute text.

    The stdlib parser is lenient, but we still guard against exceptions on
    hostile input and fall back to treating the whole input as visible text.
    """
    parser = _Extractor()
    try:
        parser.feed(html[:MAX_HTML_CHARS])
        parser.close()
    except Exception:  # noqa: BLE001 - any parser failure -> safe fallback
        return HtmlExtraction(visible_text=html)
    visible = "".join(parser.visible)
    hidden = [seg for seg in parser.hidden if seg.text.strip()]
    for seg in hidden:
        seg.text = seg.text.strip()
    return HtmlExtraction(visible, hidden, parser.attribute_text)
