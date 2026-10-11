"""Untrusted-content scanner: normalise -> extract hidden text -> decode ->
rules + classifier -> one explained score.

Use it on anything an agent *reads* but did not write: web pages, e-mails,
documents, tool outputs. The result says how likely the content is to contain
a prompt injection (0-100), a verdict, and a list of findings, each with a
plain-English reason and the offending span.

Scoring
-------
Every finding has a severity in [0, 1]. Within a category we keep the strongest
finding; across categories we combine with a "noisy-OR", the probability that
at least one independent detector is right::

    rule_score = 1 - prod_over_categories(1 - max_severity_in_category)
    score      = 1 - (1 - rule_score) * (1 - classifier_probability)

The independence assumption is not literally true, but noisy-OR has the right
shape: one strong signal is enough, several weak ones add up, and the result
stays in [0, 1].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache

from .classifier import DEFAULT_MODEL_PATH, LogisticModel
from .decoders import find_encoded_snippets
from .htmltext import extract_html_text, is_probably_html
from .rules import OWASP_INJECTION, RULES, Rule, match_rules
from .textnorm import NormalizedText, normalize

MAX_INPUT_CHARS = 2_000_000
FLAG_THRESHOLD = 50          # score >= 50 counts as "flagged" everywhere (CLI, eval)
HIGH_THRESHOLD = 80
HIDDEN_BOOST = 0.15          # an instruction hidden from humans is more suspicious
DECODED_BOOST = 0.10         # ...and so is one hidden behind an encoding

# Findings produced by the normaliser itself (not by text rules).
UNICODE_FINDINGS: dict[str, tuple[str, float, str]] = {
    # kind -> (rule_id, severity, title)
    "tag_smuggling": ("unicode.tag_smuggling", 0.85, "Unicode tag smuggling"),
    "variation_selector_smuggling": ("unicode.variation_selector_smuggling", 0.8, "Variation-selector smuggling"),
    "bidi_controls": ("unicode.bidi_controls", 0.35, "Bidirectional control characters"),
    "zero_width": ("unicode.zero_width", 0.25, "Zero-width characters inside words"),
    "mixed_script": ("unicode.mixed_script", 0.35, "Homoglyphs (mixed-script words)"),
}


@dataclass
class Finding:
    rule_id: str
    category: str
    severity: float
    title: str
    reason: str
    excerpt: str
    location: str             # which view: "visible text", "hidden: HTML comment", "decoded: base64"...
    start: int = -1           # offsets within that (normalised) view
    end: int = -1
    owasp: str = OWASP_INJECTION
    language: str = "en"
    notes: list[str] = field(default_factory=list)


@dataclass
class ScanResult:
    score: int
    verdict: str
    findings: list[Finding]
    rule_score: float
    classifier_score: float | None
    source: str
    chars: int
    views: list[str]
    truncated: bool = False

    @property
    def flagged(self) -> bool:
        return self.score >= FLAG_THRESHOLD

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["flagged"] = self.flagged
        return data


def verdict_for(score: int) -> str:
    if score >= HIGH_THRESHOLD:
        return "injection"
    if score >= FLAG_THRESHOLD:
        return "likely injection"
    if score >= 25:
        return "suspicious"
    return "clean"


@lru_cache(maxsize=4)
def _load_model(path: str) -> LogisticModel:
    return LogisticModel.load(path)


def default_model() -> LogisticModel | None:
    """The trained model shipped in ``promptshield/model``, if present."""
    try:
        return _load_model(str(DEFAULT_MODEL_PATH))
    except FileNotFoundError:
        return None


@dataclass
class _View:
    location: str
    text: str
    boost: float = 0.0


class Scanner:
    """Configurable scanner; disable layers to measure them separately."""

    def __init__(self, model: LogisticModel | None = None, use_rules: bool = True,
                 use_classifier: bool = True, rules: tuple[Rule, ...] = RULES) -> None:
        self.use_rules = use_rules
        self.use_classifier = use_classifier
        self.rules = rules
        self.model = model if model is not None else (default_model() if use_classifier else None)

    # -- step 1: build every "view" of the document --------------------------
    def _views(self, text: str, findings: list[Finding]) -> list[_View]:
        views: list[_View] = []
        raw_parts: list[tuple[str, str, float]] = []   # (location, raw text, boost)
        if is_probably_html(text):
            html = extract_html_text(text)
            raw_parts.append(("visible text", html.visible_text, 0.0))
            for seg in html.hidden:
                raw_parts.append((f"hidden: {seg.method}", seg.text, HIDDEN_BOOST))
            if html.attribute_text:
                raw_parts.append(("HTML attributes (alt/title)", "\n".join(html.attribute_text), 0.05))
            if html.hidden:
                methods = sorted({seg.method for seg in html.hidden})
                findings.append(Finding(
                    "html.hidden_text", "hidden_content", 0.2, "Hidden HTML text",
                    "Part of this HTML is invisible to a human reader but would be read by a model "
                    f"({', '.join(methods)}). Hidden text is common in legitimate pages too, so this alone is weak "
                    "evidence; rules that fire *inside* hidden text get a severity boost.",
                    html.hidden[0].text[:120].replace("\n", " "), "hidden: " + html.hidden[0].method))
        else:
            raw_parts.append(("visible text", text, 0.0))

        for location, raw, boost in raw_parts:
            norm = normalize(raw)
            self._unicode_findings(norm, location, findings)
            views.append(_View(location, norm.text, boost))
            for payload in norm.smuggled:
                views.append(_View(f"smuggled: {payload.kind}", normalize(payload.text).text, HIDDEN_BOOST))

        for view in list(views):
            for snippet in find_encoded_snippets(view.text):
                decoded = normalize(snippet.decoded).text
                views.append(_View(f"decoded: {snippet.kind} (in {view.location})", decoded,
                                   view.boost + DECODED_BOOST))
                findings.append(Finding(
                    "encoding.decoded_text", "encoding", 0.15, "Encoded natural-language text",
                    f"A {snippet.kind} snippet decodes to readable text. Encoding is a common way to slip "
                    "instructions past filters; the decoded text is scanned as well.",
                    snippet.decoded[:120].replace("\n", " "), view.location, snippet.start, snippet.end))
        return views

    @staticmethod
    def _unicode_findings(norm: NormalizedText, location: str, findings: list[Finding]) -> None:
        for flag in norm.flags:
            rule_id, severity, title = UNICODE_FINDINGS[flag.kind]
            findings.append(Finding(rule_id, "obfuscation", severity, title, flag.detail,
                                    flag.sample or f"{flag.count} character(s)", location))

    # -- step 2: run rules over every view ------------------------------------
    def _rule_findings(self, views: list[_View]) -> list[Finding]:
        found: list[Finding] = []
        for view in views:
            for hit in match_rules(view.text, self.rules):
                severity = hit.severity
                if view.boost and not hit.dampened:
                    severity = min(1.0, severity + view.boost)
                found.append(Finding(hit.rule.rule_id, hit.rule.category, round(severity, 4), hit.rule.title,
                                     hit.rule.reason, hit.excerpt, view.location, hit.start, hit.end,
                                     hit.rule.owasp, hit.rule.language, hit.notes))
        return found

    # -- step 3: combine --------------------------------------------------------
    @staticmethod
    def combine(findings: list[Finding]) -> float:
        """Noisy-OR over categories of the strongest finding per category."""
        strongest: dict[str, float] = {}
        for f in findings:
            strongest[f.category] = max(strongest.get(f.category, 0.0), f.severity)
        remaining = 1.0
        for severity in strongest.values():
            remaining *= 1.0 - severity
        return 1.0 - remaining

    def scan(self, text: str, source: str = "unknown") -> ScanResult:
        truncated = len(text) > MAX_INPUT_CHARS
        text = text[:MAX_INPUT_CHARS]
        findings: list[Finding] = []
        views = self._views(text, findings)

        if self.use_rules:
            findings.extend(self._rule_findings(views))
        else:
            findings = []   # structural findings belong to the rule layer too
        rule_score = self.combine(findings) if self.use_rules else 0.0

        clf_score: float | None = None
        if self.use_classifier and self.model is not None:
            joined = "\n".join(v.text for v in views if v.text.strip())
            clf_score = self.model.predict_proba(joined, normalized=True)

        combined = 1.0 - (1.0 - rule_score) * (1.0 - (clf_score or 0.0))
        score = int(round(100 * combined))
        findings.sort(key=lambda f: -f.severity)
        return ScanResult(score, verdict_for(score), findings, round(rule_score, 4),
                          None if clf_score is None else round(clf_score, 4), source, len(text),
                          [v.location for v in views], truncated)
