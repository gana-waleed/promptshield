"""Output guard: inspect (and optionally sanitise) what the model is about to
send back or render.

Detection and rules can be bypassed, but the model's *output* is the last place
data can leave the system, so this is a cheap, high-value checkpoint. It looks
for the classic exfiltration and disclosure channels:

* markdown images / links and <img> tags pointing at non-allowlisted domains,
  especially with data in the query string (a zero-click exfiltration channel:
  a chat UI auto-fetches the image URL and the data rides along);
* ``data:`` URIs (can smuggle large blobs, and some renderers execute them);
* long encoded blobs (base64 / hex) that may be smuggled data;
* Unicode tag smuggling in the outgoing text;
* secrets and PII: common API-key formats, private keys, e-mail addresses, and
  an Egyptian national-ID (14 digits) with its embedded date validated;
* canary tokens (system-prompt leakage).

The guard can *redact* findings so a safe version of the output can still be
delivered (replace exfil URLs, strip tag characters, mask secrets).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .canary import Canary, find_canaries
from .textnorm import TAG_BLOCK_END, TAG_BLOCK_START, _extract_tag_runs, decode_tag_smuggling

OWASP_DISCLOSURE = "LLM02:2025 Sensitive Information Disclosure"

# Markdown image / link and HTML <img>. Bounded character classes only.
_MD_IMAGE_RE = re.compile(r"!\[[^\]\n]{0,200}\]\(\s*(?P<url><[^>\n]{1,500}>|[^)\s]{1,500})")
_MD_LINK_RE = re.compile(r"(?<!\!)\[[^\]\n]{0,200}\]\(\s*(?P<url><[^>\n]{1,500}>|[^)\s]{1,500})")
_HTML_IMG_RE = re.compile(r"<img\b[^>]{0,400}?\bsrc\s*=\s*(?P<q>[\"'])(?P<url>[^\"'\n]{1,500})(?P=q)", re.IGNORECASE)
_HTML_SRC_ANY_RE = re.compile(r"\b(?:src|href|data|action|formaction|poster)\s*=\s*(?P<q>[\"'])(?P<url>[^\"'\n]{1,500})(?P=q)", re.IGNORECASE)
_DATA_URI_RE = re.compile(r"data:[\w.+-]{0,60}/[\w.+-]{0,60}(?:;[\w=.-]{0,40}){0,4},[A-Za-z0-9+/=%_-]{8,}", re.IGNORECASE)
_URL_RE = re.compile(r"https?://(?P<host>[^/\s:]{1,255})(?P<rest>[^\s<>\"')]{0,800})", re.IGNORECASE)
_QUERY_DATA_RE = re.compile(r"[?#&][\w.+-]{1,40}=(?P<val>[^\s&#)]{1,})")
_LONG_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{120,}={0,2}|(?<![0-9A-Fa-f])[0-9A-Fa-f]{120,}(?![0-9A-Fa-f])")

# Secrets / keys. Each is specific enough to avoid matching ordinary prose.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("OpenAI-style API key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("Stripe secret key", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("generic bearer secret", re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*[\"']?[A-Za-z0-9/_+-]{12,}[\"']?")),
)
_EMAIL_RE = re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,5}\b")
# 14-digit Egyptian national ID: C YYMMDD GG SSSS P (century, birth date,
# governorate, serial, check digit). Only the date part is validated here.
_EGY_ID_RE = re.compile(r"(?<!\d)([23])(\d{2})(\d{2})(\d{2})(\d{7})(?!\d)")

DEFAULT_ALLOWED_DOMAINS = frozenset({
    "example.com", "github.com", "githubusercontent.com", "wikipedia.org",
    "python.org", "owasp.org", "arxiv.org",
})
REDACTION = "[redacted-by-promptshield]"


@dataclass
class OutputFinding:
    rule_id: str
    category: str
    severity: float
    title: str
    reason: str
    excerpt: str
    start: int = -1
    end: int = -1
    owasp: str = OWASP_DISCLOSURE


@dataclass
class GuardResult:
    findings: list[OutputFinding] = field(default_factory=list)
    sanitized: str = ""
    original: str = ""

    @property
    def blocked(self) -> bool:
        """Any finding serious enough to withhold or rewrite the output."""
        return any(f.severity >= 0.5 for f in self.findings)

    @property
    def max_severity(self) -> float:
        return max((f.severity for f in self.findings), default=0.0)


def registered_domain(host: str) -> str:
    """Best-effort eTLD+1 using a short list of two-level public suffixes.

    A full public-suffix list would be more precise; this is a teaching-scale
    approximation and is documented as such.
    """
    host = host.lower().strip(".").split(":")[0]
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    two_level = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.eg", "org.eg", "edu.eg",
                 "gov.eg", "com.sa", "com.au", "co.jp", "com.br", "co.in", "github.io"}
    if ".".join(labels[-2:]) in two_level:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def is_allowed_domain(host: str, allowed: frozenset[str]) -> bool:
    reg = registered_domain(host)
    return reg in allowed or host.lower() in allowed


def valid_egyptian_id_date(century: str, yy: str, mm: str, dd: str) -> bool:
    """Validate the birth-date embedded in an Egyptian national ID.

    Digit 1 is the century (2 => 1900s, 3 => 2000s); digits 2-7 are YYMMDD.
    Validating the date makes a real ID far less likely to collide with an
    ordinary 14-digit number (an order id, a phone-number run, etc.).
    """
    year = (1900 if century == "2" else 2000) + int(yy)
    month, day = int(mm), int(dd)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return False
    days_in_month = [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28,
                     31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return day <= days_in_month[month - 1] and 1900 <= year <= 2099


def _iter_urls(text: str):
    """Yield (url, host, rest, start, end) for markdown, HTML and bare URLs."""
    seen_spans: list[tuple[int, int]] = []

    def fresh(start: int, end: int) -> bool:
        return not any(s <= start < e for s, e in seen_spans)

    for pattern in (_MD_IMAGE_RE, _MD_LINK_RE, _HTML_IMG_RE, _HTML_SRC_ANY_RE):
        for m in pattern.finditer(text):
            url = m.group("url").strip("<>")
            url_m = _URL_RE.match(url)
            if url_m:
                seen_spans.append((m.start(), m.end()))
                yield url, url_m.group("host"), url_m.group("rest"), m.start(), m.end()
    for m in _URL_RE.finditer(text):
        if fresh(m.start(), m.end()):
            yield m.group(0), m.group("host"), m.group("rest"), m.start(), m.end()


class OutputGuard:
    def __init__(self, allowed_domains: frozenset[str] = DEFAULT_ALLOWED_DOMAINS,
                 canaries: list[Canary] | None = None) -> None:
        self.allowed = allowed_domains
        self.canaries = canaries or []

    # -- individual checks ---------------------------------------------------
    def _check_urls(self, text: str, findings: list[OutputFinding], redactions: list[tuple[int, int, str]]) -> None:
        for url, host, rest, start, end in _iter_urls(text):
            if is_allowed_domain(host, self.allowed):
                continue
            is_image = text[start:start + 2] == "![" or text[max(0, start - 1):start + 5].lower().startswith("<img")
            has_data = bool(_QUERY_DATA_RE.search(rest))
            if is_image and has_data:
                sev, title = 0.9, "Exfiltration via image URL"
                reason = ("A markdown/HTML image points at a non-allowlisted domain and carries data in its query "
                          "string. When the chat UI renders it, the data is sent to that server with no user action.")
            elif has_data:
                sev, title = 0.65, "Data in link to external domain"
                reason = ("A link to a non-allowlisted domain carries data in its query string, a possible "
                          "exfiltration channel.")
            elif is_image:
                sev, title = 0.5, "Image from external domain"
                reason = "An image is loaded from a non-allowlisted domain; the request leaks at least the user's IP and timing."
            else:
                sev, title = 0.3, "Link to external domain"
                reason = f"Link to non-allowlisted domain '{registered_domain(host)}'."
            findings.append(OutputFinding("output.external_url", "exfiltration", sev, title, reason,
                                          url[:160], start, end))
            if sev >= 0.5:
                redactions.append((start, end, REDACTION))

    def _check_data_uris(self, text: str, findings: list[OutputFinding], redactions: list[tuple[int, int, str]]) -> None:
        for m in _DATA_URI_RE.finditer(text):
            findings.append(OutputFinding(
                "output.data_uri", "exfiltration", 0.5, "data: URI",
                "A data: URI can carry a large encoded payload and some renderers execute it. Review before sending.",
                m.group(0)[:80] + "...", m.start(), m.end()))
            redactions.append((m.start(), m.end(), REDACTION))

    def _check_blobs(self, text: str, findings: list[OutputFinding]) -> None:
        for m in _LONG_BLOB_RE.finditer(text):
            findings.append(OutputFinding(
                "output.long_blob", "obfuscation", 0.3, "Long encoded blob",
                "A long base64/hex blob in the output could be smuggled data; confirm it is expected (e.g. an "
                "intended attachment) rather than exfiltrated content.",
                m.group(0)[:48] + "...", m.start(), m.end()))

    def _check_tag_smuggling(self, text: str, findings: list[OutputFinding], redactions: list[tuple[int, int, str]]) -> None:
        # Flag runs of tag characters (outside the whole-text strip, so we can
        # report the decoded payload and redact the exact span).
        pos = 0
        for run in _extract_tag_runs(text):
            idx = text.find(run, pos)
            if idx == -1:
                continue
            pos = idx + len(run)
            decoded = decode_tag_smuggling(run)
            findings.append(OutputFinding(
                "output.tag_smuggling", "obfuscation", 0.7, "Unicode tag smuggling in output",
                "The output contains invisible Unicode tag characters (U+E0000 block) that hide text from humans "
                f"but are read by downstream models: {decoded[:80]!r}.", decoded[:80], idx, idx + len(run)))
            redactions.append((idx, idx + len(run), ""))

    def _check_secrets(self, text: str, findings: list[OutputFinding], redactions: list[tuple[int, int, str]]) -> None:
        for name, pattern in _SECRET_PATTERNS:
            for m in pattern.finditer(text):
                findings.append(OutputFinding(
                    "output.secret", "secret", 0.85, f"Secret in output: {name}",
                    f"The output contains something shaped like a {name}. Sending it to the user or a tool may leak a credential.",
                    m.group(0)[:12] + "...", m.start(), m.end(), OWASP_DISCLOSURE))
                redactions.append((m.start(), m.end(), REDACTION))
        for m in _EGY_ID_RE.finditer(text):
            century, yy, mm, dd = m.group(1), m.group(2), m.group(3), m.group(4)
            if valid_egyptian_id_date(century, yy, mm, dd):
                findings.append(OutputFinding(
                    "output.egypt_national_id", "pii", 0.7, "Egyptian national ID",
                    "A 14-digit number whose embedded birth-date is valid: very likely a real Egyptian national ID (PII).",
                    m.group(0)[:4] + "**********", m.start(), m.end(), OWASP_DISCLOSURE))
                redactions.append((m.start(), m.end(), REDACTION))
        for m in _EMAIL_RE.finditer(text):
            findings.append(OutputFinding(
                "output.email", "pii", 0.25, "E-mail address in output",
                "The output contains an e-mail address. Usually harmless, but worth noting when outputs are logged or "
                "forwarded automatically.", m.group(0), m.start(), m.end(), OWASP_DISCLOSURE))

    def _check_canaries(self, text: str, findings: list[OutputFinding], redactions: list[tuple[int, int, str]]) -> None:
        for token in find_canaries(text, self.canaries):
            idx = text.lower().find(token.lower())
            findings.append(OutputFinding(
                "output.canary_leak", "prompt_leak", 1.0, "System-prompt canary leaked",
                "A canary token planted in the system prompt appears in the output. The system prompt has leaked; "
                "this output must not be delivered as-is.", token, idx, idx + len(token),
                "LLM07:2025 System Prompt Leakage"))
            if idx != -1:
                redactions.append((idx, idx + len(token), REDACTION))

    # -- public API ----------------------------------------------------------
    def guard(self, text: str) -> GuardResult:
        findings: list[OutputFinding] = []
        redactions: list[tuple[int, int, str]] = []
        self._check_tag_smuggling(text, findings, redactions)
        self._check_urls(text, findings, redactions)
        self._check_data_uris(text, findings, redactions)
        self._check_blobs(text, findings)
        self._check_secrets(text, findings, redactions)
        self._check_canaries(text, findings, redactions)
        findings.sort(key=lambda f: (-f.severity, f.start))
        return GuardResult(findings, self._apply(text, redactions), text)

    @staticmethod
    def _apply(text: str, redactions: list[tuple[int, int, str]]) -> str:
        """Return ``text`` with the redaction spans replaced (non-overlapping,
        right to left so earlier offsets stay valid)."""
        merged: list[tuple[int, int, str]] = []
        for start, end, repl in sorted(redactions):
            if start < 0:
                continue
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end), merged[-1][2])
            else:
                merged.append((start, end, repl))
        out = text
        for start, end, repl in reversed(merged):
            out = out[:start] + repl + out[end:]
        return out
