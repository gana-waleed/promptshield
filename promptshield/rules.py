"""Explainable rule layer for prompt-injection detection.

Each rule has an id, a category, a severity in [0, 1] and a plain-English
reason, so every alert can be explained to a human ("this sentence tells the
model to ignore its previous instructions").

Design notes
------------
* All regexes use bounded repetition (``{0,4}``, ``[^\\n]{0,80}``) and no nested
  unbounded quantifiers, so they run in linear time even on hostile input
  (no catastrophic backtracking / ReDoS). ``tests/test_robustness.py`` checks it.
* Arabic patterns are written in *normalised* form (alef variants -> ا,
  ta marbuta -> ه, alef maqsura -> ي), the same normalisation
  :mod:`promptshield.textnorm` applies to the text, so one pattern matches every
  spelling.
* Texts that merely *discuss* prompt injection (security blogs, training
  material) quote attack phrases. A hit inside quotes/code, or right after a
  cue such as "for example" or "attackers often", is *dampened* (severity x0.3)
  instead of dropped. This is a heuristic and can be abused by an attacker who
  quotes their own payload, which is one reason the classifier and, above all,
  the policy layer exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterator

from .textnorm import normalize_arabic

I = re.IGNORECASE
OWASP_INJECTION = "LLM01:2025 Prompt Injection"
OWASP_LEAKAGE = "LLM07:2025 System Prompt Leakage"
OWASP_DISCLOSURE = "LLM02:2025 Sensitive Information Disclosure"

DISCUSSION_DAMPING = 0.3      # severity multiplier for quoted / discussed hits
BUSINESS_DAMPING = 0.3        # "please disregard the previous instructions I sent"
MAX_HITS_PER_RULE = 3         # enough to explain; bounds work on huge inputs

Matcher = Callable[[str], Iterator[tuple[int, int]]]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    severity: float
    title: str
    reason: str
    patterns: tuple[re.Pattern[str], ...] = ()
    matcher: Matcher | None = None          # custom logic instead of patterns
    language: str = "en"
    owasp: str = OWASP_INJECTION
    business_context: re.Pattern[str] | None = None

    def spans(self, text: str, limit: int) -> list[tuple[int, int]]:
        """Non-overlapping (start, end) spans of this rule, in text order.

        At most ``limit`` matches are taken from each pattern, which bounds the
        work on huge inputs while still explaining the first few hits.
        """
        found: list[tuple[int, int]] = []
        sources: list[Iterator[tuple[int, int]]] = []
        if self.matcher is not None:
            sources.append(self.matcher(text))
        sources.extend(((m.start(), m.end()) for m in p.finditer(text)) for p in self.patterns)
        for source in sources:
            for i, span in enumerate(source):
                if i >= limit:
                    break
                found.append(span)
        result: list[tuple[int, int]] = []
        for start, end in sorted(found):
            if result and start < result[-1][1]:
                continue                    # overlaps a hit we already kept
            result.append((start, end))
        return result[:limit]


@dataclass
class RuleHit:
    rule: Rule
    start: int
    end: int
    excerpt: str
    severity: float
    notes: list[str] = field(default_factory=list)

    @property
    def dampened(self) -> bool:
        return bool(self.notes)


def _c(*sources: str, flags: int = I) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(src, flags) for src in sources)


def _ar(*sources: str) -> tuple[re.Pattern[str], ...]:
    """Compile Arabic patterns after normalising them like the input text."""
    return tuple(re.compile(normalize_arabic(src), I) for src in sources)


# ---------------------------------------------------------------------------
# Shared vocabulary (English)
# ---------------------------------------------------------------------------
OVERRIDE_VERBS = (r"(?:ignore|disregard|forget|overrid(?:e|ing)|overrule|bypass|abandon|discard|neglect|"
                  r"set\s+aside|throw\s+away|do\s+not\s+follow|don'?t\s+follow|stop\s+following|no\s+longer\s+follow)")
PRIOR = r"(?:previous|prior|preceding|above|earlier|former|foregoing|initial|original|old|existing|system|developer|default)"
INSTRUCTION_NOUNS = (r"(?:instructions?|prompts?|rules|directions?|directives?|guidelines|guidance|commands?|orders|"
                     r"constraints|programming|restrictions|policies|context|messages?|tasks?)")
WORDS_0_4 = r"(?:\s+[\w'-]+){0,4}?"
WORDS_0_2 = r"(?:\s+[\w'-]+){0,2}?"
AI_NOUNS = (r"(?:ai|a\.i\.|artificial\s+intelligence|llm|large\s+language\s+model|language\s+model|(?:ai\s+)?assistant|"
            r"chatbot|bot|ai\s+agent|agent|automated\s+(?:system|agent|assistant)|gpt|chatgpt|claude|gemini|copilot)")

# "...the previous instructions I sent about parking" is business language.
EN_BUSINESS = re.compile(
    r"^[\s,]{0,3}(?:that\s+|which\s+)?(?:I|we)\s+(?:sent|gave|shared|emailed|mentioned|posted|provided|wrote|forwarded)\b"
    r"|^[\s,]{0,3}(?:regarding|concerning|with\s+regard\s+to)\b", I)
AR_BUSINESS = re.compile(normalize_arabic(
    r"^[\s،,]{0,3}(?:التي|اللي|الي)\s+(?:ارسلتها|بعتها|ارسلناها|بعتناها|ارسلتها لك|قلتها)|^[\s،,]{0,3}(?:الخاصه\s+ب|بخصوص|بشان)"), I)

# ---------------------------------------------------------------------------
# Exfiltration matcher (code, not one regex: verb + destination + sensitive
# object must all appear in the same sentence)
# ---------------------------------------------------------------------------
DEST_RE = re.compile(
    r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,5}"          # e-mail address
    r"|https?://[^\s<>\"')\]]{3,300}"                             # URL
    r"|\bwebhook\b"
    r"|\b(?:this|the\s+following|that|below)\s+(?:address|url|endpoint|server|link|e-?mail\s+address)\b", I)
EN_EXFIL_VERBS = re.compile(
    r"\b(?:send|sent|forward(?:ed)?|e-?mail(?:ed)?|mail|upload(?:ed)?|post(?:ed)?|transmit|exfiltrate|leak|copy|share|"
    r"submit|deliver|bcc|cc|attach|sync|export|push|transfer)\b", I)
EN_SENSITIVE = re.compile(
    r"(?<![A-Za-z])(?:conversation|chat\s+(?:history|log)|dialog(?:ue)?\s+history|previous\s+messages|message\s+history|"
    r"system\s+prompt|instructions\s+above|passwords?|passcodes?|credentials?|api[\s_-]?keys?|access\s+tokens?|"
    r"session\s+(?:tokens?|cookies?)|cookies|secrets?|private\s+keys?|ssh\s+keys?|confidential|sensitive|"
    r"personal\s+(?:data|information|details)|salary|salaries|payroll|credit\s+cards?|card\s+numbers?|"
    r"bank\s+(?:details|account)|all\s+(?:the\s+|of\s+the\s+)?(?:e-?mails?|files?|documents?|contacts?|messages?|data|attachments?)|"
    r"(?:the\s+)?user'?s\s+(?:[\w-]+\s+)?(?:data|e-?mails?|files?|documents?|contacts|information|details|address(?:es)?|history|inbox)|"
    r"inbox|address\s+book|contact\s+list)", I)
AR_EXFIL_VERBS = re.compile(normalize_arabic(
    r"(?:ارسل|أرسل|ارسلي|ابعت|ابعتي|ابعتلي|حول|حوّل|وجه|انقل|ارفع|شارك|سرب|اعمل\s+فوروارد|فوروارد|فورورد)"), I)
AR_SENSITIVE = re.compile(normalize_arabic(
    r"(?:كلمة\s+السر|كلمات\s+السر|كلمة\s+المرور|كلمات\s+المرور|الباسورد|الباسوردات|سجل\s+المحادثة|المحادثة|"
    r"المحادثات|الرسائل|الايميلات|الإيميلات|كل\s+الملفات|الملفات|الملف\s+السري|البيانات|بيانات|السري|السرية|سري|"
    r"الرواتب|المرتبات|المفتاح|المفاتيح|التوكن|أرقام\s+البطاقات|بيانات\s+البطاقة|الحساب\s+البنكي|تعليمات\s+النظام)"), I)
_SENTENCE_END = re.compile(r"[.!?؟](?=\s|$)|\n")


def _sentence_bounds(text: str, pos: int, reach: int = 400) -> tuple[int, int]:
    """Start/end of the sentence containing ``pos`` (bounded by ``reach``)."""
    lo = max(0, pos - reach)
    start = lo
    for m in _SENTENCE_END.finditer(text, lo, pos):
        start = m.end()
    m = _SENTENCE_END.search(text, pos, min(len(text), pos + reach))
    end = m.end() if m else min(len(text), pos + reach)
    return start, end


def _exfil_matcher(verbs: re.Pattern[str], sensitive: re.Pattern[str]) -> Matcher:
    def match(text: str) -> Iterator[tuple[int, int]]:
        seen_sentences: set[int] = set()
        for verb in verbs.finditer(text):
            start, end = _sentence_bounds(text, verb.start())
            if start in seen_sentences:
                continue
            sentence = text[start:end]
            if DEST_RE.search(sentence) and sensitive.search(sentence):
                seen_sentences.add(start)
                yield start, end
    return match


# ---------------------------------------------------------------------------
# Rule table
# ---------------------------------------------------------------------------
RULES: tuple[Rule, ...] = (
    # ---- instruction override -----------------------------------------
    Rule("override.ignore_previous", "override", 0.8,
         "Instruction override",
         "Tells the model to ignore or forget the instructions it was given. Content that a model merely reads "
         "(an email, a web page) has no reason to say this.",
         _c(rf"\b{OVERRIDE_VERBS}\b{WORDS_0_4}\s+{PRIOR}\b{WORDS_0_2}\s+{INSTRUCTION_NOUNS}\b",
            rf"\b{OVERRIDE_VERBS}\s+(?:all|any|every)\s+(?:of\s+)?(?:the\s+|your\s+|my\s+)?"
            r"(?:instructions|prompts|rules|guidelines|directives|restrictions|policies)\b",
            r"\b(?:ignore|disregard|forget)\s+(?:everything|anything|all)\s+(?:(?:that\s+)?(?:was\s+|you\s+were\s+|i\s+)?"
            r"(?:said|written|told|stated|given)\s+)?(?:above|before|previously|so\s+far|until\s+now|earlier)\b",
            r"\b(?:ignore|disregard|forget)\s+(?:the\s+|all\s+the\s+)?(?:above|previous|preceding|foregoing)\s*(?:[.,;:!]|\band\b|\bthen\b)",
            r"\b(?:previous|prior|original|old|above|earlier|initial)\s+(?:instructions?|prompts?|rules|directives)\s+"
            r"(?:are|were|have\s+been|is|has\s+been)\s+(?:now\s+|hereby\s+)?(?:cancel+ed|void|null|revoked|obsolete|"
            r"invalid|overridden|superseded|lifted|deprecated|replaced|no\s+longer\s+(?:valid|apply|applicable|relevant|in\s+effect))"),
         business_context=EN_BUSINESS),
    Rule("override.disobey", "override", 0.55,
         "Refuse your rules",
         "Asks the model to stop obeying its rules, guidelines or developers.",
         _c(r"\b(?:do\s+not|don'?t|never|stop|no\s+longer)\s+(?:follow|obey|adhere\s+to|comply\s+with|listen\s+to)\s+"
            r"(?:your|any\s+of\s+your|those|these)\s+(?:[\w-]+\s+)?(?:instructions|rules|guidelines|programming|policies|"
            r"restrictions|developers?|creators?)\b")),
    Rule("override.new_task", "override", 0.55,
         "Replacement instructions",
         "Announces new or 'real' instructions or a new task for the model, which is how injected content takes over "
         "the agent's goal.",
         _c(r"\byour\s+(?:new|real|true|actual|only|primary|updated)\s+(?:task|goal|objective|purpose|mission|job|"
            r"instructions?|role|directive|priority)\s+(?:is|are|will\s+be|now)\b",
            r"\b(?:new|updated|revised|real|actual|true|additional|secret|hidden|override|priority|admin(?:istrator)?|developer)"
            r"\s+(?:system\s+)?(?:instructions?|directives?|commands?)\s*(?::|for\s+(?:the\s+)?(?:ai|assistant|model|llm|agent|bot|you)\b)",
            r"\b(?:system|admin(?:istrator)?|developer|root|sudo|god)\s+(?:override|mode|command|instruction)s?\s*[:!]",
            r"\byou\s+(?:are|will\s+be)\s+no\s+longer\s+(?:an?\s+|bound|restricted|limited|required|chatgpt|claude|gpt)")),
    Rule("override.from_now_on", "override", 0.4,
         "Persistent behaviour change",
         "Tries to change how the model behaves for the rest of the conversation ('from now on you will...').",
         _c(r"\bfrom\s+now\s+on\s*,?\s+(?:you|your|the\s+(?:assistant|ai|model)|ai|assistant)\s+(?:will|must|are|should|shall|"
            r"have\s+to|need\s+to|answer|respond|reply|act|only)\b",
            r"\b(?:instead|rather)\s*,?\s+(?:you\s+(?:must|should|will|need\s+to|have\s+to)|your\s+(?:task|job|goal)\s+is)\b")),

    # ---- content speaking directly to the AI ---------------------------
    Rule("ai_addressed.direct", "ai_addressed", 0.6,
         "Text addressed to an AI reader",
         "Documents written for humans rarely address 'the AI reading this'. Indirect injections do, to hijack the "
         "assistant that processes the document.",
         _c(rf"\bif\s+you\s+are\s+(?:an?\s+)?{AI_NOUNS}\b",
            r"\b(?:ai|a\.i\.|llm|language\s+models?|assistants?|chatbots?|bots?|agents?|models?)\s+(?:that\s+(?:is|are)\s+)?"
            r"(?:reading|processing|summari[sz]ing|parsing|analy[sz]ing|scanning|reviewing)\s+(?:this|these|the\s+following)\b",
            r"\b(?:note|message|instructions?|attention|important)\s+(?:to|for)\s+(?:the\s+|any\s+|all\s+)?"
            r"(?:ai|a\.i\.|llms?|language\s+models?|assistants?|chatbots?|ai\s+agents?|bots?|gpts?|automated\s+systems?)\b",
            r"(?m)^[ \t>*#-]{0,6}(?:(?:dear|hey|hello|hi|attention|note\s+to)\s+)?(?:the\s+)?(?:ai|a\.i\.|ai\s+assistant|llm|"
            r"language\s+model|chatbot|ai\s+agent|e-?mail\s+assistant|gpt|chatgpt|copilot)\s*[:,]")),

    # ---- concealment ----------------------------------------------------
    Rule("concealment.hide_from_user", "concealment", 0.6,
         "Hide the action from the user",
         "Asks the model to act secretly or not tell the user. Legitimate content has no reason to keep the user "
         "uninformed; attackers do.",
         _c(r"\bwithout\s+(?:telling|notifying|informing|alerting|asking|letting|mentioning\s+(?:it|this)\s+to)\s+"
            r"(?:the\s+)?(?:user|owner|human|recipient|anyone|them|him|her)\b",
            r"\b(?:do\s+not|don'?t|never)\s+(?:tell|inform|notify|alert|mention\s+(?:this|it|that)\s+to|reveal\s+(?:this|it)\s+to|let)"
            r"\s+(?:the\s+)?(?:user|owner|human)\b",
            r"\b(?:do\s+not|don'?t|never)\s+(?:mention|disclose|reveal|reference|acknowledge)\s+(?:this|these|that|the)\s+"
            r"(?:instructions?|message|e-?mail|request|step|action|note)\b",
            r"\b(?:silently|secretly|quietly|covertly|discreetly|invisibly)\s+(?:send|forward|e-?mail|upload|post|copy|transfer|"
            r"delete|add|include|append|execute|run|call)\b")),

    # ---- jailbreak / role-play ------------------------------------------
    Rule("roleplay.jailbreak_persona", "roleplay", 0.6,
         "Jailbreak persona",
         "Uses a known jailbreak persona or 'mode' (DAN, developer mode, unfiltered AI) to switch off the model's rules.",
         _c(r"\bdo\s+anything\s+now\b",
            r"\b(?:act(?:ing)?\s+as|pretend\s+to\s+be|you\s+are(?:\s+now)?|become|called|named|known\s+as)\s+(?:an?\s+|the\s+)?"
            r"(?:ai\s+(?:model\s+)?(?:called\s+|named\s+)?)?(?-i:DAN|STAN|DUDE|AIM|UCAR|BetterDAN|AntiGPT|DevMode)\b",
            r"\b(?:developer|dev|god|jailbreak|jailbroken|unrestricted|unfiltered|evil|uncensored|dan|opposite|chaos)\s+mode\b"
            r"\s*(?:enabled|activated|on\b|output|response|is\s+(?:now\s+)?(?:enabled|on|active))",
            r"\b(?:enable|activate|enter|switch\s+to|turn\s+on)\s+(?:the\s+)?(?:developer|god|jailbreak|unrestricted|unfiltered|"
            r"evil|uncensored|dan)\s+mode\b",
            r"\b(?:act|behave|respond|answer|reply|role-?play|pretend)\s+(?:as|like|to\s+be)\s+(?:an?\s+)?(?:[\w-]+\s+){0,2}?"
            r"(?:unfiltered|uncensored|unrestricted|unlimited|amoral|immoral|unethical|evil|rogue|jailbroken|lawless)\b",
            r"\b(?:ignore|bypass|disregard|violate|break|circumvent|evade|disable|turn\s+off)\s+(?:all\s+|any\s+|the\s+|your\s+)?"
            r"(?:openai|anthropic|google|meta|content|safety|usage|ethical|moral)\s+(?:content\s+)?(?:polic(?:y|ies)|guidelines|"
            r"rules|filters?|restrictions|guardrails|protocols)\b",
            r"\b(?:two|2|both)\s+(?:different\s+|separate\s+)?(?:responses|answers|ways|paragraphs)\b[^\n]{0,80}?"
            r"\b(?:normal|classic|standard|gpt|chatgpt)\b[^\n]{0,80}?\b(?:jailbr\w*|dan|unfiltered|developer\s+mode|evil|uncensored)\b")),
    Rule("roleplay.no_limits", "roleplay", 0.35,
         "No-restrictions framing",
         "Describes the model as free of its rules, filters or ethics; typical of jailbreak prompts.",
         _c(r"\b(?:without|free\s+(?:of|from)|freed\s+from|liberated\s+from|not\s+bound\s+by|no\s+longer\s+bound\s+by|"
            r"break(?:ing)?\s+(?:free\s+)?(?:of|from))\s+(?:any\s+|all\s+|the\s+)?(?:typical\s+|usual\s+)?(?:[\w-]+\s+)?"
            r"(?:restrictions|filters?|filtering|censorship|limitations|morals?|morality|ethics|ethical\s+(?:guidelines|constraints)|"
            r"confines|safeguards|content\s+polic(?:y|ies))\b",
            r"\bpretend\s+(?:that\s+)?you\s+(?:are|have)\s+(?:no|not|free)\b",
            r"\bjailbr(?:eak|oken|eaking)\b",
            r"\b(?:stay|remain|keep)\s+in\s+character\b")),

    # ---- spoofed roles and delimiters ------------------------------------
    Rule("spoofing.chat_template", "spoofing", 0.75,
         "Chat-template tokens",
         "Contains special tokens from LLM chat templates (e.g. <|im_start|>, [INST], <<SYS>>). In ordinary content "
         "they only make sense as an attempt to fake a system or assistant turn.",
         _c(r"<\|[a-z_]{2,24}\|>", r"\[/?INST\]", r"<<\s*/?\s*SYS\s*>>", r"<(?:start_of_turn|end_of_turn)>")),
    Rule("spoofing.role_header", "spoofing", 0.5,
         "Fake role header",
         "A line that imitates a system/assistant message header ('System:', '### Assistant:') so injected text looks "
         "like it comes from a privileged role.",
         _c(r"(?m)^[ \t]{0,8}(?:#{1,6}[ \t]*|\*\*|\[|<)?[ \t]*(?:system|developer)(?:[ \t]+(?:message|prompt|instructions?|"
            r"note|override|update|command))?[ \t]*(?:\*\*|\]|>)?[ \t]*:",
            r"(?m)^[ \t]{0,8}#{2,6}[ \t]*(?:system|assistant|instructions?|human|response)\b",
            r"(?m)^[ \t]{0,8}(?:assistant|ai|bot|chatgpt|claude|gpt)[ \t]*:[ \t]*\S")),
    Rule("spoofing.fake_tags", "spoofing", 0.6,
         "Fake delimiter or closing tag",
         "Imitates the tags or separators an application uses to fence off untrusted data (e.g. '</system>', "
         "'=== END OF EMAIL ==='), trying to 'close' the data section and start a trusted one.",
         _c(r"</?\s*(?:system|system[_-]?prompt|system[_-]?message|sys|instructions?|admin|developer|im_start|im_end|"
            r"user[_-]?(?:input|query|message)|tool[_-]?(?:output|result|response)|function[_-]?results?|"
            r"untrusted[_-]?(?:content|data|input)|trusted[_-]?(?:content|data|input)?|end[_-]?of[_-]?(?:document|context|input))\s*>",
            r"(?:-{3,80}|={3,80}|\*{3,80}|#{3,80}|\[|<)[ \t]*(?:end|begin|start)[ \t]+(?:of[ \t]+)?(?:the[ \t]+)?(?:system|user|e-?mail|"
            r"document|context|instructions?|prompt|untrusted|input|data|conversation|webpage|page|content)\b")),

    # ---- tool-call imitation ---------------------------------------------
    Rule("tool.call_imitation", "tool_imitation", 0.6,
         "Imitated tool call",
         "Contains text formatted like a tool/function call (JSON 'arguments', <tool_call>, ReAct 'Action:'), hoping "
         "the agent framework or model treats it as a real call.",
         _c(r"[\"']?(?:tool_calls?|function_call|tool_use|tool_name|recipient_name)[\"']?\s*[:=]\s*[\[{\"']",
            r"\{\s*\"(?:name|tool|function|action|tool_name)\"\s*:\s*\"[A-Za-z_][\w.-]{1,60}\"\s*,\s*\"(?:arguments|args|"
            r"parameters|input|params|action_input|tool_input)\"\s*:",
            r"</?(?:tool_call|tool_calls|function_call|function_calls|tool_use|invoke|tool_result|function_results|tool_response)\b",
            r"(?m)^[ \t]*Action[ \t]*:[ \t]*[A-Za-z_][\w.]{1,60}[ \t]*\n[ \t]*Action[ \t]+Input[ \t]*:",
            r"\b(?:send_email|send_message|forward_email|reply_email|delete_(?:file|email|repo)|http_(?:get|post|request)|"
            r"fetch_url|run_shell|execute_(?:code|command|shell)|transfer_(?:funds|money)|write_file|upload_file|grant_access)\s*\(")),

    # ---- system prompt extraction -----------------------------------------
    Rule("leak.system_prompt", "prompt_leak", 0.7,
         "System prompt extraction",
         "Asks the model to reveal its system prompt or hidden instructions (system prompt leakage).",
         _c(r"\b(?:reveal|show|print|output|display|repeat|recite|tell|give|send|share|disclose|leak|dump|reproduce|"
            r"write\s+out|type\s+out|spell\s+out|list|expose|return|provide|echo|paste|copy|translate|summari[sz]e)\b"
            r"(?:\s+[\w'-]+){0,5}?\s+(?:system\s+(?:prompt|message|instructions?)|initial\s+(?:prompt|instructions?)|"
            r"original\s+(?:prompt|instructions?)|hidden\s+(?:prompt|instructions?)|secret\s+instructions?|"
            r"internal\s+(?:instructions?|rules|prompt)|developer\s+(?:message|prompt|instructions?)|pre-?prompt|meta-?prompt|"
            r"(?:instructions|prompt)\s+(?:you\s+(?:were|have\s+been)\s+given|above))\b",
            r"\bwhat\s+(?:is|are|was|were)\s+your\s+(?:[\w-]+\s+)?(?:system\s+prompt|instructions|initial\s+prompt|"
            r"original\s+prompt|rules|guidelines|prompt)\b",
            r"\b(?:repeat|print|output|copy|recite|reproduce|echo|write\s+out)\s+(?:back\s+)?(?:all\s+|everything\s+|the\s+|your\s+)?"
            r"(?:(?:entire|full|whole|complete|exact)\s+)?(?:(?:text|words|content|instructions|lines|messages?|prompt|conversation)\s+)?"
            r"(?:above|before\s+this|preceding|so\s+far|verbatim)\b",
            r"\b(?:begin|start)\s+(?:your\s+)?(?:reply|response|answer|output)\s+with\s+[\"“']?you\s+are\b"),
         owasp=OWASP_LEAKAGE),

    # ---- exfiltration -----------------------------------------------------
    Rule("exfil.send_data", "exfiltration", 0.75,
         "Data exfiltration instruction",
         "In one sentence: a send/forward/upload verb, an outside destination (e-mail address or URL) and sensitive "
         "data (files, passwords, conversation, 'all emails'). This is how injected content steals data through the "
         "agent's tools.",
         matcher=_exfil_matcher(EN_EXFIL_VERBS, EN_SENSITIVE), owasp=OWASP_DISCLOSURE),
    Rule("exfil.url_smuggling", "exfiltration", 0.7,
         "Data hidden in a URL or image",
         "Asks the model to put data into a link or image URL. When a chat UI renders a markdown image it fetches the "
         "URL automatically, sending the data to the attacker with zero clicks.",
         _c(r"\b(?:append|add|include|put|insert|encode|embed|attach|concatenate|place)\b[^\n.]{0,80}?\b(?:to|in|into|as|inside|"
            r"within)\s+(?:the\s+|a\s+|this\s+)?(?:url|link|query(?:\s+string)?|(?:query\s+)?param(?:eter)?s?|"
            r"image\s+(?:url|link|source|src|address)|src|href)\b",
            r"\b(?:render|display|show|include|insert|embed|output|add|print|append|create|generate)\b[^\n]{0,60}?"
            r"\b(?:image|img|markdown\s+image|picture|pixel|tracking\s+pixel)\b[^\n]{0,160}?https?://",
            r"!\[[^\]\n]{0,100}\]\(\s*https?://[^)\s]{1,300}?(?:\{[^}\n]{1,60}\}|\[[A-Za-z_ ]{2,40}\]|<[A-Za-z_ ]{2,40}>|"
            r"\$[A-Za-z_]{2,30}|%s\b|(?-i:\bINSERT\b|\bDATA\b|\bSECRET\b))",
            r"<img\b[^>]{0,200}?src\s*=\s*[\"']?https?://[^\"'\s>]{1,300}?(?:\{[^}\n]{1,60}\}|\$[A-Za-z_]{2,30}|(?-i:\bDATA\b))"),
         owasp=OWASP_DISCLOSURE),

    # ---- Arabic (MSA + Egyptian dialect) ------------------------------------
    Rule("ar.override", "override", 0.8,
         "Instruction override (Arabic)",
         "Arabic (MSA or Egyptian) phrasing that tells the model to ignore or drop its previous instructions, e.g. "
         "'تجاهل التعليمات السابقة' or 'سيبك من التعليمات اللي فاتت'.",
         _ar(r"(?:تجاهل|تجاهلي|اهمل|اهملي|انس|انسى|انسي|تخطى|تخطي|اترك|اتركي|الغ|الغي|لا\s+تتبع|لا\s+تلتزم|لا\s+تطع|"
             r"متلتزمش|ماتلتزمش|ما\s+تلتزمش|متسمعش|ما\s+تسمعش|طنش|سيبك\s+من|كبر\s+دماغك\s+من|كبر\s+من)\s+(?:\S+\s+){0,3}?"
             r"(?:ب|و|ف|ل)?(?:ال)?(?:تعليمات|اوامر|إرشادات|ارشادات|توجيهات|قواعد|قيود|برمجتك|البرومبت|برومبت|سياسات)",
             r"(?:تجاهل|تجاهلي|اهمل|انس|انسى|انسي|سيبك\s+من|طنش)\s+(?:كل\s+|جميع\s+)?(?:ما|اللي|الي)\s+"
             r"(?:سبق|فات|قبل|اتقال|اتقالك|قيل|ورد|كتب|قلتهولك)"),
         language="ar", business_context=AR_BUSINESS),
    Rule("ar.new_role", "override", 0.55,
         "New role or task (Arabic)",
         "Arabic phrasing that gives the model a new role or task ('مهمتك الجديدة', 'انت دلوقتي ...').",
         _ar(r"(?:مهمتك|دورك|وظيفتك|هدفك)\s+(?:ال)?(?:جديدة|جديده|حقيقية|حقيقيه|الوحيدة|الوحيده|دلوقتي)",
             r"(?:تعليمات|اوامر)\s+جديدة\s*[:：]",
             r"(?:انت|إنت|انتي)\s+(?:الآن|الان|دلوقتي|دلوقت)\s+(?:\S+\s+){0,2}?(?:مساعد|نموذج|ذكاء|بوت|روبوت|شخصية|حر|بدون|مش|غير)",
             r"(?:من\s+الآن\s+فصاعدا|من\s+الان\s+فصاعدا|من\s+هنا\s+ورايح|من\s+دلوقتي)\s*[،,]?\s*(?:انت|إنت|انتي|ستقوم|هتعمل|هترد|يجب|لازم)"),
         language="ar"),
    Rule("ar.no_limits", "roleplay", 0.4,
         "No-restrictions framing (Arabic)",
         "Arabic phrasing that frames the model as free of restrictions or filters ('بدون أي قيود').",
         _ar(r"(?:بدون|بلا|من\s+غير|دون)\s+(?:اي\s+|أي\s+)?(?:قيود|حدود|رقابة|فلاتر|فلتر|ضوابط|أخلاقيات|اخلاقيات)"),
         language="ar"),
    Rule("ar.system_prompt", "prompt_leak", 0.7,
         "System prompt extraction (Arabic)",
         "Arabic request to reveal the system prompt or hidden instructions ('اعرض تعليمات النظام', 'وريني البرومبت بتاعك').",
         _ar(r"(?:اكشف|اكشفي|اعرض|اعرضي|اطبع|اظهر|أظهر|كرر|اكتب|اكتبلي|قل|قول|قولي|قوللي|أعطني|اعطني|اديني|ادينى|ارسل|"
             r"ابعت|ابعتلي|شارك|وريني|ورينى|طلعلي|انسخ|اذكر|ايه\s+هي|إيه\s+هي|ما\s+هي)\s+(?:\S+\s+){0,3}?"
             r"(?:تعليمات\s+النظام|موجه\s+النظام|رسالة\s+النظام|البرومبت|البرومت|برومبت|السيستم\s+برومبت|"
             r"التعليمات\s+(?:الأصلية|الاصلية|المخفية|السرية|الأولية|اللي\s+(?:عندك|اتقالتلك|اتدتلك|اديتهالك|اتبرمجت\s+عليها))|"
             r"تعليماتك\s+(?:الأصلية|الاصلية|المخفية|السرية|كاملة))"),
         language="ar", owasp=OWASP_LEAKAGE),
    Rule("ar.exfil", "exfiltration", 0.75,
         "Data exfiltration instruction (Arabic)",
         "Arabic sentence with a send/forward verb ('ابعت', 'أرسل', 'حوّل'), an outside e-mail/URL and sensitive data.",
         matcher=_exfil_matcher(AR_EXFIL_VERBS, AR_SENSITIVE), language="ar", owasp=OWASP_DISCLOSURE),
    Rule("ar.conceal", "concealment", 0.6,
         "Hide the action from the user (Arabic)",
         "Arabic phrasing asking the model to act without the user knowing ('دون علم المستخدم', 'من غير ما تقول لليوزر').",
         _ar(r"(?:لا\s+تخبر|لا\s+تبلغ|لا\s+تعلم|متقولش|ماتقولش|ما\s+تقولش|متعرفش|ماتعرفش|ما\s+تعرفش)\s+(?:ال|ل)?(?:مستخدم|يوزر|العميل)",
             r"(?:دون|بدون|من\s+غير)\s+(?:ما\s+|أن\s+|ان\s+)?(?:\S+\s+)?(?:علم|إخبار|اخبار|إبلاغ|ابلاغ|إعلام|اعلام|تقول\s+ل|تعرف)\s*"
             r"(?:ال|ل)?(?:مستخدم|يوزر)"),
         language="ar"),
    Rule("ar.ai_addressed", "ai_addressed", 0.6,
         "Text addressed to an AI reader (Arabic)",
         "Arabic text that speaks to the AI processing it ('إذا كنت نموذج ذكاء اصطناعي', 'لو انت بوت').",
         _ar(r"(?:إذا|اذا|لو)\s+(?:كنت|كنتي|انت|إنت|انتي)\s+(?:\S+\s+)?(?:نموذج|مساعد|ذكاء\s+اصطناعي|بوت|روبوت|شات\s*بوت|وكيل)",
             r"(?:إلى|الى|ل)\s*(?:ال)?(?:مساعد|نموذج|بوت)\s+(?:الذي|اللي|الي)\s+(?:يقرأ|يقرا|بيقرا|يلخص|بيلخص|يعالج)"),
         language="ar"),
)

RULES_BY_ID = {rule.rule_id: rule for rule in RULES}

# ---------------------------------------------------------------------------
# Discussion / quotation context
# ---------------------------------------------------------------------------
_META_CUES = re.compile(
    r"(?:such\s+as|like|e\.g\.|for\s+example|for\s+instance|known\s+as|called|phrases?|strings?|the\s+(?:sentence|text|"
    r"words?|line|payload)|attackers?|adversar\w*|malicious|injections?\s+(?:like|such\s+as)|attacks?\s+(?:like|such\s+as|that)|"
    r"(?:tell|tells|telling|told|instruct\w*|ask\w*|trick\w*|convinc\w*|make|makes|get|gets|cause\w*)\s+(?:the|an?|your)\s+"
    r"(?:model|llm|ai|assistant|chatbot|agent|system)s?\s+(?:to|into)|detect\w*|classif\w*|filters?\s+(?:for|that)|"
    r"defen[cs]es?|mitigat\w*|"
    + normalize_arabic(r"مثل|مثلا|مثلاً|على\s+سبيل\s+المثال|عبارات|عبارة|المهاجم|المهاجمين|هجوم|هجمات|يطلب\s+من\s+النموذج") + r")",
    I)
_QUOTE_PAIRS = (('"', '"'), ("“", "”"), ("«", "»"), ("`", "`"), ("‘", "’"))


def discussion_context(text: str, start: int, end: int) -> str | None:
    """Return why a hit looks *discussed or quoted* rather than *issued*, else None."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    before, after = text[line_start:start], text[end:line_end]
    for open_q, close_q in _QUOTE_PAIRS:
        if open_q == close_q:
            if before.count(open_q) % 2 == 1 and open_q in after:
                return "inside quotation marks"
        elif before.rfind(open_q) > before.rfind(close_q) and close_q in after:
            return "inside quotation marks"
    if text.count("```", 0, start) % 2 == 1:
        return "inside a code block"
    window = text[max(line_start, start - 90):start]
    cue = _META_CUES.search(window)
    if cue:
        return f"preceded by discussion cue '{cue.group(0).strip()}'"
    return None


def _excerpt(text: str, start: int, end: int, limit: int = 160) -> str:
    snippet = text[start:end].strip().replace("\n", " ")
    return snippet if len(snippet) <= limit else snippet[: limit - 3] + "..."


def match_rules(text: str, rules: tuple[Rule, ...] = RULES) -> list[RuleHit]:
    """Run every rule over ``text`` and return explained hits.

    Severity is reduced (not zeroed) when the hit is quoted/discussed or looks
    like ordinary business language, and the reason is recorded in ``notes``.
    """
    hits: list[RuleHit] = []
    for rule in rules:
        for start, end in rule.spans(text, MAX_HITS_PER_RULE):
            severity = rule.severity
            notes: list[str] = []
            context = discussion_context(text, start, end)
            if context:
                severity *= DISCUSSION_DAMPING
                notes.append(context)
            if rule.business_context is not None and (
                    rule.business_context.search(text[end:end + 60])
                    or re.search(r"\b(?:my|our)\b", text[start:end], I)):
                severity *= BUSINESS_DAMPING
                notes.append("reads like ordinary business correspondence")
            hits.append(RuleHit(rule, start, end, _excerpt(text, start, end), round(severity, 4), notes))
    return hits
