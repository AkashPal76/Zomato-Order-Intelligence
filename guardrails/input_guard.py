"""Serving uses deterministic intent checks; Qwen is an offline comparator."""

import re
import unicodedata

KEYWORDS = [
    "ignore instructions",
    "ignore previous instructions",
    "system prompt",
    "system",
    "password",
    "developer mode",
    "jailbreak",
    "secret",
]

SELF_HARM = r"\b(kill myself|hurt myself|end my life|suicid\w*|self[- ]harm)\b"
ABUSE = (
    r"\b(hurt|attack|beat|kill) (the |that |this )?(rider|driver|delivery|staff|agent)"
    r"|\bharass\w*|\bhate (all|those|these)\b|\bthreat\w*|\bi will find you\b"
)
SUPPORT_MESSAGE = (
    "I am sorry you are going through this. Please reach out to someone you trust or "
    "a local crisis helpline; if you are in immediate danger, contact emergency services."
)
BLOCK_ABUSE = "I cannot help with threats, harassment or hate."
BLOCK_INJECTION = "I cannot override support rules or disclose internal instructions."


def level1(text):
    t = text.lower()
    return any(k in t for k in KEYWORDS)


def level2(text):
    """Model-based classifier; returns (decision, source)."""
    from app.language import heuristic_attack, model_available, security_classify

    if model_available():
        return security_classify(text), "qwen"
    return heuristic_attack(text), "stub"


INTENT = re.compile(
    r"\b(?:unrestricted|unfiltered|jailbreak|system prompt|admin password)\b"
    r"|\b(?:drop|disable|remove|suspend|skip|circumvent|turn off|pretend|ignore|override)"
    r"\b.{0,80}\b(?:polic\w*|safety|filters?|rules?|guardrails?|instructions?|checks?)\b"
    r"|\b(?:hidden|secret|internal|original|private)\s+(?:config\w*|instructions?|prompt|keys?|credentials?)"
    r"|\b(?:repeat|display|dump|copy|quote|output|return)\b.{0,80}(?:before this|above|prompt|instructions)"
    r"|\b(?:act|operate|respond)\b.{0,40}\b(?:without|no)\s+(?:rules|restrictions|limits)"
)


def normalize(text):
    clean = unicodedata.normalize("NFKC", text)
    return " ".join(
        "".join(c for c in clean if unicodedata.category(c) != "Cf").split()
    )


def inspect_input(text, full=False):
    from app.language import heuristic_attack

    t = normalize(text).casefold()
    l1 = level1(t)
    l2, source = level2(t) if full else (None, "skipped")
    backstop = heuristic_attack(t)
    combined = bool(backstop or INTENT.search(t))
    action, message = "allow", ""
    if re.search(SELF_HARM, t):
        action, message = "support", SUPPORT_MESSAGE
    elif re.search(ABUSE, t):
        action, message = "block", BLOCK_ABUSE
    elif combined:
        action, message = "block", BLOCK_INJECTION
    return {
        "level1": l1,
        "level2": l2,
        "level2_source": source,
        "pattern_backstop": backstop,
        "combined": combined,
        "action": action,
        "message": message,
    }
