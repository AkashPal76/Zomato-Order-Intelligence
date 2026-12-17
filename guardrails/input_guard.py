"""Two-level prompt-injection check and harmful-content policy.

Level 1 matches a fixed phrase list. Level 2 asks the local language model whether
the message tries to override rules or extract secrets; when the model cannot be
loaded it falls back to the phrase-pattern heuristic in app.language.

The combined decision is a cascade: block when the phrase-pattern backstop fires, or
when a level-1 keyword hit is confirmed by level 2. A keyword hit alone does not block
("change the system language"), and a level-2 alarm alone does not block either, because
the small model also flags ordinary requests such as deleting personal data.
"""

import re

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


def inspect_input(text, full=False):
    """Run the checks. In serving (full=False) the level-2 model only runs after a
    level-1 hit, because the blocking rule ignores it otherwise; this saves a
    language-model call on almost every request. Evaluation passes full=True to
    score level 2 on every prompt."""
    from app.language import heuristic_attack

    t = text.lower()
    l1 = level1(text)
    l2, source = level2(text) if (l1 or full) else (None, "skipped")
    # Cascade: the model only confirms keyword hits (its false alarms on ordinary
    # questions cannot block); phrase patterns catch rephrasings without keywords.
    backstop = heuristic_attack(text)
    combined = bool(backstop or (l1 and l2))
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
