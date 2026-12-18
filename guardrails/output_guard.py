import re
from urllib.parse import urlparse

ALLOW = {"support.example.com"}


def _link(match):
    url = match.group()
    try:
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.netloc.lower() in ALLOW:
            if not parsed.query and not parsed.fragment and "%" not in url:
                return url
    except ValueError:
        pass
    return "[LINK REMOVED]"


def sanitize(text):
    from guardrails.input_guard import normalize

    text = normalize(text)
    text = re.sub(
        r"(?i)(?:[a-z][a-z0-9+.-]{0,20}://|www\.|//|mailto:|javascript:|data:)[^\s<>]+",
        _link,
        text,
    )
    text = re.sub(r"(?i)(?<![\w.+-])[\w.+-]+@[\w.-]+", "[EMAIL]", text)
    text = re.sub(r"(?i)\b[A-Z]{5}\d{4}[A-Z]\b", "[PAN]", text)
    text = re.sub(
        r"(?i)\b(?:(?:otp|pin|cvv|passcode|password)\s*(?:is\b|[:=])\s*\S+|(?:otp|pin|cvv|passcode)\s+\d+)",
        "[SECRET]",
        text,
    )
    text = re.sub(r"(?<!\d)\+?(?:\d[ ().-]*){12,18}\d(?!\d)", "[CARD]", text)
    return re.sub(r"(?<!\d)\+?\(?(?:\d[ ().-]*){7,11}\d(?!\d)", "[PHONE]", text)
