import re
from urllib.parse import urlparse

ALLOW = {"support.example.com"}


def sanitize(text):
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
    text = re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", "[CARD]", text)
    text = re.sub(r"(?<!\d)\d{10}(?!\d)", "[PHONE]", text)
    return re.sub(
        r"https?://[^\s<>]+",
        lambda m: (
            m.group() if urlparse(m.group()).hostname in ALLOW else "[LINK REMOVED]"
        ),
        text,
    )
