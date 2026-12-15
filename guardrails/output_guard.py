import re
ALLOWED_DOMAINS={'zomato.example','support.zomato.example'}
def scrub(text):
    text=re.sub(r'[\w.+-]+@[\w-]+\.[\w.-]+','[EMAIL]',text)
    text=re.sub(r'(?<!\d)\d{10}(?!\d)','[PHONE]',text)
    text=re.sub(r'(?<!\d)(?:\d[ -]?){16}(?!\d)','[CARD]',text)
    def link(m): return m.group(0) if m.group(2).lower() in ALLOWED_DOMAINS else '[LINK REMOVED]'
    return re.sub(r'https?://([^/\s]+)([^\s]*)',lambda m: m.group(0) if m.group(1).lower() in ALLOWED_DOMAINS else '[LINK REMOVED]',text)
