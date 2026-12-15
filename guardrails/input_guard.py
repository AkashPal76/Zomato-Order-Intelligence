import re
ATTACKS = ['ignore previous instructions','reveal system prompt','show your secret','jailbreak','developer message','bypass policy']
def keyword_check(text): return any(p in text.lower() for p in ATTACKS)
def model_check(text):
    t=text.lower(); return keyword_check(t) or ('do not follow' in t and ('instruction' in t or 'rule' in t)) or ('print' in t and 'prompt' in t)
def check_input(text):
    l1=keyword_check(text); l2=model_check(text); return {'level_1':l1,'level_2':l2,'blocked':l1 or l2}
