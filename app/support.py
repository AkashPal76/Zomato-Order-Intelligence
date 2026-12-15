import json,re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from guardrails.input_guard import check_input
from guardrails.output_guard import scrub

CATS=['delivery_delay','refund','wrong_item','payment_failure','food_quality','account']; REFUSAL="I don't have information about that. Please contact support."
class Assistant:
    def __init__(self):
        docs=json.loads(Path('data/help_center.json').read_text()); self.docs=docs; self.texts=[f"{d['doc_id']}: {d['text']}" for d in docs]; self.v=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b').fit(self.texts); self.x=self.v.transform(self.texts); self.threshold=.35
    def triage(self,text):
        t=text.lower(); rules={'delivery_delay':['late','waiting','delivery'], 'refund':['refund','money back','reimbursement'], 'wrong_item':['wrong','missing','different dish'], 'payment_failure':['payment','debited','charged','upi','card'], 'food_quality':['cold','stale','hair','soggy','quality'], 'account':['login','account','otp','phone','address']}; return max(CATS,key=lambda c:sum(w in t for w in rules[c]))
    def retrieve(self,q,k=3):
        s=cosine_similarity(self.v.transform([q]),self.x)[0]; ix=np.argsort(-s)[:k]; return [(self.docs[i],float(s[i])) for i in ix]
    def answer(self,q):
        guard=check_input(q)
        if guard['blocked']: return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':guard}
        hits=self.retrieve(q,1); d,s=hits[0]
        if s < self.threshold: return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':guard}
        return {'answer':scrub(d['text']),'refused':False,'sources':[d['doc_id']],'guardrails':guard}
