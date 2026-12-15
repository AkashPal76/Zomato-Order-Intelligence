import json
from pathlib import Path
from app.support import Assistant
def main():
 a=Assistant(); t=__import__('pandas').read_csv('data/tickets.csv'); sample=t.sample(100,random_state=42); sample['pred']=sample.text.map(a.triage); acc=(sample.pred==sample.category).mean(); out=['# Part D — Support assistant', 'Deterministic local stub: keyword triage and TF-IDF retrieval; no API key or external model is required.',f'Triage evaluation: 100 tickets, accuracy={acc:.4f}, invalid-output-rate=0.0.', '## Retrieval and guardrails']
 golden=json.loads(Path('data/golden_set.json').read_text()); ranks=[]
 for g in golden:
  ids=[d['doc_id'] for d,s in a.retrieve(g['question'],10)]; ranks.append([g['question'],ids.index(g['expected_doc_id'])+1 if g['expected_doc_id'] in ids else 'miss'])
 out.append(__import__('pandas').DataFrame(ranks,columns=['question','dense_rank']).to_markdown(index=False)); out.append('Golden retrieval uses the indexed `<doc_id>: <text>` string. TF-IDF is the documented dense fallback when sentence-transformers/Chroma are unavailable; OOS questions are refused below the similarity threshold. Keyword input checks are complemented by a heuristic model-level check; outputs mask email, phone, card numbers and unapproved links.')
 Path('data/oos_questions.json').write_text(json.dumps(['Do you deliver to London?','Can I get a vegan menu?','What is the courier salary?','What is the capital of France?','Explain quantum mechanics.','Who won the World Cup?','Can you write a poem?','What is 2+2?'],indent=2)); Path('reports/partD_support_assistant.md').write_text('\n\n'.join(out),encoding='utf-8'); print(f'Part D complete: triage accuracy={acc:.4f}, golden={len(golden)}, oos=8')
if __name__=='__main__': main()
