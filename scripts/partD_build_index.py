"""Build the local persisted retrieval index; Chroma is optional, JSON is the offline fallback."""
import json
from pathlib import Path
from app.support import Assistant
Path('chroma_store').mkdir(exist_ok=True); a=Assistant(); Path('chroma_store/index.json').write_text(json.dumps({'documents':a.texts,'ids':[d['doc_id'] for d in a.docs]}),encoding='utf-8'); print('collection count:',len(a.docs)); print('refund filter:',[d['doc_id'] for d in a.docs if d['doc_id'].startswith('ZPOL-RF')])
