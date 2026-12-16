import json, re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from guardrails.input_guard import inspect_input
from guardrails.output_guard import sanitize

REFUSAL = "I don't have information about that. Please contact support."
LABELS = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]
RULES = [
    r"account|otp|phone number|saved address|log in",
    r"late|arrived after|delivery time|rider|still waiting",
    r"smelled|hair|soggy|undercooked|stale|oily|quality",
    r"deducted|debited|charged|payment failed|declined",
    r"refund|reimbursement|money back",
    r"missing|different dish|someone else|wrong order",
]


def classify_ticket(text, prompt):
    # Deterministic fallback; prompt is accepted for API compatibility.
    raw = json.dumps(
        {
            "category": next(
                (c for c, p in zip(LABELS, RULES) if re.search(p, text, re.I)),
                "unknown",
            )
        }
    )
    try:
        obj = json.loads(raw)
        return (
            obj["category"]
            if set(obj) == {"category"} and obj["category"] in LABELS
            else None
        )
    except (ValueError, KeyError, TypeError):
        return None


def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


class Retriever:
    def __init__(self, chroma=False, rebuild=False):
        self.docs = json.loads(Path("data/help_center.json").read_text())
        self.ids = [d["doc_id"] for d in self.docs]
        self.texts = [d["doc_id"] + ": " + d["text"] for d in self.docs]
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokens, token_pattern=None, norm="l2"
        )
        self.X = self.vectorizer.fit_transform(self.texts).toarray()
        assert np.allclose(np.linalg.norm(self.X, axis=1), 1, atol=1e-6)
        self.ts = [tokens(t) for t in self.texts]
        self.avg = np.mean([len(t) for t in self.ts])
        self.collection = None
        if chroma:
            import chromadb

            client = chromadb.PersistentClient(path="chroma_store")
            if rebuild:
                try:
                    client.delete_collection("policies")
                except Exception as e:
                    if (
                        "not exist" not in str(e).lower()
                        and "not found" not in str(e).lower()
                    ):
                        raise
                self.collection = client.create_collection(
                    "policies", metadata={"hnsw:space": "cosine"}
                )
                self.collection.add(
                    ids=self.ids,
                    documents=self.texts,
                    embeddings=self.X.tolist(),
                    metadatas=[{"category": i.split("-")[1]} for i in self.ids],
                )
            else:
                self.collection = client.get_collection("policies")
            assert self.collection.count() == len(self.ids)

    def dense(self, q, category=None):
        v = self.vectorizer.transform([q]).toarray()[0]
        assert len(v) == self.X.shape[1]
        if np.linalg.norm(v) == 0:
            return []
        assert abs(np.linalg.norm(v) - 1) < 1e-6
        if self.collection is not None:
            kw = {"where": {"category": category}} if category else {}
            n = (
                sum(i.split("-")[1] == category for i in self.ids)
                if category
                else len(self.ids)
            )
            r = self.collection.query(
                query_embeddings=[v.tolist()], n_results=min(10, n), **kw
            )
            return sorted(
                zip(r["ids"][0], [1 - d for d in r["distances"][0]]),
                key=lambda x: (-round(x[1], 7), x[0]),
            )
        return sorted(
            [
                (i, float(s))
                for i, s in zip(self.ids, self.X @ v)
                if not category or i.split("-")[1] == category
            ],
            key=lambda x: (-round(x[1], 7), x[0]),
        )[:10]

    def bm25(self, q):
        scores = []
        N = len(self.ts)
        for i, t in zip(self.ids, self.ts):
            s = 0
            for w in tokens(q):
                df = sum(w in z for z in self.ts)
                f = t.count(w)
                s += (
                    np.log(1 + (N - df + 0.5) / (df + 0.5))
                    * f
                    * 2.5
                    / (f + 1.5 * (0.25 + 0.75 * len(t) / self.avg))
                )
            if s > 0:
                scores.append((i, s))
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:10]

    def rankings(self, q):
        d = self.dense(q)
        b = self.bm25(q)
        f = {}
        for rank in (d, b):
            for j, (i, _) in enumerate(rank, 1):
                f[i] = f.get(i, 0) + 1 / (60 + j)
        h = sorted(f.items(), key=lambda x: (-x[1], x[0]))[:10]
        return [d, b, h, h]

    def answer(self, q, threshold, method):
        guard = inspect_input(q)
        base = {"sources": [], "guardrails": guard, "refused": True}
        if guard["action"] != "allow":
            return dict(base, answer=guard["message"])
        ranks = self.rankings(q)
        score = ranks[0][0][1] if ranks[0] else 0.0
        selected = ranks[method][:3]
        if score < threshold or not selected:
            return dict(base, answer=REFUSAL, similarity=score)
        context = "\n".join(self.texts[self.ids.index(i)] for i, _ in selected)
        prompt = (
            Path("prompts/rag_answer.txt")
            .read_text()
            .replace("{context}", context)
            .replace("{question}", q)
        )
        # Extractive stub returns top policy verbatim, no generative claims.
        i = selected[0][0]
        return dict(
            base,
            answer=sanitize(self.docs[self.ids.index(i)]["text"]),
            sources=[i],
            refused=False,
            similarity=score,
        )


class Assistant:
    def __init__(self, neural=False):
        self.retriever = None
        self.config = json.loads(
            Path(
                "data/neural_config.json" if neural else "data/support_config.json"
            ).read_text()
        )
        if not Path("chroma_store/chroma.sqlite3").exists():
            return
        import chromadb

        db = chromadb.PersistentClient(path="chroma_store")
        names = {getattr(c, "name", c) for c in db.list_collections()}
        if neural and "policies_minilm" in names:
            from app.neural import NeuralRetriever

            self.retriever = NeuralRetriever()
        elif not neural and "policies" in names:
            self.retriever = Retriever(chroma=True)

    def answer(self, question):
        if self.retriever is None:
            guard = inspect_input(question)
            result = dict(
                answer=guard["message"] or REFUSAL,
                sources=[],
                refused=True,
                guardrails=guard,
            )
        else:
            result = self.retriever.answer(question, **self.config)
        result["guardrails"].update(
            index_available=self.retriever is not None,
            threshold=self.config["threshold"],
            similarity_passed=result.get("similarity", 0) >= self.config["threshold"],
            output_checked=True,
        )
        result["answer"] = sanitize(result["answer"])
        return result


def answer(question):
    return Assistant().answer(question)
