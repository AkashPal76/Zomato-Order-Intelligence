"""Optional semantic retrieval with a separate persisted cosine index."""

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from app.support import Retriever


class NeuralRetriever(Retriever):
    def __init__(self, rebuild=False):
        super().__init__()
        self.encoder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
        )
        db = chromadb.PersistentClient(path="chroma_store")
        name = "policies_minilm"
        if rebuild:
            vectors = self.embed(self.texts)
            collection = db.get_or_create_collection(
                name, metadata={"hnsw:space": "cosine"}
            )
            collection.upsert(
                ids=self.ids,
                documents=self.texts,
                embeddings=vectors.tolist(),
                metadatas=[{"category": i.split("-")[1]} for i in self.ids],
            )
        self.collection = db.get_collection(name)
        assert self.collection.count() == len(self.ids)

    def embed(self, texts):
        v = self.encoder.encode(texts, normalize_embeddings=True)
        assert v.shape == (len(texts), 384)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-6, rtol=0)
        return v

    def dense(self, q, category=None):
        opts = {"where": {"category": category}} if category else {}
        results = self.collection.query(
            query_embeddings=self.embed([q]).tolist(), n_results=10, **opts
        )
        return [(i, 1 - d) for i, d in zip(results["ids"][0], results["distances"][0])]

    def rankings(self, q):
        dense, bm, hybrid, _ = super().rankings(q)
        values = self.reranker.predict(
            [(q, self.texts[self.ids.index(i)]) for i, _ in hybrid]
        )
        ordered = sorted(
            [(i, float(s)) for (i, _), s in zip(hybrid, values)],
            key=lambda x: (-x[1], x[0]),
        )
        return [dense, bm, hybrid, ordered]
