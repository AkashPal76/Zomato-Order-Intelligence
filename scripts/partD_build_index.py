"""Rebuild the persisted cosine Chroma collection of help-centre policies.

Run from the repository root: python -m scripts.partD_build_index
The first run downloads all-MiniLM-L6-v2 and the cross-encoder to the local cache.
"""

from app.support import COLLECTION, DIM, Retriever, recursive_split


def index_facts(r):
    plain = max(len(d["text"]) for d in r.docs)
    indexed = max(map(len, r.texts))
    assert all(recursive_split(t, 300) == [t] for t in r.texts)
    assert all(recursive_split(d["text"], 300) == [d["text"]] for d in r.docs)
    # The splitter does split long text: check it on a synthetic 700-character string.
    long = " ".join(["word"] * 140)
    assert len(recursive_split(long, 300)) == 3
    return {
        "count": r.collection.count(),
        "dimension": DIM,
        "space": r.collection.configuration["hnsw"]["space"],
        "max_text": plain,
        "max_indexed": indexed,
        "chunks": sum(len(recursive_split(t, 300)) for t in r.texts),
        "filtered": [(i, round(s, 4)) for i, s in r.dense("refund cancelled order", "RF")],
    }


def main():
    r = Retriever(rebuild=True)
    facts = index_facts(r)
    print(f"Collection {COLLECTION!r}: count {facts['count']}; dimension {facts['dimension']}; space {facts['space']}; unit norms asserted")
    print(f"Longest policy {facts['max_text']} characters; longest indexed string {facts['max_indexed']}; chunks at size 300: {facts['chunks']}")
    print("Refund-only query (category RF):", facts["filtered"])


if __name__ == "__main__":
    main()
