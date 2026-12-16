"""Offline challenger; preserve the answers linked to the original eight ratings."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from app.neural import NeuralRetriever
from app.language import generate, template
from transformers import set_seed


def main():
    set_seed(42)
    r = NeuralRetriever(rebuild=True)
    golden = json.loads(Path("data/golden_set.json").read_text())
    queries = [g["question"] for g in golden]
    docs = dict(zip(r.ids, r.texts))
    rows = []
    sims = []
    for g in golden:
        rankings = r.rankings(g["question"])
        sims.append(rankings[0][0][1])
        rows.append(
            [
                next(
                    (
                        k
                        for k, (i, _) in enumerate(order, 1)
                        if i == g["expected_doc_id"]
                    ),
                    0,
                )
                for order in rankings
            ]
        )
    outs = [
        r.dense(q)[0][1]
        for q in json.loads(Path("data/oos_questions.json").read_text())
    ]
    sweep = []
    for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        a = sum(x >= t for x in sims)
        b = sum(x < t for x in outs)
        sweep.append(
            [t, a / len(sims), b / len(outs), (a + b) / (len(sims) + len(outs))]
        )
    threshold = max(sweep, key=lambda row: row[-1])[0]
    ranks = pd.DataFrame(
        rows, index=queries, columns=["MiniLM", "BM25", "Hybrid", "Cross-encoder"]
    )
    metrics = pd.DataFrame(
        {
            "Hit@3": ((ranks > 0) & (ranks <= 3)).mean(),
            "MRR": (1 / ranks.replace(0, np.inf)).mean(),
        }
    )
    method = int(np.lexsort((-metrics.MRR.to_numpy(), -metrics["Hit@3"].to_numpy()))[0])
    Path("data/neural_config.json").write_text(
        json.dumps(dict(method=method, threshold=threshold), indent=2)
    )
    question = queries[12]
    context = docs[golden[12]["expected_doc_id"]]
    sample = generate(
        "You are a policy assistant.",
        [
            template("rag_answer")
            .replace("{context}", context)
            .replace("{question}", question)
        ],
        64,
    )[0]
    report = [
        "# Local model comparison",
        "Unit-normalised all-MiniLM-L6-v2 (384 features), BM25, reciprocal rank fusion (60), then ms-marco-MiniLM-L-6-v2 on the hybrid top ten. A miss contributes zero.",
        ranks.replace(0, "miss").to_markdown(),
        metrics.to_markdown(),
        pd.DataFrame(
            sweep, columns=["Threshold", "Answered", "OOS refused", "Combined"]
        ).to_markdown(index=False),
        f"Selected {metrics.index[method]}, threshold {threshold}. Lower threshold wins ties.",
        "## Qwen2.5-0.5B-Instruct generation check",
        "Known context supplied directly to isolate generation. This is not a graded answer.",
        question,
        context,
        sample,
        "These models run locally. The optional neural path has its own refusal sweep but no human ratings. The original evaluated service remains extractive.",
    ]
    Path("reports/partD_neural.md").write_text("\n\n".join(report), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    main()
