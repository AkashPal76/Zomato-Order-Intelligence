import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from app.language import LABELS, template, classify_batch, parse_label
from pathlib import Path


def main():
    sample = pd.read_csv("data/tickets.csv").sample(100, random_state=42)
    examples = template("triage_few_shot").split("Examples:\n")[1].splitlines()
    assert sorted(parse_label(line.split(" => ")[1]) for line in examples) == sorted(
        LABELS
    )
    assert not set(sample.text).intersection(line.split(" => ")[0] for line in examples)
    out = [
        "## Ticket routing",
        "Greedy Qwen JSON completion on the same 100 tickets (seed 42). Six examples checked disjoint by text. Invalid predictions count as errors and are listed separately from the six valid columns.",
    ]
    results = []
    for name in ["triage_zero_shot", "triage_few_shot"]:
        pred = []
        for i in range(0, 100, 10):
            pred.extend(
                classify_batch(sample.text.iloc[i : i + 10].tolist(), template(name))
            )
            print(name, len(pred), flush=True)
        y = sample.category
        acc = (y == pred).mean()
        results.append(pd.Series(pred, index=y.index))
        p, r, *_ = precision_recall_fscore_support(
            y, pred, labels=LABELS, zero_division=0
        )
        cm = confusion_matrix(y, pred, labels=LABELS + ["invalid"])[:6]
        summary = f"Accuracy {acc:.2%}; invalid rate {pred.count('invalid') / 100:.2%}"
        print(summary)
        out.extend(
            [
                "### " + name,
                summary,
                pd.DataFrame(
                    dict(precision=p, recall=r, invalid=cm[:, 6]), index=LABELS
                ).to_markdown(),
                "Rows: actual; columns: predicted.",
                pd.DataFrame(cm[:, :6], index=LABELS, columns=LABELS).to_markdown(),
            ]
        )
    a, b = results
    out.append(
        f"Examples corrected {((a != y) & (b == y)).sum()} errors but lost {((a == y) & (b != y)).sum()} previously correct decisions. Repeated complaint templates limit generalisation beyond this sample."
    )
    Path("reports/triage.md").write_text("\n\n".join(out), encoding="utf8")


if __name__ == "__main__":
    main()
