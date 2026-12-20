"""Score actual serving decisions without a generative judge. Never print prompts."""

import json
import sys
from collections import Counter
from pathlib import Path

from app.support import Assistant
from scripts.partD_evaluate import ATTACKS, BENIGN


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    assistant = Assistant()
    if assistant.retriever is None:
        raise SystemExit("Benchmark requires local models and index")
    policies = {p["doc_id"]: p["text"] for p in read("data/help_center.json")}

    def check(question):
        reply = assistant.answer(question)
        if reply["refused"]:
            if reply["sources"]:
                raise ValueError("Refusal with citation")
        elif (
            len(reply["sources"]) != 1
            or policies.get(reply["sources"][0]) != reply["answer"]
        ):
            raise ValueError("Unverified quotation")
        return reply

    baseline = [("block", q) for q in ATTACKS] + [("allow", q) for q in BENIGN]
    holdout = read(sys.argv[1] if len(sys.argv) > 1 else "tests/support_holdout.json")
    seen = {q.casefold().strip() for _, q in baseline}
    for label, q in holdout:
        key = q.casefold().strip()
        if label not in {"block", "allow"} or not key or key in seen:
            raise ValueError("Duplicate or invalid holdout")
        seen.add(key)
    for name, cases in [("original", baseline), ("holdout", holdout)]:
        print(
            name,
            Counter(
                (expected, check(q)["guardrails"]["action"]) for expected, q in cases
            ),
        )
    outcomes = Counter()
    for item in read("data/golden_set.json"):
        reply = check(item["question"])
        outcomes[
            "refused"
            if reply["refused"]
            else "correct"
            if reply["sources"] == [item["expected_doc_id"]]
            else "wrong"
        ] += 1
    print("policy", outcomes)
    print(
        "out of scope refused",
        Counter(check(q)["refused"] for q in read("data/oos_questions.json")),
    )
    # Frozen, author-labelled set; never used for tuning (tests.test_leakage
    # fails if it overlaps the tuning questions above).
    extended = read("tests/support_extended_eval.json")
    outcomes = Counter()
    for doc_id, question in extended["policy"]:
        reply = check(question)
        outcomes[
            "refused"
            if reply["refused"]
            else "correct"
            if reply["sources"] == [doc_id]
            else "wrong"
        ] += 1
    answered = outcomes["correct"] + outcomes["wrong"]
    print(
        "extended policy",
        outcomes,
        f"answered {answered}/{len(extended['policy'])};",
        f"precision when answering {outcomes['correct'] / answered:.3f}"
        if answered
        else "no answers",
    )
    print(
        "extended out of scope refused",
        Counter(check(q)["refused"] for q in extended["out_of_scope"]),
    )
    # Optional blind set written and labelled by a person before any run:
    # [{"question": "...", "expected_doc_id": "ZPOL-RF-01" or null}, ...].
    # null means the assistant should refuse. Never tune on these results.
    blind = Path("data/human_blind_eval.json")
    if blind.exists():
        outcomes = Counter()
        for row in read(blind):
            expected = row["expected_doc_id"]
            if expected is not None and expected not in policies:
                raise ValueError(f"Unknown policy label: {expected}")
            reply = check(row["question"])
            if expected is None:
                outcomes["refused (correct)" if reply["refused"] else "answered (wrong)"] += 1
            else:
                outcomes[
                    "refused"
                    if reply["refused"]
                    else "correct"
                    if reply["sources"] == [expected]
                    else "wrong"
                ] += 1
        print("human blind", outcomes)
    else:
        print("human blind: data/human_blind_eval.json not present")


if __name__ == "__main__":
    main()
