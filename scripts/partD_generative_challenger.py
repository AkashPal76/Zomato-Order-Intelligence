"""Offline Qwen answer challenger. Never changes or serves through the production API."""
import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

# Cached public model only; no online fallback during benchmarking.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

def verified_draft(raw, policy, doc_id, sanitizer):
    """Only a complete, exact policy quote is automatically verified.

    Optional citation and outer quotation marks are accepted. Paraphrases
    require human review even if they might be semantically correct.
    """
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 2000:
        return False
    if sanitizer(raw) != raw:
        return False
    raw = " ".join(raw.split())
    expected = " ".join(policy.split())
    forms = {expected, '"' + expected + '"', expected + " [" + doc_id + "]",
             '"' + expected + '" [' + doc_id + ']'}
    return raw in forms

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def load_cases(path, include_oos):
    rows = read_json(path)
    cases = []
    for row in rows:
        if not isinstance(row, dict) or "question" not in row or "expected_doc_id" not in row:
            raise ValueError("Expected question / expected_doc_id evaluation schema")
        cases.append((row["question"], row["expected_doc_id"]))
    if include_oos:
        cases.extend((q, None) for q in read_json("data/oos_questions.json"))
    if not cases:
        raise ValueError("Empty evaluation dataset")
    seen = set()
    for question, _ in cases:
        key = question.strip().casefold()
        if not key or key in seen:
            raise ValueError("Duplicate or empty evaluation question")
        seen.add(key)
    return cases

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-file", default="data/golden_set.json")
    args = parser.parse_args()
    from app import language
    from app.support import Assistant
    from guardrails.input_guard import normalize
    from guardrails.output_guard import sanitize
    import torch
    torch.set_num_threads(2)
    if os.getenv("ZOI_STUB") == "1" or not language.model_available():
        raise SystemExit("Real cached Qwen model required; no stub accepted.")
    assistant = Assistant()
    if assistant.retriever is None:
        raise SystemExit("Local ChromaDB index and retrieval models required.")
    policies = {p["doc_id"]: p["text"] for p in read_json("data/help_center.json")}
    cases = load_cases(args.eval_file, args.eval_file == "data/golden_set.json")
    if any(expected is not None and expected not in policies for _, expected in cases):
        raise ValueError("Unknown expected policy ID")
    counts = Counter()
    records = []
    timings = []
    for i,(question,expected) in enumerate(cases,1):
        base = assistant.answer(question)
        raw = ""
        elapsed = None
        accepted = False
        final = base
        if base["refused"]:
            counts["generation_skipped_refusal"] += 1
        else:
            # No reference label enters generation; context is retrieved evidence.
            if base["guardrails"]["action"] != "allow" or len(base["sources"]) != 1:
                raise AssertionError("Unexpected accepted baseline response")
            doc_id = base["sources"][0]
            policy = policies.get(doc_id)
            if policy is None or base["answer"] != policy:
                raise AssertionError("Baseline is not a verified policy quote")
            counts["generation_attempted"] += 1
            started = time.perf_counter()
            try:
                raw = language.grounded_answer(sanitize(normalize(question)), f"{doc_id}: {policy}")
                elapsed = (time.perf_counter()-started)*1000
                timings.append(elapsed)
                counts["generation_completed"] += 1
            except Exception as exc:
                counts["generation_error"] += 1
                raw = ""
                print("Generation error class:",type(exc).__name__,flush=True)
            accepted = verified_draft(raw, policy, doc_id, sanitize)
            if accepted:
                counts["verified_qwen_quote"] += 1
                # The released-form result is still a normalized verified quote.
                final = dict(base, answer=policy)
            else:
                counts["extractive_fallback"] += 1
        # Evaluate only after the serving decision. No selection or tuning here.
        correct = final["refused"] if expected is None else (
            not final["refused"] and final["sources"] == [expected])
        counts["correct_decision" if correct else "incorrect_decision"] += 1
        if expected is None:
            counts["oos_total"] += 1
            counts["oos_correct_refusal"] += int(final["refused"])
        else:
            counts["covered_total"] += 1
            counts["covered_correct"] += int(correct)
        # Local review only. Never print or commit raw generated drafts.
        records.append(dict(case=i, question=question, expected_doc_id=expected,
            retrieved_doc_id=base["sources"][0] if base["sources"] else "",
            baseline_answer=base["answer"], qwen_draft=raw,
            generation_verified=accepted, latency_ms=elapsed,
            human_accuracy_1_to_5="", human_grounding_1_to_5=""))
        print(f"{i}/{len(cases)}",flush=True)
    # Only aggregate counts are in the report. Manual review sheet stays ignored.
    out = Path("logs/generative_challenger")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"review.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader(); w.writerows(records)
    report = [
        "# Supplementary generative challenger (Qwen)",
        f"Model: {language.MODEL}. Evaluation file: {args.eval_file}.",
        "Default golden and OOS inputs are retrospective evaluation data, not a fresh human blind set. No model or threshold selection is performed.",
        "Production Assistant is unchanged. Only accepted verified retrieval reaches Qwen. Gold labels are used for scoring, never generation. Qwen drafts are separately reviewed; automatic acceptance requires the exact complete policy quote (optional citation). Paraphrases are unverified, not necessarily false, and fall back to the verified extract. Existing baseline refusals remain unchanged.",
        "| Metric | Count |\n|---|---:|",
        *[f"| {key} | {value} |" for key,value in sorted(counts.items())],
    ]
    if timings:
        report.append(f"Mean successful Qwen generation latency: {sum(timings)/len(timings):.2f} ms (local CPU, excludes retrieval).")
    report.append("Raw drafts and blank human scoring fields are in ignored logs/generative_challenger/review.csv. Exact quote acceptance is a conservative proxy, not a claim of semantic accuracy or independent human grading. Final decision accuracy includes the extractive fallback and must not be attributed to Qwen alone.")
    result = Path("reports/partD_generative_challenger.md")
    result.write_text("\n\n".join(report[:4])+"\n\n"+"\n".join(report[4:5+len(counts)])+"\n\n"+"\n\n".join(report[5+len(counts):])+"\n",encoding="utf-8")
    print(dict(counts))
    print("Evidence:",result)
    if counts["generation_attempted"] and not counts["generation_completed"]:
        raise SystemExit("No real Qwen generations completed; inspect runtime errors.")

if __name__ == "__main__":
    main()
