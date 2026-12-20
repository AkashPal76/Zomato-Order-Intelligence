# Supplementary generative challenger (Qwen)

Model: Qwen/Qwen2.5-1.5B-Instruct. Evaluation file: data/golden_set.json.

Default golden and OOS inputs are retrospective evaluation data, not a fresh human blind set. No model or threshold selection is performed.

Production Assistant is unchanged. Only accepted verified retrieval reaches Qwen. Gold labels are used for scoring, never generation. Qwen drafts are separately reviewed; automatic acceptance requires the exact complete policy quote (optional citation). Paraphrases are unverified, not necessarily false, and fall back to the verified extract. Existing baseline refusals remain unchanged.

| Metric | Count |
|---|---:|
| correct_decision | 18 |
| covered_correct | 10 |
| covered_total | 16 |
| extractive_fallback | 9 |
| generation_attempted | 10 |
| generation_completed | 10 |
| generation_skipped_refusal | 14 |
| incorrect_decision | 6 |
| oos_correct_refusal | 8 |
| oos_total | 8 |
| verified_qwen_quote | 1 |

Mean successful Qwen generation latency: 8019.00 ms (local CPU, excludes retrieval).

Raw drafts and blank human scoring fields are in ignored logs/generative_challenger/review.csv. Exact quote acceptance is a conservative proxy, not a claim of semantic accuracy or independent human grading. Final decision accuracy includes the extractive fallback and must not be attributed to Qwen alone.
