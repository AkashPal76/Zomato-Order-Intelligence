# Fresh Windows Clone Verification

Verified on 20 December 2026.

## Environment

- Fresh GitHub clone in a separate directory.
- Newly created Python 3.12.16 environment.
- PyTorch 2.15.0+cpu; CUDA unavailable.
- Scikit-learn 1.8.0.
- Pandas 2.3.3.
- ChromaDB 1.5.9.
- No broken requirements found.

## Verification results

| Check | Result |
| --- | --- |
| Automated tests | 15/15 passed |
| ETA RMSE | 4.919567 |
| Baseline RMSE | 14.749624 |
| Cancellation average precision | 0.335988 |
| Model hash matching | 3/3 |
| Normal release gates | All passed |
| Deliberately corrupted data | Rejected |
| Tampered model files | Rejected |
| API endpoints | 6/6 passed |
| Offline/API prediction parity | 5/5 |
| Invalid requests | HTTP 422 |
| Prediction requests | 200 |
| Prediction errors | 0 |

## Support assistant

- ChromaDB index rebuilt successfully.
- Policies indexed: 18.
- Embedding dimension: 384.
- Original guardrail tests: 20/20.
- Holdout guardrail tests: 12/12.
- Original policy accuracy: 10/16.
- Original out-of-scope refusal: 8/8.
- Extended policy accuracy: 33/36.
- Extended precision when answering: 100%.
- Extended out-of-scope refusal: 10/10.
- AI-assisted holdout: 14/17.
- Support available: True.

## Monitoring

| Metric | Result |
| --- | --- |
| Total predictions | 200 |
| Total errors | 0 |
| Flag share, last 100 | 22% |
| P50 latency | 6.586 ms |
| P95 latency | 9.206 ms |
| P99 latency | 12.379 ms |

## Reproduction

Follow the Windows CPU installation instructions in README.md.

Run:

- python -m pip check
- python -m unittest discover -s tests -v
- python -m mlops.pipeline_gates
- python -m scripts.partD_build_index
- python -m scripts.support_benchmark
- python -m scripts.partE_verify

## Limitations

This run verified saved-model metrics, index rebuilding,
support evaluation and API functionality in a fresh clone.

Full retraining was verified separately in the original environment.

Windows direct dependencies are pinned, but transitive dependencies
are not fully hash-locked. The Linux lock is intended for Docker and CI.

Existing Hugging Face model caches may have been reused.
Latency measurements are local, not production guarantees.

The AI-assisted holdout is not independently human-authored.
Known dependency advisories and fairness limitations remain documented.
