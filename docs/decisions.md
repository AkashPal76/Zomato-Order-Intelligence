# Engineering decisions

| Context | Decision | Consequence |
| --- | --- | --- |
| Extreme baskets may be legitimate and are needed for anomaly scoring. | Keep them and fit flags on training orders only. | Models see the long tail; review extremes separately. |
| A missed cancellation costs eight times an unnecessary contact. | Choose the minimum-cost out-of-fold threshold, not the best test score. | Revisit the sweep if costs or prevalence change. |
| One request cannot estimate restaurant frequency. | Ship training counts in each feature transformer. | New restaurants map to zero until refresh. |
| Human ratings apply to a specific set of answers. | Keep the rated extractive baseline and version semantic retrieval separately. | Neural deployment needs independent review. |
| Monitoring needs aggregates, not customer histories. | Omit identifiers and raw bodies. | Investigating individual incidents requires separate authorised systems. |

## Risk register

| Risk | Signal | Owner and response |
| --- | --- | --- |
| Dispatch feed changes | Distance PSI above 0.2 | Data engineering checks units and missingness before retraining. |
| Unequal contact burden | City selection ratio below 0.8 | Operations reviews false positives and capacity before rollout. |
| Unsupported policy answer | Wrong source or low similarity | Support audits examples, refuses and escalates. |
| Malicious model replacement | Hash mismatch | Release owner blocks loading and restores a trusted artifact. |
| Latency spikes | Rising P99 | Service owner checks worker saturation and profiles slow paths. |

## Dependency security review (16 December 2026)

`pip-audit` was run against every installed package (OSV database). Results and actions:

| Package | Before | Advisories | Action |
| --- | --- | --- | --- |
| starlette (through FastAPI) | 0.50.0 | Five, including Host-header poisoning of `request.url`, form-size limits ignored (DoS) and UNC-path SSRF in `StaticFiles` on Windows | FastAPI 0.128.0 → 0.168.1 and starlette pinned at 1.10.0 (fixed from 1.3.1); uvicorn 0.40.0 → 0.58.0 |
| torch | 2.10.0 | Memory corruption in `torch.jit.script`; unsafe deserialisation in the pt2 loading handler | Upgraded to 2.15.0 (CPU build); no advisories |
| chromadb | 1.0.20 | Four, all in the HTTP server and its auth/RBAC layer (cross-tenant access, pre-auth code injection) | Upgraded to 1.5.9, the latest release; no fixed version exists. Accepted: the project uses only the embedded `PersistentClient`, never starts the Chroma server and exposes no Chroma port |
| orjson (through chromadb) | 3.13.0 | Four memory-safety issues in `loads`/`dumps` | No fixed release. Accepted: only Chroma calls it, on locally generated policy data; the API's own JSON goes through Pydantic and the standard library |

The data and modelling libraries (NumPy, pandas, scikit-learn, XGBoost, SHAP, joblib) had no advisories and keep their versions, so the saved pipelines load unchanged. The Dockerfile now runs Uvicorn as a non-root user and sets `HF_HUB_OFFLINE=1`, so the container never downloads model code at request time. Repeat the audit before each release; replace or patch chromadb and orjson as soon as fixed versions appear.

### Code-level hardening (17 December 2026)

| Risk | Change |
| --- | --- |
| A replaced `.joblib` file runs code when unpickled | Training scripts record each model's SHA-256 in `models/manifest.json`; the API, gates, review script and challenger verify the hash before loading and refuse unlisted or modified files. `tests/api_checks.py` checks that a tampered copy and an unlisted file are both refused. The PyTorch checkpoint is reloaded with `weights_only=True`. |
| Absurd inputs reach the models | Order fields now have upper bounds (items ≤ 100, basket ≤ INR 200,000, distance ≤ 100 km, preparation ≤ 180 min, rider load ≤ 30), well above the data's maxima (39 items, INR 39,937, 18 km, 40.4 min, 9 orders). |
| Exception text leaks paths and library details | `/info` reports only a category (`index missing`, `models or index unavailable`); the traceback goes to the server log. |
| Slow support replies | The level-2 model check runs only after a level-1 keyword hit, because the blocking rule ignores it otherwise. This removes one language-model call from almost every `/support/ask` request without changing any decision; the evaluation still scores level 2 on every test prompt. |

### Serving follow-up (18 December 2026)

Python 3.12 environment, pip-audit 2.10.1 against OSV: 12 rows, eight distinct advisories after deduplication. ChromaDB 1.5.9: PYSEC-2026-311, 3813, 3814, 3815; orjson 3.13.0: PYSEC-2026-4403 through 4406. No fix versions returned. Keep Chroma embedded; only index local policies and send numeric query vectors. This limits exposure, not a patch. The [weekly audit](../.github/workflows/dependency-audit.yml) records these eight accepted advisories explicitly and fails on every other advisory; requires GitHub Actions on the default branch.

The [serving benchmark](../scripts/support_benchmark.py) supersedes the historical generative evaluation for API decisions. Offline experiments now use separate extractive run, report and grading files to preserve historical human grades. The 0.40 serving floor was chosen using the existing out-of-scope set; those results are not blind validation. CI explicitly ignores only the eight unresolved ChromaDB/orjson advisories listed above; all other and newly reported advisories remain build failures.

### Production hardening (19 December 2026)

| Risk | Change |
| --- | --- |
| Large or streamed bodies exhaust memory; the old limit read Starlette's private `request._body` | A pure-ASGI middleware checks the declared `Content-Length` and counts streamed bytes, rejecting POST bodies over 16 KiB with 413 before any handler runs. `tests/api_checks.py` sends a chunked 17,000-byte body with no length header. |
| Browsers or proxies cache or sniff API responses | Every response carries `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `Referrer-Policy: no-referrer` and `X-Frame-Options: DENY`. |
| `python -O` strips `assert`-based checks on embeddings | Shape and unit-norm checks in `app/support.py` raise `ValueError`. Asserts stay only in offline scripts and in the cleaning checks the brief requires. |
| A compromised mirror or a moved tag changes what the image installs | `requirements.lock` pins all 113 packages with SHA-256 hashes for Linux x86-64 and Python 3.12; the image installs it with `--require-hashes --no-deps`, and the base image is pinned by digest. XGBoost's Linux wheel pulls `nvidia-nccl-cu12` (about 200 MB, unused on CPU); `xgboost-cpu` would avoid it but has no macOS wheel, so the shared requirements keep `xgboost`. |
| Slow clients hold connections; the server banner advertises versions | Uvicorn runs with `--no-server-header --limit-concurrency 64 --timeout-keep-alive 5 --timeout-graceful-shutdown 20`, and the image declares a `HEALTHCHECK` on `/health`. |
| A moved action tag runs different code in CI | The audit workflow pins `actions/checkout` and `actions/setup-python` to commit SHAs, does not persist the checkout token and audits the locked set. |
| `--report-only` on a fresh clone crashed with a missing-file traceback | `scripts/partD_evaluate.py` exits with a message naming the historical run, grading and report files. |

### Leakage and validation follow-up (20 December 2026)

| Concern | Change and result |
| --- | --- |
| Restaurant frequency was counted once on all training rows, so each CV fold saw its held-out rows' counts | `RestaurantFeatures` learns the counts in `fit`, so every fold and refit uses only its own training rows. Both Part B models were retrained. ETA is unchanged (Lasso, test RMSE 4.9196). For cancellation risk, mean CV AP became 0.262701 for logistic regression and 0.260418 for XGBoost, so the brief's rule (highest mean AP) now selects logistic regression at threshold 0.10. The gap is far below the fold standard deviation (0.0345): a tie either way. Test AP 0.3360 (was 0.3411); cost INR 5,292.64 per 1,000 orders (was 5,104.52). The city selection ratio fell to 0.690 and now fails the 0.80 screen. Choosing the model to pass that screen would be selection on a test-set fairness metric, so it is reported as a finding. |
| The neural validation rows were part of the preprocessing fit | `partB_neural.py` refits the Stage 2 preprocessing steps on the network's own training rows. This departs from the brief's "same fitted preprocessing from Stage 2" in exchange for an independent validation set; the network still loses (test AP 0.2579). |
| No machine-checked record of when each input is known | `src/feature_schema.py` gives every raw column a stage (before order, checkout, after delivery, after outcome) and every engineered input its sources; `check_features` rejects any feature known after checkout and any undeclared one. |
| Leakage could re-enter silently | `tests/test_leakage.py`: outcome columns and identifiers are absent from the inputs; feature construction, fitted preprocessing and both saved pipelines give identical outputs when outcomes are scrambled; frequency counts come from fit rows only. |
| Random split, threshold from the same CV that chose the model, uncalibrated scores | The brief prescribes the random stratified split, five-fold CV and an out-of-fold threshold, so the graded protocol stays. `scripts/deployment_validation.py` adds a chronological 60/20/20 split, chooses model, calibration and threshold on the validation period only, and reports the last period once. Result: graded rule and validation-selected calibrated XGBoost both cost INR 5,788.04 per 1,000 later orders. |
| Support evaluation rests on 8 human grades | A frozen 46-question author-labelled set covers every policy twice: 33 correct, 3 refused, 0 wrong; 10/10 unrelated questions refused. It is a regression set, not human validation. `tests.test_leakage` fails if it, or a future `data/human_blind_eval.json` (rows with a `question` field), overlaps any tuning question. The eight brief-required grades in `data/human_grading.json` are golden-set answers, so they overlap tuning by design and cannot serve as blind validation. |
