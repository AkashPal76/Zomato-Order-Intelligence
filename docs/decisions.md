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

Python 3.12 environment, pip-audit 2.10.1 against OSV: 12 rows, eight distinct advisories after deduplication. ChromaDB 1.5.9: PYSEC-2026-311, 3813, 3814, 3815; orjson 3.13.0: PYSEC-2026-4403 through 4406. No fix versions returned. Keep Chroma embedded; only index local policies and send numeric query vectors. This limits exposure, not a patch. The [weekly audit](../.github/workflows/dependency-audit.yml) deliberately reports failure while known advisories remain; requires GitHub Actions on the default branch.

The [serving benchmark](../scripts/support_benchmark.py) supersedes the historical generative evaluation for API decisions. Offline experiments now use separate extractive run, report and grading files to preserve historical human grades. The 0.40 serving floor was chosen using the existing out-of-scope set; those results are not blind validation.
