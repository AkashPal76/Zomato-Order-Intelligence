# Support assistant setup

Install the [pinned stack](../requirements.txt) using the CPU setup in the README. From the repository root:

1. `python -m scripts.partD_build_index` downloads `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` on first use, then rebuilds the cosine Chroma collection `policies` in `chroma_store/`.
2. `python -m scripts.partD_evaluate` downloads `Qwen/Qwen2.5-1.5B-Instruct` (about 3.1 GB) on first use and runs triage, retrieval, the threshold sweep, guardrails, answers and the judge. It takes about half an hour on a CPU and caches every model output in `experiments/partD_run.json`.
3. Fill the `accuracy` field (1 to 5) of the eight answers in `data/human_grading.json`, then run `python -m scripts.partD_evaluate --report-only` to add the human-versus-judge comparison without rerunning the models.

After the first download, set `HF_HUB_OFFLINE=1` to load the models from the local cache only. If Hugging Face downloads stall on Windows, set `HF_HUB_DISABLE_XET=1`. Set `QWEN_MODEL` to try another local instruction model, and `ZOI_STUB=1` to force the deterministic stubs (extractive answers and the phrase-pattern level-2 check).

Rebuild the index after changing the corpus or cloning the repository; the store is ignored by Git.
