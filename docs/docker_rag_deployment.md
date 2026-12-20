# Full RAG Docker Deployment

## Overview

The application supports two container deployment modes:

1. Without local retrieval assets: the support endpoint refuses safely.
2. With mounted ChromaDB data and neural model caches: full verified-extract RAG retrieval is available.

The same Docker image is used in both modes.

## Requirements

- Docker Desktop
- Existing ChromaDB index generated locally
- Cached sentence-transformers/all-MiniLM-L6-v2 model
- Cached cross-encoder/ms-marco-MiniLM-L-6-v2 model

## Prepare the runtime assets (Windows PowerShell)

Stop any index-building or index-writing process before copying the store.

```powershell
$hub = "$HOME\.cache\huggingface\hub"
$embed = Join-Path $hub "models--sentence-transformers--all-MiniLM-L6-v2"
$rerank = Join-Path $hub "models--cross-encoder--ms-marco-MiniLM-L-6-v2"
$runtime = "$HOME\zomato-evidence\docker-rag-$(Get-Date -Format yyyyMMdd-HHmmss)"

New-Item -ItemType Directory -Path $runtime
Copy-Item .\chroma_store "$runtime\chroma_store" -Recurse
$index = "$runtime\chroma_store"
```

## Build and run

```powershell
docker build -t zoi:final .

docker run --rm -d `
    --name zoi-rag `
    -p 127.0.0.1:8003:8000 `
    -e HF_HUB_OFFLINE=1 `
    -e HF_HOME=/tmp/zoi-hf `
    -e HF_HUB_CACHE=/hub-cache `
    --mount "type=bind,source=$index,target=/app/chroma_store" `
    --mount "type=bind,source=$embed,target=/hub-cache/models--sentence-transformers--all-MiniLM-L6-v2,readonly" `
    --mount "type=bind,source=$rerank,target=/hub-cache/models--cross-encoder--ms-marco-MiniLM-L-6-v2,readonly" `
    zoi:final
```

## Verification

```powershell
Invoke-RestMethod http://localhost:8003/health
Invoke-RestMethod http://localhost:8003/info

docker exec zoi-rag python -m scripts.support_benchmark

python docker_api_verify.py --container zoi-rag --url http://127.0.0.1:8003
```

## Actual verified results

- Support availability: True
- Original guardrail benchmark: 20/20
- Holdout guardrail benchmark: 12/12
- Original policy evaluation: 10/16 correct
- Extended policy evaluation: 33/36 correct
- Extended out-of-scope refusal: 10/10
- AI-assisted holdout accuracy: 14/17
- Six API endpoints passed
- Five-order offline/API prediction parity passed
- Seven artifact, configuration and dataset hashes matched
- Maximum ETA difference: 7.105427357601002e-15
- Maximum cancellation risk difference: 0.0
- CPU-only PyTorch: 2.15.0+cpu

## Security and reproducibility

- Neural model directories are mounted read-only.
- The original ChromaDB index is preserved using a writable snapshot.
- Only required model folders are mounted.
- Hugging Face authentication token directories are not mounted.
- Hugging Face model loading runs in offline mode.
- Model caches and ChromaDB storage remain outside Git.

## Limitations

The support assistant uses verified policy extraction, not free-form
generative LLM answers. Some covered natural-language questions are
conservatively refused by the evidence validation check.

The final holdout is AI-assisted, not independently human-authored.
Do not tune the system on this holdout.

Without mounted assets the support assistant remains unavailable
and safely refuses requests. Mounted assets must be prepared before
starting the full RAG deployment.
