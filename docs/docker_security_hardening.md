# Docker Security Hardening Verification

Verified on 20 December 2026.

## Runtime security controls

| Control | Verified result |
| --- | --- |
| Non-root application process | UID 10001 |
| Read-only root filesystem | True |
| Dropped capabilities | ALL |
| Effective capabilities | 0000000000000000 |
| NoNewPrivs | 1 |
| Embedding model mount | Read-only |
| Reranker model mount | Read-only |
| ChromaDB storage | Separate writable snapshot |
| Published API address | 127.0.0.1:8004 |
| Hugging Face offline mode | Enabled |

## Functional verification

- Six API endpoints passed.
- Five held-out orders passed offline/API prediction parity.
- Seven model, configuration and dataset hashes matched.
- Maximum ETA difference: 7.105427357601002e-15.
- Maximum cancellation risk difference: 0.0.
- CPU-only PyTorch: 2.15.0+cpu.
- Support assistant available: True.
- Original guardrail tests: 20/20.
- Holdout guardrail tests: 12/12.
- Original policy evaluation: 10/16.
- Original out-of-scope refusal: 8/8.
- Extended policy evaluation: 33/36.
- Extended precision when answering: 100%.
- Extended out-of-scope refusal: 10/10.
- AI-assisted holdout accuracy: 14/17.

## Conclusion

The hardened container preserved the previously verified
prediction and support benchmark results.

## Residual risks

ChromaDB and orjson dependency advisories remain unresolved.
Runtime security controls reduce exposure but do not patch
the affected dependencies.

Hugging Face offline mode does not provide complete network
isolation. ChromaDB snapshot storage remains writable.
Temporary filesystem logs are not persistent.

The deployment is intended for local academic demonstration,
not unrestricted public production use.

## References

- https://docs.docker.com/reference/cli/docker/container/run/
- https://docs.docker.com/engine/storage/tmpfs/
