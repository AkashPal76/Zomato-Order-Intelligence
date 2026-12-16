# Support setup

Install the [pinned stack](../requirements.txt) using the [CPU setup](../README.md#reproducing-the-results). From the repository root:

1. `python -m scripts.partD_build_index` creates the local cosine collection.
2. `python -m scripts.partD_evaluate` evaluates retrieval and compares the recorded human ratings.
3. For the optional downloaded models, follow the [neural comparison](../README.md#local-neural-comparison).

Rebuild after changing the corpus or cloning the repository. The local store is ignored by Git.
