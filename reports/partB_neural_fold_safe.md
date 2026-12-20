# Supplementary neural validation - fold-safe

Assignment Stage 3 is preserved. This retrospective challenger clones the Stage 2 preprocessing layout but fits restaurant counts, imputation, scaling and encoding on the neural training rows only.

Train/validation/test: 7654/1914/2392; ID disjointness and fit-only restaurant counts: PASS.

Input features 31; parameters 4353; best epoch 7; stopped 15; validation AP 0.295351; validation threshold 0.65; reload max logit delta 0.

Threshold chosen on validation at minimum cost (FN=120, FP=15; lowest threshold on ties). Test is the previously reported assignment holdout, not fresh prospective evidence. Weighted MLP probability is not calibrated.

| model                |   threshold |   PR_AUC |   recall |   precision |   cost_INR_per_1000 |   FP |   FN |
|:---------------------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|
| Logistic             |    0.100000 | 0.335988 | 0.598726 |    0.216590 |         5292.642140 |  340 |   63 |
| MLP assignment reuse |    0.620000 | 0.284123 | 0.554140 |    0.216418 |         5487.040134 |  315 |   70 |
| MLP fold-safe        |    0.650000 | 0.281206 | 0.515924 |    0.233429 |         5480.769231 |  266 |   76 |

Candidate files and training history are saved under logs/neural_fold_safe; all released model and manifest hashes are unchanged. No automatic model promotion.
