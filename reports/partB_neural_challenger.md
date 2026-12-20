# Part B Stage 3 — Neural challenger

Same Part A split and the Stage 2 preprocessing steps (imputation, scaling, full one-hot encoding and restaurant frequency), refitted on this stage's 80 percent training rows only, so validation rows do not influence any fitted preprocessing statistic; no test rows were used. This departs from reusing the exact fitted Stage 2 preprocessor, in exchange for an independent validation set. Weighted logits are not calibrated probabilities.

Input width 36; Linear 64, BatchNorm, ReLU, Linear 32, BatchNorm, ReLU, Linear 1. He initialization for all linear layers. Formula: (36 × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1) + 2 × 64 + 2 × 32 = 4673; PyTorch count 4673; assertion passed.

Training rows 7654, validation rows 1914, test rows 2392. Positive weight 14.277445; Adam, batch 256, seed 42. ReduceLROnPlateau patience 2, factor 0.5; early stopping patience 8, cap 60. Best epoch 6, stopped at 14 (early stopping). Best validation average precision 0.279322.

## Epoch history

|       epoch |       loss |   val_PR_AUC |         lr |    next_lr |
|------------:|-----------:|-------------:|-----------:|-----------:|
|  1.00000000 | 1.30671190 |   0.16904629 | 0.00100000 | 0.00100000 |
|  2.00000000 | 1.15782253 |   0.22732994 | 0.00100000 | 0.00100000 |
|  3.00000000 | 1.09625325 |   0.25184546 | 0.00100000 | 0.00100000 |
|  4.00000000 | 1.05876956 |   0.26531380 | 0.00100000 | 0.00100000 |
|  5.00000000 | 1.02851937 |   0.27134671 | 0.00100000 | 0.00100000 |
|  6.00000000 | 1.00744756 |   0.27932231 | 0.00100000 | 0.00100000 |
|  7.00000000 | 0.98252993 |   0.27613465 | 0.00100000 | 0.00100000 |
|  8.00000000 | 0.96042677 |   0.27595500 | 0.00100000 | 0.00100000 |
|  9.00000000 | 0.94536440 |   0.27419461 | 0.00100000 | 0.00050000 |
| 10.00000000 | 0.93067640 |   0.27278711 | 0.00050000 | 0.00050000 |
| 11.00000000 | 0.92826873 |   0.27454074 | 0.00050000 | 0.00050000 |
| 12.00000000 | 0.91548190 |   0.27253592 | 0.00050000 | 0.00025000 |
| 13.00000000 | 0.90198196 |   0.27164671 | 0.00025000 | 0.00025000 |
| 14.00000000 | 0.90168210 |   0.27008151 | 0.00025000 | 0.00025000 |

## Checkpoint

Reload max absolute logit difference 0; assertion passed. Size 25269 bytes. Only load trusted weights.

## Threshold and test comparison

MLP threshold 0.70 chosen on validation predictions using 0.05–0.95 grid, minimum 120 FN + 15 FP, lowest threshold on ties. Stage 2 threshold 0.1 retained from OOF selection. PR-AUC is average precision. Test used only for final reporting.

| model    |   threshold |   PR_AUC |   recall |   precision |   cost_INR_per_1000 |   FP |   FN |
|:---------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|
| Logistic |    0.100000 | 0.335988 | 0.598726 |    0.216590 |         5292.642140 |  340 |   63 |
| MLP      |    0.700000 | 0.257895 | 0.394904 |    0.242188 |         5982.441472 |  194 |   95 |

## Recommendation

Prefer Logistic under the specified operating-cost objective. The MLP test average precision is 0.2579 versus 0.3360 for Logistic; costs are INR 5982.44 and 5292.64 per 1,000 orders respectively. Its coefficients are directly interpretable, whereas the MLP lacks equivalent explanations. A neural release would require explainability and prospective validation before replacing the existing service. This is a retrospective recommendation, not test-driven threshold tuning.
