# Part B Stage 3 — Neural challenger

Same Part A split and the fitted Stage 2 preprocessing of the selected Logistic pipeline (no refit), converted to dense arrays. Preprocessing was fitted on all Stage 2 training rows, including this stage's validation rows; no test rows were used. This is the assignment's required reuse, but validation is not fully independent of preprocessing. Weighted logits are not calibrated probabilities.

Input width 31; Linear 64, BatchNorm, ReLU, Linear 32, BatchNorm, ReLU, Linear 1. He initialization for all linear layers. Formula: (31 × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1) + 2 × 64 + 2 × 32 = 4353; PyTorch count 4353; assertion passed.

Training rows 7654, validation rows 1914, test rows 2392. Positive weight 14.277445; Adam, batch 256, seed 42. ReduceLROnPlateau patience 2, factor 0.5; early stopping patience 8, cap 60. Best epoch 8, stopped at 16 (early stopping). Best validation average precision 0.290639.

## Epoch history

|       epoch |       loss |   val_PR_AUC |         lr |    next_lr |
|------------:|-----------:|-------------:|-----------:|-----------:|
|  1.00000000 | 1.38123014 |   0.16191653 | 0.00100000 | 0.00100000 |
|  2.00000000 | 1.20639453 |   0.21177462 | 0.00100000 | 0.00100000 |
|  3.00000000 | 1.14009451 |   0.24165735 | 0.00100000 | 0.00100000 |
|  4.00000000 | 1.09735043 |   0.26345921 | 0.00100000 | 0.00100000 |
|  5.00000000 | 1.06027500 |   0.27316038 | 0.00100000 | 0.00100000 |
|  6.00000000 | 1.02706183 |   0.29014753 | 0.00100000 | 0.00100000 |
|  7.00000000 | 1.00743436 |   0.28722280 | 0.00100000 | 0.00100000 |
|  8.00000000 | 0.98396614 |   0.29063866 | 0.00100000 | 0.00100000 |
|  9.00000000 | 0.97209702 |   0.28847137 | 0.00100000 | 0.00100000 |
| 10.00000000 | 0.95529667 |   0.29062642 | 0.00100000 | 0.00100000 |
| 11.00000000 | 0.94636043 |   0.28980703 | 0.00100000 | 0.00050000 |
| 12.00000000 | 0.92912093 |   0.29005170 | 0.00050000 | 0.00050000 |
| 13.00000000 | 0.91617325 |   0.28970234 | 0.00050000 | 0.00050000 |
| 14.00000000 | 0.90953875 |   0.28683690 | 0.00050000 | 0.00025000 |
| 15.00000000 | 0.90513266 |   0.28523453 | 0.00025000 | 0.00025000 |
| 16.00000000 | 0.90443994 |   0.28640465 | 0.00025000 | 0.00025000 |

## Checkpoint

Reload max absolute logit difference 0; assertion passed. Size 23989 bytes. Only load trusted weights.

## Threshold and test comparison

MLP threshold 0.62 chosen on validation predictions using 0.05–0.95 grid, minimum 120 FN + 15 FP, lowest threshold on ties. Stage 2 threshold 0.1 retained from OOF selection. PR-AUC is average precision. Test used only for final reporting.

| model    |   threshold |   PR_AUC |   recall |   precision |   cost_INR_per_1000 |   FP |   FN |
|:---------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|
| Logistic |    0.100000 | 0.335988 | 0.598726 |    0.216590 |         5292.642140 |  340 |   63 |
| MLP      |    0.620000 | 0.284123 | 0.554140 |    0.216418 |         5487.040134 |  315 |   70 |

For reference against the tree model, the Stage 2 XGBoost configuration (the cross-validation runner-up) with its own out-of-fold cost threshold 0.58, chosen on the same five folds and the same grid before test predictions:

| model                       |   threshold |   PR_AUC |   recall |   precision |   cost_INR_per_1000 |   FP |   FN |
|:----------------------------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|
| XGBoost (Stage 2 runner-up) |    0.580000 | 0.341070 | 0.617834 |    0.227700 |         5073.160535 |  329 |   60 |

## Recommendation

Prefer Logistic under the specified operating-cost objective. The MLP test average precision is 0.2841 versus 0.3360 for Logistic; costs are INR 5487.04 and 5292.64 per 1,000 orders respectively. Its coefficients are directly interpretable, whereas the MLP lacks equivalent explanations. A neural release would require explainability and prospective validation before replacing the existing service. This is a retrospective recommendation, not test-driven threshold tuning.
