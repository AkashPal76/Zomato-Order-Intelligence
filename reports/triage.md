## Ticket routing

Greedy Qwen JSON completion on the same 100 tickets (seed 42). Six examples checked disjoint by text. Invalid predictions count as errors and are listed separately from the six valid columns.

### triage_zero_shot

Accuracy 75.00%; invalid rate 0.00%

|                 |   precision |   recall |   invalid |
|:----------------|------------:|---------:|----------:|
| delivery_delay  |    0.857143 | 1        |         0 |
| refund          |    1        | 0.615385 |         0 |
| wrong_item      |    0.916667 | 0.611111 |         0 |
| payment_failure |    0.529412 | 0.782609 |         0 |
| food_quality    |    1        | 0.933333 |         0 |
| account         |    0.545455 | 0.461538 |         0 |

Rows: actual; columns: predicted.

|                 |   delivery_delay |   refund |   wrong_item |   payment_failure |   food_quality |   account |
|:----------------|-----------------:|---------:|-------------:|------------------:|---------------:|----------:|
| delivery_delay  |               18 |        0 |            0 |                 0 |              0 |         0 |
| refund          |                0 |        8 |            0 |                 5 |              0 |         0 |
| wrong_item      |                3 |        0 |           11 |                 4 |              0 |         0 |
| payment_failure |                0 |        0 |            0 |                18 |              0 |         5 |
| food_quality    |                0 |        0 |            1 |                 0 |             14 |         0 |
| account         |                0 |        0 |            0 |                 7 |              0 |         6 |

### triage_few_shot

Accuracy 81.00%; invalid rate 0.00%

|                 |   precision |   recall |   invalid |
|:----------------|------------:|---------:|----------:|
| delivery_delay  |    1        | 0.5      |         0 |
| refund          |    1        | 1        |         0 |
| wrong_item      |    0.764706 | 0.722222 |         0 |
| payment_failure |    0.605263 | 1        |         0 |
| food_quality    |    1        | 0.733333 |         0 |
| account         |    1        | 0.923077 |         0 |

Rows: actual; columns: predicted.

|                 |   delivery_delay |   refund |   wrong_item |   payment_failure |   food_quality |   account |
|:----------------|-----------------:|---------:|-------------:|------------------:|---------------:|----------:|
| delivery_delay  |                9 |        0 |            0 |                 9 |              0 |         0 |
| refund          |                0 |       13 |            0 |                 0 |              0 |         0 |
| wrong_item      |                0 |        0 |           13 |                 5 |              0 |         0 |
| payment_failure |                0 |        0 |            0 |                23 |              0 |         0 |
| food_quality    |                0 |        0 |            4 |                 0 |             11 |         0 |
| account         |                0 |        0 |            0 |                 1 |              0 |        12 |

Examples corrected 20 errors but lost 14 previously correct decisions. Repeated complaint templates limit generalisation beyond this sample.