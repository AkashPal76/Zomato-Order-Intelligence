# Local model comparison

Unit-normalised all-MiniLM-L6-v2 (384 features), BM25, reciprocal rank fusion (60), then ms-marco-MiniLM-L-6-v2 on the hybrid top ten. A miss contributes zero.

|                                                                                    |   MiniLM | BM25   |   Hybrid |   Cross-encoder |
|:-----------------------------------------------------------------------------------|---------:|:-------|---------:|----------------:|
| I never received the paneer roll I paid for, can I get compensated?                |        2 | 8      |        3 |               8 |
| How long until my cancelled order's money comes back?                              |        1 | 3      |        2 |               1 |
| The restaurant already started cooking and I cancelled, what do I get back?        |        1 | 1      |        1 |               2 |
| My food came 40 minutes later than promised, do I get anything?                    |        6 | 1      |        3 |               1 |
| The delivery partner is not picking up calls                                       |        5 | miss   |       10 |               6 |
| UPI debited my bank but there is no order in the app                               |        1 | 1      |        1 |               1 |
| Can I pay cash for a 4,500 rupee party order?                                      |        1 | 2      |        1 |               1 |
| I want all my personal data erased                                                 |        1 | miss   |        1 |               1 |
| How can I change the mobile number linked to my profile?                           |        1 | 1      |        1 |               1 |
| The dal was spoiled, until when can I complain?                                    |        1 | miss   |        8 |               1 |
| I am allergic to peanuts, can the kitchen be told?                                 |        1 | 2      |        1 |               1 |
| I have two coupon codes, can both be applied to one order?                         |        1 | 1      |        1 |               1 |
| What does ZPOL-GC-04 say?                                                          |       10 | 1      |        2 |               1 |
| Which form is used for ZF-330 disputes?                                            |        1 | 1      |        1 |               1 |
| On which weekday do partners receive payouts?                                      |        1 | 2      |        1 |               1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? |        1 | 1      |        1 |               1 |

|               |   Hit@3 |      MRR |
|:--------------|--------:|---------:|
| MiniLM        |  0.8125 | 0.810417 |
| BM25          |  0.75   | 0.622396 |
| Hybrid        |  0.875  | 0.743229 |
| Cross-encoder |  0.875  | 0.861979 |

|   Threshold |   Answered |   OOS refused |   Combined |
|------------:|-----------:|--------------:|-----------:|
|        0.25 |     1      |         0.625 |   0.875    |
|        0.3  |     1      |         0.625 |   0.875    |
|        0.35 |     0.8125 |         0.875 |   0.833333 |
|        0.4  |     0.75   |         1     |   0.833333 |
|        0.45 |     0.6875 |         1     |   0.791667 |
|        0.5  |     0.375  |         1     |   0.583333 |

Selected Cross-encoder, threshold 0.25. Lower threshold wins ties.

## Qwen2.5-0.5B-Instruct generation check

Known context supplied directly to isolate generation. This is not a graded answer.

What does ZPOL-GC-04 say?

ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.

ZPOL-GC-04 states that gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.

These models run locally. The optional neural path has its own refusal sweep but no human ratings. The original evaluated service remains extractive.