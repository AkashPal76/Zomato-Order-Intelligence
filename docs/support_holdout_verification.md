# Support Assistant Final Benchmark

## Verification
- Python 3.12 environment
- Leakage tests: 12/12 passed
- Benchmark repeated successfully with identical results

## Guardrails
- Original benchmark: 20/20 correct
- Holdout benchmark: 12/12 correct

## Extended policy evaluation
- Correct answers: 33/36
- Refused covered questions: 3/36
- Precision when answering: 100%
- Out-of-scope refusals: 10/10

## AI-assisted final holdout
- Total questions: 17
- Policy-covered questions: 12
- Out-of-scope questions: 5
- Correct policy answers: 9
- Correct refusals: 5
- Incorrect refusals: 3
- Incorrect policy answers: 0
- Overall decision accuracy: 82.35%
- Covered-question accuracy: 75%
- Out-of-scope refusal accuracy: 100%

## Limitations
The final holdout questions were AI-assisted, not
independently human-authored. No tuning was performed
using the final holdout results.

The assistant remains conservative and incorrectly
refused three answerable holdout questions.

These small evaluation datasets do not establish
real-world production accuracy or complete guardrail safety.
