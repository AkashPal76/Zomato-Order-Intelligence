# Support verification

```text
python -m scripts.partD_build_index
Collection count: 18 dimension: 201
Filtered refund: [('ZPOL-RF-03', 0.36978280544281006), ('ZPOL-RF-02', 0.19632172584533691), ('ZPOL-RF-01', 0.0)]
python -m scripts.partD_evaluate
Hit@3 [0.75 0.75 0.75 0.75] MRR [0.62239583 0.62239583 0.62239583 0.62239583] threshold 0.3 combined 0.5833333333333334 judge [2.8125 4.125  2.8125 5.     5.    ]
Part D offline evaluation completed; Chroma verified: True
```

The [human comparison](../reports/partD_support_assistant.md) applies only to these answers. See separate [routing](../reports/triage.md) and [neural retrieval](../reports/partD_neural.md) runs.
