# stacker from FactChat extract cache

- train_items: `data/train_sample_fit_v9.jsonl`
- train_cache: `.factchat_cache/extracts_train_T3V6.jsonl` (n_fit=424)
- eval_items: `data/frozen_eval.jsonl`
- eval_cache: `.factchat_cache/extracts_frozen_T3V6.jsonl` (n_eval=300)
- class_weight: balanced (Stacker.fit)

## frozen / eval held-out

- overall acc: **0.960**  (n=300, threshold=0.5)
- mode counts: `{'lr': 150, 'gate': 150}`
- pred: `{'NONCSAT': 144, 'CSAT': 156}`
- predictions: `models/stacker_T3.pred.csv`


## segments

| segment | n | acc |
|---|---:|---:|
| csat_official | 125 | 0.976 |
| csat_synthetic | 25 | 1.000 |
| non_boundary | 70 | 0.943 |
| non_easy | 80 | 0.938 |
| role:unknown | 300 | 0.960 |
| slot:casual_qa | 10 | 1.000 |
| slot:civil_ko_en | 35 | 0.886 |
| slot:cpa_exam | 35 | 1.000 |
| slot:csat_kice | 100 | 0.970 |
| slot:csat_mopyeong | 25 | 1.000 |
| slot:csat_synthetic | 25 | 1.000 |
| slot:geomjeonggosi | 25 | 0.800 |
| slot:kmmlu_acct | 25 | 1.000 |
| slot:kmmlu_other | 20 | 1.000 |

## confusion

- TP=147 TN=141 FP=9 FN=3

Next: `python eval/analyze_stacker_pred.py` (FN p-distribution / PUA×acc / gate vs lr).
