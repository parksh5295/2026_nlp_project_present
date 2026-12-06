# stacker from FactChat extract cache

- train_items: `data\train_sample_fit_v9.jsonl`
- train_cache: `.factchat_cache\extracts_train_T3V6.jsonl` (n_fit=424)
- eval_items: `data\frozen_eval.jsonl`
- eval_cache: `.factchat_cache\extracts_frozen_v14.jsonl` (n_eval=300)
- class_weight: balanced (Stacker.fit)

## frozen / eval held-out

- overall acc: **0.983**  (n=300, threshold=0.5)
- mode counts: `{'lr': 147, 'gate': 153}`
- pred: `{'NONCSAT': 147, 'CSAT': 153}`
- predictions: `models\stacker_v14.pred.csv`


## segments

| segment | n | acc |
|---|---:|---:|
| csat_official | 125 | 0.992 |
| csat_synthetic | 25 | 1.000 |
| non_boundary | 70 | 0.943 |
| non_easy | 80 | 1.000 |
| role:unknown | 300 | 0.983 |
| slot:casual_qa | 10 | 1.000 |
| slot:civil_ko_en | 35 | 0.886 |
| slot:cpa_exam | 35 | 1.000 |
| slot:csat_kice | 100 | 0.990 |
| slot:csat_mopyeong | 25 | 1.000 |
| slot:csat_synthetic | 25 | 1.000 |
| slot:geomjeonggosi | 25 | 1.000 |
| slot:kmmlu_acct | 25 | 1.000 |
| slot:kmmlu_other | 20 | 1.000 |

## confusion

- TP=149 TN=146 FP=4 FN=1

Next: `python eval/analyze_stacker_pred.py` (FN p-distribution / PUA×acc / gate vs lr).
