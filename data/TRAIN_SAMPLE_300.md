# TRAIN_SAMPLE (v9_vision_sa_ablate)

n=**469** = text/OCR/ablate **+** vision **+** SA ablate (11).
Gold: `{'NONCSAT': 220, 'CSAT': 249}`. kinds: `{'core': 300, 'choice_ablate': 45, 'paddle_ocr': 45, 'factchat_vision': 68, 'choice_ablate_sa': 11}`.

- file: `data/train_sample_300.jsonl`
- SHA256: `01feeb06ee9a3ea9df97a6510787604c5cfbc75f5eefc7f42a3c0bf3adab17c5`
- rebuild: `python train/add_train_vision_rows.py --extra-non 24 --sa-ablate 20`

## Notes

- New holdout-safe CSAT math-SA **images** are exhausted → SA signal via `choice_ablate_sa` (q22–30, choices stripped).
- Vision extract prompt bumped to VISION5 (point_label / qn).

## Cache (server)

```bash
# probe ~10 FN images with new VISION5 prompt (~$0.005)
python eval/probe_vision_point_label.py --mode real --max_calls 12

# then full train vision + new SA ablate text
cp .factchat_cache/extracts_train_sample_300_v8.jsonl \
   .factchat_cache/extracts_train_sample_300_v9.jsonl
python eval/cache_extracts.py --mode real \
  --devset data/train_sample_300.jsonl \
  --filter standin_kind=factchat_vision \
  --out .factchat_cache/extracts_train_sample_300_v9.jsonl \
  --max_calls 100 --max_usd 0.20
python eval/cache_extracts.py --mode real \
  --devset data/train_sample_300.jsonl \
  --filter standin_kind=choice_ablate_sa \
  --out .factchat_cache/extracts_train_sample_300_v9.jsonl \
  --max_calls 30 --max_usd 0.05
```

