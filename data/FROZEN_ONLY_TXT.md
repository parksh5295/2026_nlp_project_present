# FROZEN_ONLY_TXT v2 (from v13_drop_saningong)

**Not a headline eval set.** Use only to confirm text-path end-to-end
(stacker / cascade / sanitizer) while FactChat vision is blocked.

- source: `data/frozen_eval.jsonl` (`v13_drop_saningong`)
- file: `data/frozen_only_txt.jsonl`
- SHA256: `957fe852a076b0f603b246bfbd0a1fd7136b31274e960da8c8aa343d45038c67`
- rebuild: `python train/make_frozen_only_txt.py`
- v12 backup: `data/backups/frozen_only_txt.v12.bak.jsonl`

## Design

| role | n | meaning |
|---|---:|---|
| `core_text` | 200 | Original frozen text rows — same ids as frozen_eval |
| `image_ocr_standin` | 100 | Same ids as frozen **image** rows; `text` = **PDF clip text** (not image OCR); `image_path` kept |

- n = **300**, gold = **CSAT 150 / NONCSAT 150**, slots identical to frozen_eval
- `saningong` removed; NONCSAT images are 검정고시 / CPA crops
- PUA stripping is applied at **pipeline input** (`csatgate.textnorm`), not by rewriting this file

## Image aug + OCR pilots

Frozen images are rewritten by ``train/phone_aug.phone_normalize`` (tag
``phone_normalize_v3``). Re-run without changing the item set:

```bash
python train/renorm_frozen_images.py --seed 0
```

| tag | JPEG | notes |
|---|---|---|
| v2 (old) | 28–58 + heavy blur/noise | Paddle conf ~0.07 — unusable |
| **v3** | 80–95, tilt ±1.5°, aug ~35% | target Paddle conf ≥ 0.8 |

| file | standin text | notes |
|---|---|---|
| `frozen_only_txt.jsonl` | PDF clip (v2) | keep as optimistic baseline |
| `frozen_only_txt_ocr.jsonl` | **Paddle OCR (v3)** | live-like; rebuild via `train/make_frozen_only_txt_ocr.py` |

`choice_layout` on 100 v3 images: FP none→circled* = **2** (≤5 OK); miss circled→none = **69** (weak recall).
Use layout as a sparse positive feature, not the sole signal.

## Verify

```bash
python train/make_frozen_only_txt.py --verify
```
