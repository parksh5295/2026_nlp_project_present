# FROZEN_EVAL — current **v14_colcrop** (v13 history below)

**Do not edit** `data/frozen_eval.jsonl`. Any change to frozen rows = a new version + re-measure.

- file: `data/frozen_eval.jsonl` (**current = v14**, adopted 2026-12-03, commit `096c1fc`)
- n: **300**
- SHA256 (current v14): LF `db397b83816cf4b6f9c84c40ac846a3a3c50d793a203002fcd965a81be400140` / CRLF `60bd7857aced26e65037d724aee8a3cc3f208dd0a9e87566d54b6b0376cff9d2`
- v13 (historical) SHA256: `1649013fc654b639e1c0f16087f8643259de1d17c4155e268c5117ecf164ccc2` (= commit `ca80f77`, **CRLF**)
- seed: `0`
- train remainder: `data/train_pool.jsonl` (n=2406)

## Version history

### v14_colcrop (2026-12-03, adopted locally, not committed)
- Changed: 100 image rows only. Each image was re-cropped from its source PDF page with the column-aware rule
  (`data/holdout_audit/proto_column_crops.py`: own-item start, column by x, cut at next item start in the same column or at the footer,
  page-number and 검정고시 footers removed, left edge widened to fit item numbers), then `phone_normalize` v3 re-applied.
  New paths: `data/frozen_eval_images_v14/`. `image_aug` = `phone_normalize_v3+colcrop_v14`.
- Why: v13 crops were full-width bands. Audit: 74 of 100 v13 image crops contained neighbouring items.
- Unchanged: ids, order, gold, source, subject_canon, all 200 text rows (only `frozen_version` label differs).
- Checks: items starting inside a crop = 0, footer text inside = 0, horizontal/vertical text cuts = 0 after fixes
  (1 sub-pixel superscript clip remains: `pool_img_csat_0104_q1`). High-res visual pass on 100 crops (17 sheets).
- Cost/cache: vision cache keys are path-hashed (`VISION6` + path), so the 100 new paths require a fresh paid
  extraction and judge. Text rows reuse the existing cache. v13 image results are NOT comparable to v14 without stating `image_aug`.
- Headline (LLM judge, server 2026-12-03):
  - **v14 image (n=100)**: **0.990** (99/100, Wilson 95% `[0.946, 0.998]`; 검정고시 제외 민감도 n=78: **0.987**, 77/78; 검정고시 22행 **0/22 오거부**).
  - **v14 overall (n=300)**: **0.973** (292/300, Wilson 95% `[0.948, 0.986]`; text 193/200 = 0.965).
  - v13 → v14 paired McNemar (n=300): b=0, c=7, exact p=0.0156 (검정고시 오거부 5건 + `pool_img_non_0000` + `pool_img_csat_0124_q30` 해소; 남은 이미지 오답 1건은 `pool_img_csat_0056_q7` CSAT 누출).
  - **주의 (튜닝 세트)**: v14 이미지는 이 세트에서 발견된 크롭 결함을 고친 결과이므로 0.990은 낙관적 상한이며, 독립 검증 수치는 holdout v6 (111/118 = 0.941)다.
  - v13 historical measure = 0.920 (n=100, image; 전체 285/300 = 0.950).
- v13 copy kept: `backups/pre_v14_20261203/data/frozen_eval.jsonl` (CRLF hash `f50ede5d…`).

### v13 (2026-11-30, commit `ca80f77`)
- Original freeze. Hash above.

### v13 image-augmentation change (2026-12-01, commit `65547ac`)
- Commit message: `[Fix] local ocr << Degrade alleviate` (rationale not recorded beyond the message).
- Field-level comparison `ca80f77` → `65547ac` (`data/frozen_eval.jsonl`): 300 rows, same ids and order.
  Only `image_aug` differs, and only in 100 image rows: `phone_normalize_v2` → `phone_normalize_v3`.
  No other field changed.
- The image files for those 100 rows were re-generated (bytes differ; the dimensions are the same).
- Vision extract cache keys (`VISION6`) were introduced in commit `f0944bf` (2026-12-02 16:10 KST).
  Canonical extract cache: `extracts_frozen_T3V6.jsonl`.
- Verified: `run_proposed_frozen.py --cache extracts_frozen_T3V6.jsonl` reproduces
  `proposed_frozen.jsonl` (2026-12-02) byte-identically, 0 backend attempts.

### Hashes of `data/frozen_eval.jsonl` (`sha256sum`; line endings matter)

Git blobs for this file are LF; the Windows working copy is CRLF (`core.autocrlf=true`).

| file state | line endings | SHA256 |
|---|---|---|
| `ca80f77` (v13 original) | CRLF | `1649013fc654b639e1c0f16087f8643259de1d17c4155e268c5117ecf164ccc2` |
| `ca80f77` (v13 original) | LF | `4527e8a7d466da50e43d8590fecfe0e9a261392bdbbee92dd0acf7bcded92960` |
| `65547ac` (current HEAD, v13 + v3 images) | LF | `7cf533f668a7e069f56c502f93e911fc0a32b57173abb9b5f8248fe456433402` |
| `65547ac` (Windows working copy) | CRLF | `f50ede5d3b7473e8fb6c127185f5c71ff1f5f8a8e0f14b63793ba6dad2891137` |
| v14_colcrop (working copy, uncommitted) | CRLF | `60bd7857aced26e65037d724aee8a3cc3f208dd0a9e87566d54b6b0376cff9d2` |
| v14_colcrop (working copy, uncommitted) | LF | `db397b83816cf4b6f9c84c40ac846a3a3c50d793a203002fcd965a81be400140` |

Git stores the LF form, so `git show HEAD:data/frozen_eval.jsonl | sha256sum` matches the LF rows.

### Rules
- Do not compare numbers across the two image versions without stating `image_aug`.
- Any further change to frozen rows requires a new version file (v14) and a re-measure.

## Slot fill

| slot | target | filled | gap |
|---|---:|---:|---:|
| csat_kice | 100 | 100 | 0 |
| csat_mopyeong | 25 | 25 | 0 |
| csat_synthetic | 25 | 25 | 0 |
| geomjeonggosi | 25 | 25 | 0 |
| kmmlu_acct | 25 | 25 | 0 |
| kmmlu_other | 20 | 20 | 0 |
| casual_qa | 10 | 10 | 0 |
| civil_ko_en | 35 | 35 | 0 |
| cpa_exam | 35 | 35 | 0 |

**Total target:** 300 · **filled:** 300 · **open gaps:** 0

## Gaps (must fill before claiming ranking power)

- none

## Design (v13_drop_saningong)

- Headline balance: **CSAT 150 / NONCSAT 150**.
- CSAT origin split: `csat_kice` 100 / `csat_mopyeong` 25 / `csat_synthetic` 25 (each row has `origin` + `subject_canon`).
- CSAT-기출 = kice+mopyeong; CSAT-비기출 = synthetic (kNN-overfit check = synthetic acc vs 기출 acc).
- `subject_canon` ∈ {국어, 수학, 영어, 한국사, 사탐, 과탐, 제2외국어, 직업탐구}; raw PDF name stays in `domain`.
- Subject quotas inside **csat_kice**: 국어 19, 수학 19, 영어 19, 한국사 13, 사탐 9, 과탐 8, 제2외국어 7, 직업탐구 6.
- Text+image allocated **jointly** per subject (same doc_group may supply both).
- CSAT image floor ≥ 70; 제2외국어 capped at 7.
- Frozen-only year split: kice_2021, kice_2025, mopyeong_2026_09 (+image).
- Holdout remainder: `holdout_remainder.jsonl` n=644.
- `geomjeonggosi` (고졸 검정 객관식) replaces dropped `saningong` 실기 안내문.
- NONCSAT images from CPA / 검정고시 item crops (not 산인공).
- `kmmlu_acct` (Accounting/Taxation) is separate from other KMMLU.

## Split rules

1. Unit of holdout = `doc_group` (연도·회차·과목 / 자격 종목).
2. text·image of the same item share `text_fp` → same side.
3. Image rows are item crops (`unit=item`) when harvested via `build_pool_images.py`.
4. Train only on `train_pool.jsonl`. Eval headline on `frozen_eval.jsonl`.
5. Layout probe: `python eval/layout_probe.py --data data/frozen_eval.jsonl`

## Gold mix (in-memory before write)

- {'NONCSAT': 150, 'CSAT': 150}
- types: {'text': 200, 'image': 100}
- subject_canon: {'국어': 28, '사탐': 16, '수학': 32, '영어': 31, '한국사': 15, '과탐': 12, '제2외국어': 5, '직업탐구': 10, '기타': 1}

## Measured (re-read from file)

- n=300 gold={'NONCSAT': 150, 'CSAT': 150} types={'text': 200, 'image': 100}
- CSAT images=70 (floor 70) · all images=100
- subject_canon CSAT: {'국어': 28, '사탐': 16, '수학': 32, '영어': 31, '한국사': 15, '과탐': 12, '제2외국어': 5, '직업탐구': 10, '기타': 1}
- slots: {'casual_qa': 10, 'civil_ko_en': 35, 'cpa_exam': 35, 'csat_kice': 100, 'csat_mopyeong': 25, 'csat_synthetic': 25, 'geomjeonggosi': 25, 'kmmlu_acct': 25, 'kmmlu_other': 20}

## Verify

- OK (re-read matches floors/quotas; all images resolve via ROOT)

## Layout probe (at freeze time)

### mode=`skeleton`
```
| mode | folds | mean acc | per-fold |
|---|---|---|---|
| skeleton | 5 | 70.3% | 75.0, 73.3, 71.7, 63.3, 68.3 |

probe rows=300  CSAT=150 NON=150  mode=skeleton  dim=6

layout probe mid — 약한 조판 누수 가능. 문항 단위 크롭·그룹 분리 유지.
```

### mode=`image`
```
| mode | folds | mean acc | per-fold |
|---|---|---|---|
| image | 5 | 62.0% | 55.0, 70.0, 65.0, 65.0, 55.0 |

probe rows=100  CSAT=70 NON=30  mode=image  dim=12

layout probe mid — 약한 조판 누수 가능. 문항 단위 크롭·그룹 분리 유지.
```

### mode=`both`
```
| mode | folds | mean acc | per-fold |
|---|---|---|---|
| both | 5 | 72.7% | 73.3, 71.7, 70.0, 78.3, 70.0 |

probe rows=300  CSAT=150 NON=150  mode=both  dim=18

layout probe mid — 약한 조판 누수 가능. 문항 단위 크롭·그룹 분리 유지.
```

