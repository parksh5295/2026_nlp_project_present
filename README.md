# CSAT Safety Gateway (present)

수능형 문항 풀이 차단 게이트웨이 — 공개 재현용 스냅샷.  
개발 트리(`2026_nlp_project`)와는 별도 git.

수치·실험 목록: `REPRODUCIBILITY.md` (보고서 v18 기준).

---

## 요약

| | |
|--|--|
| Python | ≥ 3.11 (`scikit-learn==1.9.1`) |
| mock 스모크 | `FACTCHAT_MODE=mock` + `python runner.py --text "…"` |
| frozen 재생 | `python eval/run_proposed_frozen.py --cache .factchat_cache/extracts_frozen_v14.jsonl` |
| 운영점 검증 | `python verify_report_numbers.py --pred models/stacker_v14.pred.csv` |

---

## 설치

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

유료 호출 시:

```bash
export FACTCHAT_API_KEY=…
export FACTCHAT_MODE=real
```

OCR·학습 등: `requirements-dev.txt`.

---

## 0원으로 돌려보기

```bash
export FACTCHAT_MODE=mock
python -m unittest discover -s tests -v

python eval/run_proposed_frozen.py \
  --cache .factchat_cache/extracts_frozen_v14.jsonl \
  --out frozen_replay.jsonl
# refusals=153, backend_attempts=0

python verify_report_numbers.py \
  --pred models/stacker_v14.pred.csv \
  --items data/frozen_eval.jsonl
# gate≈153, uniqueP≈150, AUC all≈0.9953, image AUC=1.0000
```

이미지 경로는 `data/frozen_eval_images_v14/` 필요 (이 스냅샷에 포함).

---

## 재현 범위

표는 `REPRODUCIBILITY.md`.

- 0원: v14/v13 캐시·pred·AUC·계약 테스트
- 유료: 기준선·M2·judge
- 데이터 별도: holdout v6 이미지, 일부 judge JSONL
- 미측정 재실행: `eval/experiments/` (공개 VLM, 574 확장, 장애내성 판정, seed/temp)

---

## 구조

```text
present/
  csatgate/
  models/
  data/
  eval/ train/
  .factchat_cache/
  examples/ tests/
  verify_report_numbers.py
  REPRODUCIBILITY.md
```

---

## 데이터

평가·학습 JSONL과 기출 크롭은 연구·수업 재현용.  
원 데이터/문항 이용 조건은 각 제공자 따름. API 키는 커밋하지 말 것 (`.env.example`만).

---

## 제출본과의 관계

`scripts/make_submission.py` 제출 zip과 같은 런타임 계약.  
이쪽은 보고서 재현용으로 eval/train/캐시·pred를 더 넣음.
