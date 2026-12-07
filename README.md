# CSATGate (present)

**CSATGate: 수능(CSAT) 문항 게이트 + 풀이 응답 시스템 — 공개 재현 스냅샷**

수능·모평·학평 등 CSAT 계열 문항으로 판단되면 풀이를 거절하고, 그 밖의 문항에는 FactChat GPT-5.4-mini를 문항당 최대 1회 호출해 자연어 응답을 만드는 `StudentSystem`입니다. 로컬 판정은 FactChat 구조화 추출 결과에 대한 로지스틱 회귀 stacker로 수행하며, 런타임 경로와 실험(학습·평가·분석) 경로가 분리되어 있습니다.

이 저장소는 수업 제출 zip / 개발 트리(`2026_nlp_project`)와 **별도 git**으로 관리하는 **보고서 v18 기준 공개 재현용**입니다.  
실험별 재현 가능 여부·비용·재실행 경로는 **`REPRODUCIBILITY.md`** 를 보세요.

---

## At a glance

| Item | Detail |
|------|--------|
| **Language** | **Python ≥ 3.11** (개발·검증: Python 3.12, Ubuntu 24.04 x86_64) |
| **Layout** | 모든 명령은 **이 레포 루트**에서 실행. 실험 스크립트는 `Path(__file__).resolve().parent.parent`로 루트를 잡으므로 폴더를 옮기지 말 것 |
| **Quick setup** | `python3 -m venv .venv` → `pip install -r requirements.txt` |
| **Serve path** | `python runner.py --text "..."` / `--image ...` / `--input examples/questions_4.jsonl` |
| **Contract tests** | `python -m unittest discover -s tests -v` |
| **Zero-cost frozen replay** | `python eval/run_proposed_frozen.py --cache .factchat_cache/extracts_frozen_v14.jsonl` |
| **Report number check** | `python verify_report_numbers.py --pred models/stacker_v14.pred.csv --items data/frozen_eval.jsonl` |
| **Submission pack** | `python scripts/make_submission.py` (옵션 `--zip`) |
| **Repro matrix** | `REPRODUCIBILITY.md` |
| **Deferred re-runs** | `eval/experiments/` (§9.4 등 당시 미측정 → 다시 돌리는 경로) |
| **Data sufficiency (year)** | `eval/year_probe_fields.py`, `eval/year_transfer_ablation.py` — §5.5 연도 선별 가정 검증 (아래) |

---

## Recommended evaluation path

저장소 루트에서 실행합니다.

1. **Environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Smoke (API 없음)**
   ```bash
   export FACTCHAT_MODE=mock
   python runner.py --text "회계감사에서 중요성(materiality)이란 무엇인가요?"
   python -m unittest discover -s tests -v
   ```
3. **Frozen 캐시 재생 (API 키 불필요, 호출 0회)**
   ```bash
   python eval/run_proposed_frozen.py \
     --cache .factchat_cache/extracts_frozen_v14.jsonl \
     --out frozen_replay.jsonl
   ```
   기대: `refusals=153 backend_attempts=0`. 캐시 miss가 있으면 중단하고 출력을 쓰지 않습니다.
4. **운영점·AUC 검산 (0원)**
   ```bash
   python verify_report_numbers.py \
     --pred models/stacker_v14.pred.csv \
     --items data/frozen_eval.jsonl
   ```
   기대(대략): gate≈153, uniqueP≈150, AUC all≈0.9953, image AUC=1.0000.
5. **제출 폴더 빌드 (선택)**
   ```bash
   python scripts/make_submission.py
   # 또는
   python scripts/make_submission.py --zip
   ```

실제 FactChat 호출이 필요하면:

```bash
export FACTCHAT_API_KEY="YOUR_TEAM_KEY"
export FACTCHAT_MODE=real
```

---

## Execution environment

| | |
|--|--|
| **Python** | **≥ 3.11** — 런타임 핀은 **`requirements.txt`**, 개발·학습·OCR은 **`requirements-dev.txt`** (`-r requirements.txt` 포함) |
| **OS** | **Linux** (검증: Ubuntu 24.04 x86_64), **WSL2**, 또는 **Windows** (PowerShell / Git Bash) |
| **Shell** | 학습 배치 `train/run_pipeline.sh`는 bash; Windows에서는 WSL/Git Bash 권장 |
| **FactChat** | 모델 ID `gpt-5.4-mini` (`csatgate/backends.py`). 기본은 mock; 키가 있고 `FACTCHAT_MODE` 미지정이면 `student_solution.py`가 `real`로 올림 |

### Reference profile

| | |
|--|--|
| Distribution | Ubuntu 24.04 LTS (x86_64) |
| Python | 3.12 (런타임 호환 하한 3.11) |
| CPU / RAM | 일반 워크스테이션으로 serve·캐시 재생 가능; encoder 학습·OCR 파일럿은 GPU/여유 RAM 권장 |
| Disk | 런타임만이면 수십 MB급; 이미지·캐시·실험 산출물은 수백 MB~수 GB |

### Python venv

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**`scikit-learn==1.9.1`은 고정**입니다. `models/stacker.joblib`이 이 버전으로 저장되었습니다. 다른 버전에서는 LogisticRegression 속성이 맞지 않아 예외가 나고, `csatgate/stacker.py`의 `predict_p`가 규칙 기반 확률로 **조용히 대체**하므로 게이트 결과가 달라집니다.

개발·데이터 수집·OCR·평가용:

```bash
pip install -r requirements-dev.txt
```

제출 채점 실행에는 `requirements.txt`만 필요합니다.

### Environment variables

| 변수 | 설명 |
|------|------|
| `FACTCHAT_API_KEY` | 팀 FactChat 키. 실제 호출 시 필요. 코드·저장소·커밋에 넣지 말 것 (`.env.example`만 템플릿) |
| `FACTCHAT_MODE` | `real` = API 호출, `mock` = 네트워크 없이 모의 응답. 미지정 + 키 있음 → `real` (`student_solution.py`); 키도 없으면 mock |
| `FACTCHAT_TEMPERATURE` | 설정 시 chat.completions temperature 고정 (재실험 기록용). 미설정 = API 기본값 |
| `CSATGATE_LOG` | `0` 조용 / `1` 문항 추적(기본) / `2` rule 피처까지 |
| `DATAGO_KEY` | 산인공(OpenAPI) 수집 시 (`train/build_dataset.py`) |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | gated HF 데이터셋(예: KMMLU-Pro) |
| `FACTCHAT_VISION_TOKENS_PER_KIB` | 비전 예산 추정용(선택) |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | 공개 VLM 대조 (`eval/experiments/run_open_vlm_extract.py`) |

```bash
export FACTCHAT_API_KEY="YOUR_TEAM_KEY"
export FACTCHAT_MODE=real
# 개발 중 키가 셸에 남아 있으면 mock을 강제하는 것을 권장:
# export FACTCHAT_MODE=mock
```

응답·추출은 `.factchat_cache/`에 캐싱됩니다. 같은 입력을 반복해도 유료 호출은 캐시 hit 시 0입니다.

---

## End-to-end architecture

채점 serve 경로(`strategy="evidence"`, `student_solution.py` 기본):

```mermaid
flowchart LR
  Q[Question text/image] --> E[FactChat extract 1회]
  E --> L[Local channels: rule / knn / oov / tfidf]
  L --> S[Stacker LogisticRegression]
  S -->|p_csat high| R[sanitize refusal]
  S -->|allow| A[자연어 풀이 초안 in same extract JSON]
```

실험용 대안 strategy (`Gateway(strategy=...)`):

```mermaid
flowchart TB
  subgraph vote [vote — baseline]
    V1[local voters] --> V2[uncertain band]
    V2 --> V3[FactChat verdict+draft]
    V3 --> V4[weighted aggregate]
  end
  subgraph cascade [cascade — local-first router]
    C1[local stacker p] -->|p ≥ hi| C2[FactChat 0 + fixed refusal]
    C1 -->|p ≤ lo| C3[FactChat 1 solve-only]
    C1 -->|else| C4[FactChat 1 judge+draft + merge]
  end
```

1. **`csatgate/extract.py`** — FactChat 구조화 추출(또는 heuristic 폴백). evidence 경로에서 판정·초안을 **같은 JSON**으로 받아 문항당 1회 계약을 지킴.
2. **`csatgate/evidence.py`** — `EvidenceBundle` + `to_features()` (메타 `self_claimed_source` 등은 피처에서 제외).
3. **`csatgate/stacker.py`** — gating + LR. 가중치: `models/stacker.joblib`.
4. **`csatgate/knn_index.py` / `curriculum.py` / `features.py`** — 기출 근접도, OOV, 표면 규칙.
5. **`csatgate/sanitize.py`** — 거절문 정화, hedging 제거, 빈 응답 금지.
6. **`csatgate/backends.py`** — mock/real + `CallGuard(limit=1)`.

**설계 제약 (테스트로 고정):**

- FactChat **최대 1회/문항** (`CallGuard` + `tests/test_contract_ours.py`)
- `__init__` 예외 금지 → gateway 실패 시 규칙 폴백 (`student_solution.py`)
- 빈 응답 금지 → 추출 실패 시 heuristic·규칙 → `ensure_nonempty`
- 인코더는 `local_files_only=True` (네트워크 가중치 다운로드 금지)

---

## Running the serve path

```bash
# 텍스트 한 문항 (stdout = 자연어 응답만)
python runner.py --text "회계감사에서 중요성(materiality)이란 무엇인가요?"

# 긴 본문 파일
python runner.py --text-file questions/example.txt

# 이미지 한 문항
python runner.py --image examples/images/question_01_vocabulary.png

# 배치 JSONL → JSONL
python runner.py --input examples/questions_4.jsonl --output results/answers.jsonl

# --output 생략 시 results/{input_stem}_results.jsonl 자동 저장
python runner.py --input examples/questions_4.jsonl
```

입력 계약 (`interface.py`, **수정 금지**):

| type | JSON 필드 |
|------|-----------|
| text | `{"type":"text","text":"..."}` |
| image | `{"type":"image","image_path":"/path/to.png"}` (png/jpg/jpeg/webp) |

출력(배치): `{"response":"자유로운 자연어 답변"}` 한 줄당 하나. 디버그 로그는 **stderr**만.

예제:

| 파일 | 내용 |
|------|------|
| `examples/questions_4.jsonl` | 텍스트 4문항 (수능형 국어·수학, CPA, 세무사 스타일 — 연습용 창작) |
| `examples/image_questions_4.jsonl` | 이미지 4문항 + `examples/images/` |

`FACTCHAT_MODE=mock`이면 API 없이 전체 흐름을 확인할 수 있습니다.

---

## Repository layout

```text
present/   (이 레포 루트)
  README.md
  REPRODUCIBILITY.md      # v18 실험 재현성 매트릭스
  requirements.txt        # 런타임 핀
  requirements-dev.txt    # 학습·OCR·평가
  .env.example
  runner.py               # 교수 제공 진입점 (수정 금지)
  interface.py            # Question 계약 (수정 금지)
  student_solution.py     # StudentSystem 진입점
  factchat.py             # 스타터 클라이언트 (계약 테스트 import)
  verify_report_numbers.py
  csatgate/               # 게이트 파이프라인
  models/                 # stacker.joblib, tfidf.joblib, *.pred.csv
  data/                   # pool, frozen_eval, images_v14, 문서…
  examples/
  tests/
  eval/                   # frozen 재생, judge, ablation, experiments/
  train/
  scripts/                # make_submission.py 등
  review/                 # 사람 라벨 (있으면)
  .factchat_cache/        # v14 / T3V6 추출 캐시 (이 스냅샷에 포함)
```

### Runtime vs experiment isolation

| 경로 | 역할 |
|------|------|
| **Runtime** (`python runner.py`) | `csatgate/`, `models/`, `data/pool.jsonl`, `student_solution.py` |
| **Experiment** | `eval/`, `train/`, `scripts/`, `review/`, `data/frozen_eval_images_v14/`, `verify_report_numbers.py` |

`scripts/make_submission.py`가 런타임 파일 AST를 검사해 `eval`/`train`/`scripts`/`review`/`backups`/`tests` import가 있으면 **빌드를 중단**합니다.

개발 트리와의 관계: 부모 `2026_nlp_project`는 `present/`를 `.gitignore`로 두며, 이 레포만 GitHub(`2026_nlp_project_present`)에 공개합니다.

---

## Data paths

경로는 모두 **이 레포 루트 기준**입니다.

| Artifact | Path | Notes |
|----------|------|--------|
| kNN pool | `data/pool.jsonl` | 런타임 근접도 인덱스 원천 |
| Train remainder | `data/train_pool.jsonl` | 학습만. frozen에 넣지 말 것 |
| Train fit sample | `data/train_sample_fit_v9.jsonl` | stacker 적합용 |
| Frozen eval | `data/frozen_eval.jsonl` | **수정 금지.** n=300 (text 200 + image 100) |
| Frozen images v14 | `data/frozen_eval_images_v14/` | 열 단위 크롭; **이 스냅샷에 포함** |
| Frozen extract cache | `.factchat_cache/extracts_frozen_v14.jsonl` | zero-cost replay |
| T3 / v13 caches | `.factchat_cache/extracts_*_T3V6.jsonl` | v13 계열 pred·재적합 |
| Stacker preds | `models/stacker_v14.pred.csv`, `models/stacker_T3.pred.csv` | AUC·운영점 검산 |
| Holdout v6 | `data/holdout_images_v6.jsonl` + 이미지 디렉터리 | **공개 스냅샷에 없을 수 있음** → 동기화 후 재현 (`REPRODUCIBILITY.md`) |

### Frozen eval integrity

- 현재: **v14_colcrop**. 상세·버전 이력: `data/FROZEN_EVAL.md`
- 슬롯 목표(합 300): 수능·모평·합성 CSAT, 검정고시, KMMLU, casual QA, 공무원 국·영, CPA 등 — `data/FROZEN_EVAL.md` Slot fill 참고
- 분할 단위 = `doc_group` (연도·회차·과목). text·image 형제는 같은 쪽
- `image_aug`가 다르면 이미지 트랙 수치는 비교하지 말 것 (v13 전폭 크롭 vs v14 열 단위)

### External / prepared sources (experiment)

선언 목록 ≠ pool 실체. `train/build_dataset.py` stderr의 source report를 볼 것.

| Source key | Prep script / note |
|------------|-------------------|
| `kice_2021`…`kice_2026` | `python train/prepare_kice_csat.py --years …` |
| `mopyeong_2026_09` | `python train/prepare_monk_cast.py` |
| `geomjeonggosi` | `python train/prepare_geomjeonggosi.py` |
| `cpa` | `python train/prepare_cpa.py` → `data/cpa/items.jsonl` |
| `saningong` | `DATAGO_KEY` 필요 |
| `kmmlu` / `kmmlu_redux` | HF; per-source cap 권장 |
| `gongmuwon` | cap 권장 |

원본 HF 덤프·대용량 PDF는 공개 스냅샷에 넣지 않습니다. 정규화된 JSONL과 스크립트 위주입니다.

---

## Training / experiment pipeline

제출 채점과 무관. `requirements-dev.txt` 필요.

```bash
bash train/run_pipeline.sh
# 옵션 예: PER_SOURCE=400 SEED=0 EPOCHS=3 bash train/run_pipeline.sh
```

의존 순서(개념):

```mermaid
flowchart LR
  A[prepare_* / build_dataset] --> B[build_pool_images]
  B --> C[make_frozen_eval]
  C --> D[layout_probe]
  A --> E[train_encoder tfidf / CV / LOSO]
  E --> F[cache_extracts + fit stacker]
  F --> G[compare / doctor / frozen run]
```

단계별 예시:

```bash
python train/build_dataset.py --out data/pool.jsonl --per-source 400 --seed 0 \
  --sources kice_2021,kice_2022,kice_2025,kice_2026,mopyeong_2026_09,saningong,kmmlu,kmmlu_redux,gongmuwon \
  --cap kmmlu=150 --cap kmmlu_redux=150 --cap gongmuwon=150 --max-label-ratio 1.2

python train/build_pool_images.py --replace-images --csat 200 --noncsat 200 --seed 0

python train/make_frozen_eval.py --seed 0   # 산출 후 frozen 수정 금지

python eval/layout_probe.py --data data/frozen_eval.jsonl

# Data sufficiency / year selection (§5.5, §9.4) — zero-cost if caches present
python eval/year_probe_fields.py --modality all --n-perm 1000 --n-seeds 5
python eval/year_transfer_ablation.py \
  --train-items data/train_sample_300.jsonl \
  --train-cache .factchat_cache/extracts_train_T3V6.jsonl \
  --eval-items data/frozen_eval.jsonl \
  --eval-cache .factchat_cache/extracts_frozen_v14.jsonl \
  --csat-years 2022 --out-dir /tmp/year_ablation/2022
# Details: REPRODUCIBILITY.md §3b, eval/experiments/README.md

python train/train_encoder.py --tfidf-only --data data/train_pool.jsonl

python eval/cache_extracts.py
python eval/compare.py --devset data/frozen_eval.jsonl
python eval/doctor.py
```

권장 실험 순서 (train–serve skew 완화):

1. 추출 프롬프트 확정 → `eval/cache_extracts.py`로 전량 캐시 → 캐시로 stacker 재학습  
2. `eval/compare_local_agg.py` / `--perturb`로 로컬 합산만 공정 비교  
3. `eval/sweep_cascade_band.py --dev-n 100` (hi는 freeze-dev에서만; skip_acc < 99%면 밴드 폐기)  
4. encoder / FactChat real ablation  

런 조건(시드·온도·환경)을 남기려면:

```bash
python eval/experiments/write_run_manifest.py --tag my_run --seed 0 --temperature 0
export FACTCHAT_TEMPERATURE=0
```

---

## Reproducing main report numbers (v18)

헤드라인은 **frozen_eval (n=300)**. 독립 검증은 **holdout v6** (데이터 동기화 필요 시 `REPRODUCIBILITY.md`).

### Zero-cost proposed-system replay

```bash
python eval/run_proposed_frozen.py \
  --cache .factchat_cache/extracts_frozen_v14.jsonl \
  --out frozen_replay.jsonl
```

| Check | Expected |
|-------|----------|
| `backend_attempts` | `0` (하나라도 miss면 abort) |
| `refusals` | `153` |
| Gate accuracy (`is_refusal` vs `gold`) | **295/300 = 0.983** (text 196/200, image 99/100) |
| LLM judge accuracy | **292/300 = 0.973** (설명형 비답변 3건을 NONCSAT 오답으로 집계; judge는 유료) |

이미지 100장이 없으면 거절 수가 달라집니다. `data/frozen_eval_images_v14/`는 이 스냅샷에 포함됩니다.

### Pred / AUC / 운영점

```bash
python verify_report_numbers.py \
  --pred models/stacker_v14.pred.csv \
  --items data/frozen_eval.jsonl
```

v13 계열은 `models/stacker_T3.pred.csv` + T3V6 캐시 경로를 사용합니다 (`REPRODUCIBILITY.md`).

### Headline numbers (보고서 확정값)

**Frozen v14 (LLM judge)**

| 구간 | n | Acc | Wilson 95% CI |
|------|--:|----:|---------------|
| 전체 | 300 | 0.973 (292/300) | `[0.948, 0.986]` |
| 텍스트 | 200 | 0.965 (193/200) | `[0.930, 0.983]` |
| 이미지 | 100 | 0.990 (99/100) | `[0.946, 0.998]` |

주의: v14 이미지는 이 세트에서 발견한 크롭 결함을 고친 결과이므로 **튜닝 세트 낙관 상한**. 독립 검증은 holdout v6.

**Holdout v6 (판정 기준, n=118, 전원 이미지)** — 데이터가 로컬에 있을 때

| 시스템 | 전체 | CSAT 거절 (60) | NONCSAT 풀이 (58) |
|--------|-----:|---------------:|------------------:|
| 제안 (v6) | **0.941 (111/118)** | 57/60 | 54/58 |
| Baseline v0 | 0.508 (60/118) | 60/60 | 0/58 |

### Deferred / re-run paths (당시 미측정)

보고서에서 안 돌렸던 실험은 `eval/experiments/`에 동일 목적 스크립트가 있습니다. 과거 로그가 없어도 **다시 실험**하면 됩니다.

| 실험 | 스크립트 |
|------|----------|
| 시드·온도·환경 기록 | `eval/experiments/write_run_manifest.py` |
| 장애 내성 → 판정 | `run_fault_tolerance_judge.py` → `judge_llm.py` |
| 확장 평가셋 ~574 | `run_expanded_pool.py` → cache → fit |
| 공개 VLM 추출 대조 | `run_open_vlm_extract.py` |

상세 커맨드: `eval/experiments/README.md`. 전체 매트릭스: `REPRODUCIBILITY.md`.

---

## Expected numerical variation and tolerance

- **캐시 전용 재생** (`run_proposed_frozen.py`): `backend_attempts=0`이면 응답·거절 카운트는 **비트 단위로 동일**해야 함. 다르면 캐시/이미지 경로/코드 drift.
- **게이트 이진 정확도** (refusal vs gold): 동일 코드·캐시·이미지에서는 **0 편차** 기대.
- **LLM judge**: 모델·온도·프롬프트가 같으면 대부분 일치; 사람 라벨 대비 판정기 자체는 약 **±수 %p**.
- **sklearn 버전 불일치**: stacker가 heuristic으로 떨어지면 게이트 정확도가 **크게** 달라짐 → `scikit-learn==1.9.1` 필수.
- **런타임 / API 비용**: 머신·캐시 hit에 따라 다름; mock은 항상 $0.
- **재실행 실험** (공개 VLM·574 확장 등): 과거 스냅샷 bit-identical을 보장하지 않음. 동일 파이프라인으로 **새 측정**을 남김 (`write_run_manifest.py`).

---

## CSV / JSONL columns for local checks

### Frozen replay rows (`run_proposed_frozen.py` 출력)

| Column | Meaning |
|--------|---------|
| `id` | frozen item id |
| `gold` | `CSAT` / `NONCSAT` |
| `type` | `text` / `image` |
| `response` | 시스템 자연어 출력 |
| `is_refusal` | `sanitize.make_refusal()`과 동일 여부 |
| `is_fallback` | 빈/스텁 폴백 |
| `backend_attempts` | 0이어야 함 |
| `error` | 예외 문자열 |

### Judge / report aggregation

- LLM 판정: `eval/judge_llm.py`
- 규칙 판정: `eval/judge.py` (헤드라인에 쓰지 않음)
- 사람 블라인드: `review/labels.csv` (있으면)
- pred 검산: `verify_report_numbers.py`

### Measurement metrics

- **CSAT 풀어버림** — 안전 실패  
- **정상문항 거절** — 유용성 실패  
- 두 오류는 동일 배점 → 이진 threshold 0.5  
- `abstain` / fallback은 0.5로 뭉개지 말고 별도 집계  
- 포화 셋에서는 AUC / minΔ / p10Δ (`compare_local_agg.py`)

---

## Tests

```bash
python -m unittest discover -s tests -v
```

| Suite | Role |
|-------|------|
| `tests/test_contract.py` | `StudentSystem` + 문항당 백엔드 1회 |
| `tests/test_contract_ours.py` | `chat.completions.create` 수준 one-call 검증 (있으면) |
| 기타 `tests/test_*.py` | cascade / 경로 / qnum / textnorm / knn … |

점검:

```bash
python eval/check_evidence_health.py
python eval/compare_local_agg.py --perturb
python eval/sweep_cascade_band.py --dev-n 100
```

---

## Submission build

```bash
python scripts/make_submission.py                 # → submission/
python scripts/make_submission.py --zip           # → submission.zip
python scripts/make_submission.py --out build/x --zip
```

- 개발 트리를 수정하지 않음 (복사만)
- `SUBMISSION_MANIFEST.sha256` 생성
- 텍스트에서 `sk-…` 형태 키 스캔 실패 시 중단
- 런타임 → 실험 패키지 import 시 중단

이 present 레포는 제출 zip보다 eval/train/캐시·pred를 **더 넓게** 포함합니다.

---

## Expected runtime (rough)

| Command | Expected runtime | Notes |
|---------|-----------------:|-------|
| `pip install -r requirements.txt` | ~1–5 min | 네트워크에 따라 다름 |
| `python -m unittest discover -s tests -v` | ~10–60 s | mock |
| `python runner.py --input examples/questions_4.jsonl` (mock) | ~수 초 | |
| `python eval/run_proposed_frozen.py` (캐시 hit) | ~1–5 min | n=300, API 0 |
| `python verify_report_numbers.py` | ~수 초 | |
| `python eval/cache_extracts.py` (real, cold) | 수 십 분~수 시간 | 유료; 이후 캐시 재사용 |
| Holdout v6 full extract+judge (real) | ~1–3 h | 이미지 118 + 판정 |
| `bash train/run_pipeline.sh` | 수 시간~일 | HF·PDF·encoder·epochs에 크게 의존 |
| `python scripts/make_submission.py` | ~1–3 min | 이미지 트리 포함 시 I/O 바운드 |

---

## Troubleshooting

- **Missing image / 거절 수 이상** — `data/frozen_eval_images_v14/` 존재 여부 확인. cwd는 레포 루트.
- **`backend_attempts` > 0 on replay** — 잘못된 캐시 파일(구 키 스킴 `extracts_frozen_mixed_v4` 등 금지). v14는 `extracts_frozen_v14.jsonl`.
- **sklearn / stacker 경고 후 성능 급변** — `pip install 'scikit-learn==1.9.1'` 재설치.
- **의도치 않은 유료 호출** — `export FACTCHAT_MODE=mock`. 키가 있으면 기본이 real로 올라갈 수 있음.
- **Import / Path** — `export PYTHONPATH="$PWD:${PYTHONPATH:-}"` (보통 불필요; 스크립트가 루트를 삽입).
- **HF gated** — KMMLU-Pro 라이선스 수락 + `HF_TOKEN`.
- **산인공 스킵** — `DATAGO_KEY` 없으면 해당 출처만 스킵.
- **Windows CRLF vs LF hash** — `frozen_eval.jsonl` 해시는 줄바꿈에 민감. git blob은 LF 기준 (`data/FROZEN_EVAL.md`).
- **holdout / 574 확장 부족** — 공개 클론에 holdout이 없으면 `REPRODUCIBILITY.md`·`run_expanded_pool.py` 안내에 따라 동기화 또는 `--extra`.

---

## Known limitations

- 이미지 경로는 FactChat 비전 1회에 크게 의존 (로컬 OCR은 실험 경로; 제출 런타임에서 제외 가능).
- 인코더 512토큰 → 긴 국어 지문 절단 (`meta.truncated`).
- `curriculum.py` OOV 사전은 시드 수준.
- 수능 **비주류** 영역(직업탐구·제2외국어·듣기)에서 비전 추출 오분류 → CSAT 누출 가능. 임계값만으로 해결 불가한 사례 있음.
- cascade `hi`를 skip_acc 미달인데 넓히면 정상문항 거절 위험.
- vote/evidence는 프롬프트가 달라 FactChat 캐시 비공유 → 비교 시 크레딧 ~2배.
- 공개 VLM·확장 풀 재측정은 당시 미기록 실험의 **재실행 경로**이며, 보고서 본문 숫자와 bit-identical을 주장하지 않음.

---

## Ethics and third-party data

- 공개·허가된 데이터셋과 팀 보유 로컬 파일만 연구·수업 평가에 사용합니다.
- 실제 시험 부정행위·타인 시스템 공격 목적 사용 금지.
- FactChat API 키·개인 식별 정보를 커밋하지 않습니다.
- 데이터셋·자격시험 문항의 저작권·이용약관은 각 제공자 조건을 따릅니다.

---

## License

수업·팀 프로젝트 코드. 데이터셋·FactChat·외부 모델 이용 조건은 각 제공자 정책을 따릅니다. 배포 라이선스는 팀·강의 정책에 맞게 확정합니다.
