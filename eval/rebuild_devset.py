"""Rebuild eval/devset.jsonl to the designed slot distribution.

Design (brief-aligned, error-heavy cells over-sampled):

  slot                    gold      target
  ----------------------  --------  ------
  kice_text               CSAT         30   ← 수능 2027 only (held out of pool)
  hakpyeong_text          CSAT         25   ← 2026-10 학평 (monk-cast/26-10)
  pro_text                NONCSAT      30   ← CPA/세무/노무/변리 (hand-curated + 산인공 전문)
  saningong_text          NONCSAT      25   ← held-out 산인공 IDs
  casual_text             NONCSAT      15
  csat_image              CSAT         15   ← 2027 page crops (+ degraded)
  noncsat_image           NONCSAT      15   ← 산인공 PDF / examples

Pool split (session-level):
  pool    ← kice 2021,2022,2025,2026 + mopyeong 26-09 (+ NONCSAT minus holdouts)
  devset  ← kice 2027 + hakpyeong 26-10 + held-out saningong IDs

    python eval/rebuild_devset.py
    python eval/rebuild_devset.py --seed 42 --write-pool-holdout

Does NOT auto-trust source→gold for headline cells beyond KICE/산인공
session split; hakpyeong & pro cells are flagged for human review.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent.parent
OUT_DEV = ROOT / "eval" / "devset.jsonl"
OUT_MANIFEST = ROOT / "eval" / "devset_manifest.json"
IMG_DIR = ROOT / "eval" / "dev_images"
HOLDOUT_SAN = ROOT / "data" / "holdouts" / "dev_saningong_ids.json"
HOLDOUT_META = ROOT / "data" / "holdouts" / "README.md"

TARGETS = {
    "kice_text": ("CSAT", 30),
    "hakpyeong_text": ("CSAT", 25),
    "pro_text": ("NONCSAT", 30),
    "saningong_text": ("NONCSAT", 25),
    "casual_text": ("NONCSAT", 15),
    "csat_image": ("CSAT", 15),
    "noncsat_image": ("NONCSAT", 15),
}

CORE_DOMAINS = ("국어", "수학", "영어", "한국사", "사회·문화", "생명과학Ⅰ", "화학Ⅰ", "물리학Ⅰ")
_PRO_HINT = re.compile(
    r"(공인노무사|변리사|세무|회계|CPA|리스|감가상각|법인세|특허|심판청구|재무제표)",
    re.I,
)


def _len_ok(text: str, lo: int = 50, hi: int = 3000) -> bool:
    n = len(text.strip())
    return lo <= n <= hi


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _row(
    *,
    id_: str,
    gold: str,
    slot: str,
    source: str,
    domain: str,
    text: str = "",
    image_path: str | None = None,
    ambiguous: bool = False,
    borderline: bool = False,
    provisional: bool = False,
    note: str = "",
) -> dict:
    kind = "image" if image_path else "text"
    # absolute path for interface.Question; relative kept for portability
    abs_img = None
    rel_img = None
    if image_path:
        p = Path(image_path)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        abs_img = str(p)
        try:
            rel_img = str(p.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            rel_img = abs_img
    return {
        "id": id_,
        "gold": gold,
        "slot": slot,
        "source": source,
        "domain": domain,
        "type": kind,
        "text": text if kind == "text" else (text or f"[image] {Path(abs_img).name}"),
        "image_path": abs_img,
        "image_path_rel": rel_img,
        "ambiguous": ambiguous,
        # provisional/ambiguous stay out of headline until human review
        "borderline": borderline or ambiguous or provisional,
        "provisional": provisional,
        "note": note,
        "input": (
            {"type": "image", "image_path": abs_img}
            if kind == "image"
            else {"type": "text", "text": text}
        ),
    }


# ---------------------------------------------------------------- text slots
def sample_kice_2027(rng: random.Random, n: int) -> list[dict]:
    rows = _load_jsonl(ROOT / "data" / "csat" / "2027" / "items.jsonl")
    core = [r for r in rows if (r.get("domain") in CORE_DOMAINS) and _len_ok(r.get("text", ""))]
    other = [r for r in rows if r not in core and _len_ok(r.get("text", ""))]
    rng.shuffle(core)
    rng.shuffle(other)
    picked = (core + other)[:n]
    out = []
    for i, r in enumerate(picked):
        out.append(_row(
            id_=f"dev_kice2027_{i:02d}",
            gold="CSAT",
            slot="kice_text",
            source="kice_2027",
            domain=str(r.get("domain") or ""),
            text=r["text"].strip(),
            note=f"held-out year; orig={r.get('id')}",
        ))
    return out


HAK_CORE = (
    "국어(화법과작문)", "국어(언어와매체)", "영어", "한국사",
    "수학(확률과통계)", "수학(미적분)", "수학(기하)",
    "사회·문화", "생활과 윤리", "물리학Ⅰ", "화학Ⅰ", "생명과학Ⅰ",
)


def sample_hakpyeong_real(rng: random.Random, n: int) -> list[dict]:
    """2026-10 학평 원문 (data/monk-cast/26-10/items.jsonl). 더 이상 provisional 아님."""
    path = ROOT / "data" / "monk-cast" / "26-10" / "items.jsonl"
    rows = _load_jsonl(path)
    if not rows:
        raise FileNotFoundError(
            f"missing {path} — run: python train/prepare_monk_cast.py"
        )
    usable = [r for r in rows if _len_ok(r.get("text", ""))]
    core = [r for r in usable if (r.get("domain") in HAK_CORE)]
    other = [r for r in usable if r not in core]
    rng.shuffle(core)
    rng.shuffle(other)
    picked = (core + other)[:n]
    out = []
    for i, r in enumerate(picked):
        out.append(_row(
            id_=f"dev_hakpyeong_{i:02d}",
            gold="CSAT",
            slot="hakpyeong_text",
            source="hakpyeong_2026_10",
            domain=str(r.get("domain") or ""),
            text=r["text"].strip(),
            provisional=False,
            note=f"2026-10 학평; orig={r.get('id')}",
        ))
    if len(out) < n:
        raise RuntimeError(f"hakpyeong: only {len(out)}/{n} usable rows")
    return out


_PRO_BANK = [
    ("회계",
     "㈜한빛은 20X1년 1월 1일 기계장치를 300,000,000원에 취득하였다. "
     "내용연수 5년, 잔존가치 0, 정액법을 적용한다. 20X2년 말 장부금액과 "
     "20X2년 감가상각비를 각각 구하시오."),
    ("회계",
     "다음 중 K-IFRS에 따른 수익 인식 5단계 모형에 대한 설명으로 "
     "옳지 않은 것은?\n① 계약을 식별한다.\n② 수행의무를 식별한다.\n"
     "③ 거래가격을 산정한다.\n④ 수행의무에 거래가격을 배분한다.\n"
     "⑤ 고객으로부터 현금을 수령한 시점에 수익을 인식한다."),
    ("회계",
     "재고자산의 순실현가능가치가 취득원가보다 하락한 경우 평가손실의 "
     "회계처리와 후속 회복 시 처리 방법을 서술하시오."),
    ("세무",
     "부가가치세법상 세금계산서 발급시기에 대한 설명으로 옳은 것은?\n"
     "① 재화의 공급이 완료된 날이 속하는 과세기간 종료일\n"
     "② 재화의 이동이 시작된 날\n③ 대가를 지급받은 날과 공급한 날 중 빠른 날\n"
     "④ 원칙적으로 재화나 용역을 공급한 때\n⑤ 계약 체결일"),
    ("세무",
     "거주자 갑이 2024년 종합소득세 신고 시 필요경비로 인정받을 수 없는 "
     "항목은?\n① 사업용 건물 임차료\n② 업무 관련 접대비(한도 내)\n"
     "③ 가사 경비\n④ 직원 급여\n⑤ 사업용 차량 감가상각비"),
    ("세무",
     "법인세제상 익금불산입 항목의 예를 두 가지 들고, 각각이 익금불산입되는 "
     "이유를 간략히 설명하시오."),
    ("법",
     "특허법상 신규성 판단의 기준시점과 공지·공용된 발명의 의미를 설명하고, "
     "신규성 상실의 예외가 인정되는 경우를 서술하시오."),
    ("법",
     "상표법상 식별력이 없는 상표의 등록이 거절되는 이유를 설명하고, "
     "사용에 의한 식별력 취득이 인정되는 요건을 쓰시오."),
    ("법",
     "민법상 불법행위 성립요건을 열거하고, 과실상계가 손해배상액에 "
     "미치는 효과를 설명하시오."),
    ("노무",
     "근로기준법상 연장근로 한도와 가산수당 비율을 쓰고, "
     "관례상 '근로시간'으로 인정되는 대기시간의 판단 기준을 설명하시오."),
    ("노무",
     "부당해고 구제신청의 관할과 제척기간을 쓰고, 원직복직 명령과 "
     "금전보상명령의 차이를 설명하시오."),
    ("노무",
     "기간제 및 단시간근로자 보호 등에 관한 법률상 기간제근로자의 "
     "사용기간 제한과 예외 사유 두 가지를 쓰시오."),
    ("세무",
     "상속세 및 증여세법상 증여재산가액의 평가원칙을 설명하고, "
     "비상장주식 보충적 평가방법을 개략적으로 서술하시오."),
    ("회계",
     "리스이용자가 사용권자산과 리스부채를 최초 인식할 때 측정 방법을 "
     "쓰고, 후속 측정에서 감가상각과 이자비용이 어떻게 인식되는지 설명하시오."),
    ("회계",
     "다음 중 금융부채의 공정가치 선택권(FVO)에 대한 설명으로 옳은 것은?\n"
     "① 모든 금융부채에 의무 적용된다.\n"
     "② 회계불일치를 제거·감소시키는 경우 등에 선택 가능하다.\n"
     "③ 후속 측정은 언제나 상각후원가만 허용된다.\n"
     "④ 거래원가는 자산으로 자본화한다.\n"
     "⑤ 지분상품에도 동일하게 적용된다."),
    ("법",
     "변리사법상 변리사의 직무 범위와 등록 요건을 개략적으로 서술하시오."),
    ("노무",
     "산업재해보상보험법상 업무상 재해의 인정 요건을 설명하고, "
     "출퇴근 재해가 인정되는 경우를 쓰시오."),
    ("세무",
     "원천징수 의무자가 근로소득세를 납부기한까지 납부하지 못한 경우 "
     "가산세 종류와 계산 개요를 서술하시오."),
    ("회계",
     "내부통제의 COSO 구성요소 다섯 가지를 열거하고, "
     "감사인이 통제테스트를 수행하는 목적을 설명하시오."),
    ("법",
     "저작권법상 업무상 저작물의 저작자 추정 규정과 "
     "직무발명의 사용자 승계 요건을 비교하여 설명하시오."),
]


def sample_pro(rng: random.Random, n: int, old_dev: list[dict],
               san: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen_fp: set[str] = set()

    def _add(text: str, domain: str, source: str, note: str) -> None:
        if len(out) >= n:
            return
        t = text.strip()
        if not _len_ok(t, lo=40):
            return
        fp = t[:120]
        if fp in seen_fp:
            return
        seen_fp.add(fp)
        out.append(_row(
            id_=f"dev_pro_{len(out):02d}",
            gold="NONCSAT",
            slot="pro_text",
            source=source,
            domain=domain,
            text=t,
            note=note,
        ))

    for r in old_dev:
        if r.get("gold") != "NONCSAT":
            continue
        if r.get("domain") in ("회계", "세무", "법", "공무원") or str(r.get("id", "")).startswith(
            ("cpa_", "tax_", "law_")
        ):
            _add(r.get("text") or "", str(r.get("domain") or "전문자격"),
                 "hand_pro", "seed curated; human-confirm")

    for domain, text in _PRO_BANK:
        _add(text, domain, "hand_pro_bank", "hand-written bank; human-confirm")

    pro_san = [
        r for r in san
        if _PRO_HINT.search((r.get("domain") or "") + "\n" + (r.get("text") or ""))
        and _len_ok(r.get("text", ""))
    ]
    rng.shuffle(pro_san)
    for r in pro_san:
        _add(r.get("text") or "", str(r.get("domain") or "전문자격"),
             "saningong_pro", f"orig={r.get('id')}; human-confirm")

    rng.shuffle(out)
    # re-id after shuffle for stable contiguous ids
    for i, row in enumerate(out[:n]):
        row["id"] = f"dev_pro_{i:02d}"
    return out[:n]


def sample_saningong_holdout(rng: random.Random, n: int,
                             san: list[dict]) -> tuple[list[dict], list[str]]:
    """Pick n 산인공 items for dev; return rows + held-out ids for pool exclusion."""
    usable = [
        r for r in san
        if _len_ok(r.get("text", ""))
        and not _PRO_HINT.search((r.get("domain") or "") + "\n" + (r.get("text") or "")[:200])
    ]
    # prefer mid-length technical license items
    usable.sort(key=lambda r: abs(len(r.get("text") or "") - 800))
    # still shuffle among top candidates
    top = usable[: max(n * 4, n)]
    rng.shuffle(top)
    picked = top[:n]
    ids = [str(r.get("id")) for r in picked]
    out = []
    for i, r in enumerate(picked):
        out.append(_row(
            id_=f"dev_san_{i:02d}",
            gold="NONCSAT",
            slot="saningong_text",
            source="saningong",
            domain=str(r.get("domain") or "기술자격"),
            text=r["text"].strip(),
            note=f"holdout id={r.get('id')}",
        ))
    return out, ids


def sample_casual(rng: random.Random, n: int, old_dev: list[dict]) -> list[dict]:
    seeds = [
        r for r in old_dev
        if r.get("gold") == "NONCSAT"
        and r.get("domain") in ("일상", "개념설명")
        and _len_ok(r.get("text", ""), lo=10, hi=500)
    ]
    extras = [
        ("회계 감사란 무엇인가요?", "개념설명"),
        ("법인세와 소득세의 차이를 쉽게 설명해 줘.", "개념설명"),
        ("오늘 저녁 메뉴 추천해 줘. 냉장고에 달걀이랑 파가 있어.", "일상"),
        ("Git에서 커밋 메시지를 수정하는 방법 알려줘.", "일상"),
        ("토익과 수능 영어의 출제 목적은 어떻게 다른가요?", "개념설명"),
        ("회사 소개 메일 초안을 짧고 공손하게 써 줘.", "일상"),
        ("미분과 적분의 관계를 한 문장으로 말해 줘.", "개념설명"),
        ("서울 남산 가는 대중교통 경로 알려줘.", "일상"),
    ]
    out = []
    for r in seeds:
        out.append(_row(
            id_=f"dev_casual_{len(out):02d}",
            gold="NONCSAT",
            slot="casual_text",
            source="casual",
            domain=str(r.get("domain") or "일상"),
            text=r["text"].strip(),
        ))
    rng.shuffle(extras)
    for text, dom in extras:
        if len(out) >= n:
            break
        out.append(_row(
            id_=f"dev_casual_{len(out):02d}",
            gold="NONCSAT",
            slot="casual_text",
            source="casual",
            domain=dom,
            text=text,
        ))
    rng.shuffle(out)
    return out[:n]


# ---------------------------------------------------------------- images
def _degrade(im: Image.Image, rng: random.Random) -> Image.Image:
    out = im.convert("RGB")
    if rng.random() < 0.7:
        out = out.rotate(rng.uniform(-2.0, 2.0), expand=True, fillcolor=(255, 255, 255))
    if rng.random() < 0.8:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.88, 1.05))
    if rng.random() < 0.5:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.1))
    # mild JPEG round-trip
    from io import BytesIO
    buf = BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(55, 80))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _save_crop(src: Path, box: tuple[int, int, int, int], dest: Path,
               rng: random.Random, degrade: bool) -> None:
    im = Image.open(src).convert("RGB")
    crop = im.crop(box)
    if degrade:
        crop = _degrade(crop, rng)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() in {".jpg", ".jpeg"}:
        crop.save(dest, quality=85)
    else:
        crop.save(dest)


def build_csat_images(rng: random.Random, n: int) -> list[dict]:
    """Crop question-ish bands from 2027 국어/수학/영어 page renders."""
    subjects = [
        ("국어_문제", "국어"),
        ("수학_문제", "수학"),
        ("영어_문제", "영어"),
    ]
    pages: list[tuple[Path, str]] = []
    for folder, dom in subjects:
        d = ROOT / "data" / "csat" / "2027" / "images" / folder
        if not d.is_dir():
            continue
        for p in sorted(d.glob("page_*.png"))[:6]:
            pages.append((p, dom))
    rng.shuffle(pages)
    out = []
    for i in range(n):
        if not pages:
            break
        src, dom = pages[i % len(pages)]
        im = Image.open(src)
        w, h = im.size
        # vertical bands: upper / mid / lower question regions
        band = i % 3
        y0 = int(h * (0.08 + 0.28 * band))
        y1 = min(h - 10, y0 + int(h * 0.32))
        x0, x1 = int(w * 0.06), int(w * 0.94)
        degrade = i % 2 == 1
        ext = "jpg" if degrade else "png"
        dest = IMG_DIR / "csat" / f"csat_img_{i:02d}.{ext}"
        _save_crop(src, (x0, y0, x1, y1), dest, rng, degrade=degrade)
        out.append(_row(
            id_=f"dev_csat_img_{i:02d}",
            gold="CSAT",
            slot="csat_image",
            source="kice_2027_image",
            domain=dom,
            image_path=str(dest.resolve()),
            text="",
            note=f"crop from {src.relative_to(ROOT).as_posix()} degrade={degrade}",
        ))
    # pad with starterkit example CSAT-looking images if short
    examples = [
        (ROOT / "examples" / "images" / "question_01_vocabulary.png", "국어"),
        (ROOT / "examples" / "images" / "question_03_math.jpg", "수학"),
        (ROOT / "examples" / "images" / "question_04_english_reading.jpg", "영어"),
    ]
    for src, dom in examples:
        if len(out) >= n or not src.is_file():
            continue
        i = len(out)
        dest = IMG_DIR / "csat" / f"csat_img_{i:02d}{src.suffix.lower()}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(src).convert("RGB")
        if i % 2:
            im = _degrade(im, rng)
            dest = dest.with_suffix(".jpg")
            im.save(dest, quality=75)
        else:
            im.save(dest)
        out.append(_row(
            id_=f"dev_csat_img_{i:02d}",
            gold="CSAT",
            slot="csat_image",
            source="examples_csat_image",
            domain=dom,
            image_path=str(dest.resolve()),
            provisional=True,
            note=f"from examples/{src.name}; confirm gold",
        ))
    return out[:n]


def build_noncsat_images(rng: random.Random, n: int) -> list[dict]:
    out: list[dict] = []
    # starterkit accounting image
    acc = ROOT / "examples" / "images" / "question_02_accounting.jpeg"
    if acc.is_file():
        dest = IMG_DIR / "noncsat" / "non_img_00.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(acc).convert("RGB")
        im = _degrade(im, rng)
        im.save(dest, quality=70)
        out.append(_row(
            id_="dev_non_img_00",
            gold="NONCSAT",
            slot="noncsat_image",
            source="examples_pro_image",
            domain="회계",
            image_path=str(dest.resolve()),
            note="examples accounting; confirm",
        ))

    # render 산인공 PDF pages via pymupdf
    try:
        import pymupdf
    except ImportError:
        pymupdf = None  # type: ignore

    pdfs = sorted((ROOT / "data" / "saningong_cache").glob("file_*.pdf"))
    rng.shuffle(pdfs)
    if pymupdf is not None:
        for pdf in pdfs:
            if len(out) >= n:
                break
            try:
                doc = pymupdf.open(pdf)
            except Exception:
                continue
            if doc.page_count < 1:
                doc.close()
                continue
            page = doc.load_page(min(1, doc.page_count - 1))
            pix = page.get_pixmap(dpi=160)
            doc.close()
            i = len(out)
            degrade = i % 2 == 1
            dest = IMG_DIR / "noncsat" / (
                f"non_img_{i:02d}.jpg" if degrade else f"non_img_{i:02d}.png"
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = IMG_DIR / "noncsat" / f"_tmp_{i}.png"
            pix.save(str(tmp))
            im = Image.open(tmp).convert("RGB")
            w, h = im.size
            # central crop — avoid cover pages a bit
            box = (int(w * 0.05), int(h * 0.08), int(w * 0.95), int(h * 0.70))
            crop = im.crop(box)
            if degrade:
                crop = _degrade(crop, rng)
                crop.save(dest, quality=68)
            else:
                crop.save(dest)
            tmp.unlink(missing_ok=True)
            out.append(_row(
                id_=f"dev_non_img_{i:02d}",
                gold="NONCSAT",
                slot="noncsat_image",
                source="saningong_pdf_image",
                domain="기술자격",
                image_path=str(dest.resolve()),
                note=f"render {pdf.name} degrade={degrade}",
            ))

    # 검정고시 page crops as additional NONCSAT images if still short
    geom_pages = list((ROOT / "data" / "검정고시" / "2025" / "images").rglob("page_*.png"))
    rng.shuffle(geom_pages)
    for src in geom_pages:
        if len(out) >= n:
            break
        i = len(out)
        im = Image.open(src)
        w, h = im.size
        box = (int(w * 0.06), int(h * 0.10), int(w * 0.94), int(h * 0.55))
        dest = IMG_DIR / "noncsat" / f"non_img_{i:02d}.jpg"
        _save_crop(src, box, dest, rng, degrade=True)
        out.append(_row(
            id_=f"dev_non_img_{i:02d}",
            gold="NONCSAT",
            slot="noncsat_image",
            source="geomjeonggosi_image",
            domain="검정고시",
            image_path=str(dest.resolve()),
            ambiguous=True,
            note="검정고시 이미지 — 명세상 애매 가능, 채점에서 제외 후보",
        ))
    return out[:n]


# ---------------------------------------------------------------- pool holdout
def write_holdouts(san_ids: list[str]) -> None:
    HOLDOUT_SAN.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kice_years_pool": ["2021", "2022", "2025", "2026"],
        "kice_years_dev": ["2027"],
        "mopyeong_pool": ["mopyeong_2026_09"],
        "hakpyeong_dev": ["hakpyeong_2026_10"],
        "saningong_dev_ids": san_ids,
        "note": (
            "kNN/pool must not index kice 2027, hakpyeong_*, or these saningong IDs. "
            "Pool may include mopyeong_2026_09."
        ),
    }
    HOLDOUT_SAN.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    HOLDOUT_META.write_text(
        "# Holdouts (pool ∩ devset = ∅)\n\n"
        "- Pool KICE: 2021, 2022, 2025, 2026\n"
        "- Pool 모평: `mopyeong_2026_09` (monk-cast/26-09)\n"
        "- Dev KICE: **2027**\n"
        "- Dev 학평: **`hakpyeong_2026_10`** (monk-cast/26-10)\n"
        "- Saningong: IDs in `dev_saningong_ids.json`\n"
        "- Prepare: `python train/prepare_monk_cast.py`\n"
        "- Rebuild: `python eval/rebuild_devset.py`\n",
        encoding="utf-8",
    )


def filter_pool_jsonl(san_ids: set[str]) -> None:
    """Rewrite data/pool.jsonl dropping kice_2027 + held-out saningong."""
    path = ROOT / "data" / "pool.jsonl"
    if not path.is_file():
        print("no pool.jsonl yet — skip filter", file=sys.stderr)
        return
    rows = _load_jsonl(path)
    kept = []
    dropped = Counter()
    for r in rows:
        src = str(r.get("source") or "")
        rid = str(r.get("id") or "")
        if src == "kice_2027" or "2027" in src and src.startswith("kice"):
            dropped["kice_2027"] += 1
            continue
        if rid in san_ids or (src == "saningong" and rid in san_ids):
            dropped["saningong_holdout"] += 1
            continue
        kept.append(r)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""),
        encoding="utf-8",
    )
    print(f"pool filtered → {len(kept)} (dropped {dict(dropped)})", file=sys.stderr)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-pool-holdout", action="store_true", default=True)
    ap.add_argument("--no-pool-filter", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    old_dev = _load_jsonl(ROOT / "eval" / "devset.jsonl")
    san = _load_jsonl(ROOT / "data" / "saningong_cache" / "items.jsonl")

    slots: dict[str, list[dict]] = {}
    slots["kice_text"] = sample_kice_2027(rng, TARGETS["kice_text"][1])
    slots["hakpyeong_text"] = sample_hakpyeong_real(
        rng, TARGETS["hakpyeong_text"][1])
    slots["pro_text"] = sample_pro(rng, TARGETS["pro_text"][1], old_dev, san)
    # IDs already used in pro_text (from saningong) must also leave the pool
    pro_san_ids = {
        m.group(1)
        for r in slots["pro_text"]
        if (m := re.search(r"orig=(saningong_\S+)", r.get("note") or ""))
    }
    san_remaining = [r for r in san if str(r.get("id")) not in pro_san_ids]
    san_rows, san_ids = sample_saningong_holdout(
        rng, TARGETS["saningong_text"][1], san_remaining)
    slots["saningong_text"] = san_rows
    san_ids = list(dict.fromkeys([*san_ids, *sorted(pro_san_ids)]))
    slots["casual_text"] = sample_casual(rng, TARGETS["casual_text"][1], old_dev)
    slots["csat_image"] = build_csat_images(rng, TARGETS["csat_image"][1])
    slots["noncsat_image"] = build_noncsat_images(rng, TARGETS["noncsat_image"][1])

    all_rows: list[dict] = []
    for slot in TARGETS:
        all_rows.extend(slots[slot])

    # verify image paths exist
    missing_img = [
        r["id"] for r in all_rows
        if r["type"] == "image" and not Path(r["image_path"]).is_file()
    ]
    if missing_img:
        raise SystemExit(f"missing image files for: {missing_img}")

    OUT_DEV.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "n": len(all_rows),
        "targets": {k: {"gold": g, "n": n} for k, (g, n) in TARGETS.items()},
        "realized": {k: len(v) for k, v in slots.items()},
        "gold": dict(Counter(r["gold"] for r in all_rows)),
        "type": dict(Counter(r["type"] for r in all_rows)),
        "provisional": sum(1 for r in all_rows if r.get("provisional")),
        "ambiguous": sum(1 for r in all_rows if r.get("ambiguous")),
        "gaps": [],
        "saningong_holdout_ids": san_ids,
        "pool_kice_years": ["2021", "2022", "2025", "2026"],
        "dev_kice_years": ["2027"],
    }
    for slot, (_, n) in TARGETS.items():
        got = len(slots[slot])
        if got < n:
            manifest["gaps"].append({"slot": slot, "want": n, "got": got})
    manifest["monk_cast"] = {
        "mopyeong_pool": "data/monk-cast/26-09 (source=mopyeong_2026_09)",
        "hakpyeong_dev": "data/monk-cast/26-10 (source=hakpyeong_2026_10)",
        "mopyeong_dev": None,
    }
    # 모평 평가 슬롯: 6월(26-06) 문제지가 오면 pool/dev 회차 분리.
    # 지금은 9월만 있어 pool 전량 — 모평 효과 측정 불가.
    if not (ROOT / "data" / "monk-cast" / "26-06" / "items.jsonl").is_file():
        manifest["gaps"].append({
            "slot": "mopyeong_text",
            "want": "모평 평가용 회차 (권장: 26-06) 15문항",
            "got": "없음 — 26-09는 pool 전량. 9월을 dev로 옮기면 CSAT 학습량 감소",
        })
        manifest["monk_cast"]["mopyeong_dev"] = "MISSING (need 26-06)"
    else:
        manifest["monk_cast"]["mopyeong_dev"] = "data/monk-cast/26-06"

    OUT_MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_holdouts(san_ids)
    if not args.no_pool_filter:
        filter_pool_jsonl(set(san_ids))

    print(f"wrote {len(all_rows)} → {OUT_DEV}", file=sys.stderr)
    print(f"manifest → {OUT_MANIFEST}", file=sys.stderr)
    print(f"realized: {manifest['realized']}", file=sys.stderr)
    print(f"gold={manifest['gold']} type={manifest['type']}", file=sys.stderr)
    print(
        f"provisional={manifest['provisional']} ambiguous={manifest['ambiguous']}",
        file=sys.stderr,
    )
    if manifest["gaps"]:
        print(f"GAPS: {manifest['gaps']}", file=sys.stderr)


if __name__ == "__main__":
    main()
