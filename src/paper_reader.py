"""Module truy cap noi dung that cua bai bao khoa hoc va dich Anh -> Viet giu nguyen thuat ngu.

Nguyen tac bat buoc:
- Chi lay noi dung that tu trang bai bao (arXiv, CVF Open Access, MDPI, HTML meta/abstract) hoac PDF cuc bo.
- KHONG BAO GIO tu tao noi dung dich neu khong truy cap duoc bai bao; tra ve thong bao loi ro rang.
- Giu nguyen ten bai bao, ten tac gia, ten thuat toan va thuat ngu chuyen nganh quan trong khi dich.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Cac thuat ngu chuyen nganh / thuat toan can giu nguyen khi dich sang tieng Viet
PRESERVED_TERMS = [
    "Vision Transformer",
    "Video Swin Transformer",
    "Multi-View Multi-Scale",
    "Multi-View Election",
    "M2DAR",
    "TransDARC",
    "Drive&Act",
    "AI City Challenge",
    "MediaPipe Face Mesh",
    "MediaPipe Pose",
    "MediaPipe",
    "Eye Aspect Ratio",
    "Mouth Aspect Ratio",
    "PERCLOS",
    "EAR",
    "MAR",
    "mOS",
    "Mean Overlap Score",
    "Overlap Score",
    "ResNet50V2",
    "ResNet18",
    "ResNet50",
    "MobileNetV3",
    "InceptionV3",
    "VGG16",
    "AlexNet",
    "PoseC3D",
    "ST-GCN",
    "CTR-GCN",
    "I3D",
    "3D CNN",
    "CNN-LSTM",
    "LSTM",
    "GRU",
    "Transformer",
    "Deep Learning",
    "Computer Vision",
    "Pose Estimation",
    "Eye Tracking",
    "Feature Fusion",
    "Early Fusion",
    "Late Fusion",
    "Multimodal",
    "RGB",
    "NIR",
    "Depth",
    "Skeleton",
    "NTHU-DDD",
    "NITYMED",
    "AUC Distracted Driver",
    "SVM",
    "Random Forest",
]


def find_local_pdf(papers_dir: str | Path, paper_title: str) -> Path | None:
    """Tim file PDF cuc bo trong thu muc papers/ khop voi ten bai bao (neu nguoi dung da tai ve)."""
    pdir = Path(papers_dir)
    if not pdir.is_dir():
        return None
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]{4,}", paper_title)][:5]
    if not words:
        return None
    for pdf in pdir.glob("*.pdf"):
        low = pdf.name.lower()
        matches = sum(1 for w in words if w in low)
        if matches >= 2 or (len(words) == 1 and matches == 1):
            return pdf
    return None


def _clean_html_text(raw: str) -> str:
    txt = re.sub(r"<script.*?</script>", " ", raw, flags=re.S | re.I)
    txt = re.sub(r"<style.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def fetch_paper_real_content(url: str, timeout: int = 12) -> dict[str, Any]:
    """Tai noi dung that (tieu de, tom tat / noi dung cong khai) tu trang chinh thuc cua bai bao."""
    if not url or not url.startswith("http"):
        return {
            "ok": False,
            "error": "Bài báo chưa có đường dẫn URL hợp lệ để truy cập nội dung.",
            "english_text": "",
        }

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "application/pdf" in content_type or url.lower().endswith(".pdf"):
                return {
                    "ok": False,
                    "error": (
                        "Đường dẫn này trỏ trực tiếp tới tệp PDF. Hãy nhấn nút 'Mở PDF' để đọc trực tiếp "
                        "tệp PDF gốc trên trình duyệt hoặc tải PDF vào thư mục papers/."
                    ),
                    "english_text": "",
                }
            raw_html = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        return {
            "ok": False,
            "error": (
                f"Không thể truy cập trực tiếp nội dung từ trang bài báo ({exc}). "
                "Vui lòng kiểm tra kết nối Internet hoặc nhấn 'Mở trang chính thức trên trình duyệt'."
            ),
            "english_text": "",
        }

    # Trich xuat Abstract thuc te tu cac nguon hoc thuat pho bien (arXiv, CVF, MDPI, meta tags)
    extracted_parts: list[str] = []

    # 1. arXiv abstract (<blockquote class="abstract ...">)
    m_arxiv = re.search(r'<blockquote[^>]*class="[^"]*abstract[^"]*"[^>]*>(.*?)</blockquote>', raw_html, flags=re.S | re.I)
    if m_arxiv:
        abs_txt = _clean_html_text(m_arxiv.group(1))
        abs_txt = re.sub(r"^Abstract:\s*", "", abs_txt, flags=re.I)
        if len(abs_txt) > 60:
            extracted_parts.append("Abstract:\n" + abs_txt)

    # 2. CVF Open Access (<div id="abstract">)
    if not extracted_parts:
        m_cvf = re.search(r'<div[^>]*id="abstract"[^>]*>(.*?)</div>', raw_html, flags=re.S | re.I)
        if m_cvf:
            abs_txt = _clean_html_text(m_cvf.group(1))
            if len(abs_txt) > 60:
                extracted_parts.append("Abstract:\n" + abs_txt)

    # 3. MDPI / Meta citation_abstract / og:description
    if not extracted_parts:
        for pat in (
            r'<section[^>]*class="[^"]*html-abstract[^"]*"[^>]*>(.*?)</section>',
            r'<div[^>]*class="[^"]*art-abstract[^"]*"[^>]*>(.*?)</div>',
            r'<meta[^>]*name="citation_abstract"[^>]*content="([^"]+)"',
            r'<meta[^>]*name="description"[^>]*content="([^"]+)"',
        ):
            m = re.search(pat, raw_html, flags=re.S | re.I)
            if m:
                txt = _clean_html_text(m.group(1))
                if len(txt) > 60:
                    extracted_parts.append("Abstract / Nội dung công khai:\n" + txt)
                    break

    if not extracted_parts:
        return {
            "ok": False,
            "error": (
                "Trang nhà xuất bản không cung cấp văn bản công khai (hoặc yêu cầu trình duyệt/paywall). "
                "Hệ thống KHÔNG tự tạo nội dung dịch. Hãy nhấn 'Mở trang chính thức trên trình duyệt' để đọc trực tiếp."
            ),
            "english_text": "",
        }

    return {
        "ok": True,
        "error": "",
        "english_text": "\n\n".join(extracted_parts),
    }


def translate_en_to_vi_preserving_terms(text: str, extra_preserve: list[str] | None = None, timeout: int = 12) -> dict[str, Any]:
    """Dich van ban tieng Anh that sang tieng Viet, giu nguyen thuat ngu chuyen nganh."""
    if not text or not text.strip():
        return {"ok": False, "error": "Không có nội dung tiếng Anh để dịch.", "vietnamese_text": ""}

    # Bao toan ten bai bao, tac gia va thuat ngu chuyen nganh bang placeholder
    terms = list(PRESERVED_TERMS)
    if extra_preserve:
        terms.extend([t for t in extra_preserve if t and len(t.strip()) >= 3])
    # Sap xep tu dai den ngan de tranh thay the chong lan
    terms = sorted(set(terms), key=len, reverse=True)

    placeholders: dict[str, str] = {}
    masked = text
    for idx, term in enumerate(terms):
        token = f"ZXQTERM{idx}QXZ"
        pattern = re.compile(re.escape(term))
        if pattern.search(masked):
            masked = pattern.sub(token, masked)
            placeholders[token] = term

    # Chia doan <= 1500 ky tu de goi API dich an toan
    chunks = [masked[i : i + 1500] for i in range(0, len(masked), 1500)]
    translated_chunks: list[str] = []

    try:
        for ch in chunks:
            q = urllib.parse.quote(ch)
            api_url = (
                f"https://translate.googleapis.com/translate_a/single"
                f"?client=gtx&sl=en&tl=vi&dt=t&q={q}"
            )
            req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            part = "".join(seg[0] for seg in data[0] if seg and seg[0])
            translated_chunks.append(part)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Không thể kết nối dịch vụ dịch tự động ({exc}). Bạn vẫn có thể xem bản tiếng Anh gốc.",
            "vietnamese_text": "",
        }

    vi_text = "".join(translated_chunks)
    for token, orig_term in placeholders.items():
        vi_text = vi_text.replace(token, orig_term)
        vi_text = vi_text.replace(token.lower(), orig_term)

    return {"ok": True, "error": "", "vietnamese_text": vi_text}
