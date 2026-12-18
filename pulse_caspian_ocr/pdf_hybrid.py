"""Vision-verified Apache-2.0 born-digital PDF extraction via ``pypdfium2``.

Extracts word bounding boxes directly from born-digital PDF pages, verifies
text-layer integrity optically against ``PulseLineDet`` + recognizer spot checks
(rejecting corrupt ``ToUnicode`` CMaps or broken embedded OCR layers), and
automatically runs optical OCR on uncovered visual lines (filled-in form fields,
handwritten annotations, stamps, and embedded figure labels).
"""
from __future__ import annotations

from difflib import SequenceMatcher
import time
import unicodedata
from typing import Any

import cv2
import numpy as np

from .align import deduplicate_words
from .reading_order import order_words, words_to_text


def _is_garbled_char(ch: str) -> bool:
    cp = ord(ch)
    if ch in ("\x02", "\u00ad"):
        return False
    if ch == "\ufffd":
        return True
    if 0xE000 <= cp <= 0xF8FF or 0xF0000 <= cp <= 0xFFFFD:
        return True
    return unicodedata.category(ch) in ("Cc", "Cs", "Co", "Cn")


def _norm_alnum(s: str) -> str:
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", s) if c.isalnum())


def extract_pdf_page_words(
    pdfium_page: Any,
    *,
    dpi: int = 200,
    min_words: int = 6,
    max_raster_cover: float = 0.65,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    """Extract word polygons from a born-digital ``pypdfium2`` page or return ``None``."""
    import pypdfium2.raw as pdfium_c

    t0 = time.perf_counter()
    try:
        if int(pdfium_page.get_rotation() or 0) != 0:
            return None, {"reason": "rotated_page"}
    except Exception:
        return None, {"reason": "rotation_error"}

    page_w, page_h = pdfium_page.get_size()
    page_w, page_h = float(page_w), float(page_h)
    page_area = max(1.0, page_w * page_h)

    try:
        raster_area = 0.0
        for obj in pdfium_page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=4):
            try:
                left, bottom, right, top = obj.get_pos()
            except Exception:
                continue
            ix0 = max(0.0, float(left))
            ix1 = min(page_w, float(right))
            iy0 = max(0.0, float(bottom))
            iy1 = min(page_h, float(top))
            if ix1 > ix0 and iy1 > iy0:
                raster_area += (ix1 - ix0) * (iy1 - iy0)
                if (raster_area / page_area) >= max_raster_cover:
                    return None, {"reason": "raster_page"}
    except Exception:
        pass

    # Detect invisible embedded OCR text layers (PDF Tr=3 / FPDF_TEXTRENDERMODE_INVISIBLE) on scanned PDFs.
    try:
        n_txt_obj = n_invis_obj = 0
        for tobj in pdfium_page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=4):
            n_txt_obj += 1
            raw_obj = getattr(tobj, "raw", tobj)
            try:
                rmode = int(pdfium_c.FPDFTextObj_GetTextRenderMode(raw_obj))
                if rmode == 3:
                    n_invis_obj += 1
            except Exception:
                pass
            if n_txt_obj >= 120:
                break
        if n_txt_obj >= 6 and (n_invis_obj / float(n_txt_obj)) >= 0.25:
            return None, {"reason": "invisible_ocr_layer"}
    except Exception:
        pass

    textpage = None
    try:
        textpage = pdfium_page.get_textpage()
        n_chars = int(textpage.count_chars())
        if n_chars < 15:
            return None, {"reason": "too_few_chars"}
        raw_text = textpage.get_text_range(0, n_chars)
        if not raw_text or len(raw_text) < 15:
            return None, {"reason": "too_few_chars"}

        n_tot = n_garb = n_alnum = 0
        for ch in raw_text:
            if ch.isspace():
                continue
            n_tot += 1
            if _is_garbled_char(ch):
                n_garb += 1
            elif ch.isalnum() or unicodedata.category(ch) in ("Mn", "Mc"):
                n_alnum += 1
        if n_tot < 15:
            return None, {"reason": "too_few_chars"}
        if (n_garb / float(n_tot)) > 0.015:
            return None, {"reason": "garbled_font"}
        if (n_alnum / float(n_tot)) < 0.45:
            return None, {"reason": "low_alnum_ratio"}

        try:
            cb_l, cb_b, _, cb_t = pdfium_page.get_cropbox()
            origin_x, origin_y = float(cb_l), float(cb_b)
            box_h = float(cb_t) - float(cb_b)
            if box_h <= 1.0:
                origin_x, origin_y, box_h = 0.0, 0.0, page_h
        except Exception:
            origin_x, origin_y, box_h = 0.0, 0.0, page_h

        scale = float(dpi) / 72.0
        out_w = page_w * scale
        out_h = page_h * scale

        words: list[dict[str, Any]] = []
        cur_chars: list[str] = []
        cur_x0 = cur_y0 = 1e9
        cur_x1 = cur_y1 = -1e9
        prev_r: float | None = None
        prev_cy: float | None = None
        prev_h: float | None = None

        def _flush() -> None:
            nonlocal cur_chars, cur_x0, cur_y0, cur_x1, cur_y1
            if not cur_chars:
                return
            tok = unicodedata.normalize("NFC", "".join(cur_chars)).strip()
            if tok and cur_x1 > cur_x0 + 0.5 and cur_y1 > cur_y0 + 0.5:
                x0 = max(0.0, min(out_w - 1.0, cur_x0))
                y0 = max(0.0, min(out_h - 1.0, cur_y0))
                x1 = max(x0 + 1.0, min(out_w, cur_x1))
                y1 = max(y0 + 1.0, min(out_h, cur_y1))
                words.append({
                    "text": tok,
                    "polygon": [
                        [round(x0, 2), round(y0, 2)],
                        [round(x1, 2), round(y0, 2)],
                        [round(x1, 2), round(y1, 2)],
                        [round(x0, 2), round(y1, 2)],
                    ],
                    "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    "confidence": 0.99,
                })
            cur_chars = []
            cur_x0 = cur_y0 = 1e9
            cur_x1 = cur_y1 = -1e9

        raw_tp = getattr(textpage, "raw", textpage)
        for idx in range(n_chars):
            # Read exact per-index Unicode codepoint directly from PDFium (eliminates ligature index drift!)
            try:
                cp = int(pdfium_c.FPDFText_GetUnicode(raw_tp, idx))
            except Exception:
                cp = ord(raw_text[idx]) if idx < len(raw_text) else 0
            if cp <= 0:
                continue
            ch = chr(cp)
            if ch in ("\x02", "\u00ad"):
                # PDFium soft-hyphen marker at wrapped line end -> normalize to '-' for clean dehyphenation
                ch = "-"
            elif ch.isspace() or ch in ("\r", "\n"):
                _flush()
                prev_r = prev_cy = prev_h = None
                continue
            elif cp < 32:
                continue
            try:
                left, bottom, right, top = textpage.get_charbox(idx)
            except Exception:
                continue
            px0 = (float(left) - origin_x) * scale
            px1 = (float(right) - origin_x) * scale
            py0 = (box_h - (float(top) - origin_y)) * scale
            py1 = (box_h - (float(bottom) - origin_y)) * scale
            if px1 <= px0 and py1 <= py0:
                continue
            ch_h = max(2.0, py1 - py0)
            ch_cy = 0.5 * (py0 + py1)

            if cur_chars and prev_r is not None and prev_cy is not None and prev_h is not None:
                word_h = max(cur_y1 - cur_y0, ch_h, prev_h, 6.0)
                word_cy = 0.5 * (cur_y0 + cur_y1)
                same_line = (
                    abs(ch_cy - word_cy) <= 0.80 * word_h
                    and py0 <= cur_y1 + 0.35 * word_h
                    and py1 >= cur_y0 - 0.35 * word_h
                )
                # Explicit spaces are already flushed above; only break on large unspaced column/token jumps (>0.46*h)
                if (not same_line) or (px0 - prev_r) > 0.46 * word_h or px0 < (prev_r - 0.85 * word_h):
                    _flush()

            cur_chars.append(ch)
            cur_x0 = min(cur_x0, px0)
            cur_y0 = min(cur_y0, py0)
            cur_x1 = max(cur_x1, px1)
            cur_y1 = max(cur_y1, py1)
            prev_r = px1
            prev_cy = ch_cy
            prev_h = ch_h

        _flush()
    except Exception:
        return None, {"reason": "text_extraction_error"}
    finally:
        if textpage is not None:
            try:
                textpage.close()
            except Exception:
                pass

    if len(words) < min_words:
        return None, {"reason": "too_few_words"}
    if len(words) >= 40:
        n_single = sum(1 for w in words if len(w["text"]) == 1 and w["text"].isalnum())
        if (n_single / float(len(words))) > 0.48:
            return None, {"reason": "fragmented_glyphs"}

    ordered = order_words(words)
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    return ordered, {"reason": "ok", "word_count": len(ordered), "total_ms": elapsed_ms}


def _uncovered_line_subquads(quad: np.ndarray, pdf_boxes: np.ndarray) -> tuple[float, list[int], list[np.ndarray]]:
    """Compute PDF coverage of a visual line AND return uncovered horizontal sub-quads (e.g. filled form values!)."""
    qx0, qy0 = float(quad[:, 0].min()), float(quad[:, 1].min())
    qx1, qy1 = float(quad[:, 0].max()), float(quad[:, 1].max())
    qw = max(1.0, qx1 - qx0)
    qh = max(1.0, qy1 - qy0)
    if len(pdf_boxes) == 0:
        return 0.0, [], [quad]

    ix0 = np.maximum(qx0, pdf_boxes[:, 0])
    iy0 = np.maximum(qy0, pdf_boxes[:, 1])
    ix1 = np.minimum(qx1, pdf_boxes[:, 2])
    iy1 = np.minimum(qy1, pdf_boxes[:, 3])
    iw = np.maximum(0.0, ix1 - ix0)
    ih = np.maximum(0.0, iy1 - iy0)
    # Require meaningful vertical overlap (>= 25% of line height) to count as covering this line
    hit_idx = np.flatnonzero((iw > 0.0) & (ih >= 0.25 * qh))
    if len(hit_idx) == 0:
        return 0.0, [], [quad]

    # Merge covered horizontal intervals along [qx0, qx1]
    intervals = sorted((float(ix0[i]), float(ix1[i])) for i in hit_idx)
    merged: list[list[float]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + 0.35 * qh:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    cov_w = sum(b - a for a, b in merged)
    cov = min(1.0, cov_w / qw)
    if cov < 0.16:
        return cov, [int(i) for i in hit_idx], [quad]

    # Extract uncovered horizontal gaps wide enough to hold filled-in form fields (>= 1.4 * line_h)
    sub_quads: list[np.ndarray] = []
    min_gap = max(14.0, 1.4 * qh)
    cursor = qx0
    for a, b in merged:
        if (a - cursor) >= min_gap:
            gx0, gx1 = cursor, a
            sub_quads.append(np.float32([[gx0, qy0], [gx1, qy0], [gx1, qy1], [gx0, qy1]]))
        cursor = max(cursor, b)
    if (qx1 - cursor) >= min_gap:
        sub_quads.append(np.float32([[cursor, qy0], [qx1, qy0], [qx1, qy1], [cursor, qy1]]))
    return cov, [int(i) for i in hit_idx], sub_quads


def read_pdf_page_hybrid(
    pdfium_page: Any,
    runtime: Any,
    *,
    dpi: int = 200,
) -> dict[str, Any]:
    """Vision-verified PDF-Hybrid extraction combining vector text + missing optical lines/fields."""
    t0 = time.perf_counter()
    scale = float(dpi) / 72.0
    vec_words, _ = extract_pdf_page_words(pdfium_page, dpi=dpi)

    pil_im = pdfium_page.render(scale=scale).to_pil().convert("RGB")
    bgr = cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    if vec_words is None:
        words, text, _ = runtime.read_page(bgr)
        return {
            "width": int(w),
            "height": int(h),
            "source": "optical_ocr",
            "ms": round(1000.0 * (time.perf_counter() - t0), 1),
            "text": text,
            "words": words,
        }

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    vis_quads = runtime.detect_gray(gray, single_scale=1024)
    if not vis_quads:
        return {
            "width": int(w),
            "height": int(h),
            "source": "pdf_text",
            "ms": round(1000.0 * (time.perf_counter() - t0), 1),
            "text": words_to_text(vec_words, dehyphenate=True),
            "words": vec_words,
        }

    pdf_boxes = np.asarray([wd["bbox"] for wd in vec_words], dtype=np.float32)
    covered_pairs: list[tuple[np.ndarray, list[int]]] = []
    uncovered_quads: list[np.ndarray] = []
    fully_uncovered_lines = 0

    for q in vis_quads:
        cov, hits, sub_qs = _uncovered_line_subquads(q, pdf_boxes)
        if cov < 0.16:
            fully_uncovered_lines += 1
        if sub_qs:
            uncovered_quads.extend(sub_qs)
        if cov >= 0.45 and len(hits) >= 2:
            covered_pairs.append((q, hits))

    # 1. Optical CMap & Embedded-OCR-Layer Verification: spot-check up to 6 covered lines optically.
    if covered_pairs:
        covered_pairs.sort(key=lambda item: float(item[0][:, 1].min()))
        step = max(1, len(covered_pairs) // 6)
        probes = covered_pairs[::step][:6]
        sims: list[float] = []
        for q, hits in probes:
            opt_ws, _ = runtime.recognize_quads(gray, [q])
            if not opt_ws:
                continue
            pdf_s = _norm_alnum("".join(vec_words[i]["text"] for i in sorted(hits, key=lambda idx: vec_words[idx]["bbox"][0])))
            opt_s = _norm_alnum("".join(wd["text"] for wd in sorted(opt_ws, key=lambda wd: wd["bbox"][0])))
            if len(pdf_s) >= 6 and len(opt_s) >= 6:
                sims.append(SequenceMatcher(None, pdf_s, opt_s).ratio())
        if len(sims) >= 2 and float(np.median(sims)) < 0.78:
            words, text, _ = runtime.read_page(bgr)
            return {
                "width": int(w),
                "height": int(h),
                "source": "optical_ocr",
                "ms": round(1000.0 * (time.perf_counter() - t0), 1),
                "text": text,
                "words": words,
            }

    # 2. Fill in uncovered visual lines & uncovered form-field sub-spans (handles `"Label: [Filled Value]"`!)
    source = "pdf_text"
    merged_words = list(vec_words)
    if uncovered_quads:
        if fully_uncovered_lines > max(14, int(0.65 * len(vis_quads))):
            words, text, _ = runtime.read_page(bgr)
            return {
                "width": int(w),
                "height": int(h),
                "source": "optical_ocr",
                "ms": round(1000.0 * (time.perf_counter() - t0), 1),
                "text": text,
                "words": words,
            }
        # Only run OCR on uncovered sub-quads that actually contain visible ink contrast
        ink_quads = []
        for sq in uncovered_quads:
            x0, y0 = max(0, int(sq[:, 0].min())), max(0, int(sq[:, 1].min()))
            x1, y1 = min(w, int(sq[:, 0].max())), min(h, int(sq[:, 1].max()))
            if x1 - x0 >= 10 and y1 - y0 >= 6 and float(np.std(gray[y0:y1, x0:x1])) >= 10.0:
                ink_quads.append(sq)
        if ink_quads:
            extra_words, _ = runtime.recognize_quads(gray, ink_quads)
            if extra_words:
                clean_extra = []
                mostly_digital = (fully_uncovered_lines <= max(2, int(0.12 * len(vis_quads))))
                for ew in extra_words:
                    et = str(ew.get("text") or "").strip()
                    eb = ew["bbox"]
                    if mostly_digital and (len(et) <= 1 or float(ew.get("confidence", 0.0)) < 0.65):
                        continue
                    ea = max(1.0, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                    ix0 = np.maximum(eb[0], pdf_boxes[:, 0])
                    iy0 = np.maximum(eb[1], pdf_boxes[:, 1])
                    ix1 = np.minimum(eb[2], pdf_boxes[:, 2])
                    iy1 = np.minimum(eb[3], pdf_boxes[:, 3])
                    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
                    if float(inter.max()) / ea < 0.30:
                        clean_extra.append(ew)
                if clean_extra:
                    merged_words.extend(clean_extra)
                    source = "pdf_hybrid"

    ordered = order_words(deduplicate_words(merged_words, iou_thresh=0.78))
    return {
        "width": int(w),
        "height": int(h),
        "source": source,
        "ms": round(1000.0 * (time.perf_counter() - t0), 1),
        "text": words_to_text(ordered, dehyphenate=True),
        "words": ordered,
    }
