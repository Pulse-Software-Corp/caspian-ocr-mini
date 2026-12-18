"""CTC greedy decoding, visual-RTL normalization, and frame-span word polygon projection."""
from __future__ import annotations

import collections
import math
import re
import statistics
import unicodedata
from typing import Any

import cv2
import numpy as np

from .confidence import LogisticConfidence

_RE_DETOK_PUNCT = re.compile(r"([A-Za-z0-9\)\"'\u201d\u2019])\s+([.,;:?!])(?=\s|$)")
_ATTACH_PUNCT = frozenset(".,;:?!")
_NARROW_CHARS = frozenset("ilI1.,:;!|'\"`()[]{}/\\tfjr")
_WIDE_CHARS = frozenset("mwMW@%&")


def is_rtl_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x0590 <= cp <= 0x077F) or (0x08A0 <= cp <= 0x08FF) or (0xFB50 <= cp <= 0xFEFF)


def has_rtl(text: str) -> bool:
    return any(is_rtl_char(c) for c in text)


def visual_to_logical_rtl_token(token: str) -> str:
    """Invert visual left-to-right CTC token order back to logical Unicode order for RTL words."""
    if not has_rtl(token):
        return token
    # Keep contiguous ASCII alphanumeric/number runs forward while reversing RTL characters.
    rev = token[::-1]
    return re.sub(r"[0-9A-Za-z]+(?:[.,:/-][0-9A-Za-z]+)*", lambda m: m.group(0)[::-1], rev)


def ctc_greedy_decode(
    token_ids: np.ndarray,
    token_scores: np.ndarray,
    vocab: list[str],
    valid_frames: int,
) -> tuple[str, list[tuple[str, int, int, float]]]:
    """Collapse CTC frame outputs into characters with ``(char, start, end, score)``."""
    length = min(len(token_ids), max(0, int(valid_frames)))
    if length == 0:
        return "", []
    ids = token_ids[:length]
    scores = token_scores[:length]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], length]

    chars: list[str] = []
    events: list[tuple[str, int, int, float]] = []
    vocab_size = len(vocab)
    for s_idx, e_idx in zip(starts, ends):
        cid = int(ids[s_idx])
        if 0 < cid < vocab_size:
            ch = vocab[cid]
            chars.append(ch)
            events.append((ch, int(s_idx), int(e_idx - 1), float(scores[s_idx:e_idx].max())))

    text = unicodedata.normalize("NFC", "".join(chars)).strip()
    text = _RE_DETOK_PUNCT.sub(r"\1\2", text)
    return text, events


def _local_ink_mask(patch: np.ndarray, *, thr_frac: float = 0.22) -> tuple[np.ndarray | None, bool]:
    """Compute a per-word local contrast ink mask (handles both dark-on-light and light-on-dark)."""
    h, w = patch.shape[:2]
    if h < 6 or w < 4:
        return None, False
    ry0 = max(0, int(round(h * 0.08)))
    ry1 = min(h, max(ry0 + 2, int(round(h * 0.92))))
    band = patch[ry0:ry1, :]
    hi = float(np.percentile(band, 95))
    lo = float(np.percentile(band, 5))
    if hi - lo < 20.0:
        return None, False
    med = float(np.median(band))
    if med >= 0.5 * (hi + lo):
        return patch < (med - max(14.0, thr_frac * (hi - lo))), True
    return patch > (med + max(14.0, thr_frac * (hi - lo))), True


def _detect_horizontal_rules(crop_gray: np.ndarray, ry0: int, ry1: int) -> np.ndarray:
    """Identify full-width horizontal underlines, table borders, or notebook lines in a line crop."""
    ch, cw = crop_gray.shape[:2]
    rule_rows = np.zeros(ch, dtype=bool)
    if cw <= 2.5 * ch or ch < 8:
        return rule_rows
    band = crop_gray[ry0:ry1, :]
    hi = float(np.percentile(band, 92))
    lo = float(np.percentile(band, 8))
    if hi - lo < 22.0:
        return rule_rows
    med = float(np.median(band))
    if med >= 0.5 * (hi + lo):
        mask = crop_gray < (med - max(16.0, 0.28 * (hi - lo)))
    else:
        mask = crop_gray > (med + max(16.0, 0.28 * (hi - lo)))
    row_fill = mask.mean(axis=1)
    m_top = max(1, int(round(ch * 0.24)))
    m_bot = max(m_top, ch - m_top)
    for y in range(ch):
        if row_fill[y] >= 0.80 or ((y < m_top or y >= m_bot) and row_fill[y] >= 0.62):
            rule_rows[y] = True
    return rule_rows


def frames_to_words(
    events: list[tuple[str, int, int, float]],
    *,
    total_frames: float,
    crop_width: int,
    crop_height: int,
    inv_homography: np.ndarray,
    page_width: int,
    page_height: int,
    confidence_model: LogisticConfidence | None = None,
    crop_gray: np.ndarray | None = None,
    rtl_visual_ltr: bool = False,
    is_handwriting: bool = False,
) -> list[dict[str, Any]]:
    """Project CTC character spans onto word-level page quadrilaterals.

    CTC models emit each character spike near its leading (left) edge. We anchor each word's
    right boundary using the following CTC space-token frame (or the line's median inter-character
    frame width on line-final words), then refine both edges via bounded local-contrast ink
    snapping with full-width horizontal-rule suppression and neighbor valley splitting.
    """
    if not events or total_frames <= 0 or crop_width <= 0 or crop_height <= 0:
        return []

    raw_groups: list[tuple[list[tuple[str, int, int, float]], int | None]] = []
    current: list[tuple[str, int, int, float]] = []
    for ev in events:
        if ev[0].isspace():
            if current:
                raw_groups.append((current, int(ev[1])))
                current = []
        else:
            current.append(ev)
    if current:
        raw_groups.append((current, None))

    merged_groups: list[tuple[list[tuple[str, int, int, float]], int | None]] = []
    for grp, sp_f in raw_groups:
        if (
            merged_groups
            and len(grp) == 1
            and grp[0][0] in _ATTACH_PUNCT
            and (merged_groups[-1][0][-1][0].isalnum() or merged_groups[-1][0][-1][0] in ")\"'")
        ):
            merged_groups[-1] = (merged_groups[-1][0] + grp, sp_f)
        else:
            merged_groups.append((grp, sp_f))

    if not merged_groups:
        return []

    cw = int(crop_width)
    ch = int(crop_height)
    px_per_frame = float(cw) / float(max(1.0, float(total_frames)))

    # Estimate typical character width (in CTC frames) from intra-word character gaps on this line.
    char_diffs: list[float] = []
    for grp, _ in merged_groups:
        for a, b in zip(grp, grp[1:]):
            d = float(b[1] - a[1])
            if 1.0 <= d <= 16.0:
                char_diffs.append(d)
    if char_diffs:
        line_char_f = float(np.median(char_diffs))
    else:
        line_char_f = max(1.8, min(9.0, 0.55 * float(ch) / max(0.5, px_per_frame)))

    # Printed lines follow typographic em-box height; handwritten words vary independently vertically.
    if is_handwriting:
        thr_frac, pad_x_frac, pad_y_frac, min_y_span = 0.25, 0.02, 0.03, 0.38
    else:
        thr_frac, pad_x_frac, pad_y_frac, min_y_span = 0.22, 0.05, 0.08, 0.78

    ry0 = max(0, int(round(ch * 0.08)))
    ry1 = min(ch, max(ry0 + 2, int(round(ch * 0.92))))
    rule_rows = _detect_horizontal_rules(crop_gray, ry0, ry1) if crop_gray is not None else np.zeros(ch, dtype=bool)
    has_rules = bool(rule_rows.any())

    # Pass 1: estimate CTC [x0, x1] and refine horizontally via bounded local-contrast ink walking.
    spans: list[tuple[str, list[tuple[str, int, int, float]], float, float]] = []
    for gi, (grp, sp_f) in enumerate(merged_groups):
        token = unicodedata.normalize("NFC", "".join(ev[0] for ev in grp)).strip()
        if not token:
            continue
        if rtl_visual_ltr and has_rtl(token):
            token = visual_to_logical_rtl_token(token)

        start_f = int(grp[0][1])
        end_f = int(grp[-1][2])
        last_ch = grp[-1][0]
        ch_mult = 0.55 if last_ch in _NARROW_CHARS else (1.20 if last_ch in _WIDE_CHARS else 1.0)
        est_last_f = max(1.35, ch_mult * line_char_f)

        next_sf = int(merged_groups[gi + 1][0][0][1]) if gi + 1 < len(merged_groups) else None
        prev_ef = int(merged_groups[gi - 1][0][-1][2]) if gi > 0 else None

        x0 = max(0.0, (float(start_f) - 0.35) * px_per_frame)
        if sp_f is not None:
            end_frame_est = min(float(sp_f) + 0.15, float(end_f) + 1.55 * est_last_f)
            if next_sf is not None:
                end_frame_est = min(end_frame_est, float(next_sf) - 0.25)
            end_frame_est = max(end_frame_est, float(end_f) + 1.2)
            x1 = min(float(cw), end_frame_est * px_per_frame)
        else:
            end_frame_est = float(end_f) + est_last_f
            if next_sf is not None:
                end_frame_est = min(end_frame_est, float(next_sf) - 0.25)
            x1 = min(float(cw), end_frame_est * px_per_frame)

        if x1 <= x0 + 1.0:
            cx = 0.5 * (x0 + x1)
            x0 = max(0.0, cx - 1.0)
            x1 = min(float(cw), cx + 1.0)

        left_lim = max(0.0, 0.5 * (float(prev_ef) + float(start_f)) * px_per_frame) if prev_ef is not None else 0.0
        right_lim = min(float(cw), (float(next_sf) - 0.20) * px_per_frame) if next_sf is not None else float(cw)
        if right_lim < x1:
            right_lim = x1

        if crop_gray is not None and ch >= 6:
            ix0 = max(0, min(cw - 1, int(math.floor(x0))))
            ix1 = max(ix0 + 1, min(cw, int(math.ceil(x1))))
            l_cap = max(0, int(math.floor(max(left_lim, x0 - 0.35 * float(ch)))))
            r_cap = min(cw, int(math.ceil(min(right_lim, x1 + 0.70 * float(ch)))))
            if r_cap - l_cap >= 4:
                loc_mask, ok = _local_ink_mask(crop_gray[:, l_cap:r_cap], thr_frac=thr_frac)
                if ok and loc_mask is not None:
                    if has_rules:
                        loc_mask[rule_rows, :] = False
                    col_sum = loc_mask[ry0:ry1, :].sum(axis=0)
                    rel0 = ix0 - l_cap
                    rel1 = ix1 - l_cap
                    gap_lim = max(2, int(round(0.14 * float(ch))))

                    # Walk outward right across contiguous ink when the right anchor sits on a stroke.
                    nrel1 = rel1
                    if nrel1 < len(col_sum) and col_sum[max(rel0, rel1 - 2) : rel1].any():
                        blank_run = 0
                        best_r = rel1
                        for c in range(rel1, len(col_sum)):
                            if col_sum[c] > 0:
                                blank_run = 0
                                best_r = c + 1
                            else:
                                blank_run += 1
                                if blank_run >= gap_lim:
                                    break
                        nrel1 = best_r

                    # Walk outward left across contiguous ink when the left anchor sits on a stroke.
                    nrel0 = rel0
                    if nrel0 > 0 and col_sum[rel0] > 0:
                        blank_run = 0
                        best_l = rel0
                        for c in range(rel0 - 1, -1, -1):
                            if col_sum[c] > 0:
                                blank_run = 0
                                best_l = c
                            else:
                                blank_run += 1
                                if blank_run >= gap_lim:
                                    break
                        nrel0 = best_l

                    sub = np.flatnonzero(col_sum[nrel0:nrel1] > 0)
                    if len(sub) >= 2:
                        tx0 = float(l_cap + nrel0 + int(sub[0]))
                        tx1 = float(l_cap + nrel0 + int(sub[-1]) + 1)
                        if (tx1 - tx0) >= max(3.0, 0.45 * (x1 - x0)):
                            x0, x1 = tx0, tx1

        spans.append((token, grp, x0, x1))

    # Pass 2: split any adjacent overlapping words at the lowest-ink column between them.
    xs0 = [s[2] for s in spans]
    xs1 = [s[3] for s in spans]
    if len(spans) > 1:
        med_line = float(np.median(crop_gray[ry0:ry1, :])) if crop_gray is not None else 255.0
        for i in range(len(spans) - 1):
            if xs1[i] > xs0[i + 1]:
                lo_c = max(0, int(math.floor(xs0[i + 1])))
                hi_c = min(cw, int(math.ceil(xs1[i])))
                if crop_gray is not None and hi_c > lo_c + 1:
                    col_means = crop_gray[ry0:ry1, lo_c:hi_c].mean(axis=0)
                    cut = float(lo_c + int(np.argmax(col_means) if med_line >= 127.0 else np.argmin(col_means)))
                else:
                    cut = 0.5 * (xs1[i] + xs0[i + 1])
                xs1[i] = cut
                xs0[i + 1] = cut

    base_y0 = max(0.0, float(ch) * 0.02)
    base_y1 = max(base_y0 + 1.0, float(ch) - base_y0)

    # Pass 3: vertical ink refinement, bounded side padding, and inverse perspective projection.
    words: list[dict[str, Any]] = []
    for idx, (token, grp, _, _) in enumerate(spans):
        x0, x1 = xs0[idx], xs1[idx]
        if x1 <= x0 + 1.0:
            cx = 0.5 * (x0 + x1)
            x0 = max(0.0, cx - 1.0)
            x1 = min(float(cw), cx + 1.0)

        y0, y1 = base_y0, base_y1
        if crop_gray is not None and ch >= 10:
            ix0 = max(0, int(math.floor(x0)))
            ix1 = min(cw, int(math.ceil(x1)))
            if ix1 - ix0 >= 2:
                loc_m, ok = _local_ink_mask(crop_gray[:, ix0:ix1], thr_frac=thr_frac)
                if ok and loc_m is not None:
                    if has_rules:
                        loc_m[rule_rows, :] = False
                    rows = np.flatnonzero(loc_m.any(axis=1))
                    if len(rows) >= 2:
                        pad_y = max(0.75, pad_y_frac * float(ch))
                        ny0 = max(0.0, float(rows[0]) - pad_y)
                        ny1 = min(float(ch), float(rows[-1] + 1) + pad_y)
                        min_span = min_y_span * (y1 - y0)
                        if (ny1 - ny0) < min_span:
                            cy = 0.5 * (ny0 + ny1)
                            half = 0.5 * min_span
                            ny0 = max(0.0, cy - half)
                            ny1 = min(float(ch), cy + half)
                        y0, y1 = ny0, ny1

        hx = min(0.20 * (x1 - x0), pad_x_frac * (y1 - y0))
        left_guard = xs1[idx - 1] if idx > 0 else 0.0
        right_guard = xs0[idx + 1] if idx + 1 < len(spans) else float(cw)
        x0 = max(left_guard, x0 - hx)
        x1 = min(right_guard, x1 + hx)

        local_quad = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
        page_quad = cv2.perspectiveTransform(local_quad, inv_homography)[0]
        page_quad[:, 0] = np.clip(page_quad[:, 0], 0.0, float(page_width - 1))
        page_quad[:, 1] = np.clip(page_quad[:, 1], 0.0, float(page_height - 1))

        bx0 = float(page_quad[:, 0].min())
        by0 = float(page_quad[:, 1].min())
        bx1 = float(page_quad[:, 0].max())
        by1 = float(page_quad[:, 1].max())
        if (bx1 - bx0) < 1.0 or (by1 - by0) < 1.0:
            continue

        char_scores = [ev[3] for ev in grp]
        if confidence_model is not None:
            conf = confidence_model.score(char_scores)
        else:
            conf = float(np.mean(char_scores))

        words.append({
            "text": token,
            "polygon": [[round(float(px), 2), round(float(py), 2)] for px, py in page_quad],
            "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
            "confidence": round(float(conf), 4),
        })

    return words


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def deduplicate_words(words: list[dict[str, Any]], *, iou_thresh: float = 0.78) -> list[dict[str, Any]]:
    """Suppress duplicate overlapping word boxes while keeping the higher-confidence prediction."""
    if len(words) <= 1:
        return list(words)
    ranked = sorted(words, key=lambda w: (-float(w.get("confidence", 0.0)), -len(w.get("text", ""))))
    heights = [max(1.0, w["bbox"][3] - w["bbox"][1]) for w in ranked]
    cell = max(12.0, 2.0 * statistics.median(heights))
    inv_cell = 1.0 / cell
    grid: dict[tuple[int, int], list[tuple[float, float, float, float, float]]] = collections.defaultdict(list)
    kept: list[dict[str, Any]] = []
    for cand in ranked:
        x0, y0, x1, y1 = cand["bbox"]
        area_a = max(0.0, (x1 - x0) * (y1 - y0))
        gx0, gx1 = int(x0 * inv_cell), int(x1 * inv_cell)
        gy0, gy1 = int(y0 * inv_cell), int(y1 * inv_cell)
        dup = False
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                bucket = grid.get((gx, gy))
                if not bucket:
                    continue
                for px0, py0, px1, py1, area_b in bucket:
                    ix0 = x0 if x0 > px0 else px0
                    iy0 = y0 if y0 > py0 else py0
                    ix1 = x1 if x1 < px1 else px1
                    iy1 = y1 if y1 < py1 else py1
                    if ix1 > ix0 and iy1 > iy0:
                        inter = (ix1 - ix0) * (iy1 - iy0)
                        denom = area_a + area_b - inter
                        if denom > 0.0 and (inter / denom) >= iou_thresh:
                            dup = True
                            break
                if dup:
                    break
            if dup:
                break
        if dup:
            continue
        kept.append(cand)
        item = (x0, y0, x1, y1, area_a)
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                grid[(gx, gy)].append(item)
    return kept
