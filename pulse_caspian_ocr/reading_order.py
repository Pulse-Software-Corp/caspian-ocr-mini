"""Line-grouping and recursive XY-cut reading order with RTL line-order support."""
from __future__ import annotations

import statistics
from typing import Any

from .align import is_rtl_char


def _is_rtl_line(words: list[dict[str, Any]]) -> bool:
    n_rtl = 0
    n_alpha = 0
    for w in words:
        for ch in str(w.get("text") or ""):
            if ch.isalpha():
                n_alpha += 1
                if is_rtl_char(ch):
                    n_rtl += 1
    return n_alpha >= 2 and (n_rtl / float(n_alpha)) > 0.50


def _group_and_sort_lines(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group words into horizontal lines via vertical overlap and center distance."""
    if not words:
        return []

    items = []
    for w in words:
        x0, y0, x1, y1 = w["bbox"]
        items.append((0.5 * (y0 + y1), x0, y0, y1, max(1.0, y1 - y0), w))
    items.sort(key=lambda t: (t[0], t[1]))

    lines: list[list[tuple[float, float, float, float, float, dict[str, Any]]]] = []
    # Incremental running sums [sum_cy, sum_y0, sum_y1, sum_h, count] avoid O(L^2) median scans.
    line_sums: list[list[float]] = []

    for cy, x0, y0, y1, h, word in items:
        best_idx = -1
        best_dist = 1e9
        for i in range(len(lines) - 1, max(-1, len(lines) - 16), -1):
            sums = line_sums[i]
            inv_n = 1.0 / sums[4]
            l_cy = sums[0] * inv_n
            l_y0 = sums[1] * inv_n
            l_y1 = sums[2] * inv_n
            l_h = sums[3] * inv_n
            dist = abs(cy - l_cy)
            ov_y = min(y1, l_y1) - max(y0, l_y0)
            min_h = min(h, l_h)
            max_h = max(h, l_h)
            if (ov_y >= 0.35 * min_h or dist <= 0.50 * max_h) and dist < best_dist:
                best_dist = dist
                best_idx = i

        if best_idx >= 0:
            lines[best_idx].append((cy, x0, y0, y1, h, word))
            sums = line_sums[best_idx]
            sums[0] += cy
            sums[1] += y0
            sums[2] += y1
            sums[3] += h
            sums[4] += 1.0
        else:
            lines.append([(cy, x0, y0, y1, h, word)])
            line_sums.append([cy, y0, y1, h, 1.0])

    ordered_indices = sorted(range(len(lines)), key=lambda i: line_sums[i][0] / line_sums[i][4])
    result: list[list[dict[str, Any]]] = []
    for idx in ordered_indices:
        line = lines[idx]
        ws = [t[5] for t in line]
        if _is_rtl_line(ws):
            line.sort(key=lambda t: -t[1])
        else:
            line.sort(key=lambda t: t[1])
        result.append([t[5] for t in line])
    return result


def _is_gutter_divider(word: dict[str, Any]) -> bool:
    """Ignore vertical column-divider rules (`|`) and wide dot-leaders when locating column gutters."""
    txt = str(word.get("text") or "").strip()
    if not txt:
        return True
    if txt in ("|", "¦", "│", "┃", "║"):
        return True
    if len(txt) >= 6:
        n_rule = sum(1 for c in txt if c in "._-·•…—–=")
        if (n_rule / float(len(txt))) >= 0.75:
            return True
    return False


def _column_stats(col_words: list[dict[str, Any]], med_h: float) -> tuple[float, float, float, float, float]:
    """Return ``(width, height, words_per_row, chars_per_row, numeric_frac)`` for a candidate column."""
    w = max(wd["bbox"][2] for wd in col_words) - min(wd["bbox"][0] for wd in col_words)
    h = max(wd["bbox"][3] for wd in col_words) - min(wd["bbox"][1] for wd in col_words)
    row_step = max(4.0, 0.85 * med_h)
    n_rows = max(1, len({int(0.5 * (wd["bbox"][1] + wd["bbox"][3]) / row_step) for wd in col_words}))
    wpl = len(col_words) / float(n_rows)
    cpl = sum(len(str(wd.get("text") or "").strip()) for wd in col_words) / float(n_rows)
    n_num = 0
    for wd in col_words:
        t = str(wd.get("text") or "").strip()
        if not t:
            continue
        nd = sum(1 for c in t if c.isdigit() or c in ".,:%$€£¥+-/()[]{}:;")
        if nd >= 0.70 * len(t):
            n_num += 1
    num_frac = n_num / float(max(1, len(col_words)))
    return w, h, wpl, cpl, num_frac


def _is_table_split(
    left_c: list[dict[str, Any]],
    right_c: list[dict[str, Any]],
    med_h: float,
    region_w: float,
    total_n: int,
) -> bool:
    """Return True if a candidate vertical cut looks like a table/form/line-number column rather than prose columns."""
    lw, _, l_wpl, l_cpl, l_num = _column_stats(left_c, med_h)
    rw, _, r_wpl, r_cpl, r_num = _column_stats(right_c, med_h)
    # Never slice off narrow line-number margins or narrow key/value gutters (< 16% page width)
    if lw < 0.16 * region_w or rw < 0.16 * region_w:
        return True
    # Never slice off numeric financial/table columns vertically
    if (l_num >= 0.48 and l_wpl < 2.4) or (r_num >= 0.48 and r_wpl < 2.4):
        return True
    # On full pages / dense blocks (>= 30 words), require BOTH sides to be genuine prose columns
    # (prevents splitting 2-column tables, invoices, bills of lading, and key-value forms!)
    if total_n >= 30:
        l_prose = (l_wpl >= 2.15 or l_cpl >= 12.5)
        r_prose = (r_wpl >= 2.15 or r_cpl >= 12.5)
        if not (l_prose and r_prose):
            return True
    return False


def _find_vertical_cut(words: list[dict[str, Any]], med_h: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Find the widest clear vertical column gutter separating two multi-line prose blocks.

    Protects tables, financial statements, key-value forms, and code line-number margins
    from vertical column slicing while preserving 2-/3-column academic & encyclopedia prose.
    """
    content = [w for w in words if not _is_gutter_divider(w)]
    if len(content) < 4:
        return None

    x_min = min(w["bbox"][0] for w in content)
    x_max = max(w["bbox"][2] for w in content)
    y_min = min(w["bbox"][1] for w in content)
    y_max = max(w["bbox"][3] for w in content)
    region_w = max(1.0, x_max - x_min)
    region_h = max(1.0, y_max - y_min)

    by_x = sorted(content, key=lambda w: w["bbox"][0])
    running_max_x = by_x[0]["bbox"][2]
    best_split_x: float | None = None
    best_gap = 0.0
    wide_gutter = max(1.15 * med_h, 12.0)
    tight_gutter = max(0.55 * med_h, 6.5)

    for idx in range(1, len(by_x)):
        cur_x0 = by_x[idx]["bbox"][0]
        gap = cur_x0 - running_max_x
        if gap >= tight_gutter and gap > best_gap:
            left_part = by_x[:idx]
            right_part = by_x[idx:]
            if len(left_part) >= 2 and len(right_part) >= 2:
                left_h = max(w["bbox"][3] for w in left_part) - min(w["bbox"][1] for w in left_part)
                right_h = max(w["bbox"][3] for w in right_part) - min(w["bbox"][1] for w in right_part)
                if gap >= wide_gutter:
                    valid = (
                        left_h >= 0.12 * region_h
                        and right_h >= 0.12 * region_h
                        and not _is_table_split(left_part, right_part, med_h, region_w, len(content))
                    )
                else:
                    left_w = max(w["bbox"][2] for w in left_part) - min(w["bbox"][0] for w in left_part)
                    right_w = max(w["bbox"][2] for w in right_part) - min(w["bbox"][0] for w in right_part)
                    valid = (
                        len(left_part) >= 5
                        and len(right_part) >= 5
                        and left_h >= max(2.6 * med_h, 0.14 * region_h)
                        and right_h >= max(2.6 * med_h, 0.14 * region_h)
                        and left_w >= 0.16 * region_w
                        and right_w >= 0.16 * region_w
                        and not _is_table_split(left_part, right_part, med_h, region_w, len(content))
                    )
                if valid:
                    best_gap = gap
                    best_split_x = 0.5 * (running_max_x + cur_x0)
        if by_x[idx]["bbox"][2] > running_max_x:
            running_max_x = by_x[idx]["bbox"][2]

    if best_split_x is not None:
        left_all = [w for w in words if 0.5 * (w["bbox"][0] + w["bbox"][2]) < best_split_x]
        right_all = [w for w in words if 0.5 * (w["bbox"][0] + w["bbox"][2]) >= best_split_x]
        if left_all and right_all:
            return left_all, right_all

    # Fallback: high-resolution bimodal column-valley cut ONLY for genuine multi-column prose
    if len(content) >= 50 and region_h >= 10.0 * med_h and region_w >= 14.0 * med_h:
        nbins = 256
        counts = [0] * nbins
        y_lo = y_min + 0.06 * region_h
        y_hi = y_max - 0.06 * region_h
        body = [w for w in content if 0.5 * (w["bbox"][1] + w["bbox"][3]) >= y_lo and 0.5 * (w["bbox"][1] + w["bbox"][3]) <= y_hi]
        if len(body) >= 40:
            inv_w = float(nbins - 1) / region_w
            for w in body:
                wx0 = min(w["bbox"][2], w["bbox"][0] + 1.5)
                wx1 = max(wx0, w["bbox"][2] - 1.5)
                b0 = max(0, min(nbins - 1, int((wx0 - x_min) * inv_w)))
                b1 = max(0, min(nbins - 1, int((wx1 - x_min) * inv_w)))
                for b in range(b0, b1 + 1):
                    counts[b] += 1
            peak_l = max(counts[: int(0.45 * nbins)] or [0])
            peak_r = max(counts[int(0.55 * nbins) :] or [0])
            min_peak = min(peak_l, peak_r)
            if min_peak >= 10:
                max_cross = max(2, int(0.10 * min_peak))
                lo_b = int(0.25 * nbins)
                hi_b = int(0.75 * nbins)
                best_run_w = 0
                best_run_mid = -1.0
                b = lo_b
                while b <= hi_b:
                    if counts[b] <= max_cross:
                        start = b
                        while b <= hi_b and counts[b] <= max_cross:
                            b += 1
                        run_w = b - start
                        if run_w > best_run_w:
                            best_run_w = run_w
                            best_run_mid = 0.5 * (start + b - 1)
                    else:
                        b += 1
                valley_px = best_run_w * (region_w / float(nbins))
                if best_run_mid >= 0 and valley_px >= max(0.35 * med_h, 4.0):
                    split_x = x_min + (best_run_mid / float(nbins - 1)) * region_w
                    left_all = [w for w in words if 0.5 * (w["bbox"][0] + w["bbox"][2]) < split_x]
                    right_all = [w for w in words if 0.5 * (w["bbox"][0] + w["bbox"][2]) >= split_x]
                    left_c = [w for w in content if 0.5 * (w["bbox"][0] + w["bbox"][2]) < split_x]
                    right_c = [w for w in content if 0.5 * (w["bbox"][0] + w["bbox"][2]) >= split_x]
                    if len(left_c) >= 20 and len(right_c) >= 20 and not _is_table_split(left_c, right_c, med_h, region_w, len(content)):
                        lw, lh, l_wpl, l_cpl, _ = _column_stats(left_c, med_h)
                        rw, rh, r_wpl, r_cpl, _ = _column_stats(right_c, med_h)
                        if (
                            lh >= 0.35 * region_h
                            and rh >= 0.35 * region_h
                            and lw >= 0.22 * region_w
                            and rw >= 0.22 * region_w
                            and (l_wpl >= 2.8 or l_cpl >= 15.0)
                            and (r_wpl >= 2.8 or r_cpl >= 15.0)
                        ):
                            return left_all, right_all

    return None


def _find_horizontal_cut(words: list[dict[str, Any]], med_h: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Find the widest clear horizontal whitespace cut separating top and bottom bands."""
    by_y = sorted(words, key=lambda w: w["bbox"][1])
    running_max_y = by_y[0]["bbox"][3]
    best_split = -1
    best_gap = 0.0
    min_gap = max(0.35 * med_h, 4.0)

    for idx in range(1, len(by_y)):
        cur_y0 = by_y[idx]["bbox"][1]
        gap = cur_y0 - running_max_y
        if gap >= min_gap and gap > best_gap:
            best_gap = gap
            best_split = idx
        if by_y[idx]["bbox"][3] > running_max_y:
            running_max_y = by_y[idx]["bbox"][3]

    if best_split > 0:
        return by_y[:best_split], by_y[best_split:]
    return None


def _recursive_xy_cut(words: list[dict[str, Any]], depth: int = 0) -> list[dict[str, Any]]:
    if len(words) < 6 or depth >= 12:
        return [w for line in _group_and_sort_lines(words) for w in line]

    med_h = statistics.median(max(1.0, w["bbox"][3] - w["bbox"][1]) for w in words)

    v_cut = _find_vertical_cut(words, med_h)
    if v_cut is not None:
        return _recursive_xy_cut(v_cut[0], depth + 1) + _recursive_xy_cut(v_cut[1], depth + 1)

    h_cut = _find_horizontal_cut(words, med_h)
    if h_cut is not None:
        return _recursive_xy_cut(h_cut[0], depth + 1) + _recursive_xy_cut(h_cut[1], depth + 1)

    return [w for line in _group_and_sort_lines(words) for w in line]


def order_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return word dicts ordered in natural reading order."""
    if len(words) <= 1:
        return list(words)
    return _recursive_xy_cut(words, depth=0)


def words_to_text(words: list[dict[str, Any]], *, dehyphenate: bool = True) -> str:
    """Assemble ordered word boxes into plain text with line breaks."""
    if not words:
        return ""

    lines: list[list[str]] = []
    prev_cy: float | None = None
    prev_h: float = 10.0
    prev_x1: float = -1e9
    prev_x0: float = 1e9
    prev_rtl: bool = False

    for word in words:
        txt = str(word.get("text") or "").strip()
        if not txt:
            continue
        x0, y0, x1, y1 = word["bbox"]
        h = max(1.0, y1 - y0)
        cy = 0.5 * (y0 + y1)
        cur_rtl = any(is_rtl_char(c) for c in txt)
        if cur_rtl or prev_rtl:
            horiz_ok = x1 <= prev_x0 + 0.6 * max(h, prev_h) or x0 >= prev_x1 - 0.6 * max(h, prev_h)
        else:
            horiz_ok = x0 >= prev_x1 - 0.5 * max(h, prev_h)
        same_line = prev_cy is not None and abs(cy - prev_cy) <= 0.65 * max(h, prev_h) and horiz_ok
        if same_line and lines:
            lines[-1].append(txt)
        else:
            lines.append([txt])
        prev_cy = cy
        prev_h = h
        prev_x0 = x0
        prev_x1 = x1
        prev_rtl = cur_rtl

    rendered = [" ".join(tokens) for tokens in lines if tokens]
    if not dehyphenate or len(rendered) <= 1:
        return "\n".join(rendered)

    merged: list[str] = [rendered[0]]
    for nxt in rendered[1:]:
        prev = merged[-1]
        if prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and nxt and nxt[0].islower():
            merged[-1] = prev[:-1] + nxt
        else:
            merged.append(nxt)
    return "\n".join(merged)
