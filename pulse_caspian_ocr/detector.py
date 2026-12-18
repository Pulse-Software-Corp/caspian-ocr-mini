"""Zero-third-party CPU text-line detection, 4-way orientation, and continuous deskew utilities."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

_ORI_SIZE = 512


def order_quad(points: np.ndarray) -> np.ndarray:
    """Order four 2D corner points clockwise starting from top-left."""
    pts = np.asarray(points, dtype=np.float32)
    idx = np.argsort(pts[:, 0], kind="stable")
    left = pts[idx[:2]]
    right = pts[idx[2:]]
    left = left[np.argsort(left[:, 1])]
    right = right[np.argsort(right[:, 1])]
    return np.float32([left[0], right[0], right[1], left[1]])


def rotate_points(points: np.ndarray, k_ccw: int, height: int, width: int) -> np.ndarray:
    """Map 2D coordinates across ``k_ccw`` 90-degree counter-clockwise rotations."""
    arr = np.asarray(points, dtype=np.float32)
    k = int(k_ccw) % 4
    if k == 0:
        return arr.copy()
    x, y = arr[..., 0], arr[..., 1]
    if k == 1:
        return np.stack([y, (width - 1.0) - x], axis=-1).astype(np.float32)
    if k == 2:
        return np.stack([(width - 1.0) - x, (height - 1.0) - y], axis=-1).astype(np.float32)
    return np.stack([(height - 1.0) - y, x], axis=-1).astype(np.float32)


def preprocess_orientation(gray: np.ndarray, size: int = _ORI_SIZE) -> np.ndarray:
    """Tight-ink-crop and aspect-preserving letterbox a grayscale page into ``[1, 1, size, size]``."""
    h, w = gray.shape[:2]
    scale_p = min(1.0, 256.0 / max(1, h, w))
    pw, ph = max(16, int(round(w * scale_p))), max(16, int(round(h * scale_p)))
    prev = cv2.resize(gray, (pw, ph), interpolation=cv2.INTER_AREA)
    bg = float(np.median(prev))
    diff = np.abs(prev.astype(np.float32) - bg)
    ink = diff > max(18.0, float(np.percentile(diff, 92)) * 0.45)
    ys, xs = np.nonzero(ink)
    if len(xs) >= 16:
        y0 = max(0, int(math.floor(float(ys.min()) / scale_p)) - int(0.03 * h))
        y1 = min(h, int(math.ceil((float(ys.max()) + 1.0) / scale_p)) + int(0.03 * h))
        x0 = max(0, int(math.floor(float(xs.min()) / scale_p)) - int(0.03 * w))
        x1 = min(w, int(math.ceil((float(xs.max()) + 1.0) / scale_p)) + int(0.03 * w))
        if (x1 - x0) >= 0.15 * w and (y1 - y0) >= 0.15 * h:
            gray = gray[y0:y1, x0:x1]
            h, w = gray.shape[:2]

    sc = float(size) / max(1, h, w)
    nw = max(8, min(size, int(round(w * sc))))
    nh = max(8, min(size, int(round(h * sc))))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
    rs = cv2.resize(gray, (nw, nh), interpolation=interp)
    canvas = np.full((size, size), int(round(bg)), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rs
    return np.ascontiguousarray((canvas.astype(np.float32) * (1.0 / 127.5) - 1.0)[None, None, :, :])


def predict_orientation_probs(ori_session: Any, image_gray: np.ndarray) -> np.ndarray:
    """Return 4-class orientation softmax probabilities for ``{0°, 90° CCW, 180°, 270° CCW}``."""
    if ori_session is None:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tensor = preprocess_orientation(image_gray, size=_ORI_SIZE)
    inp_name = ori_session.get_inputs()[0].name
    logits = ori_session.run(None, {inp_name: tensor})[0][0]
    shifted = np.exp(logits - float(np.max(logits)))
    return (shifted / max(1e-9, float(np.sum(shifted)))).astype(np.float32)


def predict_orientation(ori_session: Any, image_gray: np.ndarray) -> tuple[int, float]:
    """Predict page orientation correction index in ``{0: 0°, 1: 90° CCW, 2: 180°, 3: 270° CCW}``."""
    probs = predict_orientation_probs(ori_session, image_gray)
    idx = int(np.argmax(probs))
    return idx, float(probs[idx])


def estimate_continuous_skew(
    image_gray: np.ndarray,
    *,
    max_angle: float = 33.0,
    min_angle: float = 1.5,
    min_energy_ratio: float = 1.28,
) -> float:
    """Rotationally invariant circular-disk high-frequency row-diff skew estimator.

    Uses an inscribed circular mask (eliminating tall/wide aspect-ratio projection bias)
    and measures vertical row-to-row contrast energy ``sum(diff(row_sums)^2)``, which peaks
    sharply ONLY when parallel text lines align horizontally.
    """
    h, w = image_gray.shape[:2]
    if min(h, w) < 96:
        return 0.0
    sc = min(1.0, 224.0 / max(1, h, w))
    nw, nh = max(48, int(round(w * sc))), max(48, int(round(h * sc)))
    small = cv2.resize(image_gray, (nw, nh), interpolation=cv2.INTER_AREA)

    bg = float(np.median(small))
    diff = np.abs(small.astype(np.float32) - bg)
    thr = max(18.0, float(np.percentile(diff, 90)) * 0.45)
    ink = (diff > thr).astype(np.float32)

    # Inscribed circular disk mask: 100% rotationally invariant regardless of portrait/landscape aspect.
    side = min(nh, nw)
    cy0 = (nh - side) // 2
    cx0 = (nw - side) // 2
    disk_img = ink[cy0 : cy0 + side, cx0 : cx0 + side].copy()
    yy, xx = np.ogrid[:side, :side]
    rad = (side - 2) * 0.48
    ctr_i = (side - 1) * 0.5
    circle_mask = ((yy - ctr_i) ** 2 + (xx - ctr_i) ** 2) <= (rad * rad)
    disk_img *= circle_mask
    if float(disk_img.sum()) < 80.0:
        return 0.0

    ctr = (side * 0.5, side * 0.5)

    def _line_energy(ang: float) -> float:
        if abs(ang) < 1e-4:
            rot = disk_img
        else:
            M = cv2.getRotationMatrix2D(ctr, ang, 1.0)
            rot = cv2.warpAffine(disk_img, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=0.0)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        d = np.diff(row_sums)
        return float(np.dot(d, d))

    e0 = _line_energy(0.0)
    if e0 <= 1e-6:
        return 0.0

    best_ang = 0.0
    best_e = e0
    coarse_steps = int(round(max_angle / 3.0))
    for k in range(-coarse_steps, coarse_steps + 1):
        if k == 0:
            continue
        ang = float(k) * 3.0
        e = _line_energy(ang)
        if e > best_e:
            best_e = e
            best_ang = ang

    # Fast exit when 0 deg already dominates the coarse sweep.
    if best_ang == 0.0 and best_e <= e0 * 1.05:
        for ang in (-1.5, 1.5):
            e = _line_energy(ang)
            if e > best_e:
                best_e = e
                best_ang = ang
        if abs(best_ang) < min_angle or (best_e / e0) < min_energy_ratio:
            return 0.0
        return float(best_ang)

    fine_best_ang = best_ang
    fine_best_e = best_e
    for step in (-4, -3, -2, -1, 1, 2, 3, 4):
        ang = best_ang + 0.6 * step
        if abs(ang) > max_angle:
            continue
        e = _line_energy(ang)
        if e > fine_best_e:
            fine_best_e = e
            fine_best_ang = ang

    # Reject boundary spikes and weak peaks so clean 0° documents & receipts are NEVER rotated.
    if abs(fine_best_ang) < min_angle or abs(fine_best_ang) >= (max_angle - 1.0):
        return 0.0
    if (fine_best_e / e0) < min_energy_ratio:
        return 0.0
    return float(fine_best_ang)


def deskew_gray(image_gray: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grayscale page by ``angle_deg`` CCW with expanded bounds; return ``(rotated, inv_M)``."""
    h, w = image_gray.shape[:2]
    ctr = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(ctr, angle_deg, 1.0)
    cos_a = abs(float(M[0, 0]))
    sin_a = abs(float(M[0, 1]))
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    M[0, 2] += (new_w * 0.5) - ctr[0]
    M[1, 2] += (new_h * 0.5) - ctr[1]
    bg = int(round(float(np.median(image_gray))))
    rot = cv2.warpAffine(image_gray, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=bg)
    inv_M = cv2.invertAffineTransform(M).astype(np.float32)
    return rot, inv_M


def _decode_det_maps(
    out_3ch: np.ndarray,
    orig_h: int,
    orig_w: int,
    valid_h: int,
    valid_w: int,
    *,
    core_thresh: float = 0.42,
    score_thresh: float = 0.48,
    min_h_px: float = 4.0,
    min_w_px: float = 4.0,
) -> tuple[list[np.ndarray], list[float], float]:
    """Decode the core probability map and top/bottom offset channels into line quads.

    The detector exports sigmoid core probabilities in ``[0, 1]`` and
    non-negative softplus top/bottom edge offsets in output-grid pixels.
    """
    mh = max(1, valid_h // 2)
    mw = max(1, valid_w // 2)
    prob = out_3ch[0, :mh, :mw]
    top_d = out_3ch[1, :mh, :mw]
    bot_d = out_3ch[2, :mh, :mw]

    mask = (prob >= core_thresh).astype(np.uint8)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sx = float(orig_w) / float(mw)
    sy = float(orig_h) / float(mh)

    quads: list[np.ndarray] = []
    scores: list[float] = []
    det_heights: list[float] = []

    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw < 2 and bh < 2:
            continue

        sub_lbl = labels[by : by + bh, bx : bx + bw] == lbl
        sub_p = prob[by : by + bh, bx : bx + bw][sub_lbl]
        sc = float(sub_p.mean())
        if sc < score_thresh:
            continue

        ys_rel, xs_rel = np.nonzero(sub_lbl)
        xs = (xs_rel + bx).astype(np.float32)
        ys = (ys_rel + by).astype(np.float32)
        td = top_d[by : by + bh, bx : bx + bw][sub_lbl]
        bd = bot_d[by : by + bh, bx : bx + bw][sub_lbl]

        if bh > 2.2 * bw and bh >= 8:
            x0_m = max(0.0, float(bx) - float(np.median(td)) * 0.5)
            x1_m = min(float(mw - 1), float(bx + bw) + float(np.median(bd)) * 0.5)
            y0_m = max(0.0, float(by) - 1.0)
            y1_m = min(float(mh - 1), float(by + bh) + 1.0)
            poly = np.float32([
                [x0_m * sx, y0_m * sy],
                [x1_m * sx, y0_m * sy],
                [x1_m * sx, y1_m * sy],
                [x0_m * sx, y1_m * sy],
            ])
            quads.append(poly)
            scores.append(sc)
            det_heights.append(float(x1_m - x0_m) * 2.0)
            continue

        slope = 0.0
        if bw >= max(10, int(2.2 * max(2, bh))) and len(xs) >= 8:
            xm = float(xs.mean())
            dx = xs - xm
            denom = float(np.dot(dx, dx))
            if denom > 1e-3:
                m_est = float(np.dot(dx, ys - float(ys.mean()))) / denom
                if abs(m_est) >= 0.015:
                    slope = max(-0.35, min(0.35, m_est))

        y_top_pts = (ys - td) - slope * xs
        y_bot_pts = (ys + bd) - slope * xs
        a_top = float(np.percentile(y_top_pts, 35))
        a_bot = float(np.percentile(y_bot_pts, 65))
        est_h = max(2.0, a_bot - a_top)
        if est_h * 2.0 < min_h_px:
            continue

        pad_x = min(2.2, max(0.5, 0.14 * est_h))
        x0_m = max(0.0, float(bx) - pad_x)
        x1_m = min(float(mw - 1), float(bx + bw) + pad_x)
        if (x1_m - x0_m) * sx < min_w_px or est_h * sy < min_h_px:
            continue

        yt0 = max(0.0, min(float(mh - 1), a_top + slope * x0_m))
        yt1 = max(0.0, min(float(mh - 1), a_top + slope * x1_m))
        yb1 = max(0.0, min(float(mh - 1), a_bot + slope * x1_m))
        yb0 = max(0.0, min(float(mh - 1), a_bot + slope * x0_m))

        poly = np.float32([
            [x0_m * sx, yt0 * sy],
            [x1_m * sx, yt1 * sy],
            [x1_m * sx, yb1 * sy],
            [x0_m * sx, yb0 * sy],
        ])
        poly[:, 0] = np.clip(poly[:, 0], 0.0, float(orig_w - 1))
        poly[:, 1] = np.clip(poly[:, 1], 0.0, float(orig_h - 1))
        quads.append(poly)
        scores.append(sc)
        det_heights.append(est_h * 2.0)

    med_h_det = float(np.median(det_heights)) if det_heights else 0.0
    order = sorted(range(len(quads)), key=lambda i: (float(quads[i][:, 1].min()), float(quads[i][:, 0].min())))
    return [quads[i] for i in order], [scores[i] for i in order], med_h_det


def detect_lines_single(
    det_session: Any,
    image_gray: np.ndarray,
    *,
    long_side: int = 1024,
    core_thresh: float = 0.42,
    score_thresh: float = 0.48,
    min_h_px: float = 4.0,
) -> tuple[list[np.ndarray], list[float], float]:
    """Run one single-scale pass of PulseLineDet on a grayscale image."""
    orig_h, orig_w = image_gray.shape[:2]
    scale = min(1.0, float(long_side) / max(1, orig_h, orig_w))
    nh = max(32, int(round(orig_h * scale)))
    nw = max(32, int(round(orig_w * scale)))
    ph = int(math.ceil(nh / 32.0) * 32)
    pw = int(math.ceil(nw / 32.0) * 32)

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    rs = cv2.resize(image_gray, (nw, nh), interpolation=interp)
    bg = int(round(float(np.median(rs))))
    pad = np.full((ph, pw), bg, dtype=np.uint8)
    pad[:nh, :nw] = rs

    tensor = np.ascontiguousarray((pad.astype(np.float32) * (1.0 / 127.5) - 1.0)[None, None, :, :])
    inp_name = det_session.get_inputs()[0].name
    out_3ch = det_session.run(None, {inp_name: tensor})[0][0]
    return _decode_det_maps(
        out_3ch,
        orig_h,
        orig_w,
        nh,
        nw,
        core_thresh=core_thresh,
        score_thresh=score_thresh,
        min_h_px=min_h_px,
    )


def _nms_quads(quads: list[np.ndarray], scores: list[float], iou_thresh: float = 0.48) -> tuple[list[np.ndarray], list[float]]:
    if len(quads) <= 1:
        return quads, scores
    boxes = np.asarray([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in quads], dtype=np.float32)
    areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    order = np.argsort(-np.asarray(scores, dtype=np.float32))
    keep: list[int] = []
    for idx in order:
        i = int(idx)
        b = boxes[i]
        suppressed = False
        for k in keep:
            kb = boxes[k]
            ix0 = max(b[0], kb[0])
            iy0 = max(b[1], kb[1])
            ix1 = min(b[2], kb[2])
            iy1 = min(b[3], kb[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter > 0.0:
                iou = inter / max(1.0, areas[i] + areas[k] - inter)
                ioa = inter / max(1.0, min(areas[i], areas[k]))
                if iou >= iou_thresh or ioa >= 0.78:
                    suppressed = True
                    break
        if not suppressed:
            keep.append(i)
    keep.sort(key=lambda i: (float(boxes[i, 1]), float(boxes[i, 0])))
    return [quads[i] for i in keep], [scores[i] for i in keep]


def detect_lines(
    det_session: Any,
    image_gray: np.ndarray,
    *,
    long_side: int | str = "auto",
    core_thresh: float = 0.42,
    score_thresh: float = 0.48,
    min_h_px: float = 4.0,
) -> tuple[list[np.ndarray], list[float]]:
    """Adaptive multi-scale, low-DPI bicubic upscale, and large-plan tiling text-line detection."""
    orig_h, orig_w = image_gray.shape[:2]
    max_dim = max(orig_h, orig_w)

    if isinstance(long_side, int):
        quads, scores, _ = detect_lines_single(
            det_session, image_gray, long_side=long_side, core_thresh=core_thresh, score_thresh=score_thresh, min_h_px=min_h_px
        )
        return quads, scores

    pass1_side = 1280 if max_dim >= 2200 else 1024
    quads, scores, med_h_det = detect_lines_single(
        det_session, image_gray, long_side=pass1_side, core_thresh=core_thresh, score_thresh=score_thresh, min_h_px=min_h_px
    )

    # Low-DPI bicubic upscaling (e.g. 72-DPI 792x612 / 842x596 SOPs, financial tables, mobile captures)
    if max_dim < 1350 and ((quads and med_h_det < 15.0) or (len(quads) < 6 and max_dim >= 400)):
        up_scale = min(2.0, 1536.0 / float(max(1, max_dim)))
        if up_scale >= 1.20:
            up_w = int(round(orig_w * up_scale))
            up_h = int(round(orig_h * up_scale))
            up_gray = cv2.resize(image_gray, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            uq, us, u_mh = detect_lines_single(
                det_session, up_gray, long_side=max(up_w, up_h), core_thresh=core_thresh, score_thresh=score_thresh, min_h_px=min_h_px
            )
            if len(uq) >= len(quads):
                inv_s = 1.0 / up_scale
                quads = [np.clip(q * inv_s, [0.0, 0.0], [float(orig_w - 1), float(orig_h - 1)]).astype(np.float32) for q in uq]
                scores = us
                med_h_det = u_mh

    # Adaptive zoom for dense tiny-font pages (e.g. academic tiny print, dense multi-column, dense tables)
    dense_tiny = bool(quads) and (med_h_det < 12.2 or (len(quads) >= 75 and med_h_det < 15.8))
    if max_dim > 1350 and (dense_tiny or (len(quads) < 4 and max_dim >= 2400)):
        zoom_side = min(2048, max_dim)
        if zoom_side > pass1_side + 128:
            z_quads, z_scores, z_med_h = detect_lines_single(
                det_session, image_gray, long_side=zoom_side, core_thresh=core_thresh, score_thresh=score_thresh, min_h_px=min_h_px
            )
            if len(z_quads) >= len(quads):
                quads, scores, med_h_det = z_quads, z_scores, z_med_h

    # Large-format engineering plan tiling (only when image >= 3000px AND text is still ultra-tiny!)
    if max_dim >= 3000 and ((quads and med_h_det < 11.0) or len(quads) < 6):
        tile = 1280
        stride = 1056
        all_q = list(quads)
        all_s = list(scores)
        for y0 in range(0, orig_h, stride):
            y1 = min(orig_h, y0 + tile)
            y0_eff = max(0, y1 - tile)
            for x0 in range(0, orig_w, stride):
                x1 = min(orig_w, x0 + tile)
                x0_eff = max(0, x1 - tile)
                patch = image_gray[y0_eff:y1, x0_eff:x1]
                if float(np.std(patch)) < 7.0:
                    continue
                tq, ts, _ = detect_lines_single(
                    det_session, patch, long_side=tile, core_thresh=core_thresh, score_thresh=score_thresh, min_h_px=min_h_px
                )
                for q, s in zip(tq, ts):
                    q_off = q.copy()
                    q_off[:, 0] += float(x0_eff)
                    q_off[:, 1] += float(y0_eff)
                    all_q.append(q_off)
                    all_s.append(s)
            if y1 >= orig_h:
                break
        if all_q:
            quads, scores = _nms_quads(all_q, all_s, iou_thresh=0.48)

    return quads, scores


def warp_line(
    image: np.ndarray,
    quad: np.ndarray,
    *,
    pad_x: float = 0.045,
    pad_y: float = 0.055,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Rectify a line, or return None when its corners cannot define a warp."""
    q = order_quad(quad)
    # Clipping a detection at a page edge can collapse two corners into one.
    if not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return None
    top_w = float(np.linalg.norm(q[1] - q[0]))
    bot_w = float(np.linalg.norm(q[2] - q[3]))
    left_h = float(np.linalg.norm(q[3] - q[0]))
    right_h = float(np.linalg.norm(q[2] - q[1]))

    width = max(4, int(round(max(top_w, bot_w))))
    height = max(4, int(round(max(left_h, right_h))))
    px = max(1.0, round(height * pad_x))
    py = max(1.0, round(height * pad_y))
    out_w = int(round(width + 2.0 * px))
    out_h = int(round(height + 2.0 * py))

    dst = np.float32([
        [px, py],
        [px + width - 1.0, py],
        [px + width - 1.0, py + height - 1.0],
        [px, py + height - 1.0],
    ])
    mat = cv2.getPerspectiveTransform(q, dst)
    try:
        inv_mat = np.linalg.inv(mat).astype(np.float32)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(inv_mat).all():
        return None
    crop = cv2.warpPerspective(
        image,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if out_h > 1.8 * out_w:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rot_inv = np.float32([
            [0.0, -1.0, float(out_w - 1)],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        inv_mat = (inv_mat @ rot_inv).astype(np.float32)

    return crop, inv_mat
