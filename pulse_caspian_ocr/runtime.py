"""ONNX Runtime inference for Caspian OCR Mini."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
import onnxruntime as ort

from .align import ctc_greedy_decode, deduplicate_words, frames_to_words
from .confidence import LogisticConfidence
from .detector import (
    deskew_gray,
    detect_lines,
    estimate_continuous_skew,
    predict_orientation_probs,
    rotate_points,
    warp_line,
)
from .reading_order import order_words, words_to_text

_REC_HEIGHT = 48
_ROUTER_H = 32
_ROUTER_MAX_W = 256
_DOMAIN_NAMES = ("latin", "hw", "cjk", "world")


_RecResult = tuple[list[tuple[str, int, int, float]], float, float, bool]
_CUDA_WIDTH_STEP = 32


def _cuda_width(width: int) -> int:
    # Never crop a custom width that exceeds the standard CJK cap.
    return ((width + _CUDA_WIDTH_STEP - 1) // _CUDA_WIDTH_STEP) * _CUDA_WIDTH_STEP


def _create_session(model_path: str, intra_threads: int, device: str = "cpu") -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    try:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    except Exception:
        pass
    if device == "cuda":
        if hasattr(ort, "preload_dlls"):
            # ORT 1.21+ can locate CUDA libraries supplied by Python packages.
            ort.preload_dlls()
        else:
            # Earlier ORT releases need shared objects loaded before creating
            # the provider when CUDA is packaged inside a PyTorch installation.
            # A system CUDA installation can supply the same libraries directly.
            try:
                importlib.import_module("torch")
            except (ImportError, OSError):
                pass
        # Dynamic shapes can trigger costly heuristic plan rebuilds on newer
        # cuDNN frontends. Keep the measured 1.19 path and bound search elsewhere.
        algorithm = "HEURISTIC" if ort.__version__.startswith("1.19.") else "DEFAULT"
        providers: list[Any] = [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": algorithm}),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider failed to initialize. Check onnxruntime-gpu, CUDA and cuDNN versions and library paths.")
    return session


def _preprocess_rec(gray_crop: np.ndarray, *, max_width: int = 1408) -> tuple[np.ndarray, int]:
    h, w = gray_crop.shape[:2]
    nw = max(16, min(max_width, int(round(w * float(_REC_HEIGHT) / max(1, h)))))
    interp = cv2.INTER_AREA if h > _REC_HEIGHT else cv2.INTER_LINEAR
    resized = cv2.resize(gray_crop, (nw, _REC_HEIGHT), interpolation=interp)
    tensor = (resized.astype(np.float32) * (1.0 / 127.5) - 1.0)[None, :, :]
    return tensor, nw


def _preprocess_router(gray_crop: np.ndarray) -> np.ndarray:
    h, w = gray_crop.shape[:2]
    nw = max(16, min(_ROUTER_MAX_W, int(round(w * float(_ROUTER_H) / max(1, h)))))
    interp = cv2.INTER_AREA if h > _ROUTER_H else cv2.INTER_LINEAR
    resized = cv2.resize(gray_crop, (nw, _ROUTER_H), interpolation=interp)
    arr = np.ones((1, _ROUTER_H, _ROUTER_MAX_W), dtype=np.float32)
    arr[0, :, :nw] = resized.astype(np.float32) * (1.0 / 127.5) - 1.0
    return arr


class CaspianOCRMiniRuntime:
    """Thread-safe CPU-first ONNX pipeline with lazy specialist routing and continuous deskew."""

    def __init__(
        self,
        *,
        det_path: str,
        ori_path: str | None,
        router_path: str | None,
        specialist_resolver: Callable[[str], tuple[Path, Path]],
        confidence_model: LogisticConfidence | None = None,
        threads: int = 4,
        device: str = "cpu",
        det_long_side: int | str = "auto",
        auto_orient: str = "auto",
        deskew: bool = True,
        max_line_width: int = 1408,
        det_core_thresh: float = 0.42,
        det_score_thresh: float = 0.48,
        router_sure_thresh: float = 0.86,
    ) -> None:
        cv2.setNumThreads(1)
        self.threads = max(1, int(threads))
        self.device = str(device).lower().strip()
        self.det_long_side: int | str = "auto" if str(det_long_side).lower() == "auto" else int(det_long_side)
        self.auto_orient = str(auto_orient)
        self.deskew = bool(deskew)
        self.max_line_width = int(max_line_width)
        self.det_core_thresh = float(det_core_thresh)
        self.det_score_thresh = float(det_score_thresh)
        self.router_sure_thresh = float(router_sure_thresh)
        self.confidence_model = confidence_model
        self._specialist_resolver = specialist_resolver
        self._spec_lock = threading.Lock()

        self.det_sess = _create_session(det_path, self.threads, device=self.device)
        self.ori_sess = (
            _create_session(ori_path, min(self.threads, 2), device="cpu")
            if (ori_path and self.auto_orient != "off")
            else None
        )
        self.router_sess = (
            _create_session(router_path, min(self.threads, 2), device="cpu")
            if router_path
            else None
        )
        self._router_input_name = self.router_sess.get_inputs()[0].name if self.router_sess else ""

        self._num_workers = 1 if self.device == "cuda" else min(self.threads, 4)
        self._rec_intra = 1 if self._num_workers > 1 else self.threads
        self._executor = ThreadPoolExecutor(max_workers=self._num_workers) if self._num_workers > 1 else None

        # Load Latin eagerly and the other specialists on first use.
        self._rec_pools: dict[str, list[ort.InferenceSession]] = {}
        self._rec_inputs: dict[str, str] = {}
        self._rec_vocabs: dict[str, list[str]] = {}
        self._rec_rtl: dict[str, bool] = {}
        self._ensure_specialist("latin")

    def _ensure_specialist(self, domain: str) -> None:
        # Publish the pool last, after its vocabulary and input metadata are ready.
        with self._spec_lock:
            if domain in self._rec_pools:
                return
            model_p, vocab_p = self._specialist_resolver(domain)
            vobj = json.loads(vocab_p.read_text(encoding="utf-8"))
            vocab = vobj.get("idx2ch")
            if not isinstance(vocab, list) or not vocab or not all(isinstance(ch, str) for ch in vocab):
                raise ValueError(f"Invalid vocabulary for {domain}")
            pool = [
                _create_session(str(model_p), self._rec_intra, device=self.device)
                for _ in range(self._num_workers)
            ]
            self._rec_inputs[domain] = pool[0].get_inputs()[0].name
            self._rec_vocabs[domain] = vocab
            self._rec_rtl[domain] = bool(vobj.get("rtl_visual_ltr", False))
            self._rec_pools[domain] = pool

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def detect_gray(self, gray: np.ndarray, *, single_scale: int | None = None) -> list[np.ndarray]:
        quads, _ = detect_lines(
            self.det_sess,
            gray,
            long_side=single_scale if single_scale is not None else self.det_long_side,
            core_thresh=self.det_core_thresh,
            score_thresh=self.det_score_thresh,
        )
        return quads

    def _run_cuda_batches(
        self, items: list[dict[str, Any]], order: list[int]
    ) -> dict[tuple[int, str], _RecResult]:
        """Batch page-local candidates. Route arbitration still uses the original order."""
        groups: dict[tuple[str, int], list[int]] = {}
        for idx in order:
            item = items[idx]
            for domain in item["routes"]:
                groups.setdefault((domain, _cuda_width(item["nw"])), []).append(idx)

        results = {}
        for (domain, width), indices in groups.items():
            # Bound activation memory on long lines and large vocabularies.
            size = min(32, max(1, 16384 // width))
            session = self._rec_pools[domain][0]
            for start in range(0, len(indices), size):
                chunk = indices[start : start + size]
                batch = np.ones((len(chunk), 1, _REC_HEIGHT, width), dtype=np.float32)
                for row, idx in enumerate(chunk):
                    item = items[idx]
                    batch[row, :, :, : item["nw"]] = item["arr"]
                ids, scores = session.run(None, {self._rec_inputs[domain]: batch})
                for row, idx in enumerate(chunk):
                    results[idx, domain] = self._decode_line(
                        domain, ids[row], scores[row], items[idx]["nw"]
                    )
        return results

    def _decode_line(self, domain: str, ids: np.ndarray, scores: np.ndarray, nw: int) -> _RecResult:
        # Ignore padded frames in both the transcript and inverse polygon mapping.
        valid = max(1, min(len(ids), (nw + 3) // 4))
        _, events = ctc_greedy_decode(ids, scores, self._rec_vocabs[domain], valid)
        mean_sc = float(np.mean([ev[3] for ev in events])) if events else 0.0
        return events, mean_sc, min(float(len(ids)), nw / 4.0), self._rec_rtl[domain]

    def _run_rec_one(self, domain: str, worker_idx: int, arr: np.ndarray, nw: int) -> _RecResult:
        sess = self._rec_pools[domain][worker_idx]
        inp_name = self._rec_inputs[domain]
        pad_w = max(32, int(math.ceil(nw / 4.0) * 4))
        batch = np.ones((1, 1, _REC_HEIGHT, pad_w), dtype=np.float32)
        batch[0, :, :, :nw] = arr
        ids, sc = sess.run(None, {inp_name: batch})
        return self._decode_line(domain, ids[0], sc[0], nw)

    def recognize_quads(
        self,
        gray_page: np.ndarray,
        quads: list[np.ndarray],
        *,
        force_domain: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """Recognize an explicit list of line quadrilaterals on a grayscale page."""
        if not quads:
            return [], 1.0

        u_h, u_w = gray_page.shape[:2]
        raw_crops: list[tuple[np.ndarray, np.ndarray]] = []
        for quad in quads:
            warped = warp_line(gray_page, quad)
            if warped is None:
                continue
            crop, inv_h = warped
            if crop.shape[0] < 4 or crop.shape[1] < 4:
                continue
            raw_crops.append((crop, inv_h))
        if not raw_crops:
            return [], 1.0

        # Batched line routing with page-level script/HW consistency prior
        needed_domains: set[str] = {"latin"}
        route_lists: list[list[str]] = [["latin"] for _ in raw_crops]
        if force_domain is not None:
            dom = force_domain
            route_lists = [[dom] for _ in raw_crops]
            needed_domains.add(dom)
        elif self.router_sess is not None:
            rt_batch = np.stack([_preprocess_router(c) for c, _ in raw_crops], axis=0)
            probs = self.router_sess.run(None, {self._router_input_name: rt_batch})[0]
            # Page-level script/HW majority priors keep short headers/numbers on the right specialist.
            hw_frac = float(np.mean(probs[:, 1] >= 0.45)) if len(probs) >= 4 else 0.0
            cjk_frac = float(np.mean(probs[:, 2] >= 0.45)) if len(probs) >= 4 else 0.0
            world_frac = float(np.mean(probs[:, 3] >= 0.45)) if len(probs) >= 4 else 0.0
            for ri, p in enumerate(probs):
                c0 = int(np.argmax(p))
                p0 = float(p[c0])
                d0 = _DOMAIN_NAMES[c0]
                if d0 in ("cjk", "world") and p0 >= 0.40:
                    routes = [d0]
                elif cjk_frac >= 0.28 and float(p[2]) >= 0.14:
                    routes = ["cjk"]
                elif world_frac >= 0.28 and float(p[3]) >= 0.18:
                    routes = ["world"]
                elif d0 == "hw" and (p0 >= 0.60 or (hw_frac >= 0.55 and p0 >= 0.38)):
                    routes = ["hw"]
                elif d0 == "latin" and p0 >= 0.72:
                    routes = ["latin"]
                elif hw_frac >= 0.60 and float(p[1]) >= 0.30:
                    routes = ["hw"]
                else:
                    routes = [d0]
                    if d0 != "latin":
                        routes.append("latin")
                    elif float(p[1]) >= 0.25:
                        routes.append("hw")
                route_lists[ri] = routes
                for d in routes:
                    needed_domains.add(d)

        # Resolve each specialist once before dispatching the page.
        for domain in sorted(needed_domains):
            self._ensure_specialist(domain)
        items: list[dict[str, Any]] = []
        for (crop, inv_h), kept in zip(raw_crops, route_lists):
            # Allow a wider input for long CJK lines.
            lw_cap = 2048 if "cjk" in kept else self.max_line_width
            arr, nw = _preprocess_rec(crop, max_width=lw_cap)
            items.append({
                "arr": arr,
                "nw": nw,
                "crop": crop,
                "crop_h": crop.shape[0],
                "crop_w": crop.shape[1],
                "inv_h": inv_h,
                "routes": kept,
            })

        order = sorted(range(len(items)), key=lambda idx: items[idx]["nw"])

        cuda_results = self._run_cuda_batches(items, order) if self.device == "cuda" else None

        def _worker(worker_idx: int, indices: list[int]) -> tuple[list[dict[str, Any]], list[float]]:
            local_words: list[dict[str, Any]] = []
            local_scores: list[float] = []
            for idx in indices:
                it = items[idx]
                best_ev: list[tuple[str, int, int, float]] = []
                best_sc = -1.0
                best_tf = 1.0
                best_rtl = False
                best_dom = "latin"
                for dom in it["routes"]:
                    if cuda_results is None:
                        ev, sc, tf, rtl = self._run_rec_one(dom, worker_idx, it["arr"], it["nw"])
                    else:
                        ev, sc, tf, rtl = cuda_results[idx, dom]
                    if ev and sc > best_sc:
                        best_ev, best_sc, best_tf, best_rtl, best_dom = ev, sc, tf, rtl, dom
                if best_ev:
                    local_scores.append(best_sc)
                    local_words.extend(
                        frames_to_words(
                            best_ev,
                            total_frames=best_tf,
                            crop_width=it["crop_w"],
                            crop_height=it["crop_h"],
                            inv_homography=it["inv_h"],
                            page_width=u_w,
                            page_height=u_h,
                            confidence_model=self.confidence_model,
                            crop_gray=it["crop"],
                            rtl_visual_ltr=best_rtl,
                            is_handwriting=(best_dom == "hw"),
                        )
                    )
            return local_words, local_scores

        words_all: list[dict[str, Any]] = []
        line_scores: list[float] = []
        if self._executor is not None and len(order) >= 2:
            buckets = [order[i :: self._num_workers] for i in range(self._num_workers)]
            futs = [self._executor.submit(_worker, wi, bkt) for wi, bkt in enumerate(buckets) if bkt]
            for fut in futs:
                ws, scs = fut.result()
                words_all.extend(ws)
                line_scores.extend(scs)
        else:
            ws, scs = _worker(0, order)
            words_all.extend(ws)
            line_scores.extend(scs)

        mean_score = float(np.mean(line_scores)) if line_scores else 1.0
        return words_all, mean_score

    def _quick_score_orientation(self, gray: np.ndarray) -> float:
        """Fast 3-line specialist-routed optical verification score for non-zero orientations."""
        qs = self.detect_gray(gray, single_scale=512)
        if not qs:
            return 0.0
        # Prefer horizontal text lines (width > height) so 90/270 sideways pages score clearly lower.
        horiz = [q for q in qs if (q[:, 0].max() - q[:, 0].min()) >= 1.2 * max(1.0, q[:, 1].max() - q[:, 1].min())]
        pick = horiz if len(horiz) >= 2 else qs
        qs_sorted = sorted(pick, key=lambda q: -float(np.linalg.norm(q[1] - q[0])))[:3]
        ws, sc = self.recognize_quads(gray, qs_sorted)
        if not ws:
            return 0.0
        horiz_ratio = len(horiz) / float(max(1, len(qs)))
        return sc * (0.75 + 0.25 * horiz_ratio)

    def read_page(self, image_bgr: np.ndarray) -> tuple[list[dict[str, Any]], str, float]:
        """Run end-to-end word-level OCR on a BGR (or grayscale) page image."""
        t0 = time.perf_counter()
        orig_h, orig_w = image_bgr.shape[:2]
        gray0 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr

        # 1. 4-way orientation correction — optically verified only when non-zero or low upright confidence.
        rot_k = 0
        upright = gray0
        if self.ori_sess is not None and self.auto_orient != "off":
            probs = predict_orientation_probs(self.ori_sess, gray0)
            pred_k = int(np.argmax(probs))
            pred_p = float(probs[pred_k])
            if pred_k != 0 and pred_p >= 0.48:
                cand_g = np.ascontiguousarray(np.rot90(gray0, pred_k))
                sc_cand = self._quick_score_orientation(cand_g)
                sc_orig = self._quick_score_orientation(gray0)
                if sc_cand > sc_orig + 0.035:
                    rot_k = pred_k
                    upright = cand_g
            elif pred_k == 0 and pred_p < 0.55:
                alt_k = 1 + int(np.argmax(probs[1:]))
                if float(probs[alt_k]) >= 0.25:
                    cand_g = np.ascontiguousarray(np.rot90(gray0, alt_k))
                    sc_cand = self._quick_score_orientation(cand_g)
                    sc_orig = self._quick_score_orientation(gray0)
                    if sc_cand > sc_orig + 0.06:
                        rot_k = alt_k
                        upright = cand_g

        rot_h, rot_w = upright.shape[:2]

        # 2. Fast continuous ±45° deskew (handles skewed scans cleanly without touching 0° pages!)
        inv_deskew: np.ndarray | None = None
        if self.deskew:
            skew_deg = estimate_continuous_skew(upright)
            if abs(skew_deg) >= 1.5:
                upright, inv_deskew = deskew_gray(upright, skew_deg)

        # 3. Adaptive multi-scale detection + batched specialist routing & recognition
        quads = self.detect_gray(upright)
        if not quads:
            return [], "", 1000.0 * (time.perf_counter() - t0)

        words_raw, _ = self.recognize_quads(upright, quads)
        if not words_raw:
            return [], "", 1000.0 * (time.perf_counter() - t0)

        # 4. Order words before projecting them back to the original page.
        words = order_words(deduplicate_words(words_raw, iou_thresh=0.78))
        text = words_to_text(words, dehyphenate=True)

        # 5. Project polygons back through inverse deskew -> inverse 90°-multiple rotation
        if inv_deskew is not None or rot_k != 0:
            for word in words:
                poly = np.asarray(word["polygon"], dtype=np.float32)
                if inv_deskew is not None:
                    poly = cv2.transform(poly[None, :, :], inv_deskew)[0]
                    poly[:, 0] = np.clip(poly[:, 0], 0.0, float(rot_w - 1))
                    poly[:, 1] = np.clip(poly[:, 1], 0.0, float(rot_h - 1))
                if rot_k != 0:
                    poly = rotate_points(poly, -rot_k, rot_h, rot_w)
                poly[:, 0] = np.clip(poly[:, 0], 0.0, float(orig_w - 1))
                poly[:, 1] = np.clip(poly[:, 1], 0.0, float(orig_h - 1))
                word["polygon"] = [[round(float(px), 2), round(float(py), 2)] for px, py in poly]
                word["bbox"] = [
                    round(float(poly[:, 0].min()), 2),
                    round(float(poly[:, 1].min()), 2),
                    round(float(poly[:, 0].max()), 2),
                    round(float(poly[:, 1].max()), 2),
                ]

        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        return words, text, elapsed_ms
