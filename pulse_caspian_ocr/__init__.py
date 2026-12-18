"""Caspian OCR Mini word-level OCR."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .artifacts import DEFAULT_HF_REPO, MODEL_REVISION, resolve_artifact
from .confidence import LogisticConfidence
from .runtime import CaspianOCRMiniRuntime

__version__ = "1.0.3"
MODEL_ID = "caspian-ocr-mini"
MODEL_VERSION = "1.0.0"
CODE_LICENSE = "Apache-2.0"
WEIGHTS_LICENSE = "Pulse-Open-Weights-Model-License-1.2"


def _check_installation() -> None:
    """Detect competing owners of the runtime or SDK namespace before a download."""
    for first, second in (("onnxruntime", "onnxruntime-gpu"), ("pulse-caspian-ocr", "pulse-caspian-ocr-cuda")):
        try:
            version(first)
            version(second)
        except PackageNotFoundError:
            continue
        raise RuntimeError(
            f"{first} and {second} share a module. Install only one in a fresh environment."
        )


class CaspianOCRMini:
    """Recognize words on images and PDF pages with ONNX Runtime.

    The default Hub snapshot is pinned and checked against the packaged manifest.
    For a local directory or custom repository, set verify_weights=True to require
    the official bytes. On-demand profiles must contain every requested file.
    """

    def __init__(
        self,
        *,
        precision: str = "balanced",
        threads: int = 4,
        device: str = "cpu",
        det_long_side: int | str = "auto",
        det_core_thresh: float = 0.42,
        det_score_thresh: float = 0.48,
        det_box_thresh: float | None = None,
        auto_orient: str = "auto",
        deskew: bool = True,
        router_sure_thresh: float = 0.86,
        repo_id: str = DEFAULT_HF_REPO,
        model_dir: str | Path | None = None,
        verify_weights: bool | None = None,
    ) -> None:
        if precision not in ("int8", "balanced", "fp32"):
            raise ValueError(f"precision must be 'int8', 'balanced', or 'fp32', got {precision!r}")
        if auto_orient not in ("always", "auto", "off"):
            raise ValueError(f"auto_orient must be 'always', 'auto', or 'off', got {auto_orient!r}")
        if device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")

        if device == "cuda" and precision == "int8":
            raise ValueError("INT8 models target CPU. Use precision='balanced' or 'fp32' for CUDA.")
        self.requested_precision = precision
        self.precision = "fp32" if device == "cuda" else precision
        if int(threads) <= 0:
            raise ValueError("threads must be positive")
        self.threads = int(threads)
        self.device = device
        self.det_long_side: int | str = "auto" if str(det_long_side).lower() == "auto" else int(det_long_side)
        self.det_core_thresh = float(det_core_thresh)
        self.det_score_thresh = float(det_box_thresh if det_box_thresh is not None else det_score_thresh)
        if self.det_long_side != "auto" and self.det_long_side <= 0:
            raise ValueError("det_long_side must be 'auto' or positive")
        if not all(math.isfinite(v) for v in (self.det_core_thresh, self.det_score_thresh)):
            raise ValueError("Detection thresholds must be finite")
        _check_installation()
        self.auto_orient = auto_orient
        self.deskew = bool(deskew)
        self.repo_id = repo_id
        self.model_dir = Path(model_dir) if model_dir is not None else None

        official = self.model_dir is None and self.repo_id == DEFAULT_HF_REPO
        self.verify_weights = official or bool(verify_weights)
        core = self._resolve_core()
        conf_model = LogisticConfidence.from_file(core["conf_logistic"])

        self._runtime = CaspianOCRMiniRuntime(
            det_path=str(core["det"]),
            ori_path=str(core["ori"]) if (auto_orient != "off" and core.get("ori")) else None,
            router_path=str(core["router"]) if core.get("router") else None,
            specialist_resolver=self._resolve_specialist,
            confidence_model=conf_model,
            threads=self.threads,
            device=self.device,
            det_long_side=self.det_long_side,
            auto_orient=self.auto_orient,
            deskew=self.deskew,
            det_core_thresh=self.det_core_thresh,
            det_score_thresh=self.det_score_thresh,
            router_sure_thresh=router_sure_thresh,
        )

    def _get_file(self, filename: str) -> Path:
        return resolve_artifact(
            filename, model_dir=self.model_dir, repo_id=self.repo_id, verify=self.verify_weights
        )

    def _resolve_core(self) -> dict[str, Path]:
        det_name = "det_int8.onnx" if self.precision == "int8" else "det_fp32.onnx"
        core = {"det": self._get_file(det_name)}
        if self.auto_orient != "off":
            core["ori"] = self._get_file("ori.onnx")
        core["router"] = self._get_file("router.onnx")
        core["conf_logistic"] = self._get_file("conf_logistic.json")
        return core

    def _resolve_specialist(self, domain: str) -> tuple[Path, Path]:
        suffix = "fp32" if self.precision == "fp32" else "int8"
        return self._get_file(f"rec_{domain}_{suffix}.onnx"), self._get_file(f"vocab_{domain}.json")

    def close(self) -> None:
        self._runtime.close()

    def read_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Run optical word-level OCR on a single BGR (or grayscale) numpy image."""
        if not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8 or image_bgr.size == 0:
            raise ValueError("Expected a nonempty uint8 image")
        if image_bgr.ndim != 2 and not (image_bgr.ndim == 3 and image_bgr.shape[2] in (3, 4)):
            raise ValueError("Expected a grayscale, BGR or BGRA image")
        h, w = image_bgr.shape[:2]
        words, text, elapsed_ms = self._runtime.read_page(image_bgr)
        return {
            "width": int(w),
            "height": int(h),
            "source": "optical_ocr",
            "ms": round(float(elapsed_ms), 1),
            "text": text,
            "words": words,
        }

    def read_file(
        self,
        path: str | Path,
        *,
        dpi: int = 200,
        max_pages: int = 100,
        pdf_mode: str = "ocr",
    ) -> dict[str, Any]:
        """Read an image or PDF file into structured page and word outputs."""
        mode = str(pdf_mode or "ocr").lower().strip()
        if mode not in ("ocr", "hybrid"):
            raise ValueError(f"pdf_mode must be 'ocr' or 'hybrid', got {pdf_mode!r}")

        if int(dpi) <= 0 or int(max_pages) <= 0:
            raise ValueError("dpi and max_pages must both be positive")
        file_path = Path(path)
        raw = file_path.read_bytes()
        if not raw:
            raise ValueError(f"Empty input file: {file_path}")
        pages_out: list[dict[str, Any]] = []

        if file_path.suffix.lower() == ".pdf" or raw[:5] == b"%PDF-":
            try:
                import pypdfium2 as pdfium
            except ImportError as exc:
                raise ImportError(
                    "PDF input requires the optional dependency 'pypdfium2'. "
                    "Install the PDF extra for your distribution or run pip install pypdfium2."
                ) from exc

            from .pdf_hybrid import read_pdf_page_hybrid

            scale = float(dpi) / 72.0
            pdf = pdfium.PdfDocument(raw)
            try:
                try:
                    pdf.init_forms()
                except Exception:
                    pass
                for page_idx in range(min(len(pdf), int(max_pages))):
                    page = pdf[page_idx]
                    try:
                        if mode == "hybrid":
                            res = read_pdf_page_hybrid(page, self._runtime, dpi=dpi)
                        else:
                            pil_im = page.render(scale=scale).to_pil().convert("RGB")
                            bgr = cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)
                            res = self.read_image(bgr)
                        res["page_number"] = page_idx + 1
                        pages_out.append(res)
                    finally:
                        page.close()
            finally:
                pdf.close()
        else:
            image_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError(f"Failed to decode image file: {file_path}")
            res = self.read_image(image_bgr)
            res["page_number"] = 1
            pages_out.append(res)

        return {
            "model": MODEL_ID,
            "model_version": MODEL_VERSION,
            "sdk_version": __version__,
            "precision": self.precision,
            "code_license": CODE_LICENSE,
            "weights_license": WEIGHTS_LICENSE,
            "pdf_mode": mode,
            "page_count": len(pages_out),
            "pages": pages_out,
        }


__all__ = [
    "CaspianOCRMini",
    "CODE_LICENSE",
    "WEIGHTS_LICENSE",
    "DEFAULT_HF_REPO",
    "MODEL_REVISION",
    "MODEL_ID",
    "MODEL_VERSION",
    "__version__",
]
