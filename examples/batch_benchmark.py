"""Multi-process CPU throughput benchmark for Caspian OCR Mini.

Demonstrates steady-state multi-core CPU throughput using `ProcessPoolExecutor`
with 1 ONNX Runtime thread per worker process (one engine per process).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import statistics
import time
from typing import Any

from pulse_caspian_ocr import CaspianOCRMini

_WORKER_OCR: Any = None


def _init_worker(precision: str, model_dir: str | None, repo_id: str) -> None:
    global _WORKER_OCR
    _WORKER_OCR = CaspianOCRMini(
        precision=precision,
        threads=1,
        det_long_side="auto",
        auto_orient="auto",
        model_dir=model_dir,
        repo_id=repo_id,
    )


def _process_one(path_str: str) -> tuple[str, float, int]:
    res = _WORKER_OCR.read_file(path_str, dpi=200, max_pages=1, pdf_mode="ocr")
    p0 = res["pages"][0]
    return path_str, float(p0["ms"]), len(p0["words"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark multi-process CPU throughput for Caspian OCR Mini.")
    ap.add_argument("inputs", nargs="+", type=Path, help="One or more image/PDF files to benchmark")
    ap.add_argument("--precision", choices=["int8", "balanced", "fp32"], default="balanced")
    ap.add_argument("--workers", type=int, default=4, help="Number of worker processes (set to physical/logical cores)")
    ap.add_argument("--repeats", type=int, default=4, help="Repeat input list N times for steady-state measurement")
    ap.add_argument("--model-dir", type=str, default=None, help="Optional local directory with ONNX artifacts")
    ap.add_argument("--repo-id", default="pulse-ai/Caspian-OCR-Mini")
    args = ap.parse_args()

    job_paths = [str(p) for p in args.inputs] * max(1, int(args.repeats))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.precision, args.model_dir, args.repo_id),
    ) as ex:
        # Submit a warmup batch before timing the input list.
        list(ex.map(_process_one, [job_paths[0]] * args.workers))
        t0 = time.perf_counter()
        results = list(ex.map(_process_one, job_paths))
        wall = time.perf_counter() - t0

    latencies = [r[1] for r in results]
    pps = len(results) / max(1e-6, wall)
    print(f"Precision={args.precision} | Workers={args.workers} | Pages={len(results)} | Wall={wall:.2f}s")
    print(f"Throughput: {pps:.2f} pages/sec ({1000.0 / pps:.1f} ms/page amortized)")
    print(f"Per-worker p50: {statistics.median(latencies):.1f} ms | mean: {statistics.mean(latencies):.1f} ms")


if __name__ == "__main__":
    main()
