"""Command-line interface for Caspian OCR Mini."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import DEFAULT_HF_REPO, CaspianOCRMini, __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pulse-caspian-ocr",
        description="Word-level OCR on CPU or CUDA with optional PDF text extraction.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("input", type=Path, help="Path to input image or PDF file")
    parser.add_argument("--precision", choices=["int8", "balanced", "fp32"], default="balanced", help="CPU profile. CUDA uses FP32 for balanced and fp32")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread budget")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Execution device (cpu or cuda)")
    parser.add_argument("--det-long-side", default="auto", help="Max detection input side in pixels or 'auto'")
    parser.add_argument("--auto-orient", choices=["always", "auto", "off"], default="auto", help="Page orientation mode")
    parser.add_argument("--pdf-mode", choices=["ocr", "hybrid"], default="ocr", help="PDF handling mode")
    parser.add_argument("--dpi", type=int, default=200, help="PDF rasterization DPI")
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum PDF pages to process")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="Hugging Face repo for model weights")
    parser.add_argument("--model-dir", type=Path, default=None, help="Optional local directory with ONNX artifacts")
    parser.add_argument(
        "--verify-weights", action="store_true",
        help="Check local or mirrored files against the release manifest (automatic for the default Hub repo)",
    )
    parser.add_argument("--format", choices=["json", "text"], default="json", help="Output format")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Optional output file path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error("input must be a regular file")
    if args.output is not None and (
        args.output.resolve() == args.input.resolve()
        or (args.output.exists() and args.output.samefile(args.input))
    ):
        parser.error("output must differ from the input file")
    if min(args.dpi, args.threads, args.max_pages) <= 0:
        parser.error("dpi, threads and max-pages must be positive")
    if args.det_long_side.lower() != "auto":
        try:
            if int(args.det_long_side) <= 0:
                raise ValueError
        except ValueError:
            parser.error("det-long-side must be 'auto' or a positive integer")
    if args.device == "cuda" and args.precision == "int8":
        parser.error("INT8 targets CPU. Select balanced or fp32 for CUDA.")
    engine = CaspianOCRMini(
        precision=args.precision,
        threads=args.threads,
        device=args.device,
        det_long_side=args.det_long_side,
        auto_orient=args.auto_orient,
        repo_id=args.repo_id,
        model_dir=args.model_dir,
        verify_weights=args.verify_weights,
    )
    try:
        result = engine.read_file(
            args.input,
            dpi=args.dpi,
            max_pages=args.max_pages,
            pdf_mode=args.pdf_mode,
        )
    finally:
        engine.close()

    if args.format == "text":
        payload = "\n\n".join(page.get("text", "") for page in result["pages"])
    else:
        payload = json.dumps(result, ensure_ascii=False, indent=2)

    if args.output is not None:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        sys.stdout.write(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
