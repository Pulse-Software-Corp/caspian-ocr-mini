"""Minimal quickstart example for Caspian OCR Mini."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pulse_caspian_ocr import CaspianOCRMini


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/quickstart.py <image_or_pdf_path> [precision=balanced]")
        raise SystemExit(2)

    input_path = Path(sys.argv[1])
    precision = sys.argv[2] if len(sys.argv) > 2 else "balanced"

    ocr = CaspianOCRMini(precision=precision, threads=4)
    try:
        result = ocr.read_file(input_path, dpi=200, pdf_mode="ocr")
    finally:
        ocr.close()

    print(f"Model: {result['model']} | Pages: {result['page_count']}")
    for page in result["pages"]:
        print(f"\n--- Page {page['page_number']} ({page['source']}, {page['ms']} ms, {len(page['words'])} words) ---")
        print(page["text"][:1000])
        if page["words"]:
            print("\nFirst 3 word boxes:")
            print(json.dumps(page["words"][:3], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
