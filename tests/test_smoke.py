"""Unit, geometry, RTL, deskew, and hygiene tests for pulse-caspian-ocr."""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np
import pytest

import pulse_caspian_ocr
from pulse_caspian_ocr import CaspianOCRMini
from pulse_caspian_ocr.align import (
    ctc_greedy_decode,
    deduplicate_words,
    frames_to_words,
    visual_to_logical_rtl_token,
)
from pulse_caspian_ocr.confidence import LogisticConfidence
from pulse_caspian_ocr.detector import (
    _decode_det_maps,
    deskew_gray,
    estimate_continuous_skew,
    order_quad,
    rotate_points,
)
from pulse_caspian_ocr.reading_order import order_words, words_to_text


def test_no_pytorch_or_agpl_loaded() -> None:
    assert "torch" not in sys.modules
    assert "fitz" not in sys.modules
    assert "pyclipper" not in sys.modules


def test_option_validation() -> None:
    with pytest.raises(ValueError):
        CaspianOCRMini(precision="bf16")
    with pytest.raises(ValueError):
        CaspianOCRMini(auto_orient="invalid")
    with pytest.raises(ValueError):
        CaspianOCRMini(device="tpu")


def test_ctc_decode_and_word_projection() -> None:
    vocab = ["", " ", "H", "e", "l", "o", "W", "r", "d"]
    ids = np.array([2, 2, 0, 3, 4, 0, 4, 5, 1, 6, 5, 7, 4, 8], dtype=np.int64)
    scores = np.full(len(ids), 0.95, dtype=np.float32)
    text, events = ctc_greedy_decode(ids, scores, vocab, len(ids))
    assert text == "Hello World"

    cal = LogisticConfidence(w_mean_logit=0.6, w_min_logit=0.4, bias=0.1)
    words = frames_to_words(
        events,
        total_frames=len(ids),
        crop_width=280,
        crop_height=40,
        inv_homography=np.eye(3, dtype=np.float32),
        page_width=1000,
        page_height=1000,
        confidence_model=cal,
    )
    assert [w["text"] for w in words] == ["Hello", "World"]
    assert words[0]["bbox"][2] <= words[1]["bbox"][0] + 15.0
    assert all(0.0 < w["confidence"] < 1.0 for w in words)


def test_reading_order_descender_two_column_and_rtl() -> None:
    line_words = [
        {"text": "If", "bbox": [10.0, 100.0, 28.0, 120.0], "confidence": 0.98},
        {"text": "you", "bbox": [34.0, 104.2, 68.0, 124.2], "confidence": 0.98},
        {"text": "have", "bbox": [74.0, 100.0, 118.0, 120.0], "confidence": 0.98},
        {"text": "to", "bbox": [124.0, 100.0, 144.0, 120.0], "confidence": 0.98},
        {"text": "travel", "bbox": [150.0, 100.0, 205.0, 120.0], "confidence": 0.98},
    ]
    ordered = order_words(list(reversed(line_words)))
    assert [w["text"] for w in ordered] == ["If", "you", "have", "to", "travel"]

    col_words = [
        {"text": "Paper", "bbox": [100.0, 5.0, 220.0, 25.0]},
        {"text": "Title", "bbox": [230.0, 5.0, 340.0, 25.0]},
        {"text": "L1", "bbox": [20.0, 40.0, 140.0, 60.0]},
        {"text": "R1", "bbox": [260.0, 40.0, 380.0, 60.0]},
        {"text": "L2", "bbox": [20.0, 70.0, 140.0, 90.0]},
        {"text": "R2", "bbox": [260.0, 70.0, 380.0, 90.0]},
        {"text": "L3", "bbox": [20.0, 100.0, 140.0, 120.0]},
        {"text": "R3", "bbox": [260.0, 100.0, 380.0, 120.0]},
        {"text": "Footer", "bbox": [150.0, 140.0, 280.0, 160.0]},
    ]
    col_ordered = order_words(col_words)
    assert [w["text"] for w in col_ordered] == ["Paper", "Title", "L1", "L2", "L3", "R1", "R2", "R3", "Footer"]
    assert words_to_text(col_ordered) == "Paper Title\nL1\nL2\nL3\nR1\nR2\nR3\nFooter"

    # Tight academic 2-column gutter
    tight_words = []
    for row_i in range(4):
        y0, y1 = 40.0 + row_i * 30.0, 60.0 + row_i * 30.0
        tight_words.append({"text": f"LA{row_i}", "bbox": [20.0, y0, 100.0, y1]})
        tight_words.append({"text": f"LB{row_i}", "bbox": [110.0, y0, 195.0, y1]})
        tight_words.append({"text": f"RA{row_i}", "bbox": [212.0, y0, 295.0, y1]})
        tight_words.append({"text": f"RB{row_i}", "bbox": [305.0, y0, 390.0, y1]})
    tight_ordered = order_words(tight_words)
    assert [w["text"] for w in tight_ordered] == [
        "LA0", "LB0", "LA1", "LB1", "LA2", "LB2", "LA3", "LB3",
        "RA0", "RB0", "RA1", "RB1", "RA2", "RB2", "RA3", "RB3",
    ]

    # Predominantly RTL line orders right-to-left logically
    rtl_words = [
        {"text": "العالم", "bbox": [40.0, 100.0, 120.0, 125.0]},
        {"text": "مرحبا", "bbox": [140.0, 100.0, 220.0, 125.0]},
    ]
    rtl_ord = order_words(rtl_words)
    assert [w["text"] for w in rtl_ord] == ["مرحبا", "العالم"]

    # Two-column layout with vertical divider bar '|' down the gutter must still read left column before right
    ruled_words = []
    for row_i in range(6):
        y0, y1 = 40.0 + row_i * 28.0, 60.0 + row_i * 28.0
        ruled_words.append({"text": f"L{row_i}a", "bbox": [20.0, y0, 110.0, y1]})
        ruled_words.append({"text": f"L{row_i}b", "bbox": [120.0, y0, 195.0, y1]})
        ruled_words.append({"text": "|", "bbox": [202.0, y0, 206.0, y1]})
        ruled_words.append({"text": f"R{row_i}a", "bbox": [215.0, y0, 300.0, y1]})
        ruled_words.append({"text": f"R{row_i}b", "bbox": [310.0, y0, 395.0, y1]})
    ruled_ord = order_words(ruled_words)
    ruled_nonbar = [w["text"] for w in ruled_ord if w["text"] != "|"]
    assert ruled_nonbar[:12] == [x for i in range(6) for x in (f"L{i}a", f"L{i}b")]
    assert ruled_nonbar[12:] == [x for i in range(6) for x in (f"R{i}a", f"R{i}b")]

    # Wrapped hyphenated line dehyphenation
    hyph_words = [
        {"text": "coordi-", "bbox": [10.0, 10.0, 80.0, 30.0]},
        {"text": "nation", "bbox": [10.0, 40.0, 80.0, 60.0]},
    ]
    assert words_to_text(hyph_words, dehyphenate=True) == "coordination"

    # Financial table (label | numeric columns) MUST read row-by-row, never vertically
    tbl_words = []
    for row_i in range(8):
        y0, y1 = 40.0 + row_i * 28.0, 60.0 + row_i * 28.0
        tbl_words.append({"text": f"Item{row_i}", "bbox": [20.0, y0, 120.0, y1]})
        tbl_words.append({"text": f"{10 + row_i}.50", "bbox": [220.0, y0, 290.0, y1]})
        tbl_words.append({"text": f"{20 + row_i}.75", "bbox": [340.0, y0, 410.0, y1]})
    tbl_ord = order_words(tbl_words)
    assert [w["text"] for w in tbl_ord[:6]] == ["Item0", "10.50", "20.75", "Item1", "11.50", "21.75"]


def test_decode_det_maps_and_continuous_deskew() -> None:
    # Synthetic line map: one line spanning x=[40..200], y=[60..80] in original 512x512 space
    # In H/2 x W/2 (256x256): x=[20..100], y_core=[33..37], y_top=30, y_bot=40
    out = np.zeros((3, 256, 256), dtype=np.float32)
    out[0, 33:38, 22:98] = 0.92
    ys = np.arange(33, 38, dtype=np.float32)[:, None]
    out[1, 33:38, 22:98] = ys - 30.0
    out[2, 33:38, 22:98] = 40.0 - ys
    quads, scores, med_h = _decode_det_maps(out, 512, 512, 512, 512)
    assert len(quads) == 1
    assert scores[0] > 0.9
    assert 15.0 <= med_h <= 25.0
    q = quads[0]
    assert abs(float(q[:, 1].min()) - 60.0) <= 3.0
    assert abs(float(q[:, 1].max()) - 80.0) <= 3.0

    # Continuous skew estimation on a synthetic 12-degree rotated multi-line page
    page = np.full((600, 500), 245, dtype=np.uint8)
    for y in range(80, 520, 36):
        cv2.rectangle(page, (60, y), (440, y + 10), 25, -1)
    assert abs(estimate_continuous_skew(page)) < 1.5
    M = cv2.getRotationMatrix2D((250.0, 300.0), -12.0, 1.0)
    skewed = cv2.warpAffine(page, M, (500, 600), borderValue=245)
    est = estimate_continuous_skew(skewed)
    assert 9.5 <= est <= 14.5
    rot, inv_M = deskew_gray(skewed, est)
    assert rot.shape[0] >= 500 and inv_M.shape == (2, 3)


def test_deduplicate_and_geometry_helpers() -> None:
    dups = [
        {"text": "Total", "bbox": [10.0, 10.0, 60.0, 30.0], "confidence": 0.72},
        {"text": "Total", "bbox": [11.0, 10.0, 60.0, 30.0], "confidence": 0.96},
    ]
    kept = deduplicate_words(dups)
    assert len(kept) == 1
    assert kept[0]["confidence"] == 0.96

    pts = np.float32([[10, 20], [50, 20], [50, 40], [10, 40]])
    ordered = order_quad(pts[[2, 0, 3, 1]])
    assert np.allclose(ordered, pts)
    roundtrip = rotate_points(rotate_points(pts, 1, 100, 200), -1, 200, 100)
    assert np.allclose(roundtrip, pts)


def test_logistic_confidence_monotonic() -> None:
    cal = LogisticConfidence(w_mean_logit=0.7, w_min_logit=0.3, bias=0.0)
    low = cal.score([0.4, 0.5, 0.45])
    high = cal.score([0.98, 0.99, 0.97])
    assert 0.0 < low < high < 1.0


def test_required_notices_and_reference_hygiene() -> None:
    root = pathlib.Path(pulse_caspian_ocr.__file__).resolve().parent.parent
    for rel in (
        "LICENSE",
        "LICENSE-CODE",
        "NOTICE",
        "THIRD_PARTY_LICENSES/APACHE-2.0.txt",
        "THIRD_PARTY_LICENSES/THIRD_PARTY_NOTICES.txt",
    ):
        assert (root / rel).is_file(), f"Missing required legal file: {rel}"

    # Check the package text and runtime module references.
    forbidden = ("pymupdf", "fitz", "s3" + "://", "torch.")
    for rel in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES/THIRD_PARTY_NOTICES.txt"):
        txt = (root / rel).read_text(encoding="utf-8").lower()
        for bad in forbidden:
            assert bad not in txt, f"Unexpected reference {bad!r} in {rel}"

    for py_file in (root / "pulse_caspian_ocr").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8").lower()
        assert "huggingface.co/" not in text, f"Hardcoded external HF URL in {py_file.name}"
        for bad in forbidden:
            assert bad not in text, f"Unexpected reference {bad!r} in {py_file.name}"


def test_rtl_word_reversal_and_horizontal_ink_trim() -> None:
    assert visual_to_logical_rtl_token("ابحرم") == "مرحبا"
    vocab = ["", " ", "م", "ر", "ح", "ب", "ا"]
    ids = np.array([6, 5, 4, 3, 2], dtype=np.int64)
    scores = np.full(len(ids), 0.96, dtype=np.float32)
    _, events = ctc_greedy_decode(ids, scores, vocab, len(ids))
    crop = np.full((32, 160), 255, dtype=np.uint8)
    crop[8:24, 30:130] = 20
    words = frames_to_words(
        events,
        total_frames=5.0,
        crop_width=160,
        crop_height=32,
        inv_homography=np.eye(3, dtype=np.float32),
        page_width=400,
        page_height=400,
        crop_gray=crop,
        rtl_visual_ltr=True,
    )
    assert len(words) == 1
    assert words[0]["text"] == "مرحبا"
    assert words[0]["bbox"][0] >= 25.0 and words[0]["bbox"][2] <= 135.0


def test_spatial_grid_deduplicate_words_exact_and_dense() -> None:
    from pulse_caspian_ocr.align import deduplicate_words

    words = []
    for row in range(40):
        for col in range(25):
            x0, y0 = float(col * 36), float(row * 22)
            words.append({"text": f"w{row}_{col}", "bbox": [x0, y0, x0 + 28.0, y0 + 14.0], "confidence": 0.95})
            if col % 5 == 0:
                words.append({"text": f"dup{row}_{col}", "bbox": [x0 + 0.5, y0 + 0.5, x0 + 27.5, y0 + 13.5], "confidence": 0.70})
    kept = deduplicate_words(words, iou_thresh=0.78)
    assert len(kept) == 1000
    assert all(not w["text"].startswith("dup") for w in kept)


def test_frames_to_words_vertical_trim_and_dark_mode() -> None:
    vocab = ["", " ", "2", "4", "0", "."]
    ids = np.array([2, 3, 4, 5, 4, 0, 4], dtype=np.int64)
    scores = np.full(len(ids), 0.98, dtype=np.float32)
    _, events = ctc_greedy_decode(ids, scores, vocab, len(ids))
    # Dark-mode crop (bright ink on dark background) with vertical padding
    crop = np.full((48, 180), 18, dtype=np.uint8)
    crop[12:34, 24:156] = 240
    words = frames_to_words(
        events,
        total_frames=7.0,
        crop_width=180,
        crop_height=48,
        inv_homography=np.eye(3, dtype=np.float32),
        page_width=300,
        page_height=200,
        crop_gray=crop,
    )
    assert len(words) == 1
    assert words[0]["text"] == "240.00"
    for px, py in words[0]["polygon"]:
        assert 0.0 <= px < 300.0 and 0.0 <= py < 200.0


def test_frames_to_words_right_edge_and_underline_alignment() -> None:
    # Simulate CTC leading-edge spikes (each character ~5 frames wide, px_per_frame=4.0)
    # Word 1: "Hi" spans x=[20..60], spikes H@5, i@10, SP@15; Word 2: "m" spans x=[80..108], spike m@20
    crop = np.full((48, 200), 250, dtype=np.uint8)
    crop[10:38, 20:60] = 25
    crop[14:36, 80:108] = 25
    # Add a full-width horizontal underline near the bottom that must not fuse the two words
    crop[42:44, :] = 30
    events = [("H", 5, 5, 0.99), ("i", 10, 10, 0.99), (" ", 15, 15, 0.99), ("m", 20, 20, 0.99)]
    words = frames_to_words(
        events,
        total_frames=50.0,
        crop_width=200,
        crop_height=48,
        inv_homography=np.eye(3, dtype=np.float32),
        page_width=200,
        page_height=48,
        crop_gray=crop,
    )
    assert [w["text"] for w in words] == ["Hi", "m"]
    # Neither word may be clipped short on the right, nor fused across the underline gap
    assert words[0]["bbox"][0] <= 22.0 and words[0]["bbox"][2] >= 58.0
    assert words[1]["bbox"][0] <= 82.0 and words[1]["bbox"][2] >= 105.0
    assert words[0]["bbox"][2] < words[1]["bbox"][0]


def test_collapsed_border_detection_skips_only_one_line():
    from pulse_caspian_ocr.detector import warp_line
    from pulse_caspian_ocr.runtime import CaspianOCRMiniRuntime

    gray = np.full((1312, 1088), 255, np.uint8)
    edge = np.float32([[107.26038, 1309.4375], [1085.434, 1161.205],
                       [1085.434, 1219.3239], [107.26038, 1309.4375]])
    assert warp_line(gray, edge) is None
    reader = CaspianOCRMiniRuntime.__new__(CaspianOCRMiniRuntime)
    assert reader.recognize_quads(gray, [edge]) == ([], 1.0)
    good = np.float32([[10, 20], [250, 20], [250, 55], [10, 55]])
    crop, inverse = warp_line(gray, good)
    assert crop.size and np.isfinite(inverse).all()


def test_unusable_warp_is_ignored(monkeypatch):
    from pulse_caspian_ocr.detector import warp_line

    gray = np.full((72, 280), 255, np.uint8)
    quad = np.float32([[10, 20], [250, 20], [250, 55], [10, 55]])
    monkeypatch.setattr(cv2, "getPerspectiveTransform", lambda *_: np.zeros((3, 3)))
    assert warp_line(gray, quad) is None
    quad[0, 0] = np.nan
    assert warp_line(gray, quad) is None


def test_clipped_line_preserves_next_crop(monkeypatch):
    from pulse_caspian_ocr import runtime

    class Routed(Exception):
        pass

    def route(crop):
        assert crop.shape[0] >= 4 and crop.shape[1] > crop.shape[0]
        raise Routed

    monkeypatch.setattr(runtime, "_preprocess_router", route)
    gray = np.full((80, 280), 255, np.uint8)
    clipped = np.float32([[10, 78], [200, 70], [200, 75], [10, 78]])
    normal = np.float32([[10, 20], [250, 20], [250, 55], [10, 55]])
    reader = runtime.CaspianOCRMiniRuntime.__new__(runtime.CaspianOCRMiniRuntime)
    reader.router_sess = object()
    with pytest.raises(Routed):
        reader.recognize_quads(gray, [clipped, normal])
