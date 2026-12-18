import json
from pathlib import Path
import runpy

import pytest

base = Path(__file__).resolve().parents[1] / "benchmarks"
validate = runpy.run_path(str(base / "validate.py"))["validate"]


def test_release_panel_guards():
    report = json.loads((base / "benchmarks_raw.json").read_text())
    assert len(validate(report)) == 7
    for row in report["competitor_baselines"].values():
        gnhk = row["word_localization"]["gnhk"]
        gnhk["gold"] = 0
        with pytest.raises(ValueError, match="gold"):
            validate(report)
        gnhk["gold"] = 9658
    gnhk["source"] = "wrong-shard"
    with pytest.raises(ValueError, match="inconsistent sample"):
        validate(report)


def test_all_public_tables():
    checks = runpy.run_path(str(base / "validate.py"))["check_files"]
    assert len(checks(base)) == 7


def test_matching_panel_rejects_wrong_version_totals():
    report = json.loads((base / "benchmarks_raw.json").read_text())
    report["pulse"]["mean7"] += 1
    with pytest.raises(ValueError, match="mean7"):
        validate(report)


def test_matching_and_ignore_regions():
    pytest.importorskip("scipy")
    scores = runpy.run_path(str(base / "metrics.py"))
    box = [[0, 0], [100, 0], [100, 20], [0, 20]]
    ref = {"quad": box, "text": "A"}
    pred = {"quad": [[0, 0], [25, 0], [25, 20], [0, 20]], "text": "A"}
    counts = scores["word_counts"]
    assert counts([ref], [pred, pred]) == [1, 2, 1, 1, 0, 0, 1]
    assert counts([ref], [ref], [box]) == [1, 0, 0, 0, 0, 0, 0]
    assert counts([ref], [dict(ref, text="a")]) == [1, 1, 0, 1, 0, 0, 0]
    assert counts([ref], [ref]) == [1, 1, 1, 1, 1, 1, 1]


def test_text_metrics_preserve_multiplicity():
    pytest.importorskip("scipy")
    pytest.importorskip("rapidfuzz")
    metrics = runpy.run_path(str(base / "metrics.py"))
    assert metrics["document_coverage"](["a", "a", "b"], ["A.", "B"]) == 2 / 3
    assert metrics["invoice_counts"](["a", "a", "字"], "A 字") == [3, 2, 2]
    assert metrics["transcription_similarity"]("A  B", "a b") == 1.0
    assert metrics["transcription_similarity"]("AB", "AC") == 0.5


def test_order_requires_both_blocks_and_unique_centers():
    pytest.importorskip("scipy")
    from benchmarks.layout import block_order
    boxes = [[[x, 0], [x+10, 0], [x+10, 10], [x, 10]] for x in (0, 20, 40)]
    words = [{"quad": b} for b in boxes]
    result = block_order(boxes, [words[2], words[0]])
    assert (result["pairs"], result["matched"], result["correct"]) == (3, 1, 0)
    assert result["adj_matched"] == 0
    assert block_order(boxes + [boxes[0]], words)["covered"] == 2
    assert block_order(boxes[:2], [words[0], words[1], words[0]])["ties"] == 1


def test_polygon_recall_separates_transcription():
    pytest.importorskip("scipy")
    from benchmarks.layout import polygon_counts
    word = {"quad": [[0, 0], [15, 0], [15, 12], [0, 12]], "text": "8"}
    wrong = polygon_counts([word], [dict(word, text="B")])
    assert wrong["loc75"] == 1 and wrong["exact50"] == 0
    assert polygon_counts([word], [word])["iou"] == [1.0]

def test_split_rejects_duplicate_indices(tmp_path):
    import shutil
    target = tmp_path / "benchmarks"
    shutil.copytree(base, target)
    path = target / "development_indices.json"
    data = json.loads(path.read_text())
    data["cord"][1] = data["cord"][0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="development indices"):
        runpy.run_path(str(target / "validate.py"))["check_files"](target)
