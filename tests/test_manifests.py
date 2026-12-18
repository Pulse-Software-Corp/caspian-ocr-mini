"""Public inventory schema and distribution invariants."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_release_inventory():
    inventory = (ROOT / "MANIFEST.json").read_bytes()
    proof = (ROOT / "PROVENANCE_MANIFEST.json").read_bytes()
    model, origins = json.loads(inventory), json.loads(proof)
    component = ROOT / "pulse_caspian_ocr"
    assert inventory == (component / "MANIFEST.json").read_bytes()
    assert proof == (component / "PROVENANCE_MANIFEST.json").read_bytes()
    assert hashlib.sha256(inventory).hexdigest() == origins["manifest_sha256"]
    for key in ("model_id", "name", "package", "version", "code_license", "weights_license"):
        assert origins[key] == model[key]
    assert model["model_id"] == "caspian-ocr-mini"
    assert model["package"] == "pulse-caspian-ocr"
    assert model["name"] == "Caspian OCR Mini"
    assert set(origins["artifacts"]) == set(model["artifacts"])
    assert len(model["artifacts"]) == 17
    for path, entry in model["artifacts"].items():
        assert re.fullmatch(r"onnx/[a-z0-9_]+[.](onnx|json)", path)
        assert set(entry) <= {"bytes", "mb", "license", "precision", "sha256"}
        assert entry["license"] == model["weights_license"]
        assert re.fullmatch("[a-f0-9]{64}", entry["sha256"])
        assert entry["bytes"] > 0
        record = origins["artifacts"][path]
        assert set(record) == {"sha256", "bytes", "component", "origin"}
        assert all(record[k] == entry[k] for k in ("bytes", "sha256"))


def test_public_metadata_scope():
    for name in ("MANIFEST.json", "PROVENANCE_MANIFEST.json"):
        raw = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"(?i)([a-z]+://|/[a-z]+/|[a-z]:\\|@)", raw)
        keys = {"name", "model_id", "version", "package", "weights_license",
                "code_license", "artifacts"}
        if name.startswith("PROVENANCE"):
            keys |= {"training", "notice", "manifest_sha256", "data_check"}
        assert set(json.loads(raw)) == keys
