"""Release checks using tiny fixtures and stub sessions. No model downloads."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

import pulse_caspian_ocr as sdk
from pulse_caspian_ocr import artifacts, cli, runtime


def test_release_manifest_is_bundled():
    root = Path(sdk.__file__).resolve().parent.parent
    assert (root / "MANIFEST.json").read_bytes() == (root / "pulse_caspian_ocr/MANIFEST.json").read_bytes()
    assert json.loads((root / "MANIFEST.json").read_text())["version"] == sdk.MODEL_VERSION


def test_official_download_is_pinned_and_verified(tmp_path, monkeypatch):
    fake = tmp_path / "weight"
    fake.write_bytes(b"known")
    entry = {"sha256": hashlib.sha256(b"known").hexdigest(), "bytes": 5}
    monkeypatch.setitem(artifacts._ARTIFACTS, "onnx/det_fp32.onnx", entry)
    calls = []

    def download(**args):
        calls.append(args)
        return str(fake)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    engine = sdk.CaspianOCRMini.__new__(sdk.CaspianOCRMini)
    engine.model_dir, engine.repo_id, engine.verify_weights = None, sdk.DEFAULT_HF_REPO, True
    assert engine._get_file("det_fp32.onnx") == fake
    assert calls == [dict(repo_id=sdk.DEFAULT_HF_REPO, filename="onnx/det_fp32.onnx", revision=sdk.MODEL_REVISION)]
    fake.write_bytes(b"other")
    with pytest.raises(ValueError, match="release manifest"):
        sdk.CaspianOCRMini(verify_weights=False)


def test_local_verification_and_missing_precision(tmp_path):
    (tmp_path / "det_fp32.onnx").write_bytes(b"fixture")
    with pytest.raises(FileNotFoundError, match="det_int8"):
        sdk.CaspianOCRMini(model_dir=tmp_path, precision="int8")
    with pytest.raises(ValueError, match="manifest"):
        sdk.CaspianOCRMini(model_dir=tmp_path, verify_weights=True)


def test_late_specialist_failure_does_not_change_language(tmp_path, monkeypatch):
    path = tmp_path / "vocab.json"
    path.write_text('{"idx2ch": ["", "a"]}')
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
    monkeypatch.setattr(runtime, "_create_session", lambda *a, **kw: session)

    def resolve(domain):
        if domain == "world":
            raise FileNotFoundError("world")
        return tmp_path / "model", path

    eng = runtime.CaspianOCRMiniRuntime(det_path="", ori_path=None, router_path=None,
                                 specialist_resolver=resolve, threads=1)
    try:
        with pytest.raises(FileNotFoundError, match="world"):
            eng._ensure_specialist("world")
        path.write_text("{}")
        with pytest.raises(ValueError, match="vocabulary"):
            eng._ensure_specialist("hw")
        assert list(eng._rec_pools) == ["latin"]
    finally:
        eng.close()


def test_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(runtime.ort, "preload_dlls", lambda: None, raising=False)
    monkeypatch.setattr(runtime.ort, "InferenceSession", lambda *a, **kw: SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"]))
    with pytest.raises(RuntimeError, match="CUDA"):
        runtime._create_session("fixture", 1, device="cuda")


@pytest.mark.parametrize("flag", ["--max-pages", "--dpi", "--threads"])
def test_cli_input_validation_precedes_download(tmp_path, flag):
    src = tmp_path / "form.pdf"
    src.write_bytes(b"sample")
    with pytest.raises(SystemExit) as err:
        cli.main([str(src), flag, "0"])
    assert err.value.code == 2


def test_cli_cannot_overwrite_source(tmp_path):
    src = tmp_path / "form.pdf"
    src.write_bytes(b"sample")
    with pytest.raises(SystemExit) as err:
        cli.main([str(src), "--output", str(src)])
    assert err.value.code == 2
    assert src.read_bytes() == b"sample"


def test_image_and_pdf_limits(tmp_path):
    eng = sdk.CaspianOCRMini.__new__(sdk.CaspianOCRMini)
    src = tmp_path / "empty.png"
    src.touch()
    with pytest.raises(ValueError, match="Empty"):
        eng.read_file(src)
    with pytest.raises(ValueError, match="positive"):
        eng.read_file(src, max_pages=0)


@pytest.mark.parametrize("opts", [{"threads": 0}, {"det_long_side": -1},
                                  {"det_score_thresh": float("nan")}, {"det_core_thresh": float("inf")}])
def test_invalid_options_before_loading(opts):
    with pytest.raises(ValueError):
        sdk.CaspianOCRMini(**opts)


@pytest.mark.parametrize("arg", ["0", "-5", "unknown"])
def test_bad_cli_resolution(tmp_path, arg):
    src = tmp_path / "file"
    src.touch()
    with pytest.raises(SystemExit) as err:
        cli.main([str(src), "--det-long-side", arg])
    assert err.value.code == 2


def test_provider_collision_precedes_loading(monkeypatch):
    monkeypatch.setattr(sdk, "version", lambda name: "1")
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        sdk.CaspianOCRMini()


def test_invalid_image_type_or_shape():
    import numpy as np
    eng = sdk.CaspianOCRMini.__new__(sdk.CaspianOCRMini)
    for sample in [None, np.zeros((3, 4, 2), np.uint8), np.zeros((0, 4), np.uint8),
                   np.zeros((10, 10), np.float32)]:
        with pytest.raises(ValueError):
            eng.read_image(sample)

def test_caspian_release_identity():
    manifest = json.loads((Path(sdk.__file__).parent / "MANIFEST.json").read_text())
    assert manifest["name"] == "Caspian OCR Mini"
    assert manifest["model_id"] == sdk.MODEL_ID == "caspian-ocr-mini"
    assert manifest["package"] == cli.build_parser().prog == "pulse-caspian-ocr"
    assert sdk.DEFAULT_HF_REPO == "pulse-ai/Caspian-OCR-Mini"
    assert len(sdk.MODEL_REVISION) == 40
    assert sdk.MODEL_VERSION == "1.0.0"
    assert sdk.__version__ == "1.0.3"


def test_caspian_result_identifies_model_and_profile(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    image = tmp_path / "blank.png"
    assert cv2.imwrite(str(image), np.zeros((20, 20, 3), dtype=np.uint8))
    reader = sdk.CaspianOCRMini.__new__(sdk.CaspianOCRMini)
    reader.precision = "fp32"
    monkeypatch.setattr(reader, "read_image", lambda x: {"words": [], "text": ""})
    result = reader.read_file(image)
    assert result["model"] == sdk.MODEL_ID
    assert result["model_version"] == sdk.MODEL_VERSION
    assert result["sdk_version"] == sdk.__version__
    assert result["precision"] == "fp32"


def test_inventory_license_and_provenance():
    root = Path(__file__).resolve().parents[1]
    for name in ("MANIFEST.json", "PROVENANCE_MANIFEST.json"):
        assert (root / name).read_bytes() == (root / "pulse_caspian_ocr" / name).read_bytes()
    manifest = (root / "MANIFEST.json").read_bytes()
    inventory = json.loads(manifest)
    provenance = json.loads((root / "PROVENANCE_MANIFEST.json").read_bytes())
    assert provenance["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    license_id = "Pulse-Open-Weights-Model-License-1.2"
    assert sdk.WEIGHTS_LICENSE == inventory["weights_license"] == provenance["weights_license"] == license_id
    assert sdk.CODE_LICENSE == inventory["code_license"] == provenance["code_license"] == "Apache-2.0"
    assert (root / "LICENSE").read_text().startswith("PULSE OPEN-WEIGHTS MODEL LICENSE v1.2")
    assert len(inventory["artifacts"]) == 17
    assert inventory["artifacts"].keys() == provenance["artifacts"].keys()
    for name, item in inventory["artifacts"].items():
        assert item["license"] == license_id
        for key in ("bytes", "sha256"):
            assert item[key] == provenance["artifacts"][name][key]
