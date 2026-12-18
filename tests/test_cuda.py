"""CUDA batching contracts with stubbed sessions. No device or weights required."""
from pathlib import Path

import numpy as np
import pytest

import pulse_caspian_ocr as sdk
from pulse_caspian_ocr import runtime


@pytest.mark.parametrize("profile", ["balanced", "fp32"])
def test_cuda_selects_fp32_for_every_domain(monkeypatch, profile):
    monkeypatch.setattr(sdk.CaspianOCRMini, "_get_file", lambda _, name: Path(name))
    monkeypatch.setattr(sdk.LogisticConfidence, "from_file", lambda path: None)
    monkeypatch.setattr(sdk, "CaspianOCRMiniRuntime", lambda **kw: kw)
    engine = sdk.CaspianOCRMini(device="cuda", precision=profile)
    assert (engine.requested_precision, engine.precision) == (profile, "fp32")
    assert engine._runtime["det_path"] == "det_fp32.onnx"
    for name in runtime._DOMAIN_NAMES:
        assert engine._resolve_specialist(name)[0].name == f"rec_{name}_fp32.onnx"


def test_cuda_rejects_cpu_only_int8_before_loading():
    with pytest.raises(ValueError, match="INT8"):
        sdk.CaspianOCRMini(device="cuda", precision="int8")


class Session:
    def __init__(self):
        self.shapes = []

    def run(self, names, feeds):
        data = feeds["x"]
        self.shapes.append(data.shape)
        n, _, h, w = data.shape
        assert h == 48 and w % 4 == 0 and data.dtype == np.float32
        ids = np.zeros((n, w // 4), dtype=np.int64)
        ids[:, 0] = np.where(data[:, 0, 0, 0] < 0, 1, 2)
        ids[:, -1] = 3
        return ids, np.ones_like(ids, dtype=np.float32)


def test_batches_preserve_route_identity_and_exclude_padded_tokens():
    rt = runtime.CaspianOCRMiniRuntime.__new__(runtime.CaspianOCRMiniRuntime)
    rt._rec_pools = {"latin": [Session()], "world": [Session()]}
    rt._rec_inputs = dict.fromkeys(rt._rec_pools, "x")
    rt._rec_vocabs = dict.fromkeys(rt._rec_pools, ["", "a", "b", "padding"])
    rt._rec_rtl = {"latin": False, "world": True}
    items = [
        dict(nw=37, arr=np.full((1, 48, 37), i % 2 - 1, np.float32),
             routes=["world", "latin"] if i == 2 else ["latin"])
        for i in range(35)
    ]
    results = rt._run_cuda_batches(items, list(reversed(range(len(items)))))
    assert len(results) == 36
    assert [s[0] for s in rt._rec_pools["latin"][0].shapes] == [32, 3]
    assert len(rt._rec_pools["world"][0].shapes) == 1
    for (i, domain), (events, score, frames, rtl) in results.items():
        assert [ev[0] for ev in events] == ["ab"[i % 2]]
        assert (score, frames, rtl) == (1.0, 9.25, domain == "world")
    assert rt._run_cuda_batches([], []) == {}


@pytest.mark.parametrize("w", [16, 63, 128, 129, 1025, 1408, 2048, 2049])
def test_bucket_cannot_truncate(w):
    assert runtime._cuda_width(w) >= w
    assert runtime._cuda_width(w) % 4 == 0


def test_legacy_cuda_preloads_libraries_before_session(monkeypatch):
    events = []
    monkeypatch.delattr(runtime.ort, "preload_dlls", raising=False)
    monkeypatch.setattr(runtime.importlib, "import_module", lambda name: events.append(name))

    class FakeSession:
        def __init__(self, path, sess_options, providers):
            events.append(providers[0][0] if isinstance(providers[0], tuple) else providers[0])

        def get_providers(self):
            return ["CUDAExecutionProvider"]

    monkeypatch.setattr(runtime.ort, "InferenceSession", FakeSession)
    runtime._create_session("detector", 1, device="cpu")
    runtime._create_session("recognizer", 1, device="cuda")
    assert events == ["CPUExecutionProvider", "torch", "CUDAExecutionProvider"]
