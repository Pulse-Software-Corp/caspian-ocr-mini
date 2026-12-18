"""Resolve model files and verify the official release before creating sessions."""
from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path

DEFAULT_HF_REPO = "pulse-ai/Caspian-OCR-Mini"
MODEL_REVISION = "ad41eee1ea312a50a3516cac58d0d06c21890764"
_ARTIFACTS = json.loads(
    files("pulse_caspian_ocr").joinpath("MANIFEST.json").read_text(encoding="utf-8")
)["artifacts"]


def resolve_artifact(
    filename: str, *, model_dir: Path | None, repo_id: str, verify: bool
) -> Path:
    key = f"onnx/{filename}"
    if key not in _ARTIFACTS:
        raise ValueError(f"Unknown model artifact {filename!r}")
    if model_dir is not None:
        path = model_dir / filename
    else:
        from huggingface_hub import hf_hub_download

        revision = MODEL_REVISION if repo_id == DEFAULT_HF_REPO else None
        path = Path(hf_hub_download(repo_id=repo_id, filename=key, revision=revision))

    if not path.is_file():
        raise FileNotFoundError(f"Missing model artifact {filename}. Check the model directory or cache.")
    if verify:
        expected = _ARTIFACTS[key]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Model artifact {filename} does not match the bundled release manifest")
    return path
