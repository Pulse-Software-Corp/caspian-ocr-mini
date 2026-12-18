"""Build and verify one CPU sdist, its wheel, and a separate CUDA wheel."""
from __future__ import annotations

import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LEGAL = {"LICENSE", "LICENSE-CODE", "NOTICE", "THIRD_PARTY_LICENSES/APACHE-2.0.txt",
         "THIRD_PARTY_LICENSES/THIRD_PARTY_NOTICES.txt"}
CPU = "pulse-caspian-ocr"
CUDA = "pulse-caspian-ocr-cuda"


def require(test: bool, message: str) -> None:
    if not test:
        raise ValueError(message)


def cuda_metadata(source: str) -> str:
    # Keep one package tree and one source of truth for shared dependencies.
    changes = {
        f'name = "{CPU}"': f'name = "{CUDA}"',
        '"onnxruntime>=1.18,<2"': '"onnxruntime-gpu==1.19.2"',
        '"numpy>=1.24,<3"': '"numpy==1.26.4"',
        '"opencv-python-headless>=4.8"': '"opencv-python-headless==4.11.0.86"',
        'requires-python = ">=3.10"': 'requires-python = ">=3.10,<3.13"',
    }
    for before, after in changes.items():
        require(source.count(before) == 1, f"Review CUDA packaging for {before}")
        source = source.replace(before, after)
    return source


def validate_paths(names: list[str]) -> None:
    require(len(names) == len(set(names)), "Duplicate archive path")
    for name in names:
        p = PurePosixPath(name)
        require(not p.is_absolute() and ".." not in p.parts and chr(92) not in name,
                f"Unsafe path {name}")
        require(not any(part.startswith(".") or part == "__pycache__" for part in p.parts)
                and p.suffix.lower() not in {".pt", ".pyc", ".onnx", ".zip", ".whl",
                                             ".safetensors", ".npz", ".pdf", ".pem", ".env"},
                f"Unexpected distribution member {name}")


def verify_record(z: zipfile.ZipFile, path: str) -> None:
    rows = list(csv.reader(io.StringIO(z.read(path).decode())))
    require(sorted(r[0] for r in rows) == sorted(z.namelist()), "Incomplete RECORD")
    for filename, digest, length in rows:
        if filename == path:
            require(not digest and not length, "RECORD must omit its own digest")
            continue
        raw = z.read(filename)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
        require(digest == "sha256=" + encoded and length == str(len(raw)), f"Bad RECORD for {filename}")


def verify_wheel(path: Path, name: str, payload: dict[str, bytes]) -> str:
    with zipfile.ZipFile(path) as z:
        validate_paths(z.namelist())
        records = [f for f in z.namelist() if f.endswith(".dist-info/RECORD")]
        require(len(records) == 1, "Expected one metadata directory")
        verify_record(z, records[0])
        prefix = records[0][:-len("RECORD")]
        meta = BytesParser().parsebytes(z.read(prefix + "METADATA"))
        require(meta["Name"] == name and meta["License-Expression"] == "Apache-2.0", "Metadata mismatch")
        deps = [x.split(";")[0].strip() for x in meta.get_all("Requires-Dist", [])]
        ort = [x for x in deps if x.startswith("onnxruntime")]
        expected = "onnxruntime-gpu==1.19.2" if name == CUDA else "onnxruntime<2,>=1.18"
        require(ort == [expected], f"Runtime mismatch in {name}")
        require(all(z.read(prefix + "licenses/" + s) == (ROOT / s).read_bytes()
                    for s in LEGAL), "Missing or altered legal text")
        require({k: z.read(k) for k in z.namelist() if not k.startswith(prefix)} == payload,
                "Wheel differs from source package")
        require(b"pulse-caspian-ocr = pulse_caspian_ocr.cli:main" in z.read(prefix + "entry_points.txt"),
                "Missing CLI entry point")
        return meta["Version"]


def extract_sdist(sdist: Path, dest: Path, payload: dict[str, bytes]) -> None:
    with tarfile.open(sdist, "r:gz") as tar:
        validate_paths(tar.getnames())
        for item in tar:
            parts = PurePosixPath(item.name).parts
            require(parts[0] == sdist.name[:-7] and (item.isfile() or item.isdir()), "Unexpected sdist entry")
            if item.isdir():
                continue
            relative = "/".join(parts[1:])
            require(len(parts) > 1, "Empty sdist member")
            if parts[1].endswith(".egg-info") or relative in {"PKG-INFO", "setup.cfg"}:
                continue
            local = ROOT / relative
            require(local.is_file() and not local.is_symlink(), f"Untracked sdist member {relative}")
            data = tar.extractfile(item).read()
            require(data == local.read_bytes(), f"Source differs for {relative}")
            path = dest / relative
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        expected = {*payload, *LEGAL, "MANIFEST.json", "PROVENANCE_MANIFEST.json", "pyproject.toml", "tools/release.py",
                    "benchmarks/benchmarks_raw.json", "benchmarks/validate.py", "tests/test_release.py"}
        require(all((dest / name).is_file() for name in expected), "Incomplete source distribution")


def build(output: Path, *, isolated: bool = True) -> None:
    output = output.resolve()
    require(not output.exists() or not any(output.iterdir()), "Use an empty output directory")
    payload = {p.relative_to(ROOT).as_posix(): p.read_bytes()
               for p in (ROOT / "pulse_caspian_ocr").glob("*.py")}
    manifest = (ROOT / "MANIFEST.json").read_bytes()
    require(manifest == (ROOT / "pulse_caspian_ocr/MANIFEST.json").read_bytes()
            and len(json.loads(manifest)["artifacts"]) == 17, "Model manifests differ")
    payload["pulse_caspian_ocr/MANIFEST.json"] = manifest
    proof = (ROOT / "PROVENANCE_MANIFEST.json").read_bytes()
    provenance = json.loads(proof)
    require(proof == (ROOT / "pulse_caspian_ocr/PROVENANCE_MANIFEST.json").read_bytes()
            and provenance["manifest_sha256"] == hashlib.sha256(manifest).hexdigest(),
            "Invalid model provenance")
    payload["pulse_caspian_ocr/PROVENANCE_MANIFEST.json"] = proof
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "dist"
        cmd = [sys.executable, "-m", "build", "--outdir", str(target)]
        if not isolated:
            cmd += ["--no-isolation"]
        subprocess.run(cmd, check=True, cwd=ROOT)
        sdist, = target.glob("*.tar.gz")
        primary, = target.glob("*.whl")
        version = verify_wheel(primary, CPU, payload)
        cuda = Path(tmp) / "cuda"
        extract_sdist(sdist, cuda, payload)
        config = cuda / "pyproject.toml"
        config.write_text(cuda_metadata(config.read_text(encoding="utf8")), encoding="utf8")
        subprocess.run([*cmd, "--wheel"], check=True, cwd=cuda)
        gpu, = target.glob("pulse_caspian_ocr_cuda-*.whl")
        require(verify_wheel(gpu, CUDA, payload) == version, "Versions differ")
        files = sorted(target.iterdir())
        require(len(files) == 3, "Unexpected release files")
        subprocess.run([sys.executable, "-m", "twine", "check", "--strict", *map(str, files)], check=True)
        output.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(f, output / f.name)
            print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--no-isolation", action="store_true", help="Use the active build environment")
    args = parser.parse_args()
    build(args.out, isolated=not args.no_isolation)
