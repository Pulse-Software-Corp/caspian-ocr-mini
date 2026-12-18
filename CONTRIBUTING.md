# Contributing

The Python code, examples and tests use Apache-2.0. The model files have separate [terms](LICENSE).

Use Python 3.10 or newer in a virtual environment.

```sh
python -m pip install -e ".[pdf,dev]" scipy rapidfuzz
python -m pytest -q
```

Keep the default runtime CPU-compatible. Add tests for behavior changes and use synthetic inputs. Keep model files, private documents and credentials out of commits. When changing the official model revision, update both manifest copies in the same commit and check the resulting wheel. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Verify a release

Run these commands from a clean source checkout. Set a fixed source timestamp for the wheel build.

```sh
python -m pip install build "setuptools>=77.0.3" wheel twine
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
python tools/release.py --out dist
```

The build checks both wheel inventories, their RECORD hashes, license files, runtime dependencies, entry points and model manifest. It also compares their Python files with the source archive and runs strict Twine checks. The CUDA wheel is generated from the checked source archive.

For each install test, start in a separate empty environment outside the checkout. Install a single wheel or the source archive with the PDF extra, run `python -m pip check` and `pulse-caspian-ocr --version`, then verify a real image and a multipage PDF against the pinned model directory. Check the CUDA provider on a compatible device. Preserve the asset digests and the full dependency lists.
