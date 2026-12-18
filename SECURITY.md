# Security policy

Send vulnerability reports privately to [security@runpulse.com](mailto:security@runpulse.com). Include the package version and a minimal reproduction that contains no customer documents or credentials.

## Verify model files

The default repository resolves to the immutable revision in `pulse_caspian_ocr/artifacts.py`. The SDK checks file sizes and SHA-256 digests against the manifest in the installed package before use. This covers files loaded later by specialist routes. For local snapshots and custom mirrors, request `verify_weights=True` or `--verify-weights` to require the same bytes.

The manifest is part of the SDK trust boundary. Obtain the package and its digest through a trusted channel. Protect model cache directories from modification. A digest match cannot establish training history or guarantee the safety of third-party models.

## Process documents

Isolate untrusted file processing, set resource limits at the service boundary and control retention of extracted text. The page cap limits the number of PDF pages read. The SDK reads the input bytes up front. It does not impose a file size or pixel budget.
