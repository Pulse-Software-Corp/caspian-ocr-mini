# Caspian OCR Mini

## SDK 1.0.3 · 17 December 2026

### Line detection at page boundaries

Clipping a text line at a page edge can collapse two corners of its polygon. The SDK now discards a line if its perspective transform is singular, nonfinite or geometrically invalid. The reader continues with the other lines. A skipped line produces no words. A page with no usable lines returns an empty list.

The model, recognizers, routing and confidence calibration are unchanged. We measured the published benchmarks with SDK 1.0.1. Model 1.0.0 uses the same 17 files in both versions.
