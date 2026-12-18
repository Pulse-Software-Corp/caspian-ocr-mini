# Evaluation records

We measured model 1.0.0 with SDK 1.0.1. SDK 1.0.3 uses the same 17 model files and skips a line if its corners cannot define a valid perspective transform. This lets the reader process the rest of the page. The weights use the Pulse Open-Weights Model License v1.2. The model revision in the recorded results identifies the original measurement snapshot. Its 17 SHA-256 digests match the release manifest.

`paired_runtime.csv` gives the paired trials for the alignment comparison at fixed weights. Each of 34 pairs has two rows, one per SDK version.

Run `python benchmarks/validate.py` with standard Python to check the released summaries. The benchmark routines are separate from the runtime SDK.

- `benchmarks_raw.json` contains aggregate match counts and model-file sizes. `business-documents-v1` identifies the nonpublic panel. Ordered public image digests are computed over concatenated lowercase SHA-256 strings.
- `quality_by_suite.csv`, `word_scores.csv` and `paired.json` report the full, reserved and development partitions. Differences can vary in the final decimal due to rounding. Full includes development.
- `performance.csv` and `trials.csv` contain the medians and all 21 installed SDK trials. `cpu_comparison.csv` aligns reserved scores, file sizes and 16-core results. The RSS column is the recorded process-tree value. `comparators.csv` is a separate measurement series. `device.json` covers only the L4 optical checks.
- `ablations.csv` contains the four development configurations of a two-by-two router and CJK recognizer comparison. These four historical runs used SDK 1.0.0 for every arm. Their purpose is to isolate weight selection under a fixed decoder. Use the SDK 1.0.1 comparison for current recognition results. The alternate router and CJK model were experimental controls. All rows use the same detector and handwriting network. `graphs.json` summarizes the released ONNX artifacts.
- `probe.json` records 512 paired fields from 64 synthetic sheets, independently of the seven-task comparison. With Python 3.11, Pillow 11.0.0, NumPy 1.26.4, OpenCV 4.11.0.86 and ONNX Runtime 1.22.1, run the example generator supplied in the report project. Rendering libraries affect both pixels and counts.

## Reconstructing the evaluation split

[Development indices](development_indices.json) lists the exact positions of all 290 development units across the seven tasks. Positions start at zero for each task. The remaining 1,269 units form the reserved set. Use the original page order for each task and lexicographically sorted document identifiers for ParseBench, combining pages from the same document. The file contains no customer identifiers. Verify the input order against the published digest where available. The split alone cannot reconstruct the underlying data.

```python
import json
from pathlib import Path
import numpy as np

folder = Path("benchmarks")
sizes = json.loads((folder / "paired.json").read_text())["full"]["units"]
positions = json.loads((folder / "development_indices.json").read_text())
flags = {k: np.zeros(n, dtype=bool) for k, n in sizes.items()}
for task, indices in positions.items():
    flags[task][indices] = True
```

## Scoring a new panel

The metric helpers use NumPy, OpenCV, SciPy and RapidFuzz. The evaluation environment used versions 1.26.4, 4.11.0.86, 1.14.1 and 3.13.0 respectively. Convert page coordinates into a four-point `quad` and retain the `text` string. Pass actual reference words, predictions and any GNHK ignore polygons to `metrics.word_counts`. Missing references must be investigated before computing a corpus score.

`paired.compare_split(rows, flags, split)` uses dictionaries of NumPy float64 arrays indexed by reader and then task. Include `caspian_ocr_mini` and external readers. `flags[task]` is a Boolean array marking development units. Preserve identical input order by comparing source digests first. The task codes are `conf` (business documents), `cord`, `gnhk`, `funsd`, `pb`, `invoice` and `omni`. For word tasks use the seven counts returned by `word_counts`. For invoices supply reference tokens, prediction count and hits as counts. For ParseBench supply document coverage, required count and hits. For OmniDocBench supply normalized similarity, reference length and prediction length. Use `full`, `reserved` or `dev` for the split.

A resampling frequency is conditional on the units and scoring code. It is neither a p-value nor proof of independence from training. The distributed aggregates alone cannot reconstruct the paired resamples. Individual pages and predictions are omitted. Full seven-task reproduction requires access to the nonpublic business corpus. Public-source tasks use selected subsets and the scoring definitions in the report.

## Runtime controls

Use `precision="balanced"` with one inference thread per CPU worker to compare against the speed tables. The `router_sure_thresh` constructor argument is retained for compatibility. The shipped router uses fixed per-domain thresholds and page frequencies as defined in the report. Changing this argument does not change the routing rules.

## Layout and training data

`layout.json` reports aggregate polygon overlaps, block coverage and ordering. The 20 IoU bins have width 0.05 and cover [0, 1], with 1 included in the last bin. Quantiles are 10, 25, 50, 75 and 90 percent. `layout.py` provides the diagnostic routines. The order metric is specific to this study. `language_pools.csv` records target lines for the Latin refinement sampler. The group probability is repeated for each group member. Sum it once per group. `line_sampling.csv` lists the default mixture when all sources are available.

## Hardware scope

Caspian OCR Mini scores use the balanced CPU runtime. The docTR accuracy records come from the H100 integration. The 16-worker throughput measurement for docTR used the CPU runtime. The other five external readers use CPU scoring records. The file sizes describe model files, excluding system libraries, runtime packages and working memory. The hardware columns in `comparators.csv` describe the separate speed trials.
