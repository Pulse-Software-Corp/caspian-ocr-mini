# Caspian OCR Mini measurements

[Technical report](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/research/caspian_ocr_mini_technical_report.pdf) · [Task scores](benchmarks/quality_by_suite.csv) · [Paired intervals](benchmarks/paired.json) · [Word counts](benchmarks/word_scores.csv) · [Trials](benchmarks/trials.csv) · [Provenance](PROVENANCE_MANIFEST.json)

We measured model 1.0.0 with SDK 1.0.1. SDK 1.0.3 uses the same 17 model files and skips a line if its corners cannot define a valid perspective transform. This lets the reader process the rest of the page. The weights use the Pulse Open-Weights Model License v1.2.

**#1 of 7 on the reserved seven-task mean.** Caspian OCR Mini scored **73.88** on 1,269 evaluation units, 4.23 points ahead of OCRia-nano. Across the six public tasks it also ranked first, scoring **72.05** on 954 units, 3.76 points ahead of Indra 1.2.

## Accuracy, model size and CPU throughput

Rank follows the unweighted mean of seven task scores on a 0–100 scale. The public mean excludes the nonpublic business documents. All systems ran on CPU for accuracy except docTR, which ran on H100. Throughput and projected compute cost use a separate CPU test with 16 cores, 16 receipts and 16 handwriting pages. Sizes count model files for all balanced routes and exclude working memory.

| Rank | OCR system | Seven tasks | Public six | Files (MB) | Pages/s | USD per million pages |
|--:|:--|--:|--:|--:|--:|--:|
| **#1** | **Caspian OCR Mini** | **73.88** | **72.05** | 40.73 | 18.496 | 14.69 |
| #2 | OCRia-nano | 69.64 | 67.86 | 60.22 | 6.09 | 44.59 |
| #3 | Indra 1.2 | 69.57 | 68.29 | 89.06 | **34.66** | **7.84** |
| #4 | PP-OCRv6 Small | 68.70 | 66.04 | 31.19 | 9.16 | 29.65 |
| #5 | docTR | 66.83 | 64.47 | 197.48 | 1.66 | 203.44 |
| #6 | PP-OCRv6 Tiny | 63.78 | 60.67 | 6.30 | 22.12 | 12.28 |
| #7 | Tesseract 5 | 50.83 | 45.68 | **4.11** | 10.32 | 26.32 |

Caspian OCR Mini leads on the four word tasks with an average of 71.12, ahead of PP-OCRv6 Small at 69.98. It ranks first in all seven leave-one-task-out comparisons. The smallest lead is 0.82 points when OmniDocBench is omitted.

The reader refines each polygon using CTC space boundaries and local image contrast. We compared the original and refined alignment at fixed weights. On the 581 reserved word pages, exact text recall at polygon IoU ≥ 0.75 rose from 20.70% to 44.75%. At IoU ≥ 0.50 it rose from 71.11% to 80.66%. The denominator is 184,676 reference words at each threshold.

The paired 95% interval for the seven-task lead is **2.99 to 5.07 points** when the runner-up can change across the 10,000 bootstrap draws. Against OCRia-nano alone it is 3.21 to 5.27 points.

The lead on the four word tasks is 1.14 points (paired 95% interval −0.49 to +2.85). Caspian OCR Mini scores 77.55 across the three document content tasks.

## Benchmarks and measures

Each benchmark contributes one score on a 0–100 scale. Higher is better. The public-task mean excludes the nonpublic business documents. We weight tasks equally within each mean.

| Benchmark | Material | Score | Reserved units | Full units |
|---|---|---|---:|---:|
| Business documents | Nonpublic pages | Exact localized word recall | 315 | 406 |
| CORD v2 | Consolidated Receipt Dataset | Exact localized word recall | 82 | 100 |
| GNHK | GoodNotes Handwriting Kollection | Exact localized word recall | 143 | 172 |
| FUNSD | Form Understanding in Noisy Scanned Documents | Exact localized word recall | 41 | 50 |
| ParseBench | Multipage and single-page documents | Required-token coverage by document | 415 | 506 |
| Invoices | Invoices and receipts | Pooled token recall | 110 | 125 |
| OmniDocBench | Document transcription subset | Mean normalized edit similarity | 163 | 200 |

One unit is a page except on ParseBench, where all pages of a document stay together. The 506 ParseBench documents span 508 pages. These results use selected inputs and the scoring definitions below. They should not be read as scores from the original leaderboards.


## Reserved results · 1,269 units

| Benchmark or mean | Caspian OCR Mini | OCRia-nano | Indra 1.2 | PP-OCRv6 Small | docTR | PP-OCRv6 Tiny | Tesseract 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Business documents | **84.85** | 80.32 | 77.22 | 84.63 | 80.99 | 82.46 | 81.68 |
| CORD v2 | **90.17** | 82.20 | 73.65 | 82.41 | 86.56 | 76.89 | 36.18 |
| GNHK | **40.18** | 24.02 | 36.29 | 39.29 | 27.03 | 24.74 | 8.34 |
| FUNSD | 69.28 | 72.75 | 61.35 | **73.58** | 73.05 | 67.34 | 47.82 |
| ParseBench | 88.98 | **92.87** | 92.51 | 86.47 | 81.52 | 84.07 | 79.14 |
| Invoices | 88.32 | 89.88 | 85.69 | 90.49 | **90.55** | 86.75 | 66.61 |
| OmniDocBench | 55.33 | 45.46 | **60.24** | 24.00 | 28.12 | 24.21 | 36.00 |
| Four word tasks | **71.12** | 64.82 | 62.13 | 69.98 | 66.91 | 62.86 | 43.51 |
| Three content tasks | 77.55 | 76.07 | **79.48** | 66.99 | 66.73 | 65.01 | 60.58 |
| **Seven-task mean** | **73.88** | 69.64 | 69.57 | 68.70 | 66.83 | 63.78 | 50.83 |
| **Six public tasks** | **72.05** | 67.86 | 68.29 | 66.04 | 64.47 | 60.67 | 45.68 |


## Full results · 1,559 units including development

| Benchmark or mean | Caspian OCR Mini | OCRia-nano | Indra 1.2 | PP-OCRv6 Small | docTR | PP-OCRv6 Tiny | Tesseract 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Business documents | **85.32** | 80.45 | 77.05 | 84.81 | 81.31 | 82.71 | 81.59 |
| CORD v2 | **90.45** | 83.23 | 74.28 | 82.64 | 87.39 | 76.57 | 34.85 |
| GNHK | **41.57** | 24.23 | 35.85 | 39.53 | 27.56 | 25.74 | 9.20 |
| FUNSD | 69.61 | 72.54 | 61.28 | **73.53** | 73.18 | 67.57 | 47.16 |
| ParseBench | 89.04 | 92.66 | **92.69** | 86.83 | 82.02 | 84.45 | 80.00 |
| Invoices | 88.76 | 90.61 | 87.04 | 91.22 | **91.26** | 87.69 | 68.96 |
| OmniDocBench | 56.01 | 45.53 | **60.79** | 23.52 | 27.63 | 23.66 | 35.60 |
| Four word tasks | **71.74** | 65.11 | 62.12 | 70.13 | 67.36 | 63.15 | 43.20 |
| Three content tasks | 77.94 | 76.27 | **80.18** | 67.19 | 66.97 | 65.27 | 61.52 |
| **Seven-task mean** | **74.39** | 69.89 | 69.86 | 68.87 | 67.19 | 64.05 | 51.05 |
| **Six public tasks** | **72.57** | 68.13 | 68.66 | 66.21 | 64.84 | 60.95 | 45.96 |

## Scoring and split assignment

The full panel includes the 290 development units. Four word tasks pool exact localized matches over reference words. A prediction must match both normalized text and geometry one-to-one. The primary criterion is polygon intersection over union (IoU) ≥ 0.30, or IoU ≥ 0.20 with intersection covering at least 70% of the smaller polygon. GNHK ignores predictions centered in designated ignore polygons. See the [metric implementation](benchmarks/metrics.py) for normalization and assignment.

ParseBench measures required-token coverage averaged over 506 documents (508 pages). The invoice task measures pooled token recall. OmniDocBench measures normalized edit similarity averaged over a selected 200-page transcription panel. These task definitions differ from full publisher leaderboards. The seven-task score weights tasks equally. The public six omit 406 nonpublic business pages. The full panel contains 1,561 page inputs and 1,559 units.

We assigned whole images to development or evaluation by a fixed hash rule. ParseBench groups pages by document before assignment. The [split file](benchmarks/development_indices.json) lists zero-based development positions for each task in evaluation order. The remaining units form the reserved set. We resampled units in matched groups within each task 10,000 times, seed 261214. The reserved seven-task interval against the highest external score reselected on each draw is 2.99 to 5.07 points. The two-sided intervals describe variation on these data. Differences use unrounded scores. The bootstrap share ahead measures the fraction of draws in which Caspian ranks first.

## Latency, throughput and cost

Latency is reported in milliseconds at the median and 95th percentile (p95). Memory is the sum of resident set sizes (RSS) in GiB. Cost projects compute spend per million processed pages.

All nine configurations use the same model snapshot and inference code. The mixed workload contains 16 receipts and 16 handwritten pages. The dense workload contains 40 business documents, 12 receipts and 12 handwritten pages. CPU runs use one single-thread worker per core. GPU runs use a single page worker with four host cores. Mixed results give the per-column medians of three trials. Dense results use one trial.

| Panel | Allocation | Pages/s | Median (ms) | p95 (ms) | USD per million pages | RSS (GiB) |
|:--|:--|--:|--:|--:|--:|--:|
| Mixed | 1 CPU | 1.697 | 498 | 1,004 | 12.46 | 1.27 |
| Mixed | 4 CPU | 7.301 | 443 | 851 | **9.76** | 3.51 |
| Mixed | 8 CPU | 12.004 | 481 | 967 | 11.50 | 5.99 |
| Mixed | 16 CPU | 18.496 | 541 | 996 | 14.69 | 9.87 |
| Dense | 16 CPU | 4.601 | 2,493 | 7,638 | 59.07 | 20.80 |
| Mixed | L4 | 3.674 | 181 | 455 | 75.17 | 7.37 |
| Dense | L4 | 1.330 | 648 | 1,580 | 207.64 | 7.54 |
| Mixed | H100 | 6.901 | 90 | 224 | 182.90 | 7.02 |
| Dense | H100 | 2.796 | 302 | 757 | 451.42 | 7.19 |

Latency times a warm SDK call after decoding. Pool throughput includes decoding, dispatch and queue drain. Both exclude model transfer, initialization, PDF rendering and network transit. RSS sums worker processes, can double-count shared pages and excludes GPU memory.

Projected cost per million pages in USD equals one million times hourly allocation cost divided by 3,600 and pages per second. Assumed hourly rates in USD are 0.04716 per CPU core, 0.007992 per GiB, 0.7416 per L4 and 4.2912 per H100. GPU rows include four host cores and 8 GiB of host memory. CPU memory in GiB equals 2 plus 1.625 per core, or 3.5 per core for docTR plus 2. This projection assumes full utilization. It excludes storage, transfer charges and retries. See the [individual trials](benchmarks/trials.csv).

## Other readers

These are direct runs of the listed interfaces on the mixed panel in a separate campaign. Their worker latency includes image decoding. Compare throughput with that distinction in mind. CPU-only integrations are reported on the configurations measured. Sizes are deployed model-file bytes in decimal MB. The measurements exclude the Python environment and working memory.

| Reader | Allocation | Files (MB) | Median (ms) | p95 (ms) | Pages/s | USD per million pages |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Indra 1.2 | 1 CPU | 89.06 | 272 | 582 | 3.32 | 6.36 |
| Indra 1.2 | 4 CPU | 89.06 | 301 | 642 | 11.27 | 6.32 |
| Indra 1.2 | 8 CPU | 89.06 | 293 | 622 | 22.46 | 6.15 |
| Indra 1.2 | 16 CPU | 89.06 | 294 | 636 | 34.66 | 7.84 |
| PP-OCRv6 Small | 1 CPU | 31.19 | 1,048 | 1,700 | 0.87 | 24.39 |
| PP-OCRv6 Small | 4 CPU | 31.19 | 1,076 | 1,672 | 3.27 | 21.81 |
| PP-OCRv6 Small | 8 CPU | 31.19 | 1,155 | 1,855 | 5.42 | 25.47 |
| PP-OCRv6 Small | 16 CPU | 31.19 | 1,194 | 1,865 | 9.16 | 29.65 |
| PP-OCRv6 Tiny | 1 CPU | 6.30 | 483 | 680 | 1.95 | 10.85 |
| PP-OCRv6 Tiny | 4 CPU | 6.30 | 525 | 737 | 6.90 | 10.33 |
| PP-OCRv6 Tiny | 8 CPU | 6.30 | 447 | 653 | 15.08 | 9.16 |
| PP-OCRv6 Tiny | 16 CPU | 6.30 | 561 | 769 | 22.12 | 12.28 |
| OCRia-nano | 1 CPU | 60.22 | 841 | 2,871 | 0.88 | 24.07 |
| OCRia-nano | 4 CPU | 60.22 | 819 | 2,927 | 3.34 | 21.34 |
| OCRia-nano | 8 CPU | 60.22 | 1,036 | 3,480 | 4.52 | 30.55 |
| OCRia-nano | 16 CPU | 60.22 | 987 | 3,088 | 6.09 | 44.59 |
| docTR | 1 CPU | 197.48 | 6,165 | 10,967 | 0.14 | 177.51 |
| docTR | 4 CPU | 197.48 | 6,323 | 10,988 | 0.54 | 164.27 |
| docTR | 8 CPU | 197.48 | 6,347 | 11,296 | 1.02 | 168.54 |
| docTR | 16 CPU | 197.48 | 6,722 | 11,898 | 1.66 | 203.44 |
| Tesseract 5 | 1 CPU | 4.11 | 877 | 1,876 | 1.01 | 20.91 |
| Tesseract 5 | 4 CPU | 4.11 | 961 | 2,077 | 3.46 | 20.58 |
| Tesseract 5 | 8 CPU | 4.11 | 929 | 2,119 | 6.26 | 22.04 |
| Tesseract 5 | 16 CPU | 4.11 | 917 | 2,041 | 10.32 | 26.32 |
| PP-OCRv6 Small | H100 | 31.19 | 3,017 | 3,140 | 0.39 | 3,196.44 |
| PP-OCRv6 Tiny | H100 | 6.30 | 2,109 | 2,252 | 0.55 | 2,277.21 |
| docTR | H100 | 197.48 | 85 | 166 | 10.35 | 121.90 |
| PP-OCRv6 Small | L4 | 31.19 | 508 | 720 | 1.89 | 146.07 |
| PP-OCRv6 Tiny | L4 | 6.30 | 236 | 416 | 3.98 | 69.33 |
| docTR | L4 | 197.48 | 181 | 330 | 4.90 | 56.41 |

The interfaces were OCRia-nano through LiteParse, Indra 1.2, PP-OCRv6 Small and Tiny exports, docTR DB-ResNet50 with PARSeq, and Tesseract 5 English. The baseline accuracy records were reused after checking input order and per-unit denominators. On L4, Caspian OCR Mini recovered 2,129/2,356 CORD v2 words (90.37%) and 4,008/9,658 GNHK words (41.50%). Only these two tasks were checked on CUDA.

## Geometry and reading order

On all 728 word pages, 207,011 of 235,992 reference words have a spatial match at polygon IoU 0.50 (87.72%). Requiring an exact transcript gives 190,897 matches (80.89%). At IoU 0.75, spatial recall is 47.94% (113,143) and exact recall is 44.47% (104,955). Median IoU among primary exact matches is 0.759.

On 581 reserved pages, exact recall at IoU 0.75 rose by 24.06 percentage points, from 38,219 to 82,645 of 184,676 words. At 0.50, the corresponding counts were 131,318 and 148,957. Median matched IoU moved from 0.672 to 0.760. These comparisons hold the weights fixed and change the SDK from 1.0.0 to 1.0.1.

On 200 OmniDocBench pages, 3,107 of 3,137 eligible blocks contain a uniquely assigned word center. We order blocks by the median output index of their assigned words. Pair agreement averages 95.86% across 196 scorable pages. Pooling the 58,893 covered pairs gives 89.26% agreement (52,567 correct). This diagnostic is separate from the headline score.

## Reproduction

Run `python benchmarks/validate.py` to verify the published aggregates, splits, timing inputs and cost arithmetic. [Protocol](benchmarks/README.md) describes the metric helpers and what requires separate data access. The task definition and software interface determine the result.

We compared SHA-256 image hashes for 62,746 crop records (including blank negatives) and 300 detection pages with 1,561 evaluation inputs. The nine audited archives contained no exact matches. This check cannot exclude recoded images, related templates or shared writers.

The SDK estimates word confidence from character scores. Validate amounts, names and identifiers before using the result to take action. Use stricter localization tests for highlighting and redaction.
