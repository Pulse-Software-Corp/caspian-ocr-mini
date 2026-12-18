---
license: other
license_name: pulse-open-weights-1.2
license_link: https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/LICENSE
library_name: pulse-caspian-ocr
pipeline_tag: image-to-text
tags:
- ocr
- document-understanding
- onnx
- multilingual
- cpu
---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./research/pulse-labs-dark.svg">
  <img src="./research/pulse-labs.png" alt="Pulse Labs" width="176">
</picture>

# Caspian OCR Mini

[Source](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/tree/main) · [Technical report (PDF)](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/caspian_ocr_mini_technical_report.pdf) · [Evaluation tables](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/BENCHMARKS_AND_COST_REPORT.md) · [Provenance manifest](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/PROVENANCE_MANIFEST.json)

Caspian is our open-weight model family. Our first release, **Caspian OCR Mini**, runs on CPUs and starts with just **12.39 MB** of model files. It reads printed text and handwriting, returning the text, confidence score and polygon for each word. The balanced reader uses **40.73 MB** with all four recognizers available. Once downloaded, the files work offline.

This release pairs model 1.0.0 with SDK 1.0.3. The benchmarks used SDK 1.0.1 with the same 17 model files. The [changelog](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/v1.0.3/CHANGELOG.md) describes the fix for text lines clipped at page edges.

**#1 of 7 on the reserved seven-task mean.** Caspian OCR Mini scored **73.88** on 1,269 evaluation units, 4.23 points ahead of OCRia-nano. Across the six public tasks it also ranked first, scoring **72.05** on 954 units, 3.76 points ahead of Indra 1.2.

![Reserved score, model size and throughput across seven OCR systems](./research/accuracy.png)

[Ranked comparison](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/accuracy.png) · [File inventory](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/tree/v1.0.3/onnx)

## Model details

The orientation model evaluates quarter-turns. The detector predicts a center region and two line boundaries. A four-class router reads each rectified crop at a height of 32 pixels. The Latin (558 classes), handwriting (220 classes), CJK (6,500 classes) and multilingual (1,542 classes, 18 scripts) recognizers take height-48 strips and use temporal attention followed by CTC decoding. The reader projects character spans back into input coordinates. Adaptive detection may revisit a page and uncertain lines may use a second specialist. Each line starts with one recognizer.

The 17 files in the [manifest](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/MANIFEST.json) occupy 116.91 MB across all profiles. Balanced CPU uses 12.39 MB at startup and 40.73 MB across all routes. CUDA uses FP32 graphs, 20.11 MB initially and 79.19 MB across all routes. SDK 1.0.3 uses model 1.0.0.

## Use

Install the SDK with the PDF extra using the [installation instructions](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/tree/main#read-a-document).

```python
from pulse_caspian_ocr import CaspianOCRMini

reader = CaspianOCRMini(precision="balanced", threads=1)
try:
    result = reader.read_file("invoice.pdf", pdf_mode="ocr")
    for page in result["pages"]:
        print(page["text"])
        for word in page["words"]:
            print(word["text"], word["polygon"], word["confidence"])
finally:
    reader.close()
```

## Training and provenance

The detector, orientation classifier, recognizers and router are Pulse models. The two-block handwriting student learns from transcription labels and a three-block teacher. We trained the CJK and multilingual recognizers on rendered lines with vocabularies built from HPLT text. Both networks and the script router started from random initialization. The [notices](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/NOTICE) credit the document, handwriting and text collections.

A logistic fit maps word evidence to a confidence score. Expected calibration error fell from 0.1214 to 0.0182 on the same 11,354 words used for fitting. Calibration can vary on new documents.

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

On 581 held-out pages, Caspian matched the text and location of **80.66%** of 184,676 reference words at a polygon intersection over union (IoU) of at least 0.50. At the stricter 0.75 threshold, exact word recall was **44.75%**.

The lead on the four word tasks is 1.14 points (paired 95% interval −0.49 to +2.85). Caspian OCR Mini scores 77.55 across the three document content tasks.

On 16 receipts and 16 handwritten pages, 16 CPU workers processed **18.496 pages/s** at a projected **USD 14.69 per million pages**. Four cores gave the lowest projected cost at USD 9.76 per million pages. A single GPU worker processed 3.674 pages/s on L4 and 6.901 on H100.

## Spatial output

On all 728 word pages, 207,011 of 235,992 reference words have a spatial match at polygon IoU 0.50 (87.72%). Requiring an exact transcript gives 190,897 matches (80.89%). At IoU 0.75, spatial recall is 47.94% (113,143) and exact recall is 44.47% (104,955). Median IoU among primary exact matches is 0.759.

On 200 OmniDocBench pages, 3,107 of 3,137 eligible blocks contain a uniquely assigned word center. We order blocks by the median output index of their assigned words. Pair agreement averages 95.86% across 196 scorable pages. Pooling the 58,893 covered pairs gives 89.26% agreement (52,567 correct). This diagnostic is separate from the headline score.

## Intended use and limits

Use for document transcription, word alignment and search indexing. On the full GNHK handwriting panel, exact recall is 41.57% under the primary rule and 20.16% at polygon IoU 0.75. Business documents in the study are predominantly Latin. Validate cursive writing, mixed scripts, tables and complex reading order on the intended documents.

The SDK estimates word confidence from character scores. Validate amounts, names and identifiers before using the result to take action. Use stricter localization tests for highlighting and redaction.

## License

The [Python SDK and CLI](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/LICENSE-CODE) use Apache-2.0. The [Pulse Open-Weights Model License v1.2](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/blob/main/LICENSE) governs weights, vocabularies and calibration. Anyone, including competitors, may evaluate, commission paid benchmarks and publish results under Section 2(d) without prior approval, regardless of revenue or funding. Identify the version and material changes and use data you have the right to disclose.

Competitors need a separate written license for any other use. Section 3 also requires separate written permission to use the model, its derivatives or outputs to develop competing offerings or train another model to reproduce the covered capabilities.

For internal business or commercial use under Section 2(b), both group gross revenue for the preceding 12 months and total outside funding must be below USD 1 million. Section 4 covers attribution and redistribution. [Contact Pulse](mailto:security@runpulse.com) for other uses.
