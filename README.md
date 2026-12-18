<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./research/pulse-labs-dark.svg">
  <img src="./research/pulse-labs.png" alt="Pulse Labs" width="176">
</picture>

# Caspian OCR Mini

[Technical report](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/research/caspian_ocr_mini_technical_report.pdf) · [Ranked comparison](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/research/accuracy.png) · [Benchmarks](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/BENCHMARKS.md) · [Model card](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/MODEL_CARD.md) · [Provenance](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/PROVENANCE_MANIFEST.json) · [Weights](https://huggingface.co/pulse-ai/Caspian-OCR-Mini)

Caspian is our open-weight model family. Our first release, **Caspian OCR Mini**, runs on CPUs and starts with just **12.39 MB** of model files. It reads printed text and handwriting, returning the text, confidence score and polygon for each word. The balanced reader uses **40.73 MB** with all four recognizers available. Once downloaded, the files work offline.

This release pairs model 1.0.0 with SDK 1.0.3. The benchmarks used SDK 1.0.1 with the same 17 model files. The [changelog](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/v1.0.3/CHANGELOG.md) describes the fix for text lines clipped at page edges.

**#1 of 7 on the reserved seven-task mean.** Caspian OCR Mini scored **73.88** on 1,269 evaluation units, 4.23 points ahead of OCRia-nano. Across the six public tasks it also ranked first, scoring **72.05** on 954 units, 3.76 points ahead of Indra 1.2.

![Reserved score, model size and throughput across seven OCR systems](./research/accuracy.png)

## Read a document

Use Python 3.10 or later. If the repositories require authentication, sign in to GitHub and Hugging Face with read access before the first run. From a clean environment, install the tagged SDK with PDF support. For images alone, use `python -m pip install .`.

```sh
git clone --branch v1.0.3 --depth 1 https://github.com/Pulse-Software-Corp/caspian-ocr-mini
cd caspian-ocr-mini
python -m pip install ".[pdf]"
pulse-caspian-ocr invoice.pdf --output words.json
```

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

On first use the SDK fetches only the required files. It checks file lengths and SHA-256 against the [installed manifest](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/pulse_caspian_ocr/MANIFEST.json). The [model snapshot](https://huggingface.co/pulse-ai/Caspian-OCR-Mini/tree/v1.0.3/onnx) is pinned. For offline use, copy the files inside `onnx/` into a directory and set `model_dir="/path/to/files", verify_weights=True`. Include all domains that the page may request. The [security guide](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/SECURITY.md) describes the trust boundary.

## Runtime profiles

| Profile | Detector | Recognition | Startup MB | All routes MB |
|---|---|---|---:|---:|
| CPU balanced | FP32 | Dynamic INT8 matrix products | 12.39 | 40.73 |
| CPU int8 | Selective INT8 | Dynamic INT8 matrix products | 10.58 | 38.92 |
| CPU fp32 or CUDA | FP32 | FP32 | 20.11 | 79.19 |

These are decimal model-file sizes with orientation enabled. The complete snapshot of all alternative precisions is 116.91 MB. Working memory and libraries are separate.

**CUDA.** In a fresh Python 3.10–3.12 environment with compatible CUDA 12 and cuDNN 9 libraries, install the CUDA wheel from the [release downloads](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/releases). Install exactly one SDK distribution per environment. Both provide the same import path.

```sh
python -m pip install "./pulse_caspian_ocr_cuda-1.0.3-py3-none-any.whl[pdf]"
python -m pip check
pulse-caspian-ocr scan.png --device cuda --output words.json
```

The balanced request uses FP32 on CUDA. The GPU batches compatible lines within a page. CPU INT8 is unavailable on CUDA. For throughput tests run independent reader instances. The benchmark worker configuration differs from the default interactive thread budget.

## Reading the output

The JSON output identifies the model as `caspian-ocr-mini`. It reports the model and SDK versions and the effective precision separately. Coordinates are in pixels relative to the top left of the decoded page. Each word has a quadrilateral, an axis-aligned bounding box and a confidence score. `pdf_mode="ocr"` rasterizes the page. `pdf_mode="hybrid"` can also use embedded text. The optical benchmark covers the image path.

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

The SDK estimates word confidence from character scores. Validate amounts, names and identifiers before using the result to take action. Use stricter localization tests for highlighting and redaction.

## License

The [Python SDK and CLI](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/LICENSE-CODE) use Apache-2.0. The [Pulse Open-Weights Model License v1.2](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/main/LICENSE) governs weights, vocabularies and calibration. Anyone, including competitors, may evaluate, commission paid benchmarks and publish results under Section 2(d) without prior approval, regardless of revenue or funding. Identify the version and material changes and use data you have the right to disclose.

Competitors need a separate written license for any other use. Section 3 also requires separate written permission to use the model, its derivatives or outputs to develop competing offerings or train another model to reproduce the covered capabilities.

For internal business or commercial use under Section 2(b), both group gross revenue for the preceding 12 months and total outside funding must be below USD 1 million. Section 4 covers attribution and redistribution. [Contact Pulse](mailto:security@runpulse.com) for other uses.
