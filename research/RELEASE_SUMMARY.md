# Caspian OCR Mini: High-Accuracy Document OCR on CPUs

**Pulse Labs** · 17 December 2026

[Technical report](caspian_ocr_mini_technical_report.pdf) · [Ranked comparison](accuracy.png) · [Overleaf source](Overleaf.zip) · [Tables and protocol](../BENCHMARKS.md) · [Provenance](../PROVENANCE_MANIFEST.json)

This release pairs model 1.0.0 with SDK 1.0.3. The benchmarks used SDK 1.0.1 with the same 17 model files. The [changelog](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/v1.0.3/CHANGELOG.md) describes the fix for text lines clipped at page edges.

**#1 of 7 on the reserved seven-task mean.** Caspian OCR Mini scored **73.88** on 1,269 evaluation units, 4.23 points ahead of OCRia-nano. Across the six public tasks it also ranked first, scoring **72.05** on 954 units, 3.76 points ahead of Indra 1.2.

Caspian OCR Mini leads on the four word tasks with an average of 71.12, ahead of PP-OCRv6 Small at 69.98. It ranks first in all seven leave-one-task-out comparisons. The smallest lead is 0.82 points when OmniDocBench is omitted.

On 581 held-out pages, Caspian matched the text and location of **80.66%** of 184,676 reference words at a polygon intersection over union (IoU) of at least 0.50. At the stricter 0.75 threshold, exact word recall was **44.75%**.

On 16 receipts and 16 handwritten pages, 16 CPU workers processed **18.496 pages/s** at a projected **USD 14.69 per million pages**. Four cores gave the lowest projected cost at USD 9.76 per million pages. A single GPU worker processed 3.674 pages/s on L4 and 6.901 on H100. See the [benchmark protocol](../BENCHMARKS.md) for assumptions.

The report covers training, the data audit, geometry and reading order. A separate simulation recovered 501 of 512 typeset fields on clean inputs and 414 after scan damage.

The [Python SDK and CLI](../LICENSE-CODE) use Apache-2.0. The [Pulse Open-Weights Model License v1.2](../LICENSE) governs weights, vocabularies and calibration. Anyone, including competitors, may evaluate, commission paid benchmarks and publish results under Section 2(d) without prior approval, regardless of revenue or funding. Identify the version and material changes and use data you have the right to disclose.

Competitors need a separate written license for any other use. Section 3 also requires separate written permission to use the model, its derivatives or outputs to develop competing offerings or train another model to reproduce the covered capabilities.

For internal business or commercial use under Section 2(b), both group gross revenue for the preceding 12 months and total outside funding must be below USD 1 million. Section 4 covers attribution and redistribution. [Contact Pulse](mailto:security@runpulse.com) for other uses.

The [LaTeX project](Overleaf.zip) includes the figures and source tables. Compile `main.tex` with pdfLaTeX to reproduce the release layout.
