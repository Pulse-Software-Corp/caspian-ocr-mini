"""Minimal 3-parameter logistic word-confidence mapping."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence


def _logit(prob: float) -> float:
    clamped = max(1e-5, min(1.0 - 1e-5, float(prob)))
    return math.log(clamped / (1.0 - clamped))


class LogisticConfidence:
    """Calibrates raw per-character CTC probabilities via a 3-parameter logistic curve."""

    def __init__(self, w_mean_logit: float = 0.6, w_min_logit: float = 0.4, bias: float = 0.0) -> None:
        self.w_mean_logit = float(w_mean_logit)
        self.w_min_logit = float(w_min_logit)
        self.bias = float(bias)

    @classmethod
    def from_file(cls, path: str | Path) -> "LogisticConfidence":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            w_mean_logit=float(data.get("w_mean_logit", 0.6)),
            w_min_logit=float(data.get("w_min_logit", 0.4)),
            bias=float(data.get("bias", 0.0)),
        )

    def score(self, char_probs: Sequence[float]) -> float:
        if not char_probs:
            return 0.0
        mean_p = sum(char_probs) / float(len(char_probs))
        min_p = min(char_probs)
        z = self.w_mean_logit * _logit(mean_p) + self.w_min_logit * _logit(min_p) + self.bias
        z = max(-25.0, min(25.0, z))
        return 1.0 / (1.0 + math.exp(-z))
