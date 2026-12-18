"""Supplementary layout diagnostics for the Caspian OCR Mini report.

Supply SDK words in emission order, each with a four-point quad and text.
Input coordinates must be in the same pixel space as the annotations.
"""
from itertools import combinations
from statistics import median

import cv2
import numpy as np

from . import metrics


def polygon_counts(gold, words, ignore=()):
    """Return additive spatial counts and primary-match IoUs for one page."""
    if ignore:
        words = metrics._filter_gnhk_ignore(words, ignore)
    result = metrics.match_words_multi(gold, words)
    primary, strict = result["fair"], result["strict50"]
    geometry = result["pair_geom"]
    # Every IoU >= .50 edge is in the primary geometric candidate set.
    edges = [(i, j, u, True) for (i, j), (u, _) in geometry.items()]
    return {
        "gold": primary["g"], "predicted": primary["p"], "exact": primary["e"],
        "loc50": strict["l"], "loc75": len(metrics._bipartite_match(edges, .75, False)),
        "exact50": strict["e"], "exact75": strict["strict_e"],
        "iou": [geometry[i, j][0] for i, (state, j) in enumerate(result["states_fair"])
                if state == "exact"],
    }


def block_order(blocks, words):
    """Blocks are unique, explicitly ordered reference polygons in reading order.

    Exclude centers that cannot be assigned uniquely. A block without any
    remaining words has no position. Tied positions count as incorrect.
    """
    polygons = [np.asarray(b, dtype=np.float32).reshape(-1, 2) for b in blocks]
    indices = [[] for _ in polygons]
    for j, word in enumerate(words):
        center = tuple(map(float, np.mean(word["quad"], axis=0)))
        inside = [i for i, shape in enumerate(polygons)
                  if cv2.pointPolygonTest(shape, center, False) >= 0]
        if len(inside) == 1:
            indices[inside[0]].append(j)
    ranks = [median(seq) if seq else None for seq in indices]
    result = {"eligible": len(ranks), "covered": sum(x is not None for x in ranks)}
    for adjacent, pairs in [(False, combinations(ranks, 2)), (True, zip(ranks, ranks[1:]))]:
        total = matched = correct = ties = 0
        for a, b in pairs:
            total += 1
            if a is not None and b is not None:
                matched += 1
                correct += int(a < b)
                ties += int(a == b)
        key = "adj_" if adjacent else ""
        result["adjacent" if adjacent else "pairs"] = total
        result[key + "matched"] = matched
        result[key + "correct"] = correct
        result[key + "ties"] = ties
    return result
