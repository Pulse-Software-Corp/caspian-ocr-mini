"""Reference scoring functions for OCR transcripts and quadrilaterals."""
from __future__ import annotations
from collections import defaultdict, Counter
import re
import unicodedata
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment


def norm_text(s: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s or "")).split())


def poly_iou_iom(p, q) -> tuple[float, float]:
    """Return exact convex polygon (IoU, IoM) where IoM = intersection / min(area_p, area_q)."""
    p = np.ascontiguousarray(p, np.float32)
    q = np.ascontiguousarray(q, np.float32)
    if p.shape != (4, 2) or q.shape != (4, 2):
        return 0.0, 0.0
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        return 0.0, 0.0
    if (np.minimum(p.max(0), q.max(0)) <= np.maximum(p.min(0), q.min(0))).any():
        return 0.0, 0.0
    hp = cv2.convexHull(p).reshape(-1, 2)
    hq = cv2.convexHull(q).reshape(-1, 2)
    ap = float(cv2.contourArea(hp))
    aq = float(cv2.contourArea(hq))
    if ap <= 1e-4 or aq <= 1e-4:
        return 0.0, 0.0
    inter = max(0.0, float(cv2.intersectConvexConvex(hp, hq)[0]))
    iou = min(1.0, inter / max(1e-8, ap + aq - inter))
    iom = min(1.0, inter / max(1e-8, min(ap, aq)))
    return iou, iom

def _bipartite_match(edges: list[tuple[int, int, float, bool]], th: float, strict: bool,
                     exclude_g: set[int] = frozenset(), exclude_p: set[int] = frozenset()) -> dict[int, int]:
    adj = defaultdict(list)
    rev = defaultdict(list)
    weights = {}
    for i, j, v, same in edges:
        if v + 1e-10 < th or (strict and not same) or i in exclude_g or j in exclude_p:
            continue
        adj[i].append(j)
        rev[j].append(i)
        weights[i, j] = v
    seen = set()
    matches = {}
    for g in adj:
        if g in seen:
            continue
        a, b = set(), set()
        stack = [(0, g)]
        while stack:
            side, k = stack.pop()
            if not side:
                if k in a:
                    continue
                a.add(k)
                seen.add(k)
                stack.extend((1, j) for j in adj[k] if j not in b)
            else:
                if k in b:
                    continue
                b.add(k)
                stack.extend((0, i) for i in rev[k] if i not in a)
        if len(a) == len(b) == 1:
            matches[next(iter(a))] = next(iter(b))
            continue
        aa, bb = sorted(a), sorted(b)
        ib = {x: idx for idx, x in enumerate(bb)}
        mat = np.zeros((len(aa), len(bb)))
        for ix, i in enumerate(aa):
            for j in adj[i]:
                mat[ix, ib[j]] = 1.0 + weights[i, j] / (1.0 + max(len(aa), len(bb)))
        ii, jj = linear_sum_assignment(mat, maximize=True)
        for i, j in zip(ii, jj):
            if mat[i, j] > 0:
                matches[aa[i]] = bb[j]
    return matches

def match_words_multi(
    gold: list[dict],
    preds: list[dict],
    fair_iou: float = 0.30,
    fair_iom: float = 0.70,
    fair_iom_min_iou: float = 0.20,
) -> dict:
    """Compute primary, two strict and text-only matches for one page."""
    edges_fair = []
    edges_50 = []
    pair_geom: dict[tuple[int, int], tuple[float, float]] = {}
    ng, np_ = len(gold), len(preds)
    g_txts = [norm_text(gw.get("text")) for gw in gold]
    p_txts = [norm_text(pw.get("text")) for pw in preds]

    if ng > 0 and np_ > 0:
        g_qs = [np.asarray(gw["quad"], dtype=np.float32) for gw in gold]
        p_qs, p_valid = [], []
        for j, pw in enumerate(preds):
            q = pw.get("quad")
            if q is None:
                continue
            qa = np.asarray(q, dtype=np.float32)
            if qa.shape == (4, 2) and np.isfinite(qa).all():
                p_qs.append(qa)
                p_valid.append(j)
        if p_qs:
            g_arr = np.stack(g_qs, axis=0)
            p_arr = np.stack(p_qs, axis=0)
            g_min, g_max = g_arr.min(axis=1), g_arr.max(axis=1)
            p_min, p_max = p_arr.min(axis=1), p_arr.max(axis=1)
            ov = (
                (g_max[:, None, 0] > p_min[None, :, 0])
                & (p_max[None, :, 0] > g_min[:, None, 0])
                & (g_max[:, None, 1] > p_min[None, :, 1])
                & (p_max[None, :, 1] > g_min[:, None, 1])
            )
            ii, jj = np.nonzero(ov)
            for i_idx, v_idx in zip(ii.tolist(), jj.tolist()):
                j_orig = p_valid[v_idx]
                iou, iom = poly_iou_iom(g_qs[i_idx], p_qs[v_idx])
                if iou + 1e-10 >= fair_iou or (iom + 1e-10 >= fair_iom and iou + 1e-10 >= fair_iom_min_iou):
                    same = (g_txts[i_idx] == p_txts[j_orig])
                    w_sc = max(iou, 0.5 * (iou + iom))
                    edges_fair.append((i_idx, j_orig, w_sc, same))
                    pair_geom[(i_idx, j_orig)] = (iou, iom)
                    if iou + 1e-10 >= 0.50:
                        edges_50.append((i_idx, j_orig, iou, same))

    def _finish(ed, th):
        ex = _bipartite_match(ed, th, strict=True)
        loc = _bipartite_match(ed, th, strict=False)
        rem = _bipartite_match(ed, th, strict=False, exclude_g=set(ex), exclude_p=set(ex.values()))
        st = []
        for i in range(ng):
            if i in ex:
                st.append(("exact", ex[i]))
            elif i in rem:
                st.append(("different", rem[i]))
            else:
                st.append(("missing", None))
        return {"e": len(ex), "l": len(loc), "g": ng, "p": np_}, st

    m_fair, st_fair = _finish(edges_fair, 0.01)
    m_50, st_50 = _finish(edges_50, 0.50)
    ex75 = _bipartite_match(edges_50, 0.75, strict=True)
    m_50["strict_e"] = len(ex75)

    g_bag = Counter(t for t in g_txts if t)
    p_bag = Counter(t for t in p_txts if t)
    bag_hit = sum(min(v, p_bag.get(k, 0)) for k, v in g_bag.items())
    bag_g = sum(g_bag.values())
    bag_p = sum(p_bag.values())

    return {
        "fair": m_fair, "states_fair": st_fair,
        "strict50": m_50, "states_50": st_50,
        "bag": {"hit": bag_hit, "g": bag_g, "p": bag_p},
        "pair_geom": pair_geom,
    }


def _filter_gnhk_ignore(words: list[dict], ignore_quads: list) -> list[dict]:
    import cv2
    import numpy as np

    if not ignore_quads:
        return words
    ig_polys = []
    for ig in ignore_quads:
        arr = np.asarray(ig, dtype=np.float32)
        if arr.shape == (4, 2) and np.isfinite(arr).all():
            ig_polys.append(cv2.convexHull(arr).reshape(-1, 2))
    if not ig_polys:
        return words
    kept = []
    for w in words:
        q = w.get("quad")
        if not q:
            continue
        pt = tuple(map(float, np.asarray(q, dtype=np.float32).mean(0)))
        if any(cv2.pointPolygonTest(m, pt, False) >= 0 for m in ig_polys):
            continue
        kept.append(w)
    return kept


def _norm_text_for_ned(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokenize_mixed(s: str) -> list[str]:
    """Tokenize mixed English/CJK/numeric text fairly: individual CJK chars + Latin/digit words."""
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    toks: list[str] = []
    buf: list[str] = []
    for ch in s:
        cp = ord(ch)
        is_cjk = (
            (0x4E00 <= cp <= 0x9FFF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0x3040 <= cp <= 0x30FF)
            or (0xAC00 <= cp <= 0xD7AF)
        )
        if is_cjk:
            if buf:
                toks.append("".join(buf))
                buf = []
            toks.append(ch)
        elif ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                toks.append("".join(buf))
                buf = []
    if buf:
        toks.append("".join(buf))
    return toks


def _norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return re.findall(r"[^\W_]+", text)


def word_counts(gold, predictions, ignore=()):
    """Both lists contain dictionaries with text and quad. Ignore is for GNHK."""
    filtered = _filter_gnhk_ignore(predictions, ignore)
    result = match_words_multi(gold, filtered)
    primary, strict = result["fair"], result["strict50"]
    return [primary["g"], primary["p"], primary["e"], primary["l"],
            strict["e"], strict["strict_e"], result["bag"]["hit"]]


def invoice_counts(reference_tokens, prediction):
    """Reference tokens form a multiset. Return denominator, predictions and hits."""
    refs, preds = Counter(reference_tokens), Counter(_tokenize_mixed(prediction))
    return [sum(refs.values()), sum(preds.values()), sum((refs & preds).values())]


def document_coverage(reference_tokens, page_predictions):
    """Aggregate all pages within one ParseBench document before matching."""
    refs = Counter(reference_tokens)
    preds = Counter(t for page in page_predictions for t in _norm_words(page))
    if not refs:
        return 1.0
    return sum((refs & preds).values()) / sum(refs.values())


def transcription_similarity(reference, prediction):
    from rapidfuzz.distance import Levenshtein
    ref, hyp = _norm_text_for_ned(reference), _norm_text_for_ned(prediction)
    return 1.0 - Levenshtein.distance(ref, hyp) / max(1, len(ref), len(hyp))
