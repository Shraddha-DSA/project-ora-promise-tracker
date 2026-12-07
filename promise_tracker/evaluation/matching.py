from __future__ import annotations
import re


def norm_span(s: str) -> str:
    return re.sub(r"[\s]+", " ", re.sub(r"[^\w\s']", " ", (s or "").lower())).strip()


def interval(text: str, span: str):
    i = (text or "").lower().find((span or "").lower().strip())
    return (i, i + len(span.strip())) if i >= 0 and span and span.strip() else None


def iou(text: str, a: str, b: str) -> float:
    ia, ib = interval(text, a), interval(text, b)
    if not ia or not ib:                       # span not found in text (model hallucinated): fall back to word overlap
        wa, wb = set(norm_span(a).split()), set(norm_span(b).split())
        return len(wa & wb) / len(wa | wb) if wa and wb else 0.0
    inter = max(0, min(ia[1], ib[1]) - max(ia[0], ib[0]))
    union = (ia[1] - ia[0]) + (ib[1] - ib[0]) - inter
    return inter / union if union else 0.0


def match_message(text: str, gold: list, pred: list, require_owner: bool, threshold: float = 0.5) -> list:
    """Greedy one-to-one matching of predicted to gold promises inside one message, best IoU first."""
    pairs = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if require_owner and (g["owner"] or "").lower() != (p.get("owner") or "").lower():
                continue
            s = iou(text, g["source_span"], p.get("source_span") or "")
            if s >= threshold:
                pairs.append((s, gi, pi))
    pairs.sort(key=lambda x: -x[0])
    used_g, used_p, out = set(), set(), []
    for s, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); out.append((gi, pi))
    return out
