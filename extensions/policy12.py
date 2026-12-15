"""Phase 12 unsupervised risk gate, empty-matrix strip suppression, and calibrated REVIEW policy.

No file names, cohort labels, or ground-truth targets enter primary inference or routing.
"""

from __future__ import annotations

import numpy as np

from policy9 import robust_area as robust_area9
from policy11 import TOL, _post_review_needed, robust_area11


def risk12(x: dict, vertical: bool) -> float:
    """Dimensionless single-view risk score (>= 1.0 triggers auxiliary acquisition)."""
    delta = abs(float(x["raw"]) - float(x["coarse"]))
    lg_s = float(x["local_gap"]) * float(x["spread"])
    if vertical:
        return float(
            max(
                float(x["density"]) / 0.30,
                float(x["ambiguity"]) / 12.0,
                float(x["spread"]) / TOL,
                float(x["em_gap"]) / 25.0,
                delta / 24.5,
                lg_s / 72.0,
            )
        )
    return float(
        max(
            delta / (2.0 * TOL),
            float(x["ambiguity"]) / 15.0,
            lg_s / 50.0,
        )
    )


def robust_area12(z: dict) -> float:
    """Estimate strip area fraction from shared centre context while suppressing etched-matrix illusions."""
    tone = float(z["tone_area"])
    sup = float(z["support"])
    deep = float(z["deep"])
    sm = float(z["smooth_area"])
    if tone < 15.0 and sup < 0.5:
        return float(np.median([deep, sup, sm]))

    deep_ratio = float(z.get("deep_ratio", deep / max(tone, 1e-6)))
    smooth_ratio = float(z.get("smooth_ratio", sm / max(tone, 1e-6)))
    support_ratio = sup / max(tone, 1e-6)
    if deep_ratio < 0.55 and (smooth_ratio < 0.35 or support_ratio < 0.35):
        return 0.0

    vals = [float(z[f"r{r}s{s}"]) for r in (0, 1, 2) for s in ("1.5", "3")]
    area = float(np.median(vals))
    if area < 15.0 and sup >= 0.5:
        area += min(1.0, max(0.0, float(z["material"]) - area) * 0.2)
    return area


_STRIP_HEADS = {
    "fixed": lambda z: float(z["r2s3"]),
    "median": lambda z: float(np.median([float(z[f"r{r}s{s}"]) for r in (0, 1, 2) for s in ("1.5", "3")])),
    "robust9": robust_area9,
    "robust11": robust_area11,
    "robust12": robust_area12,
}


def decide12(
    xs: list[dict],
    vertical: bool,
    buy,
    threshold: float = 1.0,
    scores: list[float] | None = None,
    head: str = "robust12",
    budget: bool = True,
    abstain: bool = False,
) -> list[dict]:
    """Stream policy for one full-frame ROI (len=1) or paired Top/Bottom strip group (len=2)."""
    if len(xs) != (2 if vertical else 1):
        raise ValueError("Incorrect group size")
    if scores is None:
        scores = [risk12(x, vertical) for x in xs]
    if len(scores) != len(xs):
        raise ValueError("Missing risk score")

    flags = [float(s) >= float(threshold) for s in scores]
    result = [
        dict(risk=float(s), request=int(f), action="STOP", pred=float(x["initial"]))
        for s, f, x in zip(scores, flags, xs)
    ]
    if not any(flags):
        return result

    evidence = buy() if budget else None
    strip_fn = _STRIP_HEADS.get(head, robust_area12)
    for i, (flag, res) in enumerate(zip(flags, result)):
        if not flag:
            continue
        if not evidence:
            res.update(action="REVIEW", pred=None)
            continue
        z = evidence[i] if vertical else evidence[0]
        est = float(strip_fn(z)) if vertical else float(z["initial"])
        if not (np.isfinite(est) and 0.0 <= est <= 100.0):
            res.update(action="REVIEW", pred=None)
        elif abstain and _post_review_needed(xs[i], z, est, vertical):
            res.update(action="REVIEW", pred=None)
        else:
            res.update(action="RESCAN_STOP", pred=est)
    return result


__all__ = ["TOL", "decide12", "risk12", "robust_area12"]
