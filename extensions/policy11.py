"""Phase 11 unsupervised risk gate, empty-matrix strip filter, and calibrated REVIEW policy.

No file names, cohort labels, or ground-truth targets enter primary inference or routing.
"""

from __future__ import annotations

import numpy as np

from policy9 import robust_area as robust_area9

TOL = 5.0


def risk11(x: dict, vertical: bool) -> float:
    """Dimensionless single-view risk score (>= 1.0 triggers auxiliary acquisition)."""
    delta = abs(float(x["raw"]) - float(x["coarse"]))
    if vertical:
        return float(
            max(
                float(x["density"]) / 0.30,
                float(x["ambiguity"]) / 12.0,
                float(x["spread"]) / TOL,
                float(x["em_gap"]) / 25.0,
                delta / 24.5,
            )
        )
    return float(
        max(
            delta / (2.0 * TOL),
            float(x["ambiguity"]) / 15.0,
            (float(x["local_gap"]) * float(x["spread"])) / 72.0,
        )
    )


def robust_area11(z: dict) -> float:
    """Estimate strip area fraction from shared centre context while suppressing etched matrix artifacts."""
    tone = float(z["tone_area"])
    sup = float(z["support"])
    deep = float(z["deep"])
    sm = float(z["smooth_area"])
    if tone < 15.0 and sup < 0.5:
        return float(np.median([deep, sup, sm]))

    deep_ratio = float(z.get("deep_ratio", deep / max(tone, 1e-6)))
    smooth_ratio = float(z.get("smooth_ratio", sm / max(tone, 1e-6)))
    if deep_ratio < 0.50 and smooth_ratio < 0.35:
        # Dark tail pixels belong to rough etched matrix rather than coherent carbides
        return 0.0

    vals = [float(z[f"r{r}s{s}"]) for r in (0, 1, 2) for s in ("1.5", "3")]
    area = float(np.median(vals))
    if area < 15.0 and sup >= 0.5:
        area += min(1.0, max(0.0, float(z["material"]) - area) * 0.2)
    return area


def _post_review_needed(x_init: dict, z_aux: dict, est: float, vertical: bool) -> bool:
    """Conservative second-stage abstention check after auxiliary view is acquired."""
    if vertical:
        tone = float(z_aux["tone_area"])
        deep_ratio = float(z_aux.get("deep_ratio", float(z_aux["deep"]) / max(tone, 1e-6)))
        rc = abs(float(x_init["raw"]) - float(x_init["coarse"]))
        conflict = abs(float(x_init["initial"]) - float(est)) > 11.0
        unstable = float(x_init["spread"]) > 1.0 or rc > 12.0
        return bool(deep_ratio >= 0.50 and conflict and unstable)
    # Non-vertical: abstain only if the nominal/reference fallback itself shows extreme structural breakdown
    aux_r = risk11(z_aux, vertical=False)
    return bool(aux_r >= 2.2)


def decide11(
    xs: list[dict],
    vertical: bool,
    buy,
    threshold: float = 1.0,
    scores: list[float] | None = None,
    head: str = "robust11",
    budget: bool = True,
    abstain: bool = False,
) -> list[dict]:
    """Stream policy for one full-frame ROI (len=1) or paired Top/Bottom strip group (len=2)."""
    if len(xs) != (2 if vertical else 1):
        raise ValueError("Incorrect group size")
    if scores is None:
        scores = [risk11(x, vertical) for x in xs]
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
    for i, (flag, res) in enumerate(zip(flags, result)):
        if not flag:
            continue
        if not evidence:
            res.update(action="REVIEW", pred=None)
            continue
        if vertical:
            z = evidence[i]
            if head == "fixed":
                est = float(z["r2s3"])
            elif head == "median":
                est = float(np.median([float(z[f"r{r}s{s}"]) for r in (0, 1, 2) for s in ("1.5", "3")]))
            elif head == "robust9":
                est = float(robust_area9(z))
            else:
                est = float(robust_area11(z))
        else:
            z = evidence[0]
            est = float(z["initial"])

        if not (np.isfinite(est) and 0.0 <= est <= 100.0):
            res.update(action="REVIEW", pred=None)
        elif abstain and _post_review_needed(xs[i], z, float(est), vertical):
            res.update(action="REVIEW", pred=None)
        else:
            res.update(action="RESCAN_STOP", pred=float(est))
    return result
