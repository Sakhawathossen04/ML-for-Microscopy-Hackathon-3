"""Phase 11 unsupervised image inference, spatial mask extraction, and multi-view fusion.

No image identifier, cohort/specimen tag, test label, or prior prediction enters
inference. Every quantity is derived solely from the pixel arrays provided.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

from phase3 import smooth, closing, threshold
from phase6 import Experts, fraction


def _unit(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _bounded(x: float, limit: float = 4.0) -> float:
    return float(max(-limit, min(limit, x)))


def _edge_density(mask: np.ndarray) -> float:
    edge = sum(np.count_nonzero(np.diff(mask, axis=axis)) for axis in (0, 1))
    return float(edge / max(1, int(mask.sum())))


def _affinity_map(e: Experts, sl: tuple) -> np.ndarray:
    """Construct a continuous pixel-block foreground score in [0, 1].

    Combines signed contrast distance (-dc), EM posterior, and morphology-filtered
    multiscale consensus (plus local contrast under high ambiguity) without extra
    spatial blur, yielding crisp block masks aligned with the predicted fraction.
    """
    dc_sig = 0.5 + 0.5 * np.clip(-e.dc[sl], -1.0, 1.0)
    em = np.clip(e.cm[sl], 0.0, 1.0)
    ms = np.clip(e.candidates()["multiscale"][sl], 0.0, 1.0)
    loc = np.mean([e.local[r][sl].astype(np.float32) for r in (12, 16, 20)], axis=0)
    u = float(100.0 * e.band[sl].mean())
    loc_w = 0.15 * _unit((u - 12.0) / 8.0)
    raw_score = dc_sig + 0.4 * em + 0.4 * ms + loc_w * loc
    lo, hi = float(raw_score.min()), float(raw_score.max())
    if hi - lo < 1e-6:
        return np.zeros_like(raw_score, dtype=np.float32)
    return ((raw_score - lo) / (hi - lo)).astype(np.float32)


def mask_from_score(score: np.ndarray, area_pct: float, target_shape: tuple[int, int]) -> np.ndarray:
    """Upsample block affinity score to target_shape and threshold to match area_pct."""
    pct = float(np.clip(area_pct, 0.0, 100.0))
    h, w = target_shape
    if pct <= 0.0:
        return np.zeros((h, w), dtype=bool)
    if pct >= 100.0:
        return np.ones((h, w), dtype=bool)
    # Piecewise-constant 4x4 block upscale preserves exact block ranking cleanly;
    # mild 2x2 sub-block box tie-breaking keeps exact percentile area when needed.
    full = score.repeat(4, axis=0).repeat(4, axis=1)
    if full.shape != (h, w):
        full = zoom(score.astype(np.float32), (h / score.shape[0], w / score.shape[1]), order=0, mode="nearest")
    cutoff = np.percentile(full, 100.0 - pct)
    return np.asarray(full >= cutoff, dtype=bool)


def infer(image: np.ndarray, return_spatial: bool = True) -> tuple[dict, dict]:
    """Run label-free single-view inference on (1024, w) uint8 image (w in {320, 464, 1024}).

    Fixes the Phase 8 strip-padding boundary bias so ambiguity and edge density
    are computed strictly over the valid interior slice `sl`, while keeping full
    1024x1024 crops numerically consistent with core8.
    """
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Expected grayscale uint8 2D array")
    if image.shape[0] != 1024 or image.shape[1] not in (320, 464, 1024):
        raise ValueError(f"Unexpected crop dimensions: {image.shape}")

    pad_w = (1024 - image.shape[1]) // 2
    padded = np.pad(image, ((0, 0), (pad_w, pad_w)), mode="reflect")
    e = Experts(padded)
    sl = np.s_[:, pad_w // 4 : 256 - pad_w // 4]

    area = lambda z: fraction(z[sl])
    local = np.array([area(z) for z in e.local.values()], dtype=float)
    g = area(e.g)
    f = area(e.candidates()["multiscale"])
    em = area(e.cm)

    # Strip-safe structural descriptors evaluated only inside the crop slice `sl`
    a = float(100.0 * e.band[sl].mean())
    s = float(local.std())
    d = _edge_density(e.g[sl])
    L = abs(g - float(local.mean()))
    E = abs(em - g)

    dense = _unit((d - 0.1) / 0.06) * _unit((a - 10.0) / 3.0)
    w = _unit((a - 10.0) / 4.0 + _unit((L - 20.0) / 10.0))
    m = f + w * (g - f) - dense * (L + _unit((s - 2.0) / 1.5) * min(L, 2.0 * E))
    guarded = g if (L > 30 and s < 1 and d < 0.12) else (g - L if (a > 12 and d > 0.14) else f)

    # Padded 4x4 block intensities avoid reflect-cutoff edge bias on strips
    block_pad = padded.astype(np.float32).reshape(256, 4, 256, 4).mean(axis=(1, 3)) / 255.0

    def global_area(r: int, sigma: float = 1.5, q: float = 5.0, offset: float = 0.0) -> float:
        z = closing(block_pad, r) if r else block_pad
        th = threshold(smooth(z, sigma), q, 100.0 - q)
        return fraction(th[sl] < offset)

    raw = global_area(0)
    fine = global_area(1)
    coarse = global_area(5)
    low = global_area(2, 2.5, 1.0, -0.04)
    hi = global_area(2, 2.5, 12.0, 0.0)

    flat = _unit((g - raw - 10.0) / 15.0)
    fill = _unit((g - 50.0) / 10.0)
    plate = g + _bounded((1.0 - fill) * (coarse - g) + fill * (hi - g)) * 0.65
    blend = _unit((g - coarse - 1.0) / 4.0) * _unit((g - 35.0) / 5.0)
    bright = _unit((em - g) / 4.0) * _unit((a - 4.0) / 3.0)
    texture = _unit((fine - g - 1.0) / 3.0) * _unit((coarse - g + 3.0) / 3.0)
    posterior = _unit((6.0 - a) / 2.0) * _unit((25.0 - g) / 5.0)
    unstable = _unit((s - 4.0) / 3.0)
    bg = m + _unit((m - g + 16.0) / 8.0) * 0.35 * _bounded(coarse - m)

    def combine(b: float, geometry: bool = True, mixture: bool = True) -> float:
        base = g + 0.5 * blend * _bounded(raw - g) * (1.0 - b) + b * 0.7 * _bounded(low - g)
        base += 0.65 * texture * _bounded(low - g)
        if mixture:
            base += posterior * _bounded(em - g)
        base = base * (1.0 - flat) + flat * plate + unstable * _bounded(raw - g)
        return base * (1.0 - dense) + dense * bg if geometry else base

    weight = bright * _unit(0.5 + (em - raw) / 8.0)
    final = float(np.clip(combine(weight), 0.0, 100.0))

    preds = {
        "phase7": f,
        "global_otsu": g,
        "guarded": guarded,
        "geometry": m,
        "median": float(np.median([raw, fine, coarse, low, hi, g, em])),
        "phase8": final,
        "core11": final,
    }
    preds = {k: float(np.clip(v, 0.0, 100.0)) for k, v in preds.items()}
    route = "dense correction" if dense > 0.5 else ("interior recovery" if flat > 0.5 else "scale consensus")

    score = _affinity_map(e, sl)
    mask = mask_from_score(score, final, image.shape) if return_spatial else None

    info = {
        "route": route,
        "ambiguity": a,
        "density": d,
        "spread": s,
        "local_gap": L,
        "em_gap": E,
        "raw": raw,
        "fine": fine,
        "coarse": coarse,
        "low": low,
        "high": hi,
        "posterior": em,
        "dense": dense,
        "flat": flat,
        "weight": weight,
        "delta": final - f,
        "action": "ACCEPT",
        "requests": 1,
    }
    if return_spatial:
        info["score_map"] = score
        info["mask"] = mask
        info["experts"] = e
        info["slice"] = sl
    return preds, info


def instability_penalty(info: dict, pred: float | None = None) -> float:
    """Unsupervised internal-disagreement variance score for quality-aware fusion."""
    rc = abs(float(info["raw"]) - float(info["coarse"]))
    fc = abs(float(info["fine"]) - float(info["coarse"]))
    hc = abs(float(info["posterior"]) - float(info["coarse"]))
    pen = (
        (float(info["local_gap"]) / 6.0) ** 2
        + (float(info["spread"]) / 2.5) ** 2
        + (float(info["ambiguity"]) / 10.0) ** 2
        + (float(info["em_gap"]) / 10.0) ** 2
        + (rc / 14.0) ** 2
        + (fc / 10.0) ** 2
        + (hc / 12.0) ** 2
    )
    return float(pen)


def fuse_bse(low_image: np.ndarray, high_image: np.ndarray) -> dict:
    """Quality-aware inverse-variance fusion of low-dwell and high-dwell BSE views.

    Avoids replacing a clean low-dwell estimate when the high-dwell histogram shifts
    into an unstable threshold mode, while retaining high-dwell SNR gains elsewhere.
    """
    p_l, i_l = infer(low_image, return_spatial=True)
    p_h, i_h = infer(high_image, return_spatial=True)

    pred_l = p_l["core11"]
    pred_h = p_h["core11"]

    pen_l = instability_penalty(i_l, pred_l)
    pen_h = instability_penalty(i_h, pred_h)

    inv_l = 1.0 / (0.15 + pen_l ** 1.5)
    inv_h = 1.0 / (0.10 + pen_h ** 1.5)
    w_h = float(inv_h / (inv_l + inv_h))
    w_l = 1.0 - w_h

    pred_fused = float(np.clip(w_l * pred_l + w_h * pred_h, 0.0, 100.0))
    score_fused = (w_l * i_l["score_map"] + w_h * i_h["score_map"]).astype(np.float32)
    mask_fused = mask_from_score(score_fused, pred_fused, low_image.shape)

    return {
        "pred": pred_fused,
        "mask": mask_fused,
        "score_map": score_fused,
        "w_low": w_l,
        "w_high": w_h,
        "pred_low": pred_l,
        "pred_high": pred_h,
        "pen_low": pen_l,
        "pen_high": pen_h,
        "mask_low": i_l["mask"],
        "mask_high": i_h["mask"],
    }


def fuse_se(low_bse_image: np.ndarray, se_image: np.ndarray) -> dict:
    """Polarity-aware detector-complementarity fusion between BSE and SE.

    SE contrast polarity is inferred solely from BSE interiors; SE only refines
    uncertain boundary transition zones when interior-vs-matrix separation in SE is
    statistically clear, preventing topographic edge bias from corrupting BSE.
    """
    p_b, i_b = infer(low_bse_image, return_spatial=True)
    pred_b = p_b["core11"]
    e_b: Experts = i_b["experts"]
    sl = i_b["slice"]
    score_b = i_b["score_map"]

    pad_w = (1024 - se_image.shape[1]) // 2
    se_pad = np.pad(se_image, ((0, 0), (pad_w, pad_w)), mode="reflect")
    se_block = se_pad.astype(np.float32).reshape(256, 4, 256, 4).mean(axis=(1, 3)) / 255.0
    se_obs = smooth(se_block, 1.5)[sl]

    fg_seed = score_b >= np.percentile(score_b, max(0.0, min(100.0, 100.0 - pred_b)))
    if not fg_seed.any() or fg_seed.all():
        return {
            "pred": pred_b,
            "mask": i_b["mask"],
            "score_map": score_b,
            "polarity": 0,
            "se_snr": 0.0,
            "se_weight": 0.0,
        }

    med_fg = float(np.median(se_obs[fg_seed]))
    med_bg = float(np.median(se_obs[~fg_seed]))
    diff = med_fg - med_bg
    polarity = -1 if diff > 0 else 1
    std_all = max(float(se_obs.std()), 1e-4)
    se_snr = abs(diff) / std_all

    # Orient so foreground is bright in [0, 1], evaluate Otsu contrast in padded frame
    se_pad_obs = smooth(se_block, 1.5)
    se_oriented = -se_pad_obs if diff > 0 else se_pad_obs
    se_th = threshold(se_oriented, 3, 97)[sl]
    se_prob = (0.5 + 0.5 * np.clip(-se_th, -1.0, 1.0)).astype(np.float32)

    # Boundary transition gate: only refine pixels near ambiguous BSE edges/margins
    rim = closing(fg_seed.astype(np.float32), 1) - (-closing(-fg_seed.astype(np.float32), 1))
    transition = (np.abs(e_b.dc[sl]) < 0.08) | (rim > 0)

    # Gate SE contribution by signal-to-noise ratio between BSE phases
    se_w = 0.25 * _unit((se_snr - 0.35) / 0.65)
    score_se = np.where(transition, (1.0 - se_w) * score_b + se_w * se_prob, score_b).astype(np.float32)
    mask_se = mask_from_score(score_se, pred_b, low_bse_image.shape)

    # Refined boundary shift: combine soft transition fraction with BSE estimate
    boundary_area = 100.0 * float((score_se >= 0.5).mean())
    raw_bse_bin = 100.0 * float((score_b >= 0.5).mean())
    pred_se = float(np.clip(pred_b + (boundary_area - raw_bse_bin), 0.0, 100.0))
    mask_se = mask_from_score(score_se, pred_se, low_bse_image.shape)

    return {
        "pred": pred_se,
        "mask": mask_se,
        "score_map": score_se,
        "polarity": polarity,
        "se_snr": float(se_snr),
        "se_weight": float(se_w),
    }


def overlap(mask: np.ndarray, truth: np.ndarray) -> float:
    """Pixel-level binary Intersection-over-Union."""
    m = np.asarray(mask, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    return float((m & t).sum() / max(1, (m | t).sum()))
