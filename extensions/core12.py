"""Phase 12 unsupervised image inference, cross-microscope contrast stabilization, and multi-view fusion.

No image identifier, cohort/specimen tag, test label, or prior prediction enters inference.
Every prediction and mask is computed strictly from the pixel arrays supplied.
"""

from __future__ import annotations

import numpy as np

from core11 import (
    _affinity_map,
    _bounded,
    _edge_density,
    _unit,
    infer as infer11,
    instability_penalty,
    mask_from_score,
    overlap,
)
from phase3 import closing, smooth, threshold


def infer(image: np.ndarray, return_spatial: bool = True) -> tuple[dict, dict]:
    """Run label-free single-view Phase 12 inference on (1024, w) uint8 image (w in {320, 464, 1024}).

    Builds on `core11.infer` with two physics-grounded full-frame Vilella/contrast stabilizations:
    1. Overview network local consensus: when detector contrast shifts global Otsu and EM above
       multi-radius local closing consensus on dense dispersed networks (`d >= 0.11, s >= 2.8,
       L > 6.0, loc < g < em`), smoothly anchors back toward local closing consensus (`loc`).
    2. High-ambiguity smooth Detail tail anchor: when high threshold ambiguity (`a > 10.5`) on
       non-flat Detail crops (`d <= 0.105, s <= 2.0, flat < 0.25`) pulls global Otsu into the
       gray matrix tail while `low` stays anchored below `g` and `coarse < g`, blends toward `low`.
    """
    preds11, info11 = infer11(image, return_spatial=True)
    e = info11["experts"]
    sl = info11["slice"]
    loc = 100.0 * float(np.mean([e.local[r][sl].mean() for r in (12, 16, 20)]))

    g = float(preds11["global_otsu"])
    em = float(info11["posterior"])
    crs = float(info11["coarse"])
    low = float(info11["low"])
    d = float(info11["density"])
    a = float(info11["ambiguity"])
    s = float(info11["spread"])
    loc_gap = abs(g - loc)
    pred = float(preds11["core11"])
    route = str(info11["route"])

    if image.shape[1] == 1024:
        if d >= 0.11 and s >= 2.8 and a >= 8.0 and loc_gap > 6.0 and loc < g and em > g and pred > loc + 5.0:
            w_ov = _unit((loc_gap - 6.0) / 5.0) * _unit((s - 2.6) / 0.8)
            pred = (1.0 - 0.90 * w_ov) * pred + 0.90 * w_ov * loc
            if w_ov > 0.25:
                route = "network local consensus"
        elif d <= 0.105 and s <= 2.0 and a > 10.5 and g > low + 2.5 and crs < g and float(info11["flat"]) < 0.25:
            w_det = _unit((a - 10.0) / 2.5) * _unit((g - low - 2.0) / 2.5)
            pred = (1.0 - 0.85 * w_det) * pred + 0.85 * w_det * low
            if w_det > 0.25:
                route = "lower tail anchor"

    final = float(np.clip(pred, 0.0, 100.0))
    preds = {**preds11, "core12": final}
    score = info11["score_map"]
    mask = mask_from_score(score, final, image.shape) if return_spatial else None

    info = {k: v for k, v in info11.items() if k not in ("score_map", "mask", "experts", "slice")}
    info.update(
        route=route,
        local_consensus=loc,
        delta=final - float(preds11["phase7"]),
        delta12=final - float(preds11["core11"]),
    )
    if return_spatial:
        info["score_map"] = score
        info["mask"] = mask
        info["experts"] = e
        info["slice"] = sl
    return preds, info


def fuse_bse(low_image: np.ndarray, high_image: np.ndarray) -> dict:
    """Quality-aware inverse-variance fusion of low-dwell and high-dwell BSE views using `core12`."""
    p_l, i_l = infer(low_image, return_spatial=True)
    p_h, i_h = infer(high_image, return_spatial=True)

    pred_l = p_l["core12"]
    pred_h = p_h["core12"]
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
    """Polarity-aware detector-complementarity fusion between `core12` BSE and low-dwell SE."""
    p_b, i_b = infer(low_bse_image, return_spatial=True)
    pred_b = p_b["core12"]
    e_b = i_b["experts"]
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

    se_pad_obs = smooth(se_block, 1.5)
    se_oriented = -se_pad_obs if diff > 0 else se_pad_obs
    se_th = threshold(se_oriented, 3, 97)[sl]
    se_prob = (0.5 + 0.5 * np.clip(-se_th, -1.0, 1.0)).astype(np.float32)

    rim = closing(fg_seed.astype(np.float32), 1) - (-closing(-fg_seed.astype(np.float32), 1))
    transition = (np.abs(e_b.dc[sl]) < 0.08) | (rim > 0)

    se_w = 0.25 * _unit((se_snr - 0.35) / 0.65)
    score_se = np.where(transition, (1.0 - se_w) * score_b + se_w * se_prob, score_b).astype(np.float32)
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


__all__ = [
    "_affinity_map",
    "_bounded",
    "_edge_density",
    "_unit",
    "fuse_bse",
    "fuse_se",
    "infer",
    "instability_penalty",
    "mask_from_score",
    "overlap",
]
