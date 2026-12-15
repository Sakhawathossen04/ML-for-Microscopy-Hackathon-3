"""Phase 11 cached image feature and shared-centre context extractor.

Reuses the exact zenodo/external image loader contract from `run8` with an in-memory
crop cache (avoiding redundant 3072x2048 PNG decodes) and strip-padding-corrected
`core11.infer`, while enriching strip context descriptors with depth and texture
coherence ratios (`deep_ratio`, `smooth_ratio`) that distinguish empty etched matrix
from genuine eutectic carbides.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from core11 import infer as infer11
from phase3 import smooth, closing
from run8 import D, EXT, read, write, cases, crop, sha


@lru_cache(maxsize=256)
def cached_crop(file_id: int, domain: str, reference: bool = False) -> np.ndarray:
    """Thread-safe LRU-cached crop loader keyed by immutable (file_id, domain, reference)."""
    return crop({"file_id": int(file_id), "domain": domain}, reference=reference)


def load_crop(t: dict, reference: bool = False) -> np.ndarray:
    if "file_id" in t and "domain" in t and "path" not in t:
        return cached_crop(int(t["file_id"]), str(t["domain"]), bool(reference))
    return crop(t, reference=reference)


def context11(top_img: np.ndarray, centre_img: np.ndarray, bot_img: np.ndarray, centre_est: float) -> tuple[dict, dict]:
    """Compute multi-radius context projections and strip carbide-depth coherence descriptors."""
    f = np.concatenate([top_img.T, centre_img, bot_img.T]).astype(np.float32)
    f4 = f.reshape(416, 4, 256, 4)
    x = f4.mean((1, 3))
    dev = f4.std((1, 3))

    results = [{}, {}]
    for r in (0, 1, 2):
        h = closing(x, r) if r else x
        for sigma in (1.5, 3.0, 5.0, 7.0):
            z = smooth(h, sigma)
            q = np.percentile(z[80:-80], centre_est)
            for j, w in enumerate((z[:80], z[-80:])):
                results[j][f"r{r}s{sigma:g}"] = float(100.0 * (w < q).mean())

    z3 = smooth(x, 3.0)
    tex = smooth(dev, 3.0)
    mid = z3[80:-80]
    q3 = np.percentile(mid, centre_est)
    fg = mid < q3
    tx = tex[80:-80]
    dark = float(np.median(mid[fg])) if fg.any() else float(q3)
    fg_tx = float(np.median(tx[fg])) if fg.any() else float(np.median(tx))
    bg_tx = float(np.median(tx[~fg])) if (~fg).any() else float(np.median(tx))
    cutoff = 0.5 * fg_tx + 0.5 * bg_tx
    guide = (tex - cutoff) * np.sign(bg_tx - fg_tx) < 0
    core = smooth((z3 < q3).astype(np.float32), 6.0)
    tx_std = max(float(np.std(tx)), 1e-6)

    for j, sl in enumerate((np.s_[:80], np.s_[-80:])):
        mask = z3[sl] < q3
        tone_area = 100.0 * float(mask.mean())
        deep = 100.0 * float((z3[sl] < q3 - 0.3 * (q3 - dark)).mean())
        support = 100.0 * float((mask & (core[sl] > 0.70)).mean())
        smooth_area = 100.0 * float((mask & guide[sl]).mean())
        material = 100.0 * float(guide[sl].mean())
        deep_ratio = deep / max(tone_area, 1e-6)
        smooth_ratio = smooth_area / max(tone_area, 1e-6)
        results[j].update(
            tone_area=tone_area,
            deep=deep,
            support=support,
            smooth_area=smooth_area,
            material=material,
            deep_ratio=float(deep_ratio),
            smooth_ratio=float(smooth_ratio),
            ratio=float(fg_tx / max(bg_tx, 1e-6)),
            tdiff=float((bg_tx - fg_tx) / tx_std),
        )
    return results[0], results[1]


def extract11(t: dict, return_spatial: bool = False) -> dict:
    """Extract strip-safe Phase 11 scalar features (and optional mask/score_map) for one crop."""
    a = load_crop(t)
    p, h = infer11(a, return_spatial=return_spatial)
    row = dict(
        **{k: v for k, v in t.items()},
        image_sha=sha(a.tobytes()),
        pixels=int(a.size),
        initial=p["core11"],
        tail=float(h["low"]),
        upper=float(h["high"]),
        global_otsu=p["global_otsu"],
        median=p["median"],
        geom=p["geometry"],
        route=h["route"],
        ambiguity=float(h["ambiguity"]),
        density=float(h["density"]),
        spread=float(h["spread"]),
        local_gap=float(h["local_gap"]),
        em_gap=float(h["em_gap"]),
        raw=float(h["raw"]),
        fine=float(h["fine"]),
        coarse=float(h["coarse"]),
        posterior=float(h["posterior"]),
        dense=float(h["dense"]),
        flat=float(h["flat"]),
        weight=float(h["weight"]),
        delta=float(h["delta"]),
    )
    if return_spatial:
        row["mask"] = h["mask"]
        row["score_map"] = h["score_map"]
    return row


def grouped_context11(frames: list[dict], central: str = "Nano", max_workers: int = 4) -> list[dict]:
    """Build Top/Bottom context rows anchored on the shared central BSE crop."""
    by = {(t["roi"], t["domain"]): t for t in frames}
    rois = sorted({t["roi"] for t in frames if (t["roi"], "Top") in by and (t["roi"], central) in by})

    def go(roi: str) -> list[dict]:
        t = by[roi, "Top"]
        c = by[roi, central]
        b = by[roi, "Bottom"]
        top_ctx, bot_ctx = context11(load_crop(t), load_crop(c), load_crop(b), float(c["initial"]))
        return [dict(uid=t["uid"], **top_ctx), dict(uid=b["uid"], **bot_ctx)]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return [r for pair in pool.map(go, rois) for r in pair]
