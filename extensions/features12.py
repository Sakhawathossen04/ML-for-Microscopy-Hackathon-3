"""Phase 12 cached image feature and shared-centre context extractor."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from core12 import infer as infer12
from features11 import cached_crop, context11, load_crop
from run8 import sha


def extract12(t: dict, return_spatial: bool = False) -> dict:
    """Extract strip-safe Phase 12 scalar features (and optional mask/score_map) for one crop."""
    a = load_crop(t)
    p, h = infer12(a, return_spatial=return_spatial)
    row = dict(
        **{k: v for k, v in t.items()},
        image_sha=sha(a.tobytes()),
        pixels=int(a.size),
        initial=p["core12"],
        core11=p["core11"],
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
        local_consensus=float(h["local_consensus"]),
        dense=float(h["dense"]),
        flat=float(h["flat"]),
        weight=float(h["weight"]),
        delta=float(h["delta"]),
        delta12=float(h["delta12"]),
    )
    if return_spatial:
        row["mask"] = h["mask"]
        row["score_map"] = h["score_map"]
    return row


def grouped_context12(frames: list[dict], central: str = "Nano", max_workers: int = 4) -> list[dict]:
    """Build Top/Bottom context rows anchored on the shared Phase 12 central BSE crop."""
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


__all__ = ["cached_crop", "context11", "extract12", "grouped_context12", "load_crop"]
