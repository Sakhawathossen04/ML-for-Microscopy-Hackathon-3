"""Automated scientific contract and invariance tests for Phase 12 (MicHack 3, 3.19)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXT))

from core12 import fuse_bse, fuse_se, infer, mask_from_score, overlap  # noqa: E402
from features12 import context11  # noqa: E402
from policy12 import decide12, risk12, robust_area12  # noqa: E402
from starter_replay import Replay  # noqa: E402


def _synthetic_bimodal(h: int = 1024, w: int = 1024, frac: float = 0.25, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    field = np.sin(xx / 45.0) * np.cos(yy / 45.0)
    thresh = np.percentile(field, 100.0 * frac)
    img = np.where(field < thresh, 95.0, 175.0) + rng.normal(0.0, 8.0, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_replay_caching_and_budget_enforcement() -> None:
    calls = {"n": 0}
    reg = {
        "roi": "anonymous",
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {"bse_low": {"dwell_s": 5e-8}, "bse_high": {"dwell_s": 4e-7}},
    }

    def loader(_roi, view):
        calls["n"] += 1
        return np.zeros((1024, 1024), dtype=np.uint8)

    budget = 5e-8 * 1e6 * 1024 * 1024 + 1.0
    rep = Replay(reg, loader, budget=budget)
    obs1 = rep.request("bse_low")
    cost1 = rep.cost
    obs2 = rep.request("bse_low")
    assert rep.cost == cost1 and calls["n"] == 1 and obs2.image is obs1.image
    with pytest.raises(ValueError):
        rep.request("bse_high")


@pytest.mark.parametrize("width", [320, 464, 1024])
def test_core12_dimensions_and_mask_fraction_consistency(width: int) -> None:
    img = _synthetic_bimodal(1024, width, frac=0.30, seed=11)
    preds, info = infer(img, return_spatial=True)
    assert info["mask"].shape == (1024, width) and info["mask"].dtype == bool
    mask_pct = 100.0 * float(info["mask"].mean())
    assert abs(mask_pct - preds["core12"]) < 0.25
    assert abs(preds["core12"] - 30.0) < 6.0


def test_core12_input_validation_and_determinism() -> None:
    img = _synthetic_bimodal(1024, 1024, frac=0.20, seed=3)
    p1, i1 = infer(img.copy(), return_spatial=True)
    p2, i2 = infer(img.copy(), return_spatial=True)
    assert p1["core12"] == p2["core12"]
    assert np.array_equal(i1["mask"], i2["mask"])
    assert abs(p1["core12"] - p1["core11"]) < 1e-6

    with pytest.raises(ValueError):
        infer(img.astype(np.float32))
    with pytest.raises(ValueError):
        infer(np.zeros((512, 512), dtype=np.uint8))


def test_mask_from_score_extremes() -> None:
    score = np.linspace(0.0, 1.0, 256 * 256, dtype=np.float32).reshape(256, 256)
    z = mask_from_score(score, 0.0, (1024, 1024))
    o = mask_from_score(score, 100.0, (1024, 1024))
    assert not z.any() and o.all()


def test_qfusion_and_se_fuse_polarity_invariance() -> None:
    low = _synthetic_bimodal(1024, 1024, frac=0.25, seed=21)
    high = _synthetic_bimodal(1024, 1024, frac=0.25, seed=22)
    qf = fuse_bse(low, high)
    assert 0.0 <= qf["pred"] <= 100.0
    assert abs(qf["w_low"] + qf["w_high"] - 1.0) < 1e-6
    assert qf["mask"].shape == (1024, 1024)

    se_inv = 255 - low
    sf = fuse_se(low, se_inv)
    assert sf["polarity"] == -1
    assert abs(sf["pred"] - 25.0) < 6.0


def test_freeze9_and_freeze12_intact() -> None:
    freeze9 = json.loads((EXT / "freeze9.json").read_text(encoding="utf8"))
    for name, expected_sha in freeze9["sha256"].items():
        actual = hashlib.sha256((EXT / name).read_bytes()).hexdigest()
        assert actual == expected_sha, f"Frozen Phase 9 baseline file {name} modified!"

    f12_path = EXT / "freeze12.json"
    if f12_path.exists():
        freeze12 = json.loads(f12_path.read_text(encoding="utf8"))
        for name, expected_sha in freeze12["sha256"].items():
            actual = hashlib.sha256((EXT / name).resolve().read_bytes()).hexdigest()
            assert actual == expected_sha, f"Frozen Phase 12 file {name} modified after blind lock!"


def test_policy12_risk_and_empty_matrix_suppression() -> None:
    # Full-frame G4_5kV residual regime: local_gap * spread = 54.0 >= 50.0 triggers risk12 (>= 1.0)
    g4_lowv = dict(density=0.10, ambiguity=8.0, spread=2.7, local_gap=20.0, em_gap=4.0, raw=50.0, coarse=48.0, initial=50.0)
    assert risk12(g4_lowv, vertical=False) >= 1.0

    # Strip Overview dispersion regime: local_gap * spread = 78.0 >= 72.0 triggers risk12(vertical=True)
    strip_risky = dict(density=0.15, ambiguity=9.0, spread=3.0, local_gap=26.0, em_gap=6.0, raw=40.0, coarse=35.0, initial=40.0)
    assert risk12(strip_risky, vertical=True) >= 1.0

    # Blind Vilella empty-matrix strip: deep/tone=0.51 >= 0.50 yet support/tone=0.11 < 0.35 -> suppressed to 0.0
    empty_vilella_strip = {
        "tone_area": 30.0,
        "support": 3.3,
        "deep": 15.3,
        "smooth_area": 12.0,
        "material": 42.0,
        **{f"r{r}s{s}": 24.5 for r in (0, 1, 2) for s in ("1.5", "3")},
    }
    assert robust_area12(empty_vilella_strip) == 0.0

    # Genuine carbide strip retains multi-scale quantile transfer
    real_strip = {
        "tone_area": 32.0,
        "support": 26.0,
        "deep": 27.5,
        "smooth_area": 24.0,
        "material": 60.0,
        **{f"r{r}s{s}": 32.5 for r in (0, 1, 2) for s in ("1.5", "3")},
    }
    assert abs(robust_area12(real_strip) - 32.5) < 1e-6


def test_decide12_lazy_buy_and_abstain() -> None:
    buys = {"n": 0}
    safe_x = dict(density=0.10, ambiguity=5.0, spread=1.0, local_gap=3.0, em_gap=2.0, raw=22.0, coarse=21.0, initial=22.0)

    def buy_once():
        buys["n"] += 1
        return [dict(safe_x, initial=21.0)]

    res_safe = decide12([safe_x], vertical=False, buy=buy_once)
    assert buys["n"] == 0 and res_safe[0]["action"] == "STOP"

    risky_strip = dict(density=0.25, ambiguity=13.5, spread=3.0, local_gap=4.0, em_gap=3.0, raw=35.0, coarse=22.0, initial=35.0)
    other_strip = dict(safe_x, initial=30.0)
    conflict_ctx = [
        {"tone_area": 18.0, "deep": 15.0, "support": 8.0, "smooth_area": 15.0, "material": 50.0,
         **{f"r{r}s{s}": 21.0 for r in (0, 1, 2) for s in ("1.5", "3")}},
        {"tone_area": 31.0, "deep": 27.0, "support": 18.0, "smooth_area": 25.0, "material": 55.0,
         **{f"r{r}s{s}": 30.0 for r in (0, 1, 2) for s in ("1.5", "3")}},
    ]
    res_rev = decide12([risky_strip, other_strip], vertical=True, buy=lambda: (buys.__setitem__("n", buys["n"] + 1) or conflict_ctx), abstain=True)
    assert buys["n"] == 1
    assert res_rev[0]["action"] == "REVIEW" and res_rev[0]["pred"] is None
    assert res_rev[1]["action"] == "STOP"


def test_label_poison_invariance_and_strip_padding_safety() -> None:
    img = _synthetic_bimodal(1024, 320, frac=0.25, seed=99)
    p1, i1 = infer(img, return_spatial=True)
    assert 0.0 <= p1["core12"] <= 100.0 and i1["mask"].shape == (1024, 320)

    top = _synthetic_bimodal(1024, 320, frac=0.10, seed=1)
    ctr = _synthetic_bimodal(1024, 1024, frac=0.30, seed=2)
    bot = _synthetic_bimodal(1024, 320, frac=0.0, seed=3)
    c_top, c_bot = context11(top, ctr, bot, 30.0)
    assert "deep_ratio" in c_top and c_bot["deep_ratio"] < 0.50


def test_standard_macro_averaging_and_dual_denominators() -> None:
    sum_path = ROOT / "results" / "summary.json"
    by_spec_path = ROOT / "results" / "by_specimen.csv"
    rnd_path = ROOT / "results" / "random_controls.csv"
    if not sum_path.exists():
        pytest.skip("results/summary.json not generated yet")

    summary = json.loads(sum_path.read_text(encoding="utf8"))
    with by_spec_path.open(newline="", encoding="utf-8-sig") as f:
        byspec = list(csv.DictReader(f))
    with rnd_path.open(newline="", encoding="utf-8-sig") as f:
        rnd = list(csv.DictReader(f))

    pols = summary["policies"]
    for pname in ("low_only", "high_after_low", "qfusion_after_low", "se_after_low"):
        folds = [r for r in byspec if r["policy"] == pname]
        assert len(folds) == 3
        macro_mae = float(np.mean([float(r["mae_pp"]) for r in folds]))
        macro_iou = float(np.mean([float(r["iou"]) for r in folds]))
        assert np.isclose(macro_mae, pols[pname]["mae_pp"], atol=1e-7)
        assert np.isclose(macro_iou, pols[pname]["iou"], atol=1e-7)
        acc = pols[pname]["accepted"]
        assert np.isclose(pols[pname]["wrong_all"], pols[pname]["wrong"] / 12, atol=1e-8)
        assert np.isclose(pols[pname]["wrong_accepted"], pols[pname]["wrong"] / acc, atol=1e-8)

    for r in rnd:
        k = int(r["per_fold"])
        assert np.isclose(float(r["cost"]), pols[f"gain_{k}"]["cost_proxy"], atol=1e-6)
