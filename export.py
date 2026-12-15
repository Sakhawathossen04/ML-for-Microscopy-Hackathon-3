"""Build offline interactive replay data (`replay_data.js`) and policy comparison tables for ALL Phase 12 cohorts."""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(__file__).resolve().parent
EXT = D / "extensions"
sys.path.insert(0, str(D))
sys.path.insert(0, str(EXT))

from core12 import fuse_bse, fuse_se, infer as infer12  # noqa: E402
from run8 import crop  # noqa: E402


def read(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _contrast_u8(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, [1, 99])
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _pad_resize(im: Image.Image, size: tuple[int, int] = (180, 180)) -> Image.Image:
    w, h = im.size
    if w == h:
        return im.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new(im.mode, (max(w, h), max(w, h)), 18 if im.mode == "L" else (16, 46, 61))
    canvas.paste(im, ((max(w, h) - w) // 2, (max(w, h) - h) // 2))
    return canvas.resize(size, Image.Resampling.LANCZOS)


def _b64_gray(arr: np.ndarray, size: tuple[int, int] = (180, 180), scale: bool = True) -> str:
    u8 = _contrast_u8(arr) if scale else (arr.astype(np.uint8) * 255 if arr.dtype == bool else arr.astype(np.uint8))
    im = Image.fromarray(u8)
    if im.size != size:
        im = _pad_resize(im, size)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=72, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_overlay(gray: np.ndarray, pred_mask: np.ndarray | None, ref_mask: np.ndarray, size: tuple[int, int] = (180, 180)) -> str:
    """Create RGB TP/FP/FN mask overlay over grayscale SEM image."""
    bg = _contrast_u8(gray)
    rgb = np.stack([bg, bg, bg], axis=-1).astype(np.float32)
    ref = ref_mask.astype(bool)
    if pred_mask is None:
        rgb[ref] = 0.55 * rgb[ref] + 0.45 * np.array([16.0, 185.0, 129.0], dtype=np.float32)
    else:
        pm = pred_mask.astype(bool)
        tp = pm & ref
        fp = pm & (~ref)
        fn = (~pm) & ref
        rgb[tp] = 0.55 * rgb[tp] + 0.45 * np.array([16.0, 185.0, 129.0], dtype=np.float32)
        rgb[fp] = 0.45 * rgb[fp] + 0.55 * np.array([239.0, 68.0, 68.0], dtype=np.float32)
        rgb[fn] = 0.45 * rgb[fn] + 0.55 * np.array([245.0, 158.0, 11.0], dtype=np.float32)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    im = _pad_resize(im, size)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=76, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _export_ext_thumbs(meta_rows: list[dict], thumbs: dict[str, list[str]]) -> None:
    """Export compact thumbnails for non-10kV / strip / calib / blind cohorts using external PNGs."""
    for t in meta_rows:
        tkey = t["thumb_key"]
        if tkey in thumbs:
            continue
        dom = t["domain"]
        img = crop({"file_id": t["view"], "domain": dom}, False)
        ref = crop({"file_id": t["view"], "domain": dom}, True)
        if dom in ("Top", "Bottom"):
            pred_mask = None
        elif t.get("se_view"):
            se_img = crop({"file_id": t["se_view"], "domain": dom}, False)
            pred_mask = fuse_se(img, se_img)["mask"]
        else:
            _, h = infer12(img, return_spatial=True)
            pred_mask = h["mask"]
        thumbs[tkey] = [
            _b64_gray(img, scale=True),
            _b64_overlay(img, pred_mask, ref),
            _b64_gray(ref, scale=False),
        ]


def _append_suite_groups(
    scored_path: Path,
    plan_by_uid: dict[str, dict],
    is_blind: bool,
    groups: dict[str, list[dict]],
    thumb_jobs: list[dict],
) -> None:
    if not scored_path.exists():
        return
    data = read(scored_path)
    for gname in dict.fromkeys(r["group"] for r in data):
        sub = [r for r in data if r["group"] == gname]
        is_se = gname.endswith("_SE")
        is_nom = gname.endswith("_10kV")
        if is_se:
            by_m = {m: {r["uid"]: r for r in sub if r["method"] == m} for m in ("core12", "se_fuse")}
            for uid, r0 in by_m["core12"].items():
                r_se = by_m["se_fuse"].get(uid, r0)
                pt = plan_by_uid[uid]
                groups.setdefault(gname, []).append(
                    dict(
                        roi=r0["roi"],
                        uid=uid,
                        specimen=r0["specimen"],
                        initial=float(r0["pred"]),
                        second=float(r_se["pred"]),
                        target=float(r0["target"]),
                        risk=float(r0["risk"]),
                        iou_low=float(r0["iou"]) if r0.get("iou") not in ("", None) else None,
                        iou_second=float(r_se["iou"]) if r_se.get("iou") not in ("", None) else None,
                        cost=float(r0["cost"]),
                        extra=max(0.0, float(r_se["cost"]) - float(r0["cost"])),
                        pair=float(r0["pair_cost"]),
                        review_flag=0,
                        blind=is_blind,
                    )
                )
                thumb_jobs.append(dict(thumb_key=f"{gname}::{uid}", view=int(pt["file_id"]), se_view=pt.get("se_file_id"), domain="Blind"))
        elif is_nom:
            by_m = {m: {r["uid"]: r for r in sub if r["method"] == m} for m in ("core12", "qfusion")}
            for uid, r0 in by_m["core12"].items():
                r_qf = by_m["qfusion"].get(uid, r0)
                pt = plan_by_uid[uid]
                groups.setdefault(gname, []).append(
                    dict(
                        roi=r0["roi"],
                        uid=uid,
                        specimen=r0["specimen"],
                        initial=float(r0["pred"]),
                        second=float(r_qf["pred"]),
                        target=float(r0["target"]),
                        risk=float(r0["risk"]),
                        iou_low=float(r0["iou"]) if r0.get("iou") not in ("", None) else None,
                        iou_second=float(r_qf["iou"]) if r_qf.get("iou") not in ("", None) else None,
                        cost=float(r0["cost"]),
                        extra=max(0.0, float(r_qf["cost"]) - float(r0["cost"])),
                        pair=float(r0["pair_cost"]),
                        review_flag=0,
                        blind=is_blind,
                    )
                )
                thumb_jobs.append(dict(thumb_key=f"{gname}::{uid}", view=int(pt["file_id"]), domain="Blind"))
        else:
            bands = gname.endswith("_bands")
            al_key = "Always12" if bands else "Always"
            paired = {r["uid"]: r for r in sub if r["method"] == al_key}
            reviewed = {r["uid"]: r for r in sub if r["method"] == "Phase12_Review"}
            for r0 in [r for r in sub if r["method"] == "Phase12"]:
                uid = r0["uid"]
                b = paired[uid]
                rev = reviewed.get(uid, {})
                pt = plan_by_uid[uid]
                nom_c = float(pt["nom_low"]) * 1e6 * (1024 * 1024)
                init_c = float(pt["low"]) * 1e6 * (1024 * (320 if bands else 1024))
                groups.setdefault(gname, []).append(
                    dict(
                        roi=r0["roi"],
                        uid=uid,
                        specimen=r0["specimen"],
                        initial=float(r0["initial"]),
                        second=float(b["pred"]),
                        target=float(r0["target"]),
                        risk=float(r0["risk"]),
                        iou_low=float(r0["iou"]) if r0.get("iou") not in ("", None) else None,
                        cost=init_c,
                        extra=nom_c,
                        pair=float(r0["pair_cost"]),
                        review_flag=int(rev.get("action") == "REVIEW"),
                        blind=is_blind,
                    )
                )
                thumb_jobs.append(dict(thumb_key=f"{gname}::{uid}", view=int(pt["file_id"]), domain=pt.get("domain", "Blind")))


def export() -> None:
    out = D / "results"
    ext9 = EXT / "phase9"
    ext11 = EXT / "phase11"
    ext12 = EXT / "phase12"

    rows = read(out / "roi_results.csv")
    summary_std = json.loads((out / "summary.json").read_text(encoding="utf8"))

    groups: dict[str, list[dict]] = {}
    thumbs: dict[str, list[str]] = {}
    z = zipfile.ZipFile(D / "processed.zip")

    # 1) Standard 10 kV NanoLab benchmark
    for k in [t["roi"] for t in rows if t["policy"] == "low_only"]:
        lo = next(t for t in rows if t["policy"] == "low_only" and t["roi"] == k)
        hi = next(t for t in rows if t["policy"] == "high_after_low" and t["roi"] == k)
        qf = next(t for t in rows if t["policy"] == "qfusion_after_low" and t["roi"] == k)
        se = next(t for t in rows if t["policy"] == "se_after_low" and t["roi"] == k)

        arr = lambda p: np.load(io.BytesIO(z.read("processed/" + p + ".npy")), allow_pickle=False)
        img_l = arr(f"images/{k}__bse_low")
        img_h = arr(f"images/{k}__bse_high")
        img_se = arr(f"images/{k}__se_low")
        ref = arr(f"labels/{k}").astype(bool)
        qf_res = fuse_bse(img_l, img_h)

        thumbs[k] = [
            _b64_gray(img_l, scale=True),
            _b64_gray(img_h, scale=True),
            _b64_gray(img_se, scale=True),
            _b64_overlay(img_l, qf_res["mask"], ref),
            _b64_gray(ref, scale=False),
        ]
        groups.setdefault("10kV", []).append(
            dict(
                roi=k,
                uid=k,
                specimen=lo["specimen"],
                initial=100.0 * float(lo["prediction_fraction"]),
                second=100.0 * float(qf["prediction_fraction"]),
                second_raw=100.0 * float(hi["prediction_fraction"]),
                se_pred=100.0 * float(se["prediction_fraction"]),
                target=100.0 * float(lo["reference_fraction"]),
                risk=float(lo["risk_pp"]) / 5.0,
                gain=float(lo["gain_pp"]),
                iou_low=float(lo["iou"]),
                iou_second=float(qf["iou"]),
                iou_se=float(se["iou"]),
                cost=float(lo["cost_proxy"]),
                pair=float(hi["cost_proxy"]),
                extra=float(hi["cost_proxy"]) - float(lo["cost_proxy"]),
                review_flag=0,
            )
        )

    thumb_jobs: list[dict] = []

    # 2) Stage 3 Extension cohorts (20kV, TopBottom, 5kV, G4_bands)
    for prefix in ("", "new_"):
        sp = ext12 / f"{prefix}scored12.csv"
        if not sp.exists():
            continue
        data = read(sp)
        paired = {(r["group"], r["uid"]): r for r in data if r["method"] == "Always12"}
        reviewed = {(r["group"], r["uid"]): r for r in data if r["method"] == "Phase12_Review"}
        for t in [r for r in data if r["method"] == "Phase12"]:
            gname, uid = t["group"], t["uid"]
            b = paired[(gname, uid)]
            rev = reviewed.get((gname, uid), {})
            bands = gname in ("TopBottom", "G4_bands")
            groups.setdefault(gname, []).append(
                dict(
                    roi=t["roi"],
                    uid=uid,
                    specimen=t["specimen"],
                    initial=float(t["initial"]),
                    second=float(b["pred"]),
                    target=float(t["target"]),
                    risk=float(t["risk"]),
                    cost=float(t["initial_cost"]),
                    extra=float(b["extra_share"]) * (2 if bands else 1),
                    pair=float(t["pair_cost"]),
                    review_flag=int(rev.get("action") == "REVIEW"),
                )
            )
            dom = uid.split("_")[0] if bands else "Nano"
            thumb_jobs.append(dict(thumb_key=f"{gname}::{uid}", view=int(t["view"]), domain=dom))

    # 3) Stage 3b Calibration cohorts (7 legacy blind cohorts) + Stage 4 Preregistered Blind cohorts (5 unseen)
    calib_plan = json.loads((EXT / "blind_plan.json").read_text(encoding="utf8"))
    calib_by_uid = {t["uid"]: t for v in calib_plan.values() for t in v}
    _append_suite_groups(ext12 / "calib_scored12.csv", calib_by_uid, False, groups, thumb_jobs)

    if (EXT / "blind_plan12.json").exists():
        blind_plan = json.loads((EXT / "blind_plan12.json").read_text(encoding="utf8"))
        blind_by_uid = {t["uid"]: t for v in blind_plan.values() for t in v}
        _append_suite_groups(ext12 / "blind_scored12.csv", blind_by_uid, True, groups, thumb_jobs)

    _export_ext_thumbs(thumb_jobs, thumbs)

    # 4) Policy comparison CSV trace matching interactive UI policies
    records, details = [], []
    for group, grow in groups.items():
        for policy in ("single", "adaptive", "cautious", "rescan_all", "review_risky", "conservative"):
            charged, total, err, wrong = set(), 0.0, [], 0
            for r in grow:
                initial, risk = r["initial"], r["risk"]
                gate = 0.8 if policy == "cautious" else 1.0
                flag = risk >= gate and (group != "10kV" or r.get("gain", 1.0) > 0)
                request = policy == "rescan_all" or (policy in ("adaptive", "cautious", "conservative") and flag)
                review = policy == "review_risky" and flag
                if policy == "conservative" and r.get("review_flag"):
                    review = True
                total += r["cost"]
                if request and r["roi"] not in charged:
                    total += r["extra"]
                    charged.add(r["roi"])
                pred = None if review else (r["second"] if request else initial)
                error = None if pred is None else abs(pred - r["target"])
                if error is not None:
                    err.append(error)
                    wrong += int(error > 5.0)
                details.append(
                    dict(
                        group=group,
                        policy=policy,
                        uid=r["uid"],
                        action="REVIEW" if review else ("ACQUIRE" if request else "STOP"),
                        prediction_pp=pred,
                        reference_pp=r["target"],
                        error_pp=error,
                    )
                )
            n, acc = len(grow), len(err)
            records.append(
                dict(
                    group=group,
                    policy=policy,
                    n=n,
                    accepted=acc,
                    coverage=acc / n,
                    mae_pp=float(np.mean(err)) if err else None,
                    wrong=wrong,
                    wrong_all=wrong / n,
                    wrong_accepted=(wrong / acc) if acc else None,
                    scans=len(charged),
                    saving_pct=100.0 * (1.0 - total / max(1e-9, sum(r["pair"] for r in grow))),
                )
            )

    for name, res in (("policy_comparison", records), ("policy_trace", details)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0]))
            w.writeheader()
            w.writerows(res)

    # 5) Build Baseline vs Prior Gate vs Cou_BlackForest comparison scorecard
    p9_map = {(r["group"], r["method"]): r for r in read(ext9 / "summary.csv") + read(ext9 / "new_summary.csv")}
    p11_map = {(r["group"], r["method"]): r for r in read(ext11 / "summary11.csv") + read(ext11 / "new_summary11.csv") + read(ext11 / "blind_summary11.csv")}
    p12_s3 = {(r["group"], r["method"]): r for r in read(ext12 / "summary12.csv") + read(ext12 / "new_summary12.csv")}
    p12_cal = read(ext12 / "calib_summary12.csv")
    p12_bl = read(ext12 / "blind_summary12.csv")

    fmt_s = lambda r: f"{float(r['mae']):.3f} pp · {r['wrong']}/{r['accepted']}w ({100*float(r['coverage']):.0f}%)" if r else "—"
    compare_rows = [
        {
            "cohort": "10 kV Benchmark (qfusion / SE)",
            "init": f"{summary_std['policies']['previous_multiscale']['mae_pp']:.3f} pp (IoU {summary_std['policies']['previous_multiscale']['iou']:.3f})",
            "prior": f"{summary_std['policies']['high_after_low']['mae_pp']:.3f} pp · 1/12w (raw high)",
            "ours": f"low {summary_std['policies']['low_only']['mae_pp']:.3f} / SE {summary_std['policies']['se_after_low']['mae_pp']:.3f} / qf IoU {summary_std['policies']['qfusion_after_low']['iou']:.3f}",
        },
        {
            "cohort": "5 kV Relief Holdout",
            "init": fmt_s(p9_map.get(("5kV", "Phase8"))),
            "prior": fmt_s(p9_map.get(("5kV", "Phase9"))),
            "ours": fmt_s(p12_s3.get(("5kV", "Phase12"))),
        },
        {
            "cohort": "G4 Narrow Strips (+Review)",
            "init": fmt_s(p9_map.get(("G4_bands", "Phase8"))),
            "prior": fmt_s(p9_map.get(("G4_bands", "Phase9"))),
            "ours": fmt_s(p12_s3.get(("G4_bands", "Phase12_Review"))),
        },
    ]

    for row in p12_cal:
        if row["method"] in ("core12", "qfusion", "Phase12"):
            m11 = "core11" if row["method"] == "core12" else ("qfusion" if row["method"] == "qfusion" else "Phase11")
            r_init = next((r for r in p12_cal if r["group"] == row["group"] and r["method"] == "Phase8"), None)
            r11 = p11_map.get((row["group"], m11))
            lbl_m = "Core" if row["method"] == "core12" else ("qfusion" if row["method"] == "qfusion" else "Adaptive")
            compare_rows.append(
                {
                    "cohort": f"[CALIB] {row['group']} · {lbl_m}",
                    "init": fmt_s(r_init),
                    "prior": fmt_s(r11),
                    "ours": fmt_s(row),
                }
            )
    for row in p12_bl:
        if row["method"] in ("core12", "se_fuse", "Phase12", "Phase12_Review"):
            m11 = "core11" if row["method"] == "core12" else ("se_fuse11" if row["method"] == "se_fuse" else "Phase11")
            r_init = next((r for r in p12_bl if r["group"] == row["group"] and r["method"] == "Phase8"), None)
            r11_row = next((r for r in p12_bl if r["group"] == row["group"] and r["method"] == m11), None)
            lbl_m = {"core12": "Core", "se_fuse": "SE Fuse", "Phase12": "Adaptive", "Phase12_Review": "Adaptive+Rev"}[row["method"]]
            compare_rows.append(
                {
                    "cohort": f"[BLIND] {row['group']} · {lbl_m}",
                    "init": fmt_s(r_init),
                    "prior": fmt_s(r11_row),
                    "ours": fmt_s(row),
                }
            )

    meta_payload = {
        "frontier": {
            "gain": [
                {
                    "k": i,
                    "mae": summary_std["policies"][f"gain_{i}"]["mae_pp"],
                    "iou": summary_std["policies"][f"gain_{i}"]["iou"],
                    "cost_m": summary_std["policies"][f"gain_{i}"]["cost_proxy"] / 1e6,
                    "saving": summary_std["policies"][f"gain_{i}"]["saving_pct"],
                }
                for i in range(5)
            ],
            "random": [
                {
                    "k": int(r["per_fold"]),
                    "mae": float(r["mean"]),
                    "min": float(r["minimum"]),
                    "max": float(r["maximum"]),
                    "cost_m": float(r["cost"]) / 1e6,
                }
                for r in summary_std["random"]
            ],
            "points": [
                {"name": "Low Only", "mae": summary_std["policies"]["low_only"]["mae_pp"], "cost_m": summary_std["policies"]["low_only"]["cost_proxy"] / 1e6, "color": "#0b8275"},
                {"name": "SE Fuse", "mae": summary_std["policies"]["se_after_low"]["mae_pp"], "cost_m": summary_std["policies"]["se_after_low"]["cost_proxy"] / 1e6, "color": "#0284c7"},
                {"name": "qfusion", "mae": summary_std["policies"]["qfusion_after_low"]["mae_pp"], "cost_m": summary_std["policies"]["qfusion_after_low"]["cost_proxy"] / 1e6, "color": "#7c3aed"},
                {"name": "Oracle Ceiling", "mae": summary_std["oracle"]["mae_pp"], "cost_m": summary_std["oracle"]["cost_proxy"] / 1e6, "color": "#d97706"},
            ],
        },
        "specimens": [
            r for r in read(out / "by_specimen.csv")
            if r["policy"] in ("low_only", "high_after_low", "qfusion_after_low", "se_after_low")
        ],
        "compare": compare_rows,
    }

    js_blob = (
        "const DATA=" + json.dumps(groups, separators=(",", ":")) + ";\n"
        "const THUMBS=" + json.dumps(thumbs, separators=(",", ":")) + ";\n"
        "const META=" + json.dumps(meta_payload, separators=(",", ":")) + ";\n"
    )
    (D / "replay_data.js").write_text(js_blob, encoding="utf8")
    print("Replay bytes", (D / "replay_data.js").stat().st_size, "| Cohorts:", list(groups.keys()))


if __name__ == "__main__":
    export()
