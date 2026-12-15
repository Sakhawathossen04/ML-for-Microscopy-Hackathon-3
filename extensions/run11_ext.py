"""End-to-end Phase 11 Replay runner for voltage shifts, narrow strips, and blind SEM instruments.

Outputs live strictly inside `extensions/phase11/` so `extensions/phase9/` and
`freeze9.json` remain untouched for exact Phase 9/10 regression verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from core8 import infer as infer8
from core11 import fuse_bse, fuse_se, infer as infer11, overlap
from features11 import context11, extract11, grouped_context11, load_crop
from get5 import plan as plan5
from policy9 import decide as decide9, learned as learned9, robust_area as robust_area9
from policy11 import TOL, decide11, risk11, robust_area11
from run8 import D, EXT, cases, dump, read, sha, write
from starter_replay import Replay


OUT11 = D / "phase11"


def _num(t: dict) -> dict:
    out = {}
    keep = {"uid", "domain", "roi", "specimen", "route", "file_id", "image_sha", "cohort", "sem"}
    for k, v in t.items():
        if k in keep or k.endswith("_id"):
            out[k] = v
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def _display(t: dict) -> dict:
    keys = ["initial", "density", "ambiguity", "spread", "raw", "coarse", "em_gap", "local_gap", "geom", "median"]
    return {k: t[k] for k in keys if k in t}


def _extract_many(items: list[dict], workers: int = 4) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: extract11(r, return_spatial=False), items))


def _auc(bad: np.ndarray, score: np.ndarray) -> float | str:
    pairs = score[bad, None] - score[None, ~bad]
    return float(np.mean((pairs > 0) + 0.5 * (pairs == 0))) if pairs.size else ""


def _summarize(group: str, method: str, rs: list[dict]) -> dict:
    e = [t["error"] for t in rs if t["error"] is not None]
    bad = np.array([t["initial_error"] > TOL for t in rs])
    score = np.array([t["risk"] for t in rs])
    ious = [t["iou"] for t in rs if t.get("iou") not in (None, "")]
    return dict(
        group=group,
        method=method,
        n=len(rs),
        accepted=len(e),
        coverage=len(e) / len(rs),
        wrong_all=sum(t["wrong"] for t in rs) / len(rs),
        wrong_accepted=(sum(t["wrong"] for t in rs) / len(e)) if e else "",
        mae=float(np.mean(e)) if e else "",
        worst=float(max(e)) if e else "",
        iou=float(np.mean(ious)) if ious else "",
        wrong=sum(t["wrong"] for t in rs),
        triggered=sum(t["trigger"] for t in rs),
        scans=sum(t["extra_scans"] for t in rs),
        saving=100.0 * (1.0 - sum(t["cost"] for t in rs) / max(1e-9, sum(t["pair_cost"] for t in rs))),
        caught=sum(t["trigger"] for t in rs if t["initial_error"] > TOL),
        false_alarm=sum(t["trigger"] for t in rs if t["initial_error"] <= TOL),
        initial_failures=int(bad.sum()),
        auc=_auc(bad, score),
    )


def build_stage3_features(out: Path, holdout: bool = False) -> tuple[list[dict], list[dict]]:
    prefix = "new_" if holdout else ""
    if not holdout:
        pool_cases = [t for t in cases(True) if t["domain"] in ("Nano", "Voltage", "Top", "Bottom")]
        frames = _extract_many(pool_cases)
        ctx = grouped_context11(frames, central="Nano")
    else:
        base = [r for r in cases(False) if r["domain"] == "G4"]
        new = [dict(t, uid="LowV_" + t["roi"], domain="LowV") for t in plan5()]
        for t in base:
            for tag in ("G4", "Top", "Bottom"):
                new.append(dict(t, uid=f"{tag}_{t['roi']}", domain=tag))
        frames = _extract_many(new)
        ctx = grouped_context11([t for t in frames if t["domain"] != "LowV"], central="G4")

    write(out / f"{prefix}features11.csv", frames)
    write(out / f"{prefix}context11.csv", ctx)
    return frames, ctx


def replay_stage3(out: Path, holdout: bool = False) -> list[dict]:
    prefix = "new_" if holdout else ""
    frames = list(map(_num, read(out / f"{prefix}features11.csv")))
    refs = list(map(_num, read(out / "features11.csv")))
    by = {(t["roi"], t["domain"]): t for t in frames + ([t for t in refs if t["domain"] == "Nano"] if holdout else [])}
    ctx = {t["uid"]: _num(t) for t in read(out / f"{prefix}context11.csv")}
    historic = {t["uid"]: float(t["target"]) for t in read(D / "study" / "scores.csv")}

    records, source = [], {}
    for vertical in (False, True):
        group = ("G4_bands" if holdout else "TopBottom") if vertical else ("5kV" if holdout else "20kV")
        tags = ("Top", "Bottom") if vertical else (("LowV",) if holdout else ("Voltage",))
        rows = [t for t in frames if t["domain"] in tags]

        # Comparative specimen-disjoint LOSO supervised risk baseline
        loso_risk = {}
        if not holdout:
            for t in rows:
                train = [a for a in rows if a["specimen"] != t["specimen"]]
                assert len(train) == (16 if vertical else 8) and all(a["roi"] != t["roi"] for a in train)
                loso_risk[t["uid"]] = learned9([_display(a) for a in train], [abs(a["initial"] - historic[a["uid"]]) for a in train], _display(t))

        methods = ["Phase8", "P8_recovery", "Always9", "Always11", "Phase9", "Phase11", "Phase11_Review"]
        if not holdout:
            methods += ["Logistic_LOSO", "Kernel_LOSO", "No_core_filter", "Cautious"]
        methods += [f"Gate_{g}" for g in (60, 70, 80, 90, 100, 110, 120, 130, 150, 200)]

        # Also extract Phase 9 / core8 baseline predictions accurately so comparison matches Phase 9
        base_price = lambda t: float(t["pixels"]) * 1e6 * float(t["low"])
        for roi in sorted({t["roi"] for t in rows}):
            case = [by[roi, tag] for tag in tags]
            xs = [_display(t) for t in case]
            aux = by[roi, "G4" if holdout and vertical else "Nano"]
            source.update({t["uid"]: t for t in case})

            def run_one(method: str) -> None:
                spent = []

                def acquire():
                    if spent:
                        raise RuntimeError("Double acquisition")
                    spent.append(base_price(aux))
                    if vertical:
                        return [ctx[t["uid"]] for t in case]
                    return [_display(aux)]

                threshold, override, head, abstain = 1.0, None, "robust11", False
                if method == "Phase8":
                    override = [0.0] * len(xs)
                elif method == "P8_recovery":
                    override = [1.0] * len(xs) if vertical else [float(x["ambiguity"] > 10.0) for x in xs]
                    head = "fixed"
                elif method == "Always9":
                    override = [1.0] * len(xs)
                    head = "robust9"
                elif method == "Always11":
                    override = [1.0] * len(xs)
                    head = "robust11"
                elif method in ("Logistic_LOSO", "Kernel_LOSO"):
                    override = [loso_risk[t["uid"]][int(method == "Kernel_LOSO")] for t in case]
                    threshold = 0.5
                elif method == "No_core_filter":
                    head = "median"
                elif method == "Cautious":
                    threshold = 0.8
                elif method == "Phase9":
                    # Exact Phase 9 rule (old risk formula & old robust_area9)
                    from policy9 import risks as risks9
                    override = [risks9(x, vertical) for x in xs]
                    head = "robust9"
                elif method == "Phase11_Review":
                    abstain = True
                elif method.startswith("Gate_"):
                    threshold = int(method[5:]) / 100.0
                    abstain = True

                decisions = decide11(xs, vertical, acquire, threshold, override, head, budget=True, abstain=abstain)
                got = int(bool(spent))
                for j, (t, a) in enumerate(zip(case, decisions)):
                    records.append(
                        dict(
                            group=group,
                            method=method,
                            uid=t["uid"],
                            specimen=t["specimen"],
                            roi=roi,
                            view=t["file_id"],
                            initial=t["initial"],
                            risk=a["risk"],
                            threshold=threshold,
                            trigger=a["request"],
                            action=a["action"],
                            pred=a["pred"],
                            extra_file=aux["file_id"] if got else "",
                            extra_scans=got if j == 0 else 0,
                            initial_cost=base_price(t),
                            extra_share=sum(spent) / len(case),
                            cost=base_price(t) + sum(spent) / len(case),
                            pair_cost=base_price(t) + float(t["high"]) * 1e6 * float(t["pixels"]),
                        )
                    )

            for method in methods:
                run_one(method)

    # Seal decisions before loading any ground truth mask
    trace_path = out / f"{prefix}trace11.csv"
    write(trace_path, records)
    sig = sha(trace_path.read_bytes())

    targets, hashes = {}, {}
    for uid, t in source.items():
        mask = load_crop(t, reference=True)
        targets[uid] = 100.0 * float(mask.mean())
        hashes[uid] = sha(mask.tobytes())
        if not holdout:
            assert abs(targets[uid] - historic[uid]) < 1e-7
        elif t["domain"] == "LowV":
            assert abs(targets[uid] - historic["Nano_" + t["roi"]]) < 1e-7
    assert sig == sha(trace_path.read_bytes())

    buckets = defaultdict(list)
    for r in records:
        y = targets[r["uid"]]
        err = None if r["pred"] is None else abs(float(r["pred"]) - y)
        r.update(target=y, initial_error=abs(float(r["initial"]) - y), error=err, wrong=int(err is not None and err > TOL))
        buckets[r["group"], r["method"]].append(r)

    write(out / f"{prefix}scored11.csv", records)
    write(out / f"{prefix}primary11.csv", [r for r in records if r["method"] in ("Phase11", "Phase11_Review")])

    totals, folds = [], []
    for (k, m), b in buckets.items():
        s = _summarize(k, m, b)
        totals.append(s)
        if not m.startswith("Gate_"):
            print(f"{k:10s} {m:15s} cov={100*s['coverage']:5.1f}% mae={s['mae'] if s['mae']!='' else 0:.3f} wrong={s['wrong']} scans={s['scans']} sav={s['saving']:.1f}%")
        if m == "Phase11":
            for g in sorted({r["specimen"] for r in b}):
                folds.append(dict(specimen=g, **_summarize(k, m, [t for t in b if t["specimen"] == g])))
    write(out / f"{prefix}summary11.csv", totals)
    write(out / f"{prefix}specimens11.csv", folds)
    dump(
        out / f"{prefix}audit11.json",
        dict(
            decision_sha256=sig,
            mask_hashes=hashes,
            development=not holdout,
            shared_geometry=True,
            threshold_pp=TOL,
        ),
    )
    return totals


def _load_full(fid: int, ref: bool = False) -> np.ndarray:
    return load_crop({"file_id": int(fid), "domain": "Blind"}, reference=ref)


def _crop_strip(fid: int, domain: str, ref: bool = False) -> np.ndarray:
    return load_crop({"file_id": int(fid), "domain": domain}, reference=ref)


def run_blind(out: Path) -> None:
    """Zero-shot Stage 4 evaluation across unseen SEM microscopes & voltages using Replay."""
    from acquire11_blind import verify_freeze

    freeze = verify_freeze()
    plan = json.loads((D / "blind_plan.json").read_text(encoding="utf8"))

    trace_rows = []
    # Cache per (file_id, domain) inference & paired fusions cleanly without truth access
    nom_cache: dict[int, dict] = {}
    band_ctx_cache: dict[tuple[str, int], dict] = {}

    def get_nom(fid: int, low_dwell: float) -> dict:
        if fid not in nom_cache:
            img = _load_full(fid, False)
            p, h = infer11(img, return_spatial=True)
            nom_cache[fid] = dict(
                roi="anonymous",
                file_id=fid,
                pixels=int(img.size),
                low=float(low_dwell),
                initial=p["core11"],
                mask=h["mask"],
                route=h["route"],
                **{k: float(h[k]) for k in ("ambiguity", "density", "spread", "local_gap", "em_gap", "raw", "fine", "coarse", "posterior")},
            )
        return nom_cache[fid]

    truth_targets: dict[str, float] = {}
    truth_masks: dict[str, np.ndarray] = {}
    pred_masks: list[np.ndarray | None] = []
    init_targets: dict[str, dict] = {}

    # 1) Full-frame blind cohorts: voltage reacquisition & nominal multi-view fusion
    for cohort in ("Gemini_10kV", "Gemini_5kV", "Gemini_20kV", "VEGA_10kV", "VEGA_5kV", "VEGA_20kV", "G4_5kV", "G4_20kV"):
        items = plan.get(cohort, [])
        if not items:
            continue
        is_nom = cohort.endswith("_10kV")
        methods = ["core11", "naive_high", "qfusion", "se_fuse"] if is_nom else ["Phase8", "Phase9", "Always", "Phase11", "Phase11_Review"]
        for t in items:
            uid = t["uid"]
            fid = int(t["file_id"])
            nom_fid = int(t["nom_file_id"])
            roi_info = {
                "roi": "anonymous",
                "crop_yxhw": [0, 0, 1024, 1024],
                "views": {
                    "bse_low": {"dwell_s": float(t["low"])},
                    "bse_high": {"dwell_s": float(t["high"])},
                    "nom_low": {"dwell_s": float(t["nom_low"])},
                    **(
                        {"se_low": {"dwell_s": float(t["se_dwell"])}}
                        if t.get("se_file_id") and t.get("se_dwell")
                        else {}
                    ),
                },
            }

            def make_loader(item=t):
                def _loader(_anon, view):
                    if view == "bse_low":
                        return _load_full(int(item["file_id"]), False)
                    if view == "nom_low":
                        return _load_full(int(item["nom_file_id"]), False)
                    if view == "bse_high":
                        return _load_full(int(item["high_file_id"]), False)
                    if view == "se_low":
                        return _load_full(int(item["se_file_id"]), False)
                    raise ValueError(view)
                return _loader

            # Compute view-only initial features via Replay (zero truth touched!)
            rep_init = Replay(roi_info, make_loader())
            low_img = rep_init.request("bse_low").image
            p8_val, h8 = infer8(low_img)
            p11_init, h11_init = infer11(low_img, return_spatial=True)
            init_feat = dict(
                initial=p11_init["core11"],
                initial8=p8_val["phase8"],
                **{k: float(h11_init[k]) for k in ("ambiguity", "density", "spread", "local_gap", "em_gap", "raw", "fine", "coarse", "posterior")},
            )
            init_targets[uid] = t

            if is_nom:
                for mname in methods:
                    if mname == "se_fuse" and not t.get("se_file_id"):
                        continue
                    rep = Replay(roi_info, make_loader())
                    ob_l = rep.request("bse_low")
                    if mname == "core11":
                        pred, pmask = p11_init["core11"], h11_init["mask"]
                    elif mname == "naive_high":
                        if not t.get("high_file_id"):
                            continue
                        ob_h = rep.request("bse_high")
                        ph, hh = infer11(ob_h.image, True)
                        pred, pmask = ph["core11"], hh["mask"]
                    elif mname == "qfusion":
                        if not t.get("high_file_id"):
                            continue
                        ob_h = rep.request("bse_high")
                        qf = fuse_bse(ob_l.image, ob_h.image)
                        pred, pmask = qf["pred"], qf["mask"]
                    else:  # se_fuse
                        ob_s = rep.request("se_low")
                        sf = fuse_se(ob_l.image, ob_s.image)
                        pred, pmask = sf["pred"], sf["mask"]

                    pair_cost = float(t["low"]) * 1e6 * low_img.size + float(t["high"]) * 1e6 * low_img.size
                    trace_rows.append(
                        dict(
                            group=cohort,
                            method=mname,
                            uid=uid,
                            specimen=t["specimen"],
                            roi=t["roi"],
                            view=fid,
                            initial=init_feat["initial"],
                            risk=risk11(init_feat, False),
                            threshold=1.0,
                            trigger=int(len(rep.requested) > 1),
                            action="RESCAN_STOP" if len(rep.requested) > 1 else "STOP",
                            pred=pred,
                            requested=">".join(rep.requested),
                            extra_scans=int(len(rep.requested) > 1),
                            cost=rep.cost,
                            pair_cost=pair_cost,
                        )
                    )
                    pred_masks.append(pmask)
            else:
                for mname in methods:
                    rep = Replay(roi_info, make_loader())
                    rep.request("bse_low")
                    aux_info = None

                    def buy_nom():
                        obs = rep.request("nom_low")
                        nonlocal aux_info
                        p_a, h_a = infer11(obs.image, True)
                        aux_info = (p_a["core11"], h_a["mask"], dict(initial=p_a["core11"], **{k: float(h_a[k]) for k in ("ambiguity", "density", "spread", "local_gap", "em_gap", "raw", "fine", "coarse", "posterior")}))
                        return [aux_info[2]]

                    if mname == "Phase8":
                        pred, pmask, risk, trig, act = p8_val["phase8"], None, 0.0, 0, "STOP"
                    else:
                        override = None
                        if mname == "Always":
                            override = [1.0]
                        elif mname == "Phase9":
                            from policy9 import risks as risks9
                            override = [risks9(init_feat, False)]
                        abstain = mname == "Phase11_Review"
                        dec, = decide11([init_feat], False, buy_nom, 1.0, override, "robust11", budget=True, abstain=abstain)
                        pred = dec["pred"]
                        risk = dec["risk"]
                        trig = dec["request"]
                        act = dec["action"]
                        pmask = aux_info[1] if (trig and aux_info is not None and pred is not None) else (h11_init["mask"] if pred is not None else None)

                    pair_cost = (float(t["low"]) + float(t["high"])) * 1e6 * low_img.size
                    trace_rows.append(
                        dict(
                            group=cohort,
                            method=mname,
                            uid=uid,
                            specimen=t["specimen"],
                            roi=t["roi"],
                            view=fid,
                            initial=p8_val["phase8"] if mname in ("Phase8", "Phase9") else init_feat["initial"],
                            risk=risk,
                            threshold=1.0,
                            trigger=trig,
                            action=act,
                            pred=pred,
                            requested=">".join(rep.requested),
                            extra_scans=int("nom_low" in rep.requested),
                            cost=rep.cost,
                            pair_cost=pair_cost,
                        )
                    )
                    pred_masks.append(pmask)

    # 2) Blind vertical strips on Gemini and VEGA
    for cohort in ("Gemini_bands", "VEGA_bands"):
        items = plan.get(cohort, [])
        if not items:
            continue
        pairs = defaultdict(dict)
        for t in items:
            pairs[t["roi"]][t["domain"]] = t
        for roi, pair in sorted(pairs.items()):
            top_t, bot_t = pair["Top"], pair["Bottom"]
            fid = int(top_t["file_id"])
            img_t = _crop_strip(fid, "Top", False)
            img_b = _crop_strip(fid, "Bottom", False)
            p11_t, h11_t = infer11(img_t, False)
            p11_b, h11_b = infer11(img_b, False)
            p8_t, _ = infer8(img_t)
            p8_b, _ = infer8(img_b)
            nom = get_nom(int(top_t["nom_file_id"]), float(top_t["nom_low"]))
            ctx_t, ctx_b = context11(img_t, _load_full(int(top_t["nom_file_id"]), False), img_b, nom["initial"])

            init_targets[top_t["uid"]] = top_t
            init_targets[bot_t["uid"]] = bot_t
            xs = [
                dict(initial=p11_t["core11"], **{k: float(h11_t[k]) for k in ("ambiguity", "density", "spread", "local_gap", "em_gap", "raw", "fine", "coarse", "posterior")}),
                dict(initial=p11_b["core11"], **{k: float(h11_b[k]) for k in ("ambiguity", "density", "spread", "local_gap", "em_gap", "raw", "fine", "coarse", "posterior")}),
            ]
            ctxs = [ctx_t, ctx_b]
            for mname in ("Phase8", "P8_recovery", "Always9", "Always11", "Phase9", "Phase11", "Phase11_Review"):
                spent = []

                def buy_centre():
                    if spent:
                        raise RuntimeError("Double acquisition")
                    spent.append(float(top_t["nom_low"]) * 1e6 * (1024 * 1024))
                    return ctxs

                override, head, abstain = None, "robust11", (mname == "Phase11_Review")
                if mname == "Phase8":
                    override = [0.0, 0.0]
                elif mname == "P8_recovery":
                    override, head = [1.0, 1.0], "fixed"
                elif mname == "Always9":
                    override, head = [1.0, 1.0], "robust9"
                elif mname == "Always11":
                    override, head = [1.0, 1.0], "robust11"
                elif mname == "Phase9":
                    from policy9 import risks as risks9
                    override = [risks9(x, True) for x in xs]
                    head = "robust9"

                decs = decide11(xs, True, buy_centre, 1.0, override, head, budget=True, abstain=abstain)
                got = int(bool(spent))
                for j, (tb, dec) in enumerate(zip((top_t, bot_t), decs)):
                    base_c = float(tb["low"]) * 1e6 * (1024 * 320)
                    pair_c = base_c + float(tb["high"]) * 1e6 * (1024 * 320)
                    trace_rows.append(
                        dict(
                            group=cohort,
                            method=mname,
                            uid=tb["uid"],
                            specimen=tb["specimen"],
                            roi=tb["roi"],
                            view=fid,
                            initial=p8_t["phase8"] if (j == 0 and mname in ("Phase8", "Phase9")) else (p8_b["phase8"] if (j == 1 and mname in ("Phase8", "Phase9")) else xs[j]["initial"]),
                            risk=dec["risk"],
                            threshold=1.0,
                            trigger=dec["request"],
                            action=dec["action"],
                            pred=dec["pred"],
                            requested="bse_low>centre" if got else "bse_low",
                            extra_scans=got if j == 0 else 0,
                            cost=base_c + sum(spent) / 2.0,
                            pair_cost=pair_c,
                        )
                    )
                    pred_masks.append(None)

    # Seal blind trace BEFORE touching ground truth masks!
    trace_path = out / "blind_trace11.csv"
    write(trace_path, trace_rows)
    blind_sig = sha(trace_path.read_bytes())

    for uid, t in init_targets.items():
        if "domain" in t:
            m = _crop_strip(int(t["file_id"]), t["domain"], True)
        else:
            m = _load_full(int(t["file_id"]), True)
        truth_masks[uid] = m
        truth_targets[uid] = 100.0 * float(m.mean())
    assert blind_sig == sha(trace_path.read_bytes())

    buckets = defaultdict(list)
    for r, pmask in zip(trace_rows, pred_masks):
        y = truth_targets[r["uid"]]
        err = None if r["pred"] is None else abs(float(r["pred"]) - y)
        iou = overlap(pmask, truth_masks[r["uid"]]) if pmask is not None else ""
        r.update(target=y, initial_error=abs(float(r["initial"]) - y), error=err, wrong=int(err is not None and err > TOL), iou=iou)
        buckets[r["group"], r["method"]].append(r)

    write(out / "blind_scored11.csv", trace_rows)
    write(out / "blind_primary11.csv", [r for r in trace_rows if r["method"] in ("core11", "qfusion", "se_fuse", "Phase11", "Phase11_Review")])

    totals, specs = [], []
    for (k, m), b in buckets.items():
        s = _summarize(k, m, b)
        totals.append(s)
        print(f"[BLIND] {k:13s} {m:15s} n={s['n']:2d} cov={100*s['coverage']:5.1f}% mae={s['mae'] if s['mae']!='' else 0:.3f} iou={s['iou'] if s['iou']!='' else float('nan'):.3f} wrong={s['wrong']} sav={s['saving']:.1f}%")
        if m in ("Phase11", "core11", "qfusion"):
            for sp in sorted({r["specimen"] for r in b}):
                specs.append(dict(specimen=sp, **_summarize(k, m, [t for t in b if t["specimen"] == sp])))
    write(out / "blind_summary11.csv", totals)
    write(out / "blind_specimens11.csv", specs)
    dump(
        out / "blind_audit11.json",
        dict(
            freeze_sha256=sha((D / "freeze11.json").read_bytes()),
            blind_decision_sha256=blind_sig,
            frozen_files=freeze["sha256"],
            threshold_pp=TOL,
        ),
    )


def main() -> None:
    assert __debug__, "Do not run with -O"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT11)
    ap.add_argument("--extra", action="store_true", help="Include holdout Stage 3 cohorts (5kV & G4_bands)")
    ap.add_argument("--blind", action="store_true", help="Run Stage 4 preregistered blind SEM evaluation")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    build_stage3_features(args.out, False)
    replay_stage3(args.out, False)
    if args.extra:
        build_stage3_features(args.out, True)
        replay_stage3(args.out, True)
    if args.blind:
        run_blind(args.out)


if __name__ == "__main__":
    main()
