"""End-to-end Phase 12 Replay runner for Stage 3 (20kV/5kV/strips), Stage 3b (Calib), & Stage 4 (Blind).

Outputs live strictly inside `extensions/phase12/` so `extensions/phase9/`, `extensions/phase11/`,
`freeze9.json`, and `freeze11.json` remain untouched for exact regression comparison.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from core8 import infer as infer8
from core11 import fuse_bse as fuse_bse11, fuse_se as fuse_se11, infer as infer11
from core12 import fuse_bse, fuse_se, infer as infer12, overlap
from features12 import context11, extract12, grouped_context12, load_crop
from get5 import plan as plan5
from policy9 import learned as learned9, risks as risks9
from policy11 import decide11, risk11
from policy12 import TOL, decide12, risk12
from run8 import D, cases, dump, read, sha, write
from starter_replay import Replay

OUT12 = D / "phase12"
_STAT_KEYS = ("ambiguity", "density", "spread", "local_gap", "em_gap", "raw", "fine", "coarse", "posterior")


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


def _display(t: dict, init_key: str = "initial") -> dict:
    keys = [init_key, "density", "ambiguity", "spread", "raw", "coarse", "em_gap", "local_gap", "geom", "median"]
    out = {k: t[k] for k in keys if k in t}
    out["initial"] = float(t[init_key])
    return out


def _feat_dict(p: dict, h: dict, pred_key: str) -> dict:
    return dict(initial=float(p[pred_key]), **{k: float(h[k]) for k in _STAT_KEYS})


def _extract_many(items: list[dict], workers: int = 4) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: extract12(r, return_spatial=False), items))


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
        ctx = grouped_context12(frames, central="Nano")
    else:
        base = [r for r in cases(False) if r["domain"] == "G4"]
        new = [dict(t, uid="LowV_" + t["roi"], domain="LowV") for t in plan5()]
        for t in base:
            for tag in ("G4", "Top", "Bottom"):
                new.append(dict(t, uid=f"{tag}_{t['roi']}", domain=tag))
        frames = _extract_many(new)
        ctx = grouped_context12([t for t in frames if t["domain"] != "LowV"], central="G4")

    write(out / f"{prefix}features12.csv", frames)
    write(out / f"{prefix}context12.csv", ctx)
    return frames, ctx


def replay_stage3(out: Path, holdout: bool = False) -> list[dict]:
    prefix = "new_" if holdout else ""
    frames = list(map(_num, read(out / f"{prefix}features12.csv")))
    refs = list(map(_num, read(out / "features12.csv")))
    by = {(t["roi"], t["domain"]): t for t in frames + ([t for t in refs if t["domain"] == "Nano"] if holdout else [])}
    ctx = {t["uid"]: _num(t) for t in read(out / f"{prefix}context12.csv")}
    historic = {t["uid"]: float(t["target"]) for t in read(D / "study" / "scores.csv")}

    records, source = [], {}
    for vertical in (False, True):
        group = ("G4_bands" if holdout else "TopBottom") if vertical else ("5kV" if holdout else "20kV")
        tags = ("Top", "Bottom") if vertical else (("LowV",) if holdout else ("Voltage",))
        rows = [t for t in frames if t["domain"] in tags]

        loso_risk = {}
        if not holdout:
            for t in rows:
                train = [a for a in rows if a["specimen"] != t["specimen"]]
                assert len(train) == (16 if vertical else 8) and all(a["roi"] != t["roi"] for a in train)
                loso_risk[t["uid"]] = learned9([_display(a) for a in train], [abs(a["initial"] - historic[a["uid"]]) for a in train], _display(t))

        methods = ["Phase8", "P8_recovery", "Always9", "Always11", "Always12", "Phase9", "Phase11", "Phase12", "Phase12_Review"]
        if not holdout:
            methods += ["Logistic_LOSO", "Kernel_LOSO", "No_core_filter", "Cautious"]
        methods += [f"Gate_{g}" for g in (60, 70, 80, 90, 100, 110, 120, 130, 150, 200)]

        base_price = lambda t: float(t["pixels"]) * 1e6 * float(t["low"])
        for roi in sorted({t["roi"] for t in rows}):
            case = [by[roi, tag] for tag in tags]
            xs12 = [_display(t, "initial") for t in case]
            xs11 = [_display(t, "core11") for t in case]
            aux = by[roi, "G4" if holdout and vertical else "Nano"]
            source.update({t["uid"]: t for t in case})

            def run_one(method: str) -> None:
                spent = []
                is_p11_line = method in ("Always11", "Phase11", "Phase9", "Always9", "P8_recovery", "Phase8")

                def acquire():
                    if spent:
                        raise RuntimeError("Double acquisition")
                    spent.append(base_price(aux))
                    if vertical:
                        return [ctx[t["uid"]] for t in case]
                    return [_display(aux, "core11" if is_p11_line else "initial")]

                threshold, override, head, abstain = 1.0, None, ("robust11" if is_p11_line else "robust12"), False
                xs = xs11 if is_p11_line else xs12
                if method == "Phase8":
                    override = [0.0] * len(xs)
                elif method == "P8_recovery":
                    override = [1.0] * len(xs) if vertical else [float(x["ambiguity"] > 10.0) for x in xs]
                    head = "fixed"
                elif method == "Always9":
                    override, head = [1.0] * len(xs), "robust9"
                elif method == "Always11":
                    override, head = [1.0] * len(xs), "robust11"
                elif method == "Always12":
                    override, head = [1.0] * len(xs), "robust12"
                elif method in ("Logistic_LOSO", "Kernel_LOSO"):
                    override = [loso_risk[t["uid"]][int(method == "Kernel_LOSO")] for t in case]
                    threshold = 0.5
                elif method == "No_core_filter":
                    head = "median"
                elif method == "Cautious":
                    threshold = 0.8
                elif method == "Phase9":
                    override = [risks9(x, vertical) for x in xs]
                    head = "robust9"
                elif method == "Phase11":
                    override = [risk11(x, vertical) for x in xs]
                    head = "robust11"
                elif method == "Phase12_Review":
                    abstain = True
                elif method.startswith("Gate_"):
                    threshold = int(method[5:]) / 100.0
                    abstain = True

                decisions = (decide11 if is_p11_line else decide12)(xs, vertical, acquire, threshold, override, head, budget=True, abstain=abstain)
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
                            initial=t["core11"] if is_p11_line else t["initial"],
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

    trace_path = out / f"{prefix}trace12.csv"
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

    write(out / f"{prefix}scored12.csv", records)
    write(out / f"{prefix}primary12.csv", [r for r in records if r["method"] in ("Phase11", "Phase12", "Phase12_Review")])

    totals, folds = [], []
    for (k, m), b in buckets.items():
        s = _summarize(k, m, b)
        totals.append(s)
        if not m.startswith("Gate_"):
            print(f"{k:10s} {m:15s} cov={100*s['coverage']:5.1f}% mae={s['mae'] if s['mae']!='' else 0:.3f} wrong={s['wrong']} scans={s['scans']} sav={s['saving']:.1f}%")
        if m == "Phase12":
            for g in sorted({r["specimen"] for r in b}):
                folds.append(dict(specimen=g, **_summarize(k, m, [t for t in b if t["specimen"] == g])))
    write(out / f"{prefix}summary12.csv", totals)
    write(out / f"{prefix}specimens12.csv", folds)
    dump(out / f"{prefix}audit12.json", dict(decision_sha256=sig, mask_hashes=hashes, development=not holdout, shared_geometry=True, threshold_pp=TOL))
    return totals


def _load_full(fid: int, ref: bool = False) -> np.ndarray:
    return load_crop({"file_id": int(fid), "domain": "Blind"}, reference=ref)


def _crop_strip(fid: int, domain: str, ref: bool = False) -> np.ndarray:
    return load_crop({"file_id": int(fid), "domain": domain}, reference=ref)


def _run_cohort_suite(plan: dict, cohorts: list[str], out: Path, prefix: str, audit_meta: dict | None = None) -> list[dict]:
    """Shared Replay runner for both Calibration (`calib_`) and Preregistered Blind (`blind_`) suites."""
    trace_rows: list[dict] = []
    nom12_cache: dict[int, dict] = {}
    nom11_cache: dict[int, dict] = {}
    truth_targets: dict[str, float] = {}
    truth_masks: dict[str, np.ndarray] = {}
    pred_masks: list[np.ndarray | None] = []
    init_targets: dict[str, dict] = {}

    def get_nom(fid: int, low_dwell: float, cache: dict, infer_fn, pred_key: str) -> dict:
        if fid not in cache:
            img = _load_full(fid, False)
            p, h = infer_fn(img, True)
            cache[fid] = dict(
                roi="anonymous",
                file_id=fid,
                pixels=int(img.size),
                low=float(low_dwell),
                initial=p[pred_key],
                mask=h["mask"],
                route=h["route"],
                **{k: float(h[k]) for k in _STAT_KEYS},
            )
        return cache[fid]

    for cohort in cohorts:
        items = plan.get(cohort, [])
        if not items:
            continue
        if cohort.endswith("_bands"):
            pairs = defaultdict(dict)
            for t in items:
                pairs[t["roi"]][t["domain"]] = t
            for roi, pair in sorted(pairs.items()):
                top_t, bot_t = pair["Top"], pair["Bottom"]
                fid = int(top_t["file_id"])
                img_t, img_b = _crop_strip(fid, "Top", False), _crop_strip(fid, "Bottom", False)
                p12_t, h12_t = infer12(img_t, False)
                p12_b, h12_b = infer12(img_b, False)
                p11_t, h11_t = infer11(img_t, False)
                p11_b, h11_b = infer11(img_b, False)
                p8_t, _ = infer8(img_t)
                p8_b, _ = infer8(img_b)

                nom12 = get_nom(int(top_t["nom_file_id"]), float(top_t["nom_low"]), nom12_cache, infer12, "core12")
                nom_img = _load_full(int(top_t["nom_file_id"]), False)
                ctx_t, ctx_b = context11(img_t, nom_img, img_b, nom12["initial"])

                init_targets[top_t["uid"]] = top_t
                init_targets[bot_t["uid"]] = bot_t
                xs12 = [_feat_dict(p12_t, h12_t, "core12"), _feat_dict(p12_b, h12_b, "core12")]
                xs11 = [_feat_dict(p11_t, h11_t, "core11"), _feat_dict(p11_b, h11_b, "core11")]
                ctxs = [ctx_t, ctx_b]

                for mname in ("Phase8", "P8_recovery", "Always9", "Always11", "Always12", "Phase9", "Phase11", "Phase12", "Phase12_Review"):
                    spent = []
                    is_p11_line = mname in ("Phase8", "P8_recovery", "Always9", "Always11", "Phase9", "Phase11")
                    xs = xs11 if is_p11_line else xs12

                    def buy_centre():
                        if spent:
                            raise RuntimeError("Double acquisition")
                        spent.append(float(top_t["nom_low"]) * 1e6 * (1024 * 1024))
                        return ctxs

                    override, head, abstain = None, ("robust11" if is_p11_line else "robust12"), (mname == "Phase12_Review")
                    if mname == "Phase8":
                        override = [0.0, 0.0]
                    elif mname == "P8_recovery":
                        override, head = [1.0, 1.0], "fixed"
                    elif mname == "Always9":
                        override, head = [1.0, 1.0], "robust9"
                    elif mname == "Always11":
                        override, head = [1.0, 1.0], "robust11"
                    elif mname == "Always12":
                        override, head = [1.0, 1.0], "robust12"
                    elif mname == "Phase9":
                        override, head = [risks9(x, True) for x in xs], "robust9"
                    elif mname == "Phase11":
                        override, head = [risk11(x, True) for x in xs], "robust11"

                    decs = (decide11 if is_p11_line else decide12)(xs, True, buy_centre, 1.0, override, head, budget=True, abstain=abstain)
                    got = int(bool(spent))
                    for j, (tb, dec) in enumerate(zip((top_t, bot_t), decs)):
                        base_c = float(tb["low"]) * 1e6 * (1024 * 320)
                        pair_c = base_c + float(tb["high"]) * 1e6 * (1024 * 320)
                        init_val = (p8_t["phase8"] if j == 0 else p8_b["phase8"]) if mname in ("Phase8", "Phase9") else xs[j]["initial"]
                        trace_rows.append(
                            dict(
                                group=cohort,
                                method=mname,
                                uid=tb["uid"],
                                specimen=tb["specimen"],
                                roi=tb["roi"],
                                view=fid,
                                initial=init_val,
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
            continue

        # Full-frame cohorts: SE complementarity, 10 kV multi-dwell, or Voltage-shift -> 10 kV anchor
        is_se = cohort.endswith("_SE")
        is_nom = cohort.endswith("_10kV")
        if is_se:
            methods = ["core11", "core12", "se_fuse11", "se_fuse"]
        elif is_nom:
            methods = ["core11", "core12", "naive_high", "qfusion11", "qfusion"]
        else:
            methods = ["Phase8", "Phase9", "Always", "Phase11", "Phase12", "Phase12_Review"]

        for t in items:
            uid, fid = t["uid"], int(t["file_id"])
            roi_info = {
                "roi": "anonymous",
                "crop_yxhw": [0, 0, 1024, 1024],
                "views": {
                    "bse_low": {"dwell_s": float(t["low"])},
                    "bse_high": {"dwell_s": float(t["high"])},
                    "nom_low": {"dwell_s": float(t["nom_low"])},
                    **({"se_low": {"dwell_s": float(t["se_dwell"])}} if t.get("se_file_id") and t.get("se_dwell") else {}),
                },
            }

            def make_loader(item=t):
                def _loader(_anon, view):
                    key_map = {"bse_low": "file_id", "nom_low": "nom_file_id", "bse_high": "high_file_id", "se_low": "se_file_id"}
                    if view not in key_map:
                        raise ValueError(view)
                    return _load_full(int(item[key_map[view]]), False)
                return _loader

            rep_init = Replay(roi_info, make_loader())
            low_img = rep_init.request("bse_low").image
            p8_val, _ = infer8(low_img)
            p11_init, h11_init = infer11(low_img, return_spatial=True)
            p12_init, h12_init = infer12(low_img, return_spatial=True)
            f11 = _feat_dict(p11_init, h11_init, "core11")
            f12 = _feat_dict(p12_init, h12_init, "core12")
            init_targets[uid] = t

            if is_se or is_nom:
                for mname in methods:
                    if mname in ("se_fuse", "se_fuse11") and not t.get("se_file_id"):
                        continue
                    if mname in ("naive_high", "qfusion11", "qfusion") and not t.get("high_file_id"):
                        continue
                    rep = Replay(roi_info, make_loader())
                    ob_l = rep.request("bse_low")
                    if mname == "core11":
                        pred, pmask, feat = p11_init["core11"], h11_init["mask"], f11
                    elif mname == "core12":
                        pred, pmask, feat = p12_init["core12"], h12_init["mask"], f12
                    elif mname == "naive_high":
                        ob_h = rep.request("bse_high")
                        ph, hh = infer12(ob_h.image, True)
                        pred, pmask, feat = ph["core12"], hh["mask"], f12
                    elif mname == "qfusion11":
                        ob_h = rep.request("bse_high")
                        qf = fuse_bse11(ob_l.image, ob_h.image)
                        pred, pmask, feat = qf["pred"], qf["mask"], f11
                    elif mname == "qfusion":
                        ob_h = rep.request("bse_high")
                        qf = fuse_bse(ob_l.image, ob_h.image)
                        pred, pmask, feat = qf["pred"], qf["mask"], f12
                    elif mname == "se_fuse11":
                        ob_s = rep.request("se_low")
                        sf = fuse_se11(ob_l.image, ob_s.image)
                        pred, pmask, feat = sf["pred"], sf["mask"], f11
                    else:  # se_fuse
                        ob_s = rep.request("se_low")
                        sf = fuse_se(ob_l.image, ob_s.image)
                        pred, pmask, feat = sf["pred"], sf["mask"], f12

                    r_score = risk11(f11, False) if mname in ("core11", "qfusion11", "se_fuse11") else risk12(f12, False)
                    pair_cost = float(t["low"]) * 1e6 * low_img.size + (
                        float(t["se_dwell"]) if is_se else float(t["high"])
                    ) * 1e6 * low_img.size
                    trace_rows.append(
                        dict(
                            group=cohort,
                            method=mname,
                            uid=uid,
                            specimen=t["specimen"],
                            roi=t["roi"],
                            view=fid,
                            initial=feat["initial"],
                            risk=r_score,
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
                    is_p11_line = mname in ("Phase9", "Phase11")

                    def buy_nom():
                        obs = rep.request("nom_low")
                        nonlocal aux_info
                        if is_p11_line:
                            p_a, h_a = infer11(obs.image, True)
                            aux_info = (p_a["core11"], h_a["mask"], _feat_dict(p_a, h_a, "core11"))
                        else:
                            p_a, h_a = infer12(obs.image, True)
                            aux_info = (p_a["core12"], h_a["mask"], _feat_dict(p_a, h_a, "core12"))
                        return [aux_info[2]]

                    if mname == "Phase8":
                        pred, pmask, risk, trig, act = p8_val["phase8"], None, 0.0, 0, "STOP"
                        init_use = p8_val["phase8"]
                    else:
                        xs = [f11] if is_p11_line else [f12]
                        init_use = p8_val["phase8"] if mname == "Phase9" else xs[0]["initial"]
                        override = None
                        if mname == "Always":
                            override = [1.0]
                        elif mname == "Phase9":
                            override = [risks9(f11, False)]
                        elif mname == "Phase11":
                            override = [risk11(f11, False)]
                        abstain = (mname == "Phase12_Review")
                        dec, = (decide11 if is_p11_line else decide12)(xs, False, buy_nom, 1.0, override, "robust12", budget=True, abstain=abstain)
                        pred, risk, trig, act = dec["pred"], dec["risk"], dec["request"], dec["action"]
                        if pred is None:
                            pmask = None
                        elif trig and aux_info is not None:
                            pmask = aux_info[1]
                        else:
                            pmask = h11_init["mask"] if is_p11_line else h12_init["mask"]

                    pair_cost = (float(t["low"]) + float(t["high"])) * 1e6 * low_img.size
                    trace_rows.append(
                        dict(
                            group=cohort,
                            method=mname,
                            uid=uid,
                            specimen=t["specimen"],
                            roi=t["roi"],
                            view=fid,
                            initial=init_use,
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

    trace_path = out / f"{prefix}trace12.csv"
    write(trace_path, trace_rows)
    sig = sha(trace_path.read_bytes())

    for uid, t in init_targets.items():
        m = _crop_strip(int(t["file_id"]), t["domain"], True) if "domain" in t else _load_full(int(t["file_id"]), True)
        truth_masks[uid] = m
        truth_targets[uid] = 100.0 * float(m.mean())
    assert sig == sha(trace_path.read_bytes())

    buckets = defaultdict(list)
    for r, pmask in zip(trace_rows, pred_masks):
        y = truth_targets[r["uid"]]
        err = None if r["pred"] is None else abs(float(r["pred"]) - y)
        iou = overlap(pmask, truth_masks[r["uid"]]) if pmask is not None else ""
        r.update(target=y, initial_error=abs(float(r["initial"]) - y), error=err, wrong=int(err is not None and err > TOL), iou=iou)
        buckets[r["group"], r["method"]].append(r)

    write(out / f"{prefix}scored12.csv", trace_rows)
    write(out / f"{prefix}primary12.csv", [r for r in trace_rows if r["method"] in ("core12", "qfusion", "se_fuse", "Phase12", "Phase12_Review")])

    tag = prefix.rstrip("_").upper()
    totals, specs = [], []
    for (k, m), b in buckets.items():
        s = _summarize(k, m, b)
        totals.append(s)
        iou_s = f"{s['iou']:.3f}" if s["iou"] != "" else " n/a "
        print(f"[{tag}] {k:13s} {m:15s} n={s['n']:2d} cov={100*s['coverage']:5.1f}% mae={s['mae'] if s['mae']!='' else 0:.3f} iou={iou_s} wrong={s['wrong']} sav={s['saving']:.1f}%")
        if m in ("Phase12", "core12", "qfusion", "se_fuse"):
            for sp in sorted({r["specimen"] for r in b}):
                specs.append(dict(specimen=sp, **_summarize(k, m, [t for t in b if t["specimen"] == sp])))
    write(out / f"{prefix}summary12.csv", totals)
    write(out / f"{prefix}specimens12.csv", specs)
    audit = dict(decision_sha256=sig, threshold_pp=TOL, **(audit_meta or {}))
    dump(out / f"{prefix}audit12.json", audit)
    return totals


def run_calib(out: Path) -> None:
    """Evaluate Phase 12 on the Phase 11 legacy blind cohorts (now Phase 12 calibration split)."""
    plan = json.loads((D / "blind_plan.json").read_text(encoding="utf8"))
    cohorts = ["Gemini_10kV", "Gemini_5kV", "Gemini_bands", "VEGA_10kV", "VEGA_bands", "G4_5kV", "G4_20kV"]
    _run_cohort_suite(plan, cohorts, out, "calib_", {"split": "phase12_calibration", "manifest": "blind_plan.json"})


def run_blind(out: Path) -> None:
    """Zero-shot Stage 4 evaluation on untouched Phase 12 blind cohorts locked by freeze12.json."""
    from acquire12_blind import verify_freeze

    freeze = verify_freeze()
    plan = json.loads((D / "blind_plan12.json").read_text(encoding="utf8"))
    cohorts = [c for c in ("Gemini_20kV", "VEGA_5kV", "VEGA_20kV", "Gemini_SE", "VEGA_SE") if plan.get(c)]
    _run_cohort_suite(
        plan,
        cohorts,
        out,
        "blind_",
        {
            "split": "phase12_preregistered_blind",
            "freeze_sha256": sha((D / "freeze12.json").read_bytes()),
            "frozen_files": freeze["sha256"],
        },
    )


def main() -> None:
    assert __debug__, "Do not run with -O"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT12)
    ap.add_argument("--extra", action="store_true", help="Include Stage 3 holdout cohorts (5kV & G4_bands)")
    ap.add_argument("--calib", action="store_true", help="Include Phase 12 calibration split (legacy 7 cohorts)")
    ap.add_argument("--blind", action="store_true", help="Run Stage 4 preregistered blind evaluation under freeze12.json")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    build_stage3_features(args.out, False)
    replay_stage3(args.out, False)
    if args.extra:
        build_stage3_features(args.out, True)
        replay_stage3(args.out, True)
    if args.calib:
        run_calib(args.out)
    if args.blind:
        run_blind(args.out)


if __name__ == "__main__":
    main()
