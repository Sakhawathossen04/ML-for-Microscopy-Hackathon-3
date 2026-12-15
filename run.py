"""MicHack3 3.19. End-to-end specimen-grouped SEM replay. CPU, no network."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / "extensions"))
from core12 import fuse_bse, fuse_se, infer, overlap  # noqa: E402
from starter_replay import Replay  # noqa: E402

TOL = 5.0


def write(p, r):
    with p.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=r[0].keys())
        w.writeheader()
        w.writerows(r)


def dump(p, r):
    p.write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf8")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def load_data(path):
    z = zipfile.ZipFile(path)
    idx, = [k for k in z.namelist() if k.endswith("/index.json") or k == "index.json"]
    prefix = idx[:-10]
    meta = json.loads(z.read(idx))
    regs = meta["regions"]
    assert not meta["synthetic"] and len(regs) == 12 and len(set(r["roi"] for r in regs)) == 12
    assert all(
        set(r["views"]) == {"se_low", "bse_low", "se_high", "bse_high"}
        and r["crop_yxhw"][-2:] == [1024, 1024]
        for r in regs
    )
    for line in (D / "data.sha256").read_text().splitlines():
        sig, name = line.split(None, 1)
        if digest(z.read(prefix + name)) != sig:
            raise ValueError(name)

    from functools import lru_cache

    @lru_cache(maxsize=64)
    def arr(k):
        return np.load(io.BytesIO(z.read(prefix + k)), allow_pickle=False)

    return regs, lambda key, v: arr("images/" + key + "__" + v + ".npy"), lambda key: arr("labels/" + key + ".npy").astype(bool)


def model(x):
    preds, h = infer(x, return_spatial=True)
    features = [
        h["ambiguity"] / 12,
        h["density"] / 0.3,
        h["spread"] / 5,
        abs(h["raw"] - h["coarse"]) / 10,
        h["em_gap"] / 10,
    ]
    return (
        preds["core12"],
        np.array(features),
        preds["phase7"],
        h["mask"],
        (h["experts"].candidates()["multiscale"] >= 0.5).repeat(4, 0).repeat(4, 1),
    )


def fit(train, get, truth):
    X, lo, gain, values = [], [], [], []
    for r in train:
        k = r["roi"]
        y = 100 * float(truth(k).mean())
        values.append(y)
        a, x, _, _, _ = get(k, "bse_low")
        b, _, _, _, _ = get(k, "bse_high")
        X.append(x)
        lo.append(abs(a - y))
        gain.append(abs(a - y) - abs(b - y))
    X = np.stack(X)
    mu = X.mean(0)
    sd = X.std(0).clip(0.25)
    z = (X - mu) / sd
    Y = np.column_stack((lo, gain))
    avg = Y.mean(0)
    co = np.linalg.solve(z.T @ z + 8 * np.eye(z.shape[1]), z.T @ (Y - avg))
    radius = sorted(lo)[math.ceil(0.8 * (len(lo) + 1)) - 1]

    def score(x):
        risk, benefit = avg + np.clip((x - mu) / sd, -3, 3) @ co
        return max(float(risk), 0), float(benefit)

    return mean(values), float(radius), score


def evaluate(path, out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    out.mkdir(exist_ok=True, parents=True)
    regs, image, label = load_data(path)
    groups = sorted(set(t["specimen"] for t in regs))
    assert len(groups) == 3
    cache = {}
    fuse_cache = {}
    se_cache = {}

    def get(k, v, raw=None):
        if (k, v) not in cache:
            cache[k, v] = model(image(k, v) if raw is None else raw)
        return cache[k, v]

    def get_qfusion(k, raw_low, raw_high):
        if k not in fuse_cache:
            res = fuse_bse(raw_low, raw_high)
            fuse_cache[k] = (res["pred"], res["mask"])
        return fuse_cache[k]

    def get_se_fuse(k, raw_low, raw_se):
        if k not in se_cache:
            res = fuse_se(raw_low, raw_se)
            se_cache[k] = (res["pred"], res["mask"])
        return se_cache[k]

    rows, folds, masks_by_decision = [], [], []
    for group in groups:
        test = [r for r in regs if r["specimen"] == group]
        tr = [r for r in regs if r["specimen"] != group]
        assert len(test) == 4 and len(tr) == 8 and {r["roi"] for r in tr}.isdisjoint(r["roi"] for r in test)
        center, radius, score = fit(tr, get, label)
        folds.append(
            dict(
                held_out=group,
                train=[r["roi"] for r in tr],
                test=[r["roi"] for r in test],
                train_mean=center,
                radius80_pp=radius,
            )
        )
        obs = []
        for r in test:
            stream = Replay(r, image)
            a = stream.request("bse_low")
            low, x, old, _, _ = get(r["roi"], a.view, a.image)
            risk, gain = score(x)
            obs.append((low, risk, gain, old))

        order = sorted(range(4), key=lambda i: -obs[i][2])
        adaptive_idx = [i for i in order if obs[i][2] > 0 and obs[i][1] > TOL]
        arms = [
            ("train_mean", []),
            ("low_only", []),
            ("high_after_low", list(range(4))),
            ("qfusion_after_low", list(range(4))),
            ("se_after_low", list(range(4))),
            ("previous_multiscale", []),
            ("adaptive", adaptive_idx),
            ("adaptive_qfusion", adaptive_idx),
            ("adaptive_se", adaptive_idx),
            ("review", []),
        ]
        for k in range(5):
            arms.append((f"gain_{k}", order[:k]))
            for seed in range(20):
                selected = np.random.default_rng(seed + 100 * groups.index(group)).choice(4, k, replace=False).tolist()
                arms.append((f"random_{k}_{seed}", selected))

        for name, selected in arms:
            for i, r in enumerate(test):
                key = r["roi"]
                stream = Replay(r, image)
                low, err, gain, old = obs[i]
                a = stream.request("bse_low")
                _, _, _, low_mask, prev_mask = get(key, "bse_low", a.image)

                pred = {"train_mean": center, "previous_multiscale": old}.get(name, low)
                pred_mask = {"train_mean": None, "previous_multiscale": prev_mask}.get(name, low_mask)

                if i in selected:
                    if name in ("se_after_low", "adaptive_se"):
                        se_obs = stream.request("se_low")
                        pred, pred_mask = get_se_fuse(key, a.image, se_obs.image)
                    elif name in ("qfusion_after_low", "adaptive_qfusion"):
                        b = stream.request("bse_high")
                        pred, pred_mask = get_qfusion(key, a.image, b.image)
                    else:
                        b = stream.request("bse_high")
                        pred, _, _, pred_mask, _ = get(key, b.view, b.image)

                accept = not (name == "review" and err + radius > TOL)
                rows.append(
                    dict(
                        policy=name,
                        specimen=group,
                        roi=key,
                        prediction_fraction=pred / 100,
                        accepted=int(accept),
                        risk_pp=err,
                        gain_pp=gain,
                        radius80_low_pp=radius,
                        requested=">".join(stream.requested),
                        cost_proxy=stream.cost,
                    )
                )
                masks_by_decision.append(pred_mask)

    write(out / "decisions.csv", rows)
    dump(out / "folds.json", folds)
    seal = digest((out / "decisions.csv").read_bytes())

    truth_masks = {r["roi"]: label(r["roi"]) for r in regs}
    truth = {k: float(m.mean()) for k, m in truth_masks.items()}
    iou_cache = {}
    for r, pmask in zip(rows, masks_by_decision):
        ref = truth[r["roi"]]
        err = 100 * abs(r["prediction_fraction"] - ref)
        if pmask is not None:
            ck = (r["roi"], id(pmask))
            if ck not in iou_cache:
                iou_cache[ck] = overlap(pmask, truth_masks[r["roi"]])
            iou = iou_cache[ck]
        else:
            iou = None
        r.update(
            reference_fraction=ref,
            error_pp=err,
            wrong=int(r["accepted"] and err > TOL),
            iou=iou,
        )
    write(out / "roi_results.csv", rows)

    def stats(rs):
        acc = [r for r in rs if r["accepted"]]
        wrong = sum(t["wrong"] for t in rs)
        ious = [r["iou"] for r in acc if r["iou"] is not None]
        return dict(
            mae_pp=mean([r["error_pp"] for r in acc]),
            iou=mean(ious),
            coverage=len(acc) / len(rs),
            wrong_all=wrong / len(rs),
            wrong_accepted=wrong / len(acc) if acc else None,
            cost_proxy=mean([r["cost_proxy"] for r in rs]),
        )

    metrics, byspec = {}, []
    for name in dict.fromkeys(r["policy"] for r in rows):
        sub = [r for r in rows if r["policy"] == name]
        fold_stats = [stats([t for t in sub if t["specimen"] == g]) for g in groups]
        for g, f in zip(groups, fold_stats):
            byspec.append(dict(policy=name, specimen=g, **f))
        metrics[name] = {k: mean([f[k] for f in fold_stats if f[k] is not None]) for k in fold_stats[0]}
        metrics[name].update(
            accepted=sum(r["accepted"] for r in sub),
            wrong=sum(r["wrong"] for r in sub),
            upgrades=sum(">" in r["requested"] for r in sub),
        )
    for m in metrics.values():
        m["saving_pct"] = 100 * (1 - m["cost_proxy"] / metrics["high_after_low"]["cost_proxy"])

    # Post-hoc oracle ceiling over recorded single & paired acquisitions (reference only, never in decisions.csv)
    oracle_rows = []
    for r in regs:
        k = r["roi"]
        ref = truth[k]
        choices = []
        for view_tag, arm_name in [("bse_low", "low_only"), ("bse_high", "high_after_low"), ("bse_low>bse_high", "qfusion_after_low"), ("bse_low>se_low", "se_after_low")]:
            cand = next(x for x in rows if x["policy"] == arm_name and x["roi"] == k)
            choices.append(cand)
        best = min(choices, key=lambda x: x["error_pp"])
        oracle_rows.append(dict(roi=k, specimen=r["specimen"], best_arm=best["policy"], error_pp=best["error_pp"], iou=best["iou"], cost_proxy=best["cost_proxy"]))
    oracle_summary = dict(
        mae_pp=mean([o["error_pp"] for o in oracle_rows]),
        iou=mean([o["iou"] for o in oracle_rows]),
        wrong=sum(o["error_pp"] > TOL for o in oracle_rows),
        cost_proxy=mean([o["cost_proxy"] for o in oracle_rows]),
        saving_pct=100 * (1 - mean([o["cost_proxy"] for o in oracle_rows]) / metrics["high_after_low"]["cost_proxy"]),
        per_roi=oracle_rows,
    )

    random = []
    for k in range(5):
        block = [metrics[f"random_{k}_{s}"] for s in range(20)]
        mae = [m["mae_pp"] for m in block]
        cost = metrics[f"gain_{k}"]["cost_proxy"]
        assert all(abs(a["cost_proxy"] - cost) < 1e-6 for a in block)
        random.append(dict(per_fold=k, mean=mean(mae), sd=float(np.std(mae)), minimum=min(mae), maximum=max(mae), cost=cost))

    write(out / "random_controls.csv", random)
    write(out / "by_specimen.csv", byspec)
    dump(out / "summary.json", dict(tolerance_pp=TOL, decision_sha256=seal, policies=metrics, random=random, oracle=oracle_summary))
    simple = [dict(policy=k, **m) for k, m in metrics.items() if not k.startswith("random")]
    write(out / "metrics.csv", simple)
    for m in simple:
        print(f"{m['policy']:20s} mae={m['mae_pp']:.4f} iou={m['iou'] if m['iou'] is not None else float('nan'):.4f} acc={m['accepted']} wrong={m['wrong']} upg={m['upgrades']} sav={m['saving_pct']:.1f}%")
    print(f"{'oracle_best_view':20s} mae={oracle_summary['mae_pp']:.4f} iou={oracle_summary['iou']:.4f} wrong={oracle_summary['wrong']} sav={oracle_summary['saving_pct']:.1f}%")
    for i in range(5):
        print(i, random[i]["mean"])
    print("Decision seal:", seal)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=D / "processed.zip")
    p.add_argument("--out", type=Path, default=D / "rerun")
    a = p.parse_args()
    evaluate(a.data, a.out)
