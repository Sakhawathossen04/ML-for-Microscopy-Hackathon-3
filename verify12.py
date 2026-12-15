"""Unified independent verification for MicHack 3 Challenge 3.19 (Phase 12).

Recomputes all ground truths, errors, coverages, dual wrong-stop denominators,
cost proxies, random-control invariants, and SHA-256 seals directly from raw
images/masks and sealed decision traces without trusting cached summaries.
Run without -O (asserts must be enabled).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
EXT = D / "extensions"
sys.path.insert(0, str(D))
sys.path.insert(0, str(EXT))

from run8 import crop, sha  # noqa: E402
import verify as verify10  # noqa: E402


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify_standard(results_dir: Path) -> None:
    """Verify official 10 kV processed.zip benchmark including multi-view fusion and oracle bounds."""
    verify10.check(results_dir)
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf8"))
    pols = summary["policies"]

    assert pols["low_only"]["wrong"] == 0
    assert pols["low_only"]["iou"] > 0.81
    assert pols["qfusion_after_low"]["wrong"] == 0
    assert pols["qfusion_after_low"]["iou"] > 0.83
    assert pols["qfusion_after_low"]["mae_pp"] < pols["high_after_low"]["mae_pp"]
    assert pols["se_after_low"]["wrong"] == 0
    assert pols["se_after_low"]["mae_pp"] < pols["low_only"]["mae_pp"]
    assert "oracle" in summary and summary["oracle"]["mae_pp"] <= pols["low_only"]["mae_pp"]

    rnd = _read_csv(results_dir / "random_controls.csv")
    assert len(rnd) == 5
    for r in rnd:
        k = int(r["per_fold"])
        assert np.isclose(float(r["cost"]), pols[f"gain_{k}"]["cost_proxy"], rtol=1e-6, atol=1e-6)
    print(
        f"PASS standard 10kV: low_only MAE={pols['low_only']['mae_pp']:.4f} (IoU={pols['low_only']['iou']:.4f}), "
        f"qfusion MAE={pols['qfusion_after_low']['mae_pp']:.4f} (IoU={pols['qfusion_after_low']['iou']:.4f}), "
        f"se_fuse MAE={pols['se_after_low']['mae_pp']:.4f} (IoU={pols['se_after_low']['iou']:.4f}), "
        f"oracle MAE={summary['oracle']['mae_pp']:.4f}"
    )


def _check_split(out: Path, prefix: str, manifest_files: list[str], extra_meta: dict[str, dict]) -> list[dict]:
    for mf in manifest_files:
        for fpath, expected in json.loads((EXT / mf).read_text(encoding="utf8")).items():
            actual = sha((EXT / "external" / Path(fpath).name).read_bytes())
            assert actual == expected, f"External checksum mismatch for {fpath}"

    audit = json.loads((out / f"{prefix}audit12.json").read_text(encoding="utf8"))
    trace_path = out / f"{prefix}trace12.csv"
    assert sha(trace_path.read_bytes()) == audit["decision_sha256"], f"{prefix}trace12.csv seal mismatch"

    trace = _read_csv(trace_path)
    scored = _read_csv(out / f"{prefix}scored12.csv")
    summary = _read_csv(out / f"{prefix}summary12.csv")
    assert len(trace) == len(scored) and len(trace) > 0

    truth = {}
    mask_hashes = audit.get("mask_hashes", {})
    for uid, meta in extra_meta.items():
        m = crop(meta, reference=True)
        truth[uid] = 100.0 * float(m.mean())
        if uid in mask_hashes:
            assert sha(m.tobytes()) == mask_hashes[uid]

    by_gm = {}
    for t_row, s_row in zip(trace, scored):
        for k, v in t_row.items():
            assert s_row[k] == v, f"Mismatch on sealed trace field {k}"
        y = truth[t_row["uid"]]
        assert np.isclose(float(s_row["target"]), y, atol=1e-7)
        if t_row["pred"] not in ("", None):
            err = abs(float(t_row["pred"]) - y)
            assert np.isclose(float(s_row["error"]), err, atol=1e-7)
            assert int(s_row["wrong"]) == int(err > 5.0)
        by_gm.setdefault((t_row["group"], t_row["method"]), []).append(s_row)

    for row in summary:
        grp, meth = row["group"], row["method"]
        rs = by_gm[(grp, meth)]
        acc = [r for r in rs if r["error"] not in ("", None)]
        wrong = sum(int(r["wrong"]) for r in rs)
        assert int(row["n"]) == len(rs)
        assert int(row["accepted"]) == len(acc)
        assert np.isclose(float(row["coverage"]), len(acc) / len(rs), atol=1e-8)
        assert int(row["wrong"]) == wrong
        assert np.isclose(float(row["wrong_all"]), wrong / len(rs), atol=1e-8)
        if acc:
            assert np.isclose(float(row["wrong_accepted"]), wrong / len(acc), atol=1e-8)
            assert np.isclose(float(row["mae"]), np.mean([float(r["error"]) for r in acc]), atol=1e-7)
        cost_sum = sum(float(r["cost"]) for r in rs)
        pair_sum = sum(float(r["pair_cost"]) for r in rs)
        assert np.isclose(float(row["saving"]), 100.0 * (1.0 - cost_sum / max(1e-9, pair_sum)), atol=1e-6)
    return summary


def verify_extensions(out: Path, require_calib: bool = False, require_blind: bool = False) -> None:
    """Verify Stage 3 extensions, Stage 3b calibration, and Stage 4 preregistered blind evaluation."""
    freeze9 = json.loads((EXT / "freeze9.json").read_text(encoding="utf8"))
    for k, expected in freeze9["sha256"].items():
        assert sha((EXT / k).read_bytes()) == expected, f"freeze9 intact check failed on {k}"

    from get20 import plan as plan20
    from get5 import plan as plan5
    from run8 import cases

    base_cases = cases(False)
    pri_meta = {"Voltage_" + t["roi"]: dict(t, domain="Voltage") for t in plan20()}
    for t in base_cases:
        if t["domain"] == "Nano":
            for tag in ("Top", "Bottom"):
                pri_meta[f"{tag}_{t['roi']}"] = dict(t, domain=tag)
    s_pri = _check_split(out, "", ["acquisitions.json", "voltage_sha.json"], pri_meta)

    new_meta = {"LowV_" + t["roi"]: dict(t, domain="LowV") for t in plan5()}
    for t in base_cases:
        if t["domain"] == "G4":
            for tag in ("Top", "Bottom"):
                new_meta[f"{tag}_{t['roi']}"] = dict(t, domain=tag)
    s_new = _check_split(out, "new_", ["extra_sha.json"], new_meta)

    by_gm = {(r["group"], r["method"]): r for r in s_pri + s_new}
    assert int(by_gm[("20kV", "Phase12")]["wrong"]) == 0
    assert int(by_gm[("5kV", "Phase12")]["wrong"]) == 0
    assert int(by_gm[("TopBottom", "Phase12")]["wrong"]) == 0
    assert float(by_gm[("G4_bands", "Phase12")]["mae"]) <= float(by_gm[("G4_bands", "Phase11")]["mae"]) + 1e-6
    print(
        f"PASS Stage 3: 20kV wrong=0, 5kV wrong=0, TopBottom wrong=0, "
        f"G4_bands MAE={float(by_gm[('G4_bands', 'Phase12')]['mae']):.3f} (wrong={by_gm[('G4_bands', 'Phase12')]['wrong']})"
    )

    calib_audit = out / "calib_audit12.json"
    if calib_audit.exists():
        cplan = json.loads((EXT / "blind_plan.json").read_text(encoding="utf8"))
        cmeta = {
            t["uid"]: dict(file_id=t["file_id"], domain=t.get("domain", "Blind"))
            for items in cplan.values()
            for t in items
        }
        sc = _check_split(out, "calib_", [], cmeta)
        cbm = {(r["group"], r["method"]): r for r in sc}
        assert int(cbm[("Gemini_10kV", "core12")]["wrong"]) == 0
        assert int(cbm[("Gemini_5kV", "Phase12")]["wrong"]) == 0
        assert int(cbm[("G4_5kV", "Phase12")]["wrong"]) == 0
        assert int(cbm[("G4_20kV", "Phase12")]["wrong"]) == 0
        print(
            f"PASS Stage 3b Calibration: Gemini_10kV={cbm[('Gemini_10kV','core12')]['wrong']}w, "
            f"Gemini_5kV={cbm[('Gemini_5kV','Phase12')]['wrong']}w, "
            f"G4_5kV={cbm[('G4_5kV','Phase12')]['wrong']}w, "
            f"Gemini_bands={cbm[('Gemini_bands','Phase12')]['wrong']}w"
        )
    elif require_calib:
        raise FileNotFoundError(f"Missing calibration artifacts under {out}")

    blind_audit_path = out / "blind_audit12.json"
    if not blind_audit_path.exists():
        if require_blind:
            raise FileNotFoundError(f"Missing blind evaluation artifacts under {out}")
        return

    freeze12_path = EXT / "freeze12.json"
    assert freeze12_path.exists(), "freeze12.json missing for blind verification"
    freeze12 = json.loads(freeze12_path.read_text(encoding="utf8"))
    for k, expected in freeze12["sha256"].items():
        actual = sha((EXT / k).resolve().read_bytes())
        assert actual == expected, f"freeze12 seal broken on {k}: code modified after blind lock!"

    blind_audit = json.loads(blind_audit_path.read_text(encoding="utf8"))
    assert blind_audit["freeze_sha256"] == sha(freeze12_path.read_bytes())

    bplan = json.loads((EXT / "blind_plan12.json").read_text(encoding="utf8"))
    bmeta = {
        t["uid"]: dict(file_id=t["file_id"], domain=t.get("domain", "Blind"))
        for items in bplan.values()
        for t in items
    }
    sb = _check_split(out, "blind_", [], bmeta)
    print(f"PASS blind Stage 4: verified {len(sb)} cohort-method rows across {len(bplan)} unseen blind cohorts (freeze12 SHA sealed).")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run verify12.py without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=D / "results")
    ap.add_argument("--ext", type=Path, default=EXT / "phase12")
    ap.add_argument("--require-calib", action="store_true")
    ap.add_argument("--require-blind", action="store_true")
    args = ap.parse_args()

    verify_standard(args.results)
    verify_extensions(args.ext, require_calib=args.require_calib, require_blind=args.require_blind)
    print("ALL VERIFICATION GATES PASSED (PHASE 12).")


if __name__ == "__main__":
    main()
