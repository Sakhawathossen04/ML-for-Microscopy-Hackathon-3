"""Preregistered acquisition manifest builder and downloader for Stage 4 blind cohorts.

Important scientific protocol:
1. `build_plan()` inspects ONLY metadata (`Metadata_All_Samples.xlsx`, `central.json`, `plan.json`),
   never any pixel content of blind cohorts.
2. Blind cohort PNGs/masks are fetched into `extensions/external/` ONLY after `freeze11.json`
   is generated and SHA-256 locked (`verify_freeze()` check passes).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

import openpyxl

from fetch_archive import B, fetch, members


def _roi_map() -> dict[str, str]:
    plan = json.loads((B / "plan.json").read_text(encoding="utf8"))["plan"]
    return {r["roi"]: r["specimen"] for r in plan}


def build_blind_plan() -> dict[str, list[dict]]:
    """Enumerate all completely unseen blind instrument/voltage cohorts from Excel + ZIP index."""
    spec_by_roi = _roi_map()
    cat = members()
    has_img = {k.split("/")[-1][:-4] for k in cat if k.startswith("Images/") and k.endswith(".png")}
    has_msk = {k.split("/")[-1][:-9] for k in cat if k.startswith("Masks/") and k.endswith("_Mask.png")}

    wb = openpyxl.load_workbook(B / "external" / "Metadata_All_Samples.xlsx", read_only=True, data_only=True)
    it = iter(wb.active.values)
    head = next(it)
    rows = [dict(zip(head, t)) for t in it if t[0]]

    def find_row(sem: str, voltage: int, detector: str, dwell: str, roi: str) -> dict | None:
        for r in rows:
            if (
                r["SEM"] == sem
                and int(r["Voltage"]) == voltage
                and r["Detector"] == detector
                and r["Dwell Time cat"] == dwell
                and f"{r['Sample']}_{r['Kind']}_{r['Etching']}" == roi
            ):
                fid = str(int(r["File Name"]))
                if fid in has_img and fid in has_msk:
                    return r
        return None

    # Full-cohort preregistered unseen validation suite across 3 microscopes & 3 voltages:
    # - Zeiss Gemini: 10 kV (low + high qfusion + 24 strips) and 5 kV -> 10 kV shift
    # - VEGA3 XMH: 10 kV (low + 22 strips)
    # - Helios G4 PFIB CXe: 5 kV -> 10 kV and 20 kV -> 10 kV shifts
    cohorts: dict[str, list[dict]] = {}
    targets = [
        ("Gemini_10kV", "Zeiss Gemini", 10000, "BSE", True, True, False),
        ("Gemini_5kV", "Zeiss Gemini", 5000, "BSE", False, False, False),
        ("VEGA_10kV", "VEGA3 XMH", 10000, "BSE", True, False, False),
        ("G4_5kV", "Helios G4 PFIB CXe", 5000, "BSE", False, False, False),
        ("G4_20kV", "Helios G4 PFIB CXe", 20000, "BSE", False, False, False),
    ]
    for name, sem, volt, det, is_nom, include_high, include_se in targets:
        items = []
        for roi in sorted(spec_by_roi):
            lo = find_row(sem, volt, det, "low", roi)
            hi = find_row(sem, volt, det, "high", roi)
            se_lo = find_row(sem, volt, "SE", "low", roi) if include_se else None
            nom = lo if is_nom else find_row(sem, 10000, det, "low", roi)
            if lo is None or nom is None:
                continue
            rec = {
                "cohort": name,
                "uid": f"{name}_{roi}",
                "sem": sem,
                "voltage": volt,
                "detector": det,
                "roi": roi,
                "specimen": spec_by_roi[roi],
                "file_id": int(lo["File Name"]),
                "low": float(lo["Dwell Time"]),
                "high": float(hi["Dwell Time"]) if hi is not None else float(lo["Dwell Time"]) * 4.0,
                "high_file_id": int(hi["File Name"]) if (include_high and hi is not None) else None,
                "se_file_id": int(se_lo["File Name"]) if se_lo is not None else None,
                "se_dwell": float(se_lo["Dwell Time"]) if se_lo is not None else None,
                "nom_file_id": int(nom["File Name"]),
                "nom_low": float(nom["Dwell Time"]),
            }
            items.append(rec)
        cohorts[name] = items

    for src_name, band_name, tag_prefix in [
        ("Gemini_10kV", "Gemini_bands", "Gemini"),
        ("VEGA_10kV", "VEGA_bands", "VEGA"),
    ]:
        bands = []
        for rec in cohorts[src_name]:
            for tag in ("Top", "Bottom"):
                bands.append({
                    "cohort": band_name,
                    "uid": f"{tag_prefix}_{tag}_{rec['roi']}",
                    "sem": rec["sem"],
                    "voltage": rec["voltage"],
                    "detector": "BSE",
                    "domain": tag,
                    "roi": rec["roi"],
                    "specimen": rec["specimen"],
                    "file_id": rec["file_id"],
                    "low": rec["low"],
                    "high": rec["high"],
                    "nom_file_id": rec["file_id"],
                    "nom_low": rec["low"],
                })
        cohorts[band_name] = bands
    return cohorts


def verify_freeze() -> dict:
    """Assert that freeze11.json exists and all frozen Phase 11 modules match its SHA-256."""
    fp = B / "freeze11.json"
    if not fp.exists():
        raise RuntimeError("Refusing blind image fetch before freeze11.json preregistration lock exists!")
    freeze = json.loads(fp.read_text(encoding="utf8"))
    for fname, expected in freeze["sha256"].items():
        actual = hashlib.sha256((B / fname).resolve().read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Freeze seal mismatch on {fname}: expected {expected[:12]}, got {actual[:12]}")
    return freeze


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="Download missing blind PNGs/masks after verifying freeze11.json")
    args = ap.parse_args()

    cohorts = build_blind_plan()
    (B / "blind_plan.json").write_text(json.dumps(cohorts, indent=2), encoding="utf8")
    for k, v in cohorts.items():
        print(f"  {k:15s}: {len(v)} items")

    if not args.fetch:
        print("Metadata plan written to extensions/blind_plan.json (no images fetched).")
        return

    verify_freeze()
    needed_ids = set()
    for name, items in cohorts.items():
        for t in items:
            needed_ids.add(int(t["file_id"]))
            needed_ids.add(int(t["nom_file_id"]))
            if name.endswith("_10kV"):
                if t.get("high_file_id"):
                    needed_ids.add(int(t["high_file_id"]))
                if t.get("se_file_id"):
                    needed_ids.add(int(t["se_file_id"]))

    # Fetch small masks first, then images
    masks = [f"Masks/{fid}_Mask.png" for fid in sorted(needed_ids)]
    imgs = [f"Images/{fid}.png" for fid in sorted(needed_ids)]
    targets = masks + imgs
    print(f"Fetching/verifying {len(targets)} blind Zenodo artifacts across {len(needed_ids)} IDs...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        done = list(pool.map(fetch, targets))
    print(f"Ready: {len(done)} blind files cached under {B / 'external'}.", flush=True)


if __name__ == "__main__":
    main()
