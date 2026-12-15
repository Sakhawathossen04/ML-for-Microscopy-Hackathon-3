"""Preregistered acquisition manifest builder, pre-freeze verifier, and downloader for Phase 12 blind cohorts.

Important scientific protocol:
1. `build_blind_plan()` inspects ONLY Zenodo Excel/ZIP index metadata (`Metadata_All_Samples.xlsx` and
   `fetch_archive.members()`), never any pixel content of blind cohorts.
2. Before locking `freeze12.json`, all target Phase 12 blind files (`Gemini_20kV`, `VEGA_5kV`,
   `VEGA_20kV`, and `Gemini_SE` low-dwell SE images) must be verified completely absent on disk.
3. Missing blind PNGs/masks are fetched into `extensions/external/` ONLY after `freeze12.json`
   is generated and SHA-256 verified (`verify_freeze()`).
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
    """Enumerate completely untouched Zenodo blind cohorts from Excel + ZIP catalog only."""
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

    # Completely unseen Phase 12 blind validation cohorts (zero pixels touched in Phases 1-12):
    # - Gemini_20kV: Zeiss Gemini 20 kV -> 10 kV anchor (12 ROIs)
    # - VEGA_5kV  : VEGA3 XMH 5 kV -> 10 kV anchor (10 ROIs)
    # - VEGA_20kV : VEGA3 XMH 20 kV -> 10 kV anchor (10 ROIs)
    # - Gemini_SE : Zeiss Gemini 10 kV SE detector complementarity (12 unseen SE low-dwell scans)
    # - VEGA_SE   : VEGA3 XMH 10 kV SE detector complementarity (11 unseen SE low-dwell scans)
    cohorts: dict[str, list[dict]] = {}
    targets = [
        ("Gemini_20kV", "Zeiss Gemini", 20000, "BSE", False, False),
        ("VEGA_5kV", "VEGA3 XMH", 5000, "BSE", False, False),
        ("VEGA_20kV", "VEGA3 XMH", 20000, "BSE", False, False),
        ("Gemini_SE", "Zeiss Gemini", 10000, "BSE", True, True),
        ("VEGA_SE", "VEGA3 XMH", 10000, "BSE", True, True),
    ]
    for name, sem, volt, det, is_nom, include_se in targets:
        items = []
        for roi in sorted(spec_by_roi):
            lo = find_row(sem, volt, det, "low", roi)
            hi = find_row(sem, volt, det, "high", roi)
            se_lo = find_row(sem, volt, "SE", "low", roi) if include_se else None
            nom = lo if is_nom else find_row(sem, 10000, det, "low", roi)
            if lo is None or nom is None:
                continue
            if include_se and se_lo is None:
                continue
            items.append(
                {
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
                    "high_file_id": None,
                    "se_file_id": int(se_lo["File Name"]) if se_lo is not None else None,
                    "se_dwell": float(se_lo["Dwell Time"]) if se_lo is not None else None,
                    "nom_file_id": int(nom["File Name"]),
                    "nom_low": float(nom["Dwell Time"]),
                }
            )
        cohorts[name] = items
    return cohorts


def _blind_target_ids(cohorts: dict[str, list[dict]]) -> set[int]:
    """Return file IDs that represent genuinely unseen blind acquisitions (excluding 10 kV anchors)."""
    ids: set[int] = set()
    for name, items in cohorts.items():
        for t in items:
            if name.endswith("_SE"):
                if t.get("se_file_id"):
                    ids.add(int(t["se_file_id"]))
            else:
                ids.add(int(t["file_id"]))
    return ids


def verify_freeze() -> dict:
    """Assert that freeze12.json exists and every frozen Phase 12 module matches its SHA-256."""
    fp = B / "freeze12.json"
    if not fp.exists():
        raise RuntimeError("Refusing blind image fetch before freeze12.json preregistration lock exists!")
    freeze = json.loads(fp.read_text(encoding="utf8"))
    for fname, expected in freeze["sha256"].items():
        actual = hashlib.sha256((B / fname).resolve().read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Freeze12 seal mismatch on {fname}: expected {expected[:12]}, got {actual[:12]}")
    return freeze


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="Download missing blind PNGs/masks after verifying freeze12.json")
    ap.add_argument("--check-untouched", action="store_true", help="Verify zero blind target PNGs exist on disk yet")
    args = ap.parse_args()

    cohorts = build_blind_plan()
    (B / "blind_plan12.json").write_text(json.dumps(cohorts, indent=2), encoding="utf8")
    for k, v in cohorts.items():
        print(f"  {k:15s}: {len(v)} items")

    blind_only_ids = _blind_target_ids(cohorts)
    already = [fid for fid in sorted(blind_only_ids) if (B / "external" / f"{fid}.png").exists()]
    print(f"  Untouched check: {len(blind_only_ids) - len(already)}/{len(blind_only_ids)} blind target PNGs absent on disk.")
    if args.check_untouched and already:
        raise RuntimeError(f"Blind targets already on disk before freeze: {already}")

    if not args.fetch:
        print("Metadata plan written to extensions/blind_plan12.json (no images fetched).")
        return

    verify_freeze()
    needed_ids = set(blind_only_ids)
    for items in cohorts.values():
        for t in items:
            needed_ids.add(int(t["file_id"]))
            needed_ids.add(int(t["nom_file_id"]))

    targets = [f"Masks/{fid}_Mask.png" for fid in sorted(needed_ids)] + [f"Images/{fid}.png" for fid in sorted(needed_ids)]
    print(f"Fetching/verifying {len(targets)} blind Zenodo artifacts across {len(needed_ids)} IDs...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        done = list(pool.map(fetch, targets))
    print(f"Ready: {len(done)} blind files cached under {B / 'external'}.", flush=True)


if __name__ == "__main__":
    main()
