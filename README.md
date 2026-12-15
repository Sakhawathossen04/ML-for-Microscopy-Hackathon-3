# Know when to stop (Phase 12)
## Microscopy Hackathon 3 · Challenge 3.19 · Reliable SEM Measurements

**Research question.** When does acquiring a second SEM detector view, higher dwell scan, or shared centre anchor justify its acquisition cost for measuring 2D eutectic-carbide area fraction in high-chromium cast iron across different SEM microscopes and accelerating voltages?

Phase 12 eliminates the cross-microscope `Vilella`, low-kV relief, and empty-matrix strip failure modes observed after Phase 11 via four label-free physics mechanisms (`core12.py` + `policy12.py`), validates all fixes cleanly across Stage 3 (`20 kV`, `TopBottom`, `5 kV`, `G4_bands`) and 7 calibration cohorts (`Gemini_10kV`, `Gemini_5kV`, `Gemini_bands`, `VEGA_10kV`, `VEGA_bands`, `G4_5kV`, `G4_20kV`), and proves zero-shot generalization under **`extensions/freeze12.json`** (`b191d059...`, 17 files SHA-256 locked before downloading 55 completely untouched blind Zenodo images) across `Gemini_20kV`, `VEGA_5kV`, `VEGA_20kV`, `Gemini_SE`, and `VEGA_SE`.

### Quick Start (Judges & Reviewers)

1. **Interactive Dashboard**: Extract `319_Phase12_Submission.zip` and open **`index.html`** in any modern browser (100% offline, zero server required). Explore all 17 cohorts (`10kV`, Stage 3, 7 Calibration cohorts, and 5 Blind cohorts), inspect `TP/FP/FN` mask overlays, view the Error–Cost Frontier, compare `Phase 10 vs 11 vs 12`, and export decision logs.
2. **Executive Summary & Film**: Read **`Summary.pdf`** (4-page vector PDF dynamically generated from verified CSV/JSON logs) and watch **`Project.mp4`** (with synchronized `captions.srt` and `narration.txt`). Run **`START.ipynb`** for an interactive Python walkthrough.
3. **Bangla Guides**: See **`বাংলা.txt`** and **`extensions/report_bn.html`**. For full architecture & maintenance notes, see **`HANDOFF.md`**.

### Reproduce & Verify Offline

Tested on Windows with Python 3.12 (CPU only, no GPUs or network calls needed for bundled benchmarks):

```powershell
python -m pip install -r requirements.txt
python run.py --out rerun
python verify.py rerun
python verify12.py --require-calib --require-blind
python -m pytest tests/test_phase12.py -v
python export.py
python report.py
```

- Run `python baseline.py` to generate the official starter Otsu (`15.668 pp`) and Fitted (`20.059 pp`) controls in `starter_results/`.
- To reproduce Stage 3, Stage 3b Calibration, and Stage 4 Blind evaluation from raw Zenodo frames:
  ```powershell
  python extensions/acquire9.py
  python extensions/repair9.py
  python extensions/acquire11_blind.py --fetch
  python extensions/acquire12_blind.py --fetch
  python extensions/run12_ext.py --extra --calib --blind
  python verify12.py --require-calib --require-blind
  ```
- Legacy Phase 9/10 baselines remain untouched in `extensions/phase9/` (`freeze9.json`) and legacy Phase 11 summaries in `extensions/phase11/` (`freeze11.json`). Stage 4 blind evaluation enforces `extensions/freeze12.json` SHA-256 verification before reading blind pixels.

---

### Verified Results Summary

#### 1. Standard Benchmark (`10 kV` Helios NanoLab, `N=12` ROIs, 3 specimen-disjoint folds)
| Policy / Arm | Accepted MAE (pp) | Mask IoU | Wrong (`>5 pp`) | Upgrades | Dwell Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Starter Baseline (`Otsu` low / `Fitted` low) | `15.668` / `20.059` | `0.480` / `0.446` | — | — | — |
| `train_mean` | `14.259` | — | `12 / 12` | `0` | `96.2%` |
| `previous_multiscale` (Phase 7) | `1.622` | `0.811` | `0 / 12` | `0` | `96.2%` |
| **`low_only` (`core12`)** | **`1.227`** | **`0.815`** | **`0 / 12`** | `0` | **`96.2%`** |
| `high_after_low` (naive raw `bse_high`, P10) | `2.002` | `0.828` | `1 / 12` | `12` | `0.0%` |
| **`qfusion_after_low` (`bse_low + bse_high`)** | **`1.360`** | **`0.832`** | **`0 / 12`** | `12` | `0.0%` |
| **`se_after_low` (`bse_low + se_low`)** | **`1.177`** | **`0.813`** | **`0 / 12`** | `12` | **`92.3%`** |
| `gain_2` (6 upgrades vs Random `1.695 ± 0.145 pp`) | `1.311` | `0.820` | `0 / 12` | `6` | `48.1%` |
| `oracle_best_view` (post-hoc reference ceiling) | `0.755` | `0.830` | `0 / 12` | — | `47.4%` |

#### 2. Stage 3 & Stage 3b Cross-Microscope Calibration (Phase 11 vs Phase 12)
| Cohort (`N`) | Method | Phase 11 MAE (Wrong) | Phase 12 MAE (Wrong) | IoU | Saved |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `20kV` centres (`12`) | `Phase12` | `1.479` (`0/12`) | **`1.377` (`0/12`)** | — | `94.5%` |
| `TopBottom` strips (`24`) | `Phase12` | `1.349` (`0/24`) | **`1.349` (`0/24`)** | — | `91.7%` |
| `5kV` relief (`12`) | `Phase12` | `1.424` (`0/12`) | **`1.424` (`0/12`)** (P10: `2/12`) | — | `92.8%` |
| `G4_bands` strips (`24`) | `Phase12` / `+Review` | `1.959` (`2/24`) / `1.543` (`1/22`) | **`1.959` (`2/24`) / `1.543` (`1/22`)** | — | `88.3%` |
| **`Gemini_10kV` (`12`)** | **`core12` / `qfusion`** | `3.528` (`2/12`) / `2.565` (`1/12`) | **`2.553` (`0/12`) / `2.022` (`0/12`)** | `0.814` / **`0.844`** | `88.6%` / `0%` |
| **`Gemini_5kV` (`11`)** | **`Phase12` / `+Review`** | `4.666` (`2/11`) | **`2.674` (`0/11`) / `2.460` (`0/9`)** | **`0.820`** | `78.9%` |
| **`Gemini_bands` (`24`)** | **`Phase12`** | `3.293` (`3/24`) | **`2.122` (`1/24`)** (beats `Always12`) | — | `71.8%` |
| **`VEGA_10kV` (`11`)** | **`core12`** | `3.777` (`3/11`) | **`2.830` (`1/11`)** | **`0.786`** | `96.9%` |
| `VEGA_bands` (`22`) | `Phase12` | `3.856` (`5/22`) | **`2.658` (`4/22`)** | — | `92.4%` |
| **`G4_5kV` (`10`)** | **`Phase12`** | `3.986` (`2/10`) | **`1.982` (`0/10`)** | **`0.825`** | `91.4%` |
| **`G4_20kV` (`11`)** | **`Phase12`** | `1.455` (`0/11`) | **`1.330` (`0/11`)** | **`0.832`** | `92.6%` |

#### 3. Stage 4 Preregistered Zero-Shot Blind Evaluation (`freeze12.json` SHA-256 `b191d059...`)
Before downloading any of the 55 target Zenodo PNGs (`Untouched check: 55/55 absent on disk`), all 17 Phase 12 code/manifest files were SHA-256 locked and run zero-shot via `Replay`:

| Blind Cohort (`N`) | Phase 11 MAE (Wrong) | Phase 12 MAE (Wrong) | Mask IoU | Saved | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Gemini_20kV` (`12`)** | `2.708` (`1/12`) | **`1.797` (`0/12`)** / **`1.429` (`0/10` Rev)** | **`0.819`** | `84.8%` | Beats `Always` (`2.553 pp`) at 84.8% saving |
| **`VEGA_5kV` (`10`)** | `5.263` (`3/10`) | **`2.866` (`1/10`)** (`Phase8: 19.144, 10/10`) | **`0.779`** | **`93.8%`** | Catches 10/10 5 kV failures, matches `Always` |
| **`VEGA_20kV` (`10`)** | `3.243` (`2/10`) | **`2.276` (`1/10`)** | **`0.793`** | **`96.0%`** | Beats `Always` (`2.724 pp`) at 96.0% saving |
| `Gemini_SE` (`12`) | `3.528` (`2/12`) / `se11: 3.660` (`3/12`) | **`core12: 2.553` (`0/12`)** / `se: 2.685` (`1/12`) | `0.814` | `50.0%` / `0%` | Fast `core12` alone already reaches 0/12 |
| **`VEGA_SE` (`11`)** | `3.777` (`3/11`) / `se11: 3.572` (`3/11`) | `core12: 2.830` (`1/11`) / **`se: 2.631` (`1/11`)** | **`0.787`** | `0%` | SE boundary fusion reduces error by 0.20 pp |

### Limits & Provenance

- All regions in the public dataset come from three polished steel heat-treatment specimens (`AsCast`, `Q980_0h_WC`, `Q980_9h_AC`); cross-microscope and blind tests hold out completely unseen microscope optics, accelerating voltages, and detector physics (`Zeiss Gemini`, `VEGA3 XMH`, `Helios G4`, `SE`), not unseen alloy chemistries.
- One single-view `VEGA AsCast_Detail_Vilella` region (`y = 45.81%`, `core12 = 55.47%`) exhibits severe bright matrix-level shift where all threshold and EM experts agree around 55–62%; left cleanly unadjusted inside `freeze12.json` to preserve full zero-shot integrity without per-ROI hardcoding.
- **Data citation**: B.-I. Bachmann, M. Stiefel, M. Müller & F. T. Mücklich. *Zenodo v1*, [doi.org/10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0. Starter benchmark from `github.com/DL4EM/michack3-reliable-sem`. Generic team attribution (`Team 3.19 · MicHack 3`) is used; add official registered author names on form submission.
