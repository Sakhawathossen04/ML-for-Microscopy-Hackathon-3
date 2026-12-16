# When Is One SEM Scan Enough?
## Microscopy Hackathon 3 · Challenge 3.19 · Team **Cou_BlackForest**

**Research question.** When does acquiring an auxiliary SEM detector view (`SE`), higher dwell scan (`bse_high`), or shared `10 kV` centre anchor justify its acquisition cost for measuring 2D eutectic-carbide area fraction in high-chromium cast iron across different microscopes and accelerating voltages?

Our system (**Team Cou_BlackForest**) combines unsupervised pixel-level carbide segmentation (`0.815 IoU` on low BSE), quality-aware multi-dwell fusion (`qfusion`, `0.831 IoU`), polarity-calibrated secondary-electron boundary refinement (`SE Fuse`), physics-grounded cross-microscope contrast & relief stabilization, calibrated `REVIEW` abstention, and SHA-256 preregistered zero-shot blind validation across four distinct SEM instruments (`Helios NanoLab`, `Helios G4 PFIB CXe`, `Zeiss Gemini`, `VEGA3 XMH`).

---

### Live Links & Submission Deliverables

| Resource | Direct Link / File |
| :--- | :--- |
| **Live Interactive Web Prototype (Vercel)** | https://microscopy.vercel.app/ |
| **YouTube Video Pitch** | https://www.youtube.com/watch?v=-x18WGGACUM |
| **Executive Technical Brief (2-Page PDF)** | [`Summary.pdf`](Summary.pdf) · Live: https://microscopy.vercel.app/Summary.pdf |
| **GitHub Repository (Open Source)** | https://github.com/Sakhawathossen04/ML-for-Microscopy-Hackathon-3 |
| **Offline Demo Video & Captions** | [`Project.mp4`](Project.mp4) (`captions.srt`, `narration.txt`) · Live: https://microscopy.vercel.app/Project.mp4 |
| **Bangla Summary & Web Brief** | [`বাংলা.txt`](বাংলা.txt) & [`extensions/report_bn.html`](extensions/report_bn.html) · Live: https://microscopy.vercel.app/extensions/report_bn.html |
| **Interactive Notebook & Execution Map** | [`START.ipynb`](START.ipynb) & [`HANDOFF.md`](HANDOFF.md) |

> **Offline Judge Quick Start:** Extract `319_Phase12_Submission.zip` (or clone this repo) and open [`index.html`](index.html) directly in any modern browser — 100% offline, zero server required. Explore all 17 cohorts, inspect `TP/FP/FN` segmentation overlays, view the interactive Error–Cost–Coverage frontier, and export per-ROI CSV decision logs.

---

### Reproduce & Verify Offline

Tested on Windows with Python 3.12 (CPU only, zero GPUs or network calls needed for bundled benchmarks):

```powershell
python -m pip install -r requirements.txt
python run.py --out rerun
python verify.py rerun
python verify12.py --require-calib --require-blind
python -m pytest tests/test_phase12.py -v
python export.py
python report.py
```

- Run `python baseline.py` to generate official MicHack3 starter Otsu (`15.668 pp`) and Fitted (`20.059 pp`) controls in `starter_results/`.
- Full Zenodo reproduction (`5 kV`, `20 kV`, strips, calibration, & SHA-locked blind suite via `extensions/freeze12.json`):
  ```powershell
  python extensions/acquire9.py
  python extensions/repair9.py
  python extensions/acquire11_blind.py --fetch
  python extensions/acquire12_blind.py --fetch
  python extensions/run12_ext.py --extra --calib --blind
  python verify12.py --require-calib --require-blind
  ```

---

### Physics Stabilization Architecture

1. **Network Local Consensus (`extensions/core12.py`)**: On dispersed dense `1024×1024` overview networks with wide threshold ambiguity (`d >= 0.11`, `s >= 2.8`, `a >= 8.0`, `loc < g < em`), smoothly re-anchors away from detector-drifted global Otsu toward multi-radius local closing consensus without altering low-ambiguity Nital scans.
2. **Lower Tail Anchor (`extensions/core12.py`)**: On smooth high-ambiguity Detail crops (`d <= 0.105`, `s <= 2.0`, `a > 10.5`, `flat < 0.25`) where global Otsu drifts into textured gray matrix tails, re-anchors toward the noise-resistant lower percentile threshold.
3. **Low-kV `/50` & Strip `/72` Relief Gate (`extensions/policy12.py`)**: Detects shallow 5 kV relief artifacts via dimensionless `(local_gap × spread) / 50` on full frames and `/ 72` on paired vertical strips.
4. **Support/Tone Etched-Matrix Filter (`extensions/policy12.py`)**: Rejects dark textured zero-carbide strip illusions whenever coherent depth and structural support fall below threshold (`deep/tone < 0.55` and `(smooth/tone < 0.35 or support/tone < 0.35)`).

---

### Verified Benchmark & Cross-Microscope Summary

#### 1. Standard Benchmark (`10 kV` Helios NanoLab, `N=12` ROIs, 3 specimen-disjoint folds)
| Policy / Method | Accepted MAE (pp) | Mask IoU | Wrong (`>5 pp`) | Upgrades | Dwell Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Starter Baseline (`Otsu` low / `Fitted` low) | `15.668` / `20.059` | `0.480` / `0.446` | — | — | — |
| `train_mean` | `14.259` | — | `12 / 12` | `0` | `96.2%` |
| Unstabilized Multiscale (`previous_multiscale`) | `1.622` | `0.811` | `0 / 12` | `0` | `96.2%` |
| **`low_only` (`Cou_BlackForest Core`)** | **`1.227`** | **`0.815`** | **`0 / 12`** | `0` | **`96.2%`** |
| `high_after_low` (naive raw `bse_high`) | `2.002` | `0.828` | `1 / 12` | `12` | `0.0%` |
| **`qfusion_after_low` (`bse_low + bse_high`)** | **`1.360`** | **`0.831`** | **`0 / 12`** | `12` | `0.0%` |
| **`se_after_low` (`bse_low + se_low`)** | **`1.177`** | **`0.813`** | **`0 / 12`** | `12` | **`92.3%`** |
| `gain_2` (6 upgrades vs Random `1.695 ± 0.145 pp`) | `1.311` | `0.820` | `0 / 12` | `6` | `48.1%` |
| `oracle_best_view` (post-hoc ceiling) | `0.755` | `0.830` | `0 / 12` | — | `47.4%` |

#### 2. Voltage-Shift, Narrow-Strip & Cross-Microscope Calibration
| Cohort (`N`) | Initial BSE | Prior Gate | Cou_BlackForest MAE (Wrong) | IoU | Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `20kV` centres (`12`) | `9.296` (`4/12`) | `1.479` (`0/12`) | **`1.377` (`0/12`)** [`+Rev 1.341`] | — | `94.5%` |
| `TopBottom` strips (`24`) | `16.728` (`12/24`) | `1.349` (`0/24`) | **`1.349` (`0/24`)** | — | `91.7%` |
| **`5kV` relief (`12`)** | `15.968` (`9/12`) | `3.881` (`2/12`) | **`1.424` (`0/12`)** | — | `92.8%` |
| **`G4_bands` strips (`24`)** | `19.096` (`11/24`) | `5.020` (`5/24`) | **`1.959` (`2/24`) / `+Rev 1.543` (`1/22`)** | — | `88.3%` |
| **`Gemini_10kV` (`12`)** | `3.528` (`2/12`) | `qfusion11: 2.565` (`1/12`) | **`2.553` (`0/12`) / `qfusion 2.022` (`0/12`)** | `0.814` / **`0.844`** | `88.6%` / `0%` |
| **`Gemini_5kV` (`11`)** | `20.806` (`10/11`) | `4.666` (`2/11`) | **`2.674` (`0/11`) / `+Rev 2.460` (`0/9`)** | **`0.820`** | `78.9%` |
| **`Gemini_bands` (`24`)** | `16.754` (`13/24`) | `3.293` (`3/24`) | **`2.122` (`1/24`)** (beats `Always`) | — | `71.8%` |
| **`VEGA_10kV` (`11`)** | `3.777` (`3/11`) | — | **`2.830` (`1/11`)** | **`0.786`** | `96.9%` |
| `VEGA_bands` (`22`) | `14.875` (`12/22`) | `3.856` (`5/22`) | **`2.658` (`4/22`)** | — | `92.4%` |
| **`G4_5kV` (`10`)** | `9.645` (`7/10`) | `3.986` (`2/10`) | **`1.982` (`0/10`)** | **`0.825`** | `91.4%` |
| **`G4_20kV` (`11`)** | `6.324` (`2/11`) | `1.455` (`0/11`) | **`1.330` (`0/11`)** | **`0.832`** | `92.6%` |

#### 3. Preregistered Zero-Shot Blind Evaluation (`extensions/freeze12.json`, 55 untouched Zenodo PNGs)
All 17 modules and manifests were SHA-256 locked (`b191d059...`) prior to downloading a single image from unseen microscope×voltage and SE cohorts:

| Blind Cohort (`N`) | Prior Gate MAE (Wrong) | Cou_BlackForest MAE (Wrong) | IoU | Saved | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Gemini_20kV` (`12`)** | `2.708` (`1/12`) | **`1.797` (`0/12`)** / **`+Rev 1.429` (`0/10`)** | **`0.819`** | `84.8%` | Beats `Always` (`2.553 pp`) at 84.8% saving |
| **`VEGA_5kV` (`10`)** | `5.263` (`3/10`) | **`2.866` (`1/10`)** (`Initial: 19.144, 10/10`) | **`0.779`** | **`93.8%`** | Catches 10/10 5 kV failures |
| **`VEGA_20kV` (`10`)** | `3.243` (`2/10`) | **`2.276` (`1/10`)** (`Always: 2.724`) | **`0.793`** | **`96.0%`** | Beats `Always` at 96.0% saving |
| `Gemini_SE` (`12`) | `3.528` (`2/12`) / `se11: 3.660` (`3/12`) | **`Core: 2.553` (`0/12`)** / `SE: 2.685` (`1/12`) | `0.814` | `50.0%` / `0%` | Single-view Core already reaches `0/12` |
| **`VEGA_SE` (`11`)** | `3.777` (`3/11`) / `se11: 3.572` (`3/11`) | `Core: 2.830` (`1/11`) / **`SE: 2.631` (`1/11`)** | **`0.787`** | `0%` | SE boundary fusion reduces MAE by 0.20 pp |

### Limits & Provenance

- All regions originate from three steel heat-treatment specimens (`AsCast`, `Q980_0h_WC`, `Q980_9h_AC`); blind tests hold out unseen microscopes, voltages, and SE detectors rather than unseen steel compositions.
- Residual single-view drift on `VEGA AsCast_Detail_Vilella` (`y = 45.81%`, `55.47%` predicted where all threshold experts shift simultaneously) is kept unadjusted under `extensions/freeze12.json` to preserve full zero-shot integrity.
- **Team**: **Cou_BlackForest** (`MicHack 3 · Challenge 3.19`). **Data citation**: B.-I. Bachmann, M. Stiefel, M. Müller & F. T. Mücklich, *HCCI Zenodo v1*, [doi.org/10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0. Starter benchmark: `github.com/DL4EM/michack3-reliable-sem`.
