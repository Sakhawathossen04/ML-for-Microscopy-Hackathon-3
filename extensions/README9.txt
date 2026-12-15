MicHack3 | Problem 3.19 | Phase 9
Open report_bn.html to see the Bengali report or 10_phase9.ipynb for the notebook.
Prerequisites: Python 3.12 and the bundled requirements. Run from the extracted
package. Preserve original line endings because the policy hashes are pinned.

python -m pip install -r requirements.txt
python acquire9.py
python repair9.py
python run9.py --extra --out rerun
python verify9.py rerun
python random9.py rerun
python fig9.py rerun

Raw inputs are excluded. The first two downloaders fetch the required 10 and 20 kV,
then 5 kV views and masks by byte ranges from the public 4.3 GB ZIP. Downloads
are cached in external/. Rerun a failed network transfer. For only the primary
cohorts, skip repair9.py, omit --extra, and choose a fresh output directory.
If you already have the Phase 8 external folder, copy its contents into external/
before using these commands. The public image data are CC BY 4.0. No live SEM
is needed. SHA-256 checks are applied to all pinned members and core source files.

Key files
phase9/primary.csv           36 primary decisions and signed-off scores
phase9/summary.csv           per-policy comparisons and threshold sweep
phase9/trace.csv             label-free actions for all comparisons
phase9/scored.csv            scores after actions are sealed
phase9/on_demand.csv         ordered acquisitions and charges, per ROI
phase9/verification.json     pixel replay and independent scoring check
phase9/random.csv            5,000 matched-cost shuffles per cohort
phase9/new_*                 additional 5 kV and G4 strip tests
study/ and results/          required Phase 8 input tables, not Phase 9 outputs
features9.py                 context and image evidence
policy9.py                   STOP, RESCAN_STOP and REVIEW decisions
run9.py                      benchmark runner with metered access to recorded views
verify9.py                   on-demand replay from pixels and independent labels/costs

Operating assumptions
The 20 kV and TopBottom development groups were inspected during design.
These 36 cases were used to engineer the gate and are not independent validation.
The same thresholds were frozen before scoring 5 kV and G4 bands. Those views
share the same physical specimens and geometry. The G4 centre came from earlier
development. The thresholds are heuristic risk indices, not probabilities.
Two comparison models use specimen-blocked supervised fitting. The main policy
uses only image evidence and acquisition type. For the offline evaluation all
counterfactuals are cached. The separate on-demand replay opens only actual
requested images before scoring. Labels are never inputs to the primary gate.
Phase 8 recovery on voltage is its ambiguity >10 rule. The original fixed
10 kV fallback is also scored as Always. For bands, P8_recovery transfers the
Phase 8 r2/s3 centre quantile, while Always uses the new robust method.
One pair shares one physical centre charge, apportioned equally over the rows.
The primary metric is absolute error in percentage points. Wrong stop means
accepted error strictly above 5 pp. No_budget reports selective MAE only.
Cost saving is relative to low+high BSE dwell times pixel area on the original
target. It excludes voltage changes, travel, human review and computing time.
Conditional purchase is demonstrated in recorded data, not hardware.
Original centre images are 1024 square. Top and bottom bands are 1024 by 320.
The combined field is 1024 by 1664. The centre quantile is predicted, never
measured from an annotation. The 10 kV fallback is the same ROI, not new truth.
An inconclusive budget stop is counted as review. The main result has no reviews.
Each shuffle preserves the gate pattern counts within dwell strata. Top and
bottom flags are exchanged randomly while preserving paired scan sharing.
These simulated random assignments are not additional independent image samples.

Bachmann, Stiefel, Mueller and Muecklich, HCCI v1, CC BY 4.0
https://doi.org/10.5281/zenodo.21931379
https://creativecommons.org/licenses/by/4.0/
See LICENSE-starter.txt for the original challenge replay.
