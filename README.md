# Cross-Scale Hippocampal CA3–CA1 Transcriptional Architecture (Reproducible Pipeline)

## Overview
This repository reproduces all statistical analyses, spatial autocorrelation checks, exploratory ODE modeling, human sex-stratified analyses, and publication figures for:

> *Cross-Scale Mapping of Hippocampal CA3–CA1 Transcriptional Architecture Reveals Conserved Regional Organization and Sex-Dependent Molecular Associations*

## Public Data Sources
1. **Allen Mouse Brain Connectivity Atlas** (`api.brain-map.org`, product ID 5, CA3 structure ID 463 / CA1 structure ID 382)
2. **Allen Mouse Brain ISH Atlas** (`api.brain-map.org`, product ID 1, 200-µm expression energy grids + CCFv3 `annotation_100.nrrd`)
3. **NCBI GEO `GSE283483`** (`GSE283483_241022_12tp_EE_raw_counts.txt.gz`, 11 recovery time points across CA1, CA3, DG)
4. **NCBI GEO `GSE29378`** (`GSE29378_series_matrix.txt.gz` + `GPL6947.annot.gz`, 63 human CA1/CA3 samples from 33 subjects)

## Environment (Tested)
* `Python 3.13.5`
* `numpy 2.4.3`, `pandas 2.3.3`, `scipy 1.17.1`, `statsmodels 0.14.6`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `requests`

## Reproducible Execution Order
```bash
# 1. Fetch public metadata, expression matrices, and Allen 3D grids
python3 scripts/fetch_and_inspect_all.py
python3 scripts/fetch_allen_3d_grids.py
python3 scripts/fetch_annotations.py

# 2. Primary preprocessing & module analyses
python3 scripts/preprocess_and_explore.py
python3 scripts/run_module1_allen.py
python3 scripts/run_module2_dynamics.py
python3 scripts/run_module3_human_sex.py

# 3. Rigorous spatial autocorrelation, Region x Time, ODE LOOCV, & LOO sensitivity
python3 scripts/run_rigorous_reanalysis.py
python3 scripts/fix_ode_and_check_6h.py

# 4. Generate revised 300-DPI figures and cohort Table 1
MPLCONFIGDIR=/tmp/mpl python3 scripts/generate_revised_figures_and_tables.py
```

## Outputs
* `manuscript/Manuscript_Draft.md` — Complete revised manuscript
* `manuscript/Cover_Letter_Brain_Research.md` — Cover letter for Elsevier Subscription Track (\$0 APC)
* `manuscript/Submission_Guide_0APC.md` — Step-by-step 0 APC submission checklist
* `results/figures/Fig1_*.png` – `Fig4_*.png` — 300 DPI multi-panel figures
* `results/Table1_Study_Cohorts.csv` & `results/rev_*.csv` — Statistical tables and diagnostics
