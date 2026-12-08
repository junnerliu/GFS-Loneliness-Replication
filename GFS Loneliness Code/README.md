# Perceived Help Availability, Close Personal Ties, and Later Loneliness Across 23 Populations (Global Flourishing Study Wave 1–2)

## English Overview

This repository provides the complete, portable R and Python analysis code, software version logs, and independent cross-software verification records for:

> Liu, J., & Xiao, Y. *Perceived help availability, close personal ties, and later loneliness: a two-wave study across 23 populations.* (*Frontiers in Psychology*, R1 Revision)

### Data Access (No Raw Data Included)
In accordance with the Center for Open Science (COS) data-use agreement, **no individual-level Global Flourishing Study (GFS) data are included in this repository**. Researchers may obtain the public Wave 1–2 rectangular dataset (`gfs_all_countries_wave2.csv`) directly from COS:
- **GFS Data Portal**: https://www.cos.io/gfs-wave-data
- **OSF DOI**: https://doi.org/10.17605/OSF.IO/3JTZ8
- **Verified input SHA256**: `3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47`

Place `gfs_all_countries_wave2.csv` in a `data/` folder at the repository root before executing scripts. Official UN World Population Prospects 2024 (2023 adult 18+ population) weights used for population-size-weighted fixed-effects synthesis are included in `logs/T7_UN_WPP2024_2023_adult18plus.csv`.

### Repository Structure
- `scripts/`: Complete R1 revision analysis pipeline (portable, no hardcoded local paths):
  1. `batch1_part1_core_R.R` — Core & extended models (M1, M2, M1+, M2+, M3 recentered), within-population standardized effects, non-linearity tests, fixed common-weight & paired M1−M2 differences, classical EIV measurement-error sensitivity, India sparse-cell audit, and Holm–Bonferroni multiplicity adjustment.
  2. `batch1_part2_ordinal_R.R` — Survey-weighted ordinal logistic regressions (`survey::svyolr`) across all 23 populations and binary threshold consistency checks (≥3, ≥5, ≥7).
  3. `batch1_part3_python_verify.py` — Independent Python Taylor-linearized cross-check of R `survey::svyglm` estimates (`max |Δβ| ≤ 1.48e-14`, `max |ΔSE| ≤ 1.11e-14`).
  4. `batch2_T7_T8_R.R` & `batch2_python_verify.py` — UN WPP 2024 population-size-weighted fixed-effects synthesis, non-probability panel exclusions (Sweden, Japan, Hong Kong), 23-population fielding windows, and three pre-specified univariate random-effects meta-regressions (actual Wave 2 follow-up rate, age structure, mean interview interval) + Python verification.
  5. `batch3_T9_ipw_R.R` — IPW three-way weight separation (`L2` vs. `R2` vs. `R2 × IPW`), 230-cell post-weighting SMD balance diagnostics, and stratified Rao–Wu PSU rescaling bootstrap ($B = 500$).
  6. `batch3_T10_pmm_and_T11_mnar.py` — Design-aware chained PMM ($M = 70$, 20 sweeps, multinomial marital imputation; all 184 cells `MCSE/SE < 0.10`) and bidirectional MNAR delta-adjustment tipping-point curves ($\delta \in [-3, +3]$; all missing, equal-size 50/50, original definitions, and equal-n original high-resource subsample).
  7. `make_figure2_tipping_R.R` — Publication-grade 300 dpi Figure 2 and Supplementary Figure S1.
  8. `final_qa_audit.R` — Automated 12-check QA audit and SHA256 manifest generator.
- `original_submission_scripts/`: Archived original submission scripts (M1, M2, M3, IPW, PMM/MNAR, interview lag, subgroup meta-analysis) preserved for auditability.
- `logs/`: Software version records (`batch1_part1_R_sessionInfo.txt`), `FINAL_QA_STATUS.json` (12/12 PASS), R/Python verification tables, and extracted UN WPP 2024 18+ population table.

### Verified Software Environment
- **R 4.6.2**: `survey 4.5`, `metafor 5.2.1`, `mice 3.20.0`, `mitools 2.7`, `data.table 1.18.6.1`, `boot 1.3.32`, `MASS 7.3.66`, `ggplot2 4.0.4`, `ragg 1.5.2`
- **Python 3.13.17**: `numpy 2.5.5`, `pandas 2.3.3`, `scipy 1.18.1`, `statsmodels 0.15.0`, `patsy 1.0.3`, `scikit-learn 1.9.1`

### Execution Order
```bash
# Place official GFS CSV at ./data/gfs_all_countries_wave2.csv, then run from repo root:
Rscript scripts/batch1_part1_core_R.R .
Rscript scripts/batch1_part2_ordinal_R.R .
python3 scripts/batch1_part3_python_verify.py .
Rscript scripts/batch2_T7_T8_R.R .
python3 scripts/batch2_python_verify.py .
Rscript scripts/batch3_T9_ipw_R.R . 500
python3 scripts/batch3_T10_pmm_and_T11_mnar.py . 70 20
Rscript scripts/make_figure2_tipping_R.R .
Rscript scripts/final_qa_audit.R .
```

---

## 中文说明

本仓库包含论文 *Perceived help availability, close personal ties, and later loneliness: a two-wave study across 23 populations*（*Frontiers in Psychology* R1 修回版）的全部可复现 R 与 Python 分析脚本、软件版本记录及跨软件独立核验日志。

- **数据说明（不含原始数据）**：遵循 Center for Open Science (COS) 数据使用协议，本仓库**不包含**任何受访者原始数据。请从官方渠道（https://www.cos.io/gfs-wave-data 或 https://doi.org/10.17605/OSF.IO/3JTZ8 ）获取 `gfs_all_countries_wave2.csv`（SHA256：`3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47`），放入根目录 `data/` 文件夹后按上方英文 `Execution Order` 顺序运行即可完整复现全部表格、敏感性分析及图 2 / 补充图 S1。
- **目录构成**：
  - `scripts/`：R1 修回完整分析与作图脚本（无本地硬编码路径）；
  - `original_submission_scripts/`：原始投稿阶段脚本归档（便于审稿人对照溯源）；
  - `logs/`：最终 QA 核查记录（`FINAL_QA_STATUS.json`，12/12 通过）、R/Python 跨软件误差核验表及 UN WPP 2024 成年人口权重表。
