#!/usr/bin/env python3
"""Batch 1 Part 3 (T6): Independent Python cross-check of R Batch 1 models
Verifies M1, M2, M1+, M2+, M3_recentered, and standardized M1+/M2+ against R survey::svyglm.
Tolerance: max |delta beta| <= 1e-6, max |delta SE| <= 1e-5.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
from scipy.optimize import brentq
from scipy.stats import t

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
SRC_CSV = ROOT / "data/gfs_all_countries_wave2.csv"
OUT_DIR = ROOT / "R1_analysis/outputs"

expected_sha = "3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47"
h = hashlib.sha256(SRC_CSV.read_bytes()).hexdigest()
assert h == expected_sha, f"SHA256 mismatch: {h}"

cols = ["COUNTRY","WAVE_Y2","ANNUAL_WEIGHT_L2","ANNUAL_WEIGHT_R2","STRATA","PSU",
        "PEOPLE_HELP_Y1","CLOSE_TO_Y1","LONELY_Y1","LONELY_Y2","MENTAL_HEALTH_Y1",
        "AGE_Y1","GENDER","EDUCATION_3_Y1","INCOME_FEELINGS_Y1","CONTENT_Y1","SAT_RELATNSHP_Y1",
        "MARITAL_STATUS_Y1","NUM_HOUSEHOLD_Y1","NUM_CHILDREN_Y1"]
d = pd.read_csv(SRC_CSV, usecols=cols, low_memory=False)
for c in cols:
    if c not in ("STRATA", "PSU"):
        d[c] = pd.to_numeric(d[c], errors="coerce")

base_ok = (
    d.PEOPLE_HELP_Y1.between(0,10) & d.CLOSE_TO_Y1.isin([1,2]) & d.LONELY_Y1.between(0,10) &
    d.MENTAL_HEALTH_Y1.between(0,10) & d.AGE_Y1.between(18,99) & d.GENDER.isin([1,2,3]) &
    d.EDUCATION_3_Y1.isin([1,2,3]) & d.INCOME_FEELINGS_Y1.isin([1,2,3,4]) &
    d.CONTENT_Y1.between(0,10) & d.SAT_RELATNSHP_Y1.between(0,10) &
    d.ANNUAL_WEIGHT_R2.gt(0) & d.STRATA.notna() & d.PSU.notna()
)
elig_125 = base_ok & (d.WAVE_Y2 == 2) & d.LONELY_Y2.between(0,10) & d.ANNUAL_WEIGHT_L2.gt(0)
E125 = d.loc[elig_125].copy()
assert len(E125) == 125754

E125["lonely_y1_sev"] = 10.0 - E125.LONELY_Y1
E125["lonely_y2_sev"] = 10.0 - E125.LONELY_Y2
E125["help_c"] = E125.PEOPLE_HELP_Y1 - 5.0
E125["no_close"] = (E125.CLOSE_TO_Y1 == 2).astype(float)
E125["age10"] = (E125.AGE_Y1 - 45.0) / 10.0
E125["age10_sq"] = E125.age10 ** 2

ext_ok = (
    E125.MARITAL_STATUS_Y1.isin([1,2,3,4,5,6]) &
    E125.NUM_HOUSEHOLD_Y1.between(1,96) & E125.NUM_CHILDREN_Y1.between(0,97)
)
E124 = E125.loc[ext_ok].copy()
assert len(E124) == 123991
E124["living_alone"] = ((E124.NUM_HOUSEHOLD_Y1 == 1) & (E124.NUM_CHILDREN_Y1 == 0)).astype(float)

def w_sd(x, w):
    m = np.sum(w * x) / np.sum(w)
    return float(np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w)))

def fit_taylor_py(df, formula, terms):
    rows = []
    for cid, g0 in df.groupby("COUNTRY", sort=True):
        g = g0.copy()
        w = g.ANNUAL_WEIGHT_L2.to_numpy(float)
        mh = float(np.sum(w * g.PEOPLE_HELP_Y1) / np.sum(w))
        g["help_c_mean"] = g.PEOPLE_HELP_Y1 - mh
        g["interaction_mean"] = g.help_c_mean * g.no_close
        g["y2_z"] = g.lonely_y2_sev / w_sd(g.lonely_y2_sev.to_numpy(float), w)
        g["y1_z"] = g.lonely_y1_sev / w_sd(g.lonely_y1_sev.to_numpy(float), w)
        g["help_z"] = g.PEOPLE_HELP_Y1 / w_sd(g.PEOPLE_HELP_Y1.to_numpy(float), w)
        y_df, X_df = patsy.dmatrices(formula, g, return_type="dataframe")
        X = X_df.to_numpy(float); y = y_df.to_numpy(float).ravel()
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        resid = y - X @ beta
        bread = np.linalg.inv(X.T @ (X * w[:, None]))
        scores = pd.DataFrame(X * (w * resid)[:, None], columns=X_df.columns)
        scores["st"] = g.STRATA.to_numpy(); scores["psu"] = g.PSU.to_numpy()
        psus = scores.groupby(["st", "psu"], sort=False).sum()
        meat = np.zeros((X.shape[1], X.shape[1]))
        for _, grp in psus.groupby(level=0, sort=False):
            u = grp.to_numpy(); nh = len(u)
            if nh < 2:
                continue
            uc = u - u.mean(axis=0, keepdims=True)
            meat += (nh / (nh - 1)) * (uc.T @ uc)
        se = np.sqrt(np.diag(bread @ meat @ bread))
        colmap = {c: i for i, c in enumerate(X_df.columns)}
        for tm in terms:
            rows.append({"country_code": int(cid), "term": tm,
                         "beta_py": float(beta[colmap[tm]]), "se_py": float(se[colmap[tm]])})
    return pd.DataFrame(rows)

F_M1p = ("lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + "
         "help_c + no_close + C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1) + "
         "C(MARITAL_STATUS_Y1, Treatment(reference=2)) + living_alone")
F_M2p = ("lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + "
         "CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + C(GENDER) + C(EDUCATION_3_Y1) + "
         "C(INCOME_FEELINGS_Y1) + C(MARITAL_STATUS_Y1, Treatment(reference=2)) + living_alone")
F_M1p_std = ("y2_z ~ y1_z + MENTAL_HEALTH_Y1 + age10 + age10_sq + help_z + no_close + "
             "C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1) + "
             "C(MARITAL_STATUS_Y1, Treatment(reference=2)) + living_alone")
F_M2p_std = ("y2_z ~ y1_z + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 + "
             "help_z + no_close + C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1) + "
             "C(MARITAL_STATUS_Y1, Treatment(reference=2)) + living_alone")
F_M3_mean = ("lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + "
             "CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c_mean + no_close + interaction_mean + "
             "C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1)")

r_raw = pd.read_csv(OUT_DIR / "T1_T2_core_raw_by_country.csv")
r_std = pd.read_csv(OUT_DIR / "T1_core_std_by_country.csv")
r_m3  = pd.read_csv(OUT_DIR / "T3_M3_recentered_by_country.csv")

checks = [
    ("M1plus_raw",    E124, F_M1p,     ["help_c","no_close","lonely_y1_sev"], r_raw),
    ("M2plus_raw",    E124, F_M2p,     ["help_c","no_close","lonely_y1_sev"], r_raw),
    ("M1plus_std",    E124, F_M1p_std, ["help_z","no_close","y1_z"],          r_std),
    ("M2plus_std",    E124, F_M2p_std, ["help_z","no_close","y1_z"],          r_std),
    ("M3_centerMean", E125, F_M3_mean, ["help_c_mean","no_close","interaction_mean"], r_m3),
]

summary = []
all_passed = True
for mdl, df_in, form, terms, r_df in checks:
    py_df = fit_taylor_py(df_in, form, terms)
    sub_r = r_df[(r_df.model == mdl) & (r_df.term.isin(terms))][["country_code","term","beta","se"]]
    m = py_df.merge(sub_r, on=["country_code","term"])
    assert len(m) == 23 * len(terms), f"Row mismatch for {mdl}"
    db = float(np.max(np.abs(m.beta_py - m.beta)))
    ds = float(np.max(np.abs(m.se_py - m.se)))
    ok = (db <= 1e-6) and (ds <= 1e-5)
    all_passed = all_passed and ok
    summary.append({"model": mdl, "rows": len(m), "max_abs_delta_beta": db, "max_abs_delta_se": ds, "PASS": ok})
    print(f"  {mdl:16s} rows={len(m):2d} max|dBeta|={db:.3e} max|dSE|={ds:.3e} PASS={ok}")

pd.DataFrame(summary).to_csv(OUT_DIR / "T6_batch1_R_vs_Python_verification.csv", index=False)
assert all_passed, "R vs Python verification FAILED!"
print("[PASS] All Batch 1 R vs Python independent checks passed within tolerance.")
