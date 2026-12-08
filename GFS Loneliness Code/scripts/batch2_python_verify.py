#!/usr/bin/env python3
"""Batch 2 Independent Python Verification: T7 IV-FE, UN WPP 2024 Pop-FE, and Non-probability exclusions."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t, norm

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
OUT = ROOT / "R1_analysis/outputs"

pop = pd.read_csv(OUT / "T7_UN_WPP2024_2023_adult18plus.csv")
raw = pd.read_csv(OUT / "T1_T2_core_raw_by_country.csv")
r_syn = pd.read_csv(OUT / "T7_syntheses_and_exclusions.csv")

def pm_mhk(beta, se):
    beta = np.asarray(beta, float); se = np.asarray(se, float); k = len(beta); v = se ** 2
    def Q(tau):
        w = 1.0 / (v + tau); mu = np.dot(w, beta) / w.sum()
        return float(np.dot(w, (beta - mu) ** 2))
    if Q(0.0) <= k - 1:
        tau = 0.0
    else:
        hi = 0.01
        while Q(hi) > k - 1:
            hi *= 2.0
        tau = brentq(lambda x: Q(x) - (k - 1), 0.0, hi, xtol=1e-13)
    w = 1.0 / (v + tau); mu = float(np.dot(w, beta) / w.sum())
    qr = float(np.dot(w, (beta - mu) ** 2))
    sehk = float(np.sqrt(max(1.0, qr / (k - 1)) / w.sum()))
    return mu, sehk

rows = []
for mdl in ["M1_raw", "M2_raw", "M1plus_raw", "M2plus_raw"]:
    for tm in ["help_c", "no_close"]:
        sub = raw[(raw.model == mdl) & (raw.term == tm)].merge(pop[["country_code", "pop_18plus_2023_k"]], on="country_code")
        b = sub.beta.to_numpy(float); s = sub.se.to_numpy(float); p = sub.pop_18plus_2023_k.to_numpy(float)
        # IV-FE
        w_iv = 1.0 / (s ** 2); est_iv = float(np.dot(w_iv, b) / w_iv.sum()); se_iv = float(np.sqrt(1.0 / w_iv.sum()))
        # Pop-FE
        w_p = p / p.sum(); est_p = float(np.dot(w_p, b)); se_p = float(np.sqrt(np.sum((w_p ** 2) * (s ** 2))))
        # RE excl SWE(23), JPN(9), HKG(24)
        s20 = sub[~sub.country_code.isin([9, 23, 24])]
        est_20, se_20 = pm_mhk(s20.beta, s20.se)
        for syn_name, est, se in [("IV_FE_k23", est_iv, se_iv), ("Pop_FE_WPP2024_k23", est_p, se_p), ("RE_excl_SWE_JPN_HKG_k20", est_20, se_20)]:
            r_row = r_syn[(r_syn.model == mdl) & (r_syn.term == tm) & (r_syn.synthesis == syn_name)].iloc[0]
            rows.append({
                "model": mdl, "term": tm, "synthesis": syn_name,
                "diff_est": abs(est - float(r_row.est)),
                "diff_se": abs(se - float(r_row.se))
            })

res = pd.DataFrame(rows)
res.to_csv(OUT / "T7_batch2_R_vs_Python_verification.csv", index=False)
max_e = float(res.diff_est.max()); max_s = float(res.diff_se.max())
print(f"[PASS] Batch 2 Python verification: rows={len(res)}, max|dEst|={max_e:.3e}, max|dSE|={max_s:.3e}")
assert max_e <= 1e-10 and max_s <= 1e-10
