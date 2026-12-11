#!/usr/bin/env python3
"""Round 2 frozen addition (R2 #1 and R2 #4):
M1+ bidirectional MNAR delta-adjustment tipping-point curves across all 6 scenarios
using the EXACT same M = 70, 20-sweep design-aware PMM RNG stream as batch3_T10_pmm_and_T11_mnar.py.
Never overwrites any frozen R1 CSV; verifies M1plus_MAR matches frozen T10 output to < 1e-12.
"""
import os, sys, time, hashlib
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import brentq
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
M = int(sys.argv[2]) if len(sys.argv) > 2 else 70
SWEEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 20

SRC_CSV = ROOT / "data/gfs_all_countries_wave2.csv"
OUT_DIR = ROOT / "R1_analysis/outputs"
START = time.time()

expected_sha = "3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47"
assert hashlib.sha256(SRC_CSV.read_bytes()).hexdigest() == expected_sha

COUNTRY_MAP = {
    1:"Argentina", 2:"Australia", 3:"Brazil", 4:"Egypt", 5:"Germany", 6:"India",
    7:"Indonesia", 8:"Israel", 9:"Japan", 10:"Kenya", 11:"Mexico", 12:"Nigeria",
    13:"Philippines", 14:"Poland", 16:"South Africa", 17:"Spain", 18:"Tanzania",
    19:"Turkiye", 20:"United Kingdom", 22:"United States", 23:"Sweden", 24:"Hong Kong", 25:"China"
}

ycols = ["LONELY_Y2", "MENTAL_HEALTH_Y2", "SAT_RELATNSHP_Y2"]
extcols = ["MARITAL_STATUS_Y1", "NUM_HOUSEHOLD_Y1", "NUM_CHILDREN_Y1"]
cols = [
    "COUNTRY","WAVE_Y2","ANNUAL_WEIGHT_R2","ANNUAL_WEIGHT_L2","STRATA","PSU",
    "PEOPLE_HELP_Y1","CLOSE_TO_Y1","LONELY_Y1","MENTAL_HEALTH_Y1","AGE_Y1",
    "GENDER","EDUCATION_3_Y1","INCOME_FEELINGS_Y1","CONTENT_Y1","SAT_RELATNSHP_Y1",
    "MODE_ANNUAL","URBAN_RURAL_Y1"
] + ycols + extcols

d = pd.read_csv(SRC_CSV, usecols=cols, low_memory=False)
for c in cols:
    if c not in ("STRATA", "PSU"):
        d[c] = pd.to_numeric(d[c], errors="coerce")

base_ok = (
    d.PEOPLE_HELP_Y1.between(0,10) & d.CLOSE_TO_Y1.isin((1,2)) & d.LONELY_Y1.between(0,10) &
    d.MENTAL_HEALTH_Y1.between(0,10) & d.AGE_Y1.between(18,99) & d.GENDER.isin((1,2,3)) &
    d.EDUCATION_3_Y1.isin((1,2,3)) & d.INCOME_FEELINGS_Y1.isin((1,2,3,4)) &
    d.CONTENT_Y1.between(0,10) & d.SAT_RELATNSHP_Y1.between(0,10) &
    d.ANNUAL_WEIGHT_R2.gt(0) & d.STRATA.notna() & d.PSU.notna()
)
d = d.loc[base_ok].copy()
assert len(d) == 201537

d["lonely_y1_sev"] = 10.0 - d.LONELY_Y1
d["help_c"] = d.PEOPLE_HELP_Y1 - 5.0
d["no_close"] = (d.CLOSE_TO_Y1 == 2).astype(float)
d["age10"] = (d.AGE_Y1 - 45.0) / 10.0
d["age10_sq"] = d.age10 ** 2
d["log_r2"] = np.log(d.ANNUAL_WEIGHT_R2.to_numpy(float))
d["urban_clean"] = np.where(d.URBAN_RURAL_Y1.isin([1,2,3,4]), d.URBAN_RURAL_Y1.fillna(0).astype(int), 0)

coarse = np.round(np.arange(-3.0, 3.001, 0.25), 4)
fine = np.round(np.arange(-1.5, 1.501, 0.05), 4)
DELTA_GRID = np.unique(np.concatenate([coarse, fine]))
SCENARIOS = ["all_missing", "orig_low", "orig_high", "orig_high_eq_n", "equal_low_50", "equal_high_50"]

def build_matrices(g):
    base_feats = ["lonely_y1_sev", "MENTAL_HEALTH_Y1", "age10", "age10_sq", "help_c", "no_close"]
    m2_feats = base_feats + ["CONTENT_Y1", "SAT_RELATNSHP_Y1"]
    def make_df(feats):
        x = g[feats].reset_index(drop=True).copy()
        for k in ("GENDER", "EDUCATION_3_Y1", "INCOME_FEELINGS_Y1"):
            dum = pd.get_dummies(g[k].astype(int).astype(str), prefix=k, drop_first=True, dtype=float).reset_index(drop=True)
            x = pd.concat([x, dum], axis=1)
        x.insert(0, "Intercept", 1.0)
        x = x.loc[:, x.nunique(dropna=False) > 1]
        if "Intercept" not in x.columns:
            x.insert(0, "Intercept", 1.0)
        return x
    X_m2_df = make_df(m2_feats)
    X_m1_df = make_df(base_feats)
    Z_df = X_m2_df.copy()
    Z_df["log_r2"] = g["log_r2"].to_numpy(float)
    if g["MODE_ANNUAL"].nunique() > 1:
        Z_df = pd.concat([Z_df, pd.get_dummies(g["MODE_ANNUAL"].astype(int).astype(str), prefix="MODE", drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
    if g["urban_clean"].nunique() > 1:
        Z_df = pd.concat([Z_df, pd.get_dummies(g["urban_clean"].astype(int).astype(str), prefix="URB", drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
    if g["STRATA"].nunique() > 1:
        Z_df = pd.concat([Z_df, pd.get_dummies(g["STRATA"].astype(str), prefix="ST", drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
    psu_key = g["STRATA"].astype(str) + "___" + g["PSU"].astype(str)
    n_psu = psu_key.nunique()
    if 10 <= n_psu < 0.5 * len(g):
        Z_df["psu_mean_lon1"] = g.groupby(psu_key)["lonely_y1_sev"].transform("mean").to_numpy(float)
        Z_df["psu_mean_help"] = g.groupby(psu_key)["PEOPLE_HELP_Y1"].transform("mean").to_numpy(float)
    Z_df = Z_df.loc[:, Z_df.nunique(dropna=False) > 1]
    if "Intercept" not in Z_df.columns:
        Z_df.insert(0, "Intercept", 1.0)
    return X_m1_df.to_numpy(float), X_m1_df.columns.tolist(), Z_df.to_numpy(float)

def pmm_draw(xo, xm, yo, wo, rng, k_donors=5):
    if len(xm) == 0:
        return np.empty(0, float)
    w = wo / np.mean(wo)
    xtw = xo.T * w
    iv = np.linalg.pinv(xtw @ xo, hermitian=True)
    beta = iv @ (xtw @ yo)
    res = yo - xo @ beta
    dof = max(1, len(yo) - xo.shape[1])
    v = iv * float(np.dot(w, res ** 2) / dof)
    ev, U = np.linalg.eigh((v + v.T) / 2.0)
    draw = beta + U @ (np.sqrt(np.maximum(ev, 0.0)) * rng.normal(size=len(ev)))
    k = min(k_donors, len(yo))
    _, ix = cKDTree((xo @ beta)[:, None]).query((xm @ draw)[:, None], k=k)
    if k == 1:
        return yo[ix]
    return yo[ix[np.arange(len(ix)), rng.integers(0, k, size=len(ix))]]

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
    tc = float(t.ppf(0.975, k - 1))
    pval = float(2.0 * t.sf(abs(mu / sehk), k - 1))
    fw = 1.0 / v; fmu = float(np.dot(fw, beta) / fw.sum())
    q0 = float(np.dot(fw, (beta - fmu) ** 2))
    i2 = max(0.0, (q0 - (k - 1)) / q0) * 100.0 if q0 > 0 else 0.0
    hpi = float(t.ppf(0.975, k - 2) * np.sqrt(tau + sehk ** 2))
    return dict(k=k, beta=mu, se_mhk=sehk, ci_low=mu-tc*sehk, ci_high=mu+tc*sehk,
                p_value=pval, tau2=tau, I2_pct=i2, pi_low=mu-hpi, pi_high=mu+hpi)

def w_mean(x, w):
    return float(np.sum(w * x) / np.sum(w))

def w_sd(x, w):
    m = w_mean(x, w)
    return float(np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w)))

mnar_country_rows = []
shift_diag_rows = []
mar_check_rows = []

print(f"[R2 M1+ MNAR] Starting exact seed-matched M1+ MNAR (M={M}, sweeps={SWEEPS})...", flush=True)

for ic, (cid, g0) in enumerate(d.groupby("COUNTRY", sort=True), 1):
    g = g0.reset_index(drop=True)
    n = len(g)
    X1, cX1, Z = build_matrices(g)
    idx1 = [cX1.index("help_c"), cX1.index("no_close")]

    orig_y = g[ycols].to_numpy(float)
    q_y = (np.isfinite(orig_y) & (orig_y >= 0) & (orig_y <= 10) &
           g.WAVE_Y2.eq(2).to_numpy()[:, None] & g.ANNUAL_WEIGHT_L2.gt(0).to_numpy()[:, None])
    y0 = orig_y.copy(); y0[~q_y] = np.nan

    mar_raw = g["MARITAL_STATUS_Y1"].to_numpy(float)
    nhh_raw = g["NUM_HOUSEHOLD_Y1"].to_numpy(float)
    nch_raw = g["NUM_CHILDREN_Y1"].to_numpy(float)
    q_mar = np.isin(mar_raw, [1,2,3,4,5,6])
    q_nhh = np.isfinite(nhh_raw) & (nhh_raw >= 1) & (nhh_raw <= 96)
    q_nch = np.isfinite(nch_raw) & (nch_raw >= 0) & (nch_raw <= 97)

    wrect = g.ANNUAL_WEIGHT_R2.to_numpy(float)
    wl2 = g.ANNUAL_WEIGHT_L2.to_numpy(float)

    mar_probs_miss = None; mar_classes = None
    if not q_mar.all():
        scaler = StandardScaler()
        Z_no_int = Z[:, 1:]
        Z_sc_obs = scaler.fit_transform(Z_no_int[q_mar])
        Z_sc_mis = scaler.transform(Z_no_int[~q_mar])
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(Z_sc_obs, mar_raw[q_mar].astype(int), sample_weight=wrect[q_mar] / np.mean(wrect[q_mar]))
        mar_probs_miss = clf.predict_proba(Z_sc_mis)
        mar_classes = clf.classes_

    codes, uu = pd.factorize(pd.MultiIndex.from_arrays([g.STRATA, g.PSU]), sort=False)
    su = np.asarray(uu.get_level_values(0))
    groupidx = [np.where(su == s)[0] for s in np.unique(su)]
    is_1to1_psu = (len(uu) == n) and (len(groupidx) == 1)

    miss_lon = ~q_y[:, 0]
    orig_low = miss_lon & ((g.PEOPLE_HELP_Y1 <= 4).to_numpy() | (g.CLOSE_TO_Y1 == 2).to_numpy())
    orig_high = miss_lon & ((g.PEOPLE_HELP_Y1 >= 7).to_numpy() & (g.CLOSE_TO_Y1 == 1).to_numpy())

    hz = (g.PEOPLE_HELP_Y1.to_numpy(float) - w_mean(g.PEOPLE_HELP_Y1.to_numpy(float), wrect)) / max(1e-8, w_sd(g.PEOPLE_HELP_Y1.to_numpy(float), wrect))
    cz = (g.no_close.to_numpy(float) - w_mean(g.no_close.to_numpy(float), wrect)) / max(1e-8, w_sd(g.no_close.to_numpy(float), wrect))
    comp_score = hz - cz
    miss_idx = np.where(miss_lon)[0]
    order_m = np.lexsort((miss_idx, comp_score[miss_idx]))
    cw = np.cumsum(wrect[miss_idx[order_m]])
    cut = 0.5 * cw[-1]
    eq_low = np.zeros(n, dtype=bool); eq_high = np.zeros(n, dtype=bool)
    eq_low[miss_idx[order_m[cw <= cut]]] = True
    eq_high[miss_idx[order_m[cw > cut]]] = True

    scen_masks = {
        "all_missing": miss_lon, "orig_low": orig_low, "orig_high": orig_high,
        "orig_high_eq_n": None, "equal_low_50": eq_low, "equal_high_50": eq_high
    }
    orig_high_idx = np.where(orig_high)[0]
    n_eq_orig = int(min(orig_low.sum(), orig_high.sum()))
    orig_high_eq_wpct_list = []

    mnar_B = {sc: np.zeros((len(DELTA_GRID), M, 2), float) for sc in SCENARIOS}
    mnar_V = {sc: np.zeros((len(DELTA_GRID), M, 2), float) for sc in SCENARIOS}
    mnar_realized = {sc: np.zeros((len(DELTA_GRID), M), float) for sc in SCENARIOS}
    mnar_clipped  = {sc: np.zeros((len(DELTA_GRID), M), float) for sc in SCENARIOS}

    for m in range(M):
        rng = np.random.default_rng(20261205 + int(cid) * 1000 + m)
        Y = y0.copy()
        for j in range(3):
            sel = q_y[:, j]
            Y[~sel, j] = pmm_draw(Z[sel], Z[~sel], Y[sel, j], wl2[sel], rng)
        for sw in range(SWEEPS):
            for j in range(3):
                sel = q_y[:, j]
                ZZ = np.column_stack((Z, Y[:, [v for v in range(3) if v != j]]))
                Y[~sel, j] = pmm_draw(ZZ[sel], ZZ[~sel], Y[sel, j], wl2[sel], rng)

        y2_sev_mar = 10.0 - Y[:, 0]

        mar_m = mar_raw.copy()
        if not q_mar.all():
            u_draw = rng.random(mar_probs_miss.shape[0])[:, None]
            cdf = np.cumsum(mar_probs_miss, axis=1)
            cdf[:, -1] = 1.0
            chosen_idx = (u_draw > cdf).sum(axis=1)
            mar_m[~q_mar] = mar_classes[chosen_idx].astype(float)
        nhh_m = nhh_raw.copy()
        if not q_nhh.all():
            nhh_m[~q_nhh] = pmm_draw(Z[q_nhh], Z[~q_nhh], nhh_raw[q_nhh], wrect[q_nhh], rng)
        nch_m = nch_raw.copy()
        if not q_nch.all():
            nch_m[~q_nch] = pmm_draw(Z[q_nch], Z[~q_nch], nch_raw[q_nch], wrect[q_nch], rng)

        living_alone_m = ((nhh_m == 1) & (nch_m == 0)).astype(float)
        mar_int = np.rint(mar_m).astype(int)
        mar_levels = sorted(set(mar_int) - {2})
        mar_dums = np.column_stack([(mar_int == lv).astype(float) for lv in mar_levels]) if mar_levels else np.empty((n, 0))
        X1p = np.column_stack([X1, mar_dums, living_alone_m])

        eq_orig_mask = np.zeros(n, dtype=bool)
        if n_eq_orig > 0:
            sub_idx = rng.choice(orig_high_idx, size=n_eq_orig, replace=False)
            eq_orig_mask[sub_idx] = True
        orig_high_eq_wpct_list.append(100.0 * float(wrect[eq_orig_mask].sum()) / float(wrect[miss_lon].sum()))

        # Precompute M1+ bread & focal influence projection for this imputation m
        XtW1p = X1p.T * wrect
        A1p = np.linalg.pinv(XtW1p @ X1p, hermitian=True)
        H1p = A1p[idx1, :] @ XtW1p

        for sc in SCENARIOS:
            msk = eq_orig_mask if sc == "orig_high_eq_n" else scen_masks[sc]
            w_msk = wrect[msk]
            for di, dl in enumerate(DELTA_GRID):
                yy = y2_sev_mar.copy()
                if dl != 0.0 and msk.any():
                    shifted = np.clip(yy[msk] + dl, 0.0, 10.0)
                    actual_d = shifted - yy[msk]
                    mnar_realized[sc][di, m] = float(np.sum(w_msk * actual_d) / np.sum(w_msk))
                    mnar_clipped[sc][di, m] = float(np.mean(np.abs(actual_d - dl) > 1e-9))
                    yy[msk] = shifted
                beta_d = A1p @ (XtW1p @ yy)
                resid_d = yy - X1p @ beta_d
                psi = (H1p * resid_d[None, :]).T
                if is_1to1_psu:
                    psi_c = psi - psi.mean(axis=0, keepdims=True)
                    var_d = (n / (n - 1.0)) * np.sum(psi_c ** 2, axis=0)
                else:
                    scores2 = np.zeros((len(uu), 2), float)
                    np.add.at(scores2, codes, psi)
                    var_d = np.zeros(2, float)
                    for ix in groupidx:
                        nn = len(ix)
                        if nn < 2:
                            continue
                        z = scores2[ix]
                        z = z - z.mean(axis=0, keepdims=True)
                        var_d += (nn / (nn - 1.0)) * np.sum(z ** 2, axis=0)
                mnar_B[sc][di, m, :] = beta_d[idx1]
                mnar_V[sc][di, m, :] = np.maximum(var_d, 0.0)

    w_miss_tot = float(wrect[miss_lon].sum())
    for sc in SCENARIOS:
        if sc == "orig_high_eq_n":
            n_sc = n_eq_orig
            w_pct_sc = float(np.mean(orig_high_eq_wpct_list))
        else:
            msk = scen_masks[sc]
            n_sc = int(msk.sum()); w_pct_sc = 100.0 * float(wrect[msk].sum()) / w_miss_tot
        for di, dl in enumerate(DELTA_GRID):
            B = mnar_B[sc][di]; V = mnar_V[sc][di]
            est = B.mean(axis=0); W_v = V.mean(axis=0); B_v = B.var(axis=0, ddof=1)
            T_v = W_v + (1.0 + 1.0 / M) * B_v
            for ti, tm in enumerate(["help_c", "no_close"]):
                mnar_country_rows.append({
                    "scenario": sc, "delta": float(dl), "country_code": int(cid),
                    "country": COUNTRY_MAP[int(cid)], "term": tm,
                    "estimate": float(est[ti]), "se_rubin": float(np.sqrt(T_v[ti]))
                })
            shift_diag_rows.append({
                "scenario": sc, "delta": float(dl), "country_code": int(cid),
                "n_shifted": n_sc, "w_pct_of_missing": w_pct_sc,
                "realized_shift": float(mnar_realized[sc][di].mean()),
                "pct_clipped": 100.0 * float(mnar_clipped[sc][di].mean())
            })
    print(f"  {ic:02d}/23 {COUNTRY_MAP[int(cid)]:<16s} elapsed={time.time()-START:.0f}s", flush=True)

mnar_c_df = pd.DataFrame(mnar_country_rows)
shift_df = pd.DataFrame(shift_diag_rows)
shift_agg = shift_df.groupby(["scenario", "delta"], as_index=False).agg(
    n_shifted_total=("n_shifted", "sum"),
    mean_w_pct_missing=("w_pct_of_missing", "mean"),
    mean_realized_shift=("realized_shift", "mean"),
    mean_pct_clipped=("pct_clipped", "mean")
)

mnar_meta_rows = []
for (sc, dl, tm), grp in mnar_c_df.groupby(["scenario", "delta", "term"]):
    res = pm_mhk(grp.estimate, grp.se_rubin)
    res.update({"scenario": sc, "delta": float(dl), "term": tm})
    mnar_meta_rows.append(res)
mnar_meta_df = pd.DataFrame(mnar_meta_rows).merge(shift_agg, on=["scenario", "delta"], how="left")
mnar_meta_df.to_csv(OUT_DIR / "R2_M1plus_mnar_tipping_curves_meta.csv", index=False)

# Verify MAR delta=0 matches frozen T10_design_pmm_mar_meta.csv M1plus_MAR
frozen_mar = pd.read_csv(OUT_DIR / "T10_design_pmm_mar_meta.csv")
for tm in ["help_c", "no_close"]:
    b_new = float(mnar_meta_df[(mnar_meta_df.scenario == "all_missing") & (mnar_meta_df.delta == 0.0) & (mnar_meta_df.term == tm)].beta.iloc[0])
    b_old = float(frozen_mar[(frozen_mar.model == "M1plus_MAR") & (frozen_mar.term == tm)].beta.iloc[0])
    diff = abs(b_new - b_old)
    print(f"[SEED VERIFY] M1plus_MAR {tm}: new={b_new:+.8f} vs frozen={b_old:+.8f} (|diff|={diff:.2e})")
    assert diff < 1e-12, f"Seed mismatch for {tm}!"

def find_crossing(deltas, vals):
    for i in range(len(deltas) - 1):
        if vals[i] == 0.0:
            return float(deltas[i])
        if (vals[i] < 0 and vals[i+1] > 0) or (vals[i] > 0 and vals[i+1] < 0):
            frac = abs(vals[i]) / (abs(vals[i]) + abs(vals[i+1]))
            return float(deltas[i] + frac * (deltas[i+1] - deltas[i]))
    return np.nan

tp_rows = []
for (sc, tm), grp in mnar_meta_df.groupby(["scenario", "term"]):
    g = grp.sort_values("delta")
    dls = g.delta.to_numpy(float)
    b = g.beta.to_numpy(float)
    ci_edge = g.ci_high.to_numpy(float) if tm == "help_c" else g.ci_low.to_numpy(float)
    d_pt = find_crossing(dls, b)
    d_ci = find_crossing(dls, ci_edge)
    r_pt = float(np.interp(d_pt, dls, g.mean_realized_shift)) if np.isfinite(d_pt) else np.nan
    r_ci = float(np.interp(d_ci, dls, g.mean_realized_shift)) if np.isfinite(d_ci) else np.nan
    tp_rows.append({
        "scenario": sc, "term": tm,
        "n_shifted_total": int(g.n_shifted_total.iloc[0]),
        "mean_w_pct_missing": float(g.mean_w_pct_missing.iloc[0]),
        "delta_ci_crosses_zero": d_ci, "realized_at_ci_cross": r_ci,
        "delta_point_crosses_zero": d_pt, "realized_at_point_cross": r_pt
    })
tp_df = pd.DataFrame(tp_rows)
tp_df.to_csv(OUT_DIR / "R2_M1plus_tipping_points_summary.csv", index=False)

print("\n=== R2 M1+ TIPPING POINTS SUMMARY ===")
print(tp_df.to_string(index=False))
print(f"\n[DONE] Total elapsed: {time.time()-START:.1f}s")
