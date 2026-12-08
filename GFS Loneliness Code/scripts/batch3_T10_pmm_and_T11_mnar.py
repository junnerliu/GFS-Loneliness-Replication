#!/usr/bin/env python3
"""Batch 3 Part 2 (T10) & Batch 4 (T11):
- T10: Design-aware chained PMM (M=40, 20 sweeps, STRATA + MODE_ANNUAL + URBAN_RURAL + log(R2) + PSU cluster means)
       on N=201,537 baseline-complete cohort; evaluates MAR M2, M1+, and M2+ with convergence & MCSE diagnostics.
- T11: Bidirectional Delta-adjustment & Tipping-point curves (delta in [-3, +3], step 0.25 + fine 0.05 in [-1.5, +1.5])
       for 5 scenarios (all_missing, orig_low, orig_high, equal_low_50pct, equal_high_50pct),
       reporting realized mean shift, clipping %, affected n/weighted %, crossing-zero delta*, and empirical baseline anchor.
Strictly follows Phase2_SAP.md.
"""
import os, sys, json, time, hashlib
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
M = int(sys.argv[2]) if len(sys.argv) > 2 else 40
SWEEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 20

SRC_CSV = ROOT / "data/gfs_all_countries_wave2.csv"
OUT_DIR = ROOT / "R1_analysis/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

# Delta grid (severity direction: +1 = missing respondents 1 point MORE lonely)
coarse = np.round(np.arange(-3.0, 3.001, 0.25), 4)
fine = np.round(np.arange(-1.5, 1.501, 0.05), 4)
DELTA_GRID = np.unique(np.concatenate([coarse, fine]))

def build_matrices(g):
    # Outcome regression design matrices: M2 (base) and M1 (core)
    base_feats = ["lonely_y1_sev", "MENTAL_HEALTH_Y1", "age10", "age10_sq", "help_c", "no_close"]
    m2_feats = base_feats + ["CONTENT_Y1", "SAT_RELATNSHP_Y1"]

    def make_df(feats, extra_cats=()):
        x = g[feats].reset_index(drop=True).copy()
        for k in ("GENDER", "EDUCATION_3_Y1", "INCOME_FEELINGS_Y1") + extra_cats:
            dum = pd.get_dummies(g[k].astype(int).astype(str), prefix=k, drop_first=True, dtype=float).reset_index(drop=True)
            x = pd.concat([x, dum], axis=1)
        x.insert(0, "Intercept", 1.0)
        x = x.loc[:, x.nunique(dropna=False) > 1]
        if "Intercept" not in x.columns:
            x.insert(0, "Intercept", 1.0)
        return x

    X_m2_df = make_df(m2_feats)
    X_m1_df = make_df(base_feats)

    # Imputation design matrix Z: M2 predictors + design variables
    Z_df = X_m2_df.copy()
    Z_df["log_r2"] = g["log_r2"].to_numpy(float)
    # MODE_ANNUAL dummies
    if g["MODE_ANNUAL"].nunique() > 1:
        Z_df = pd.concat([Z_df, pd.get_dummies(g["MODE_ANNUAL"].astype(int).astype(str), prefix="MODE", drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
    # URBAN_RURAL dummies
    if g["urban_clean"].nunique() > 1:
        Z_df = pd.concat([Z_df, pd.get_dummies(g["urban_clean"].astype(int).astype(str), prefix="URB", drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
    # STRATA dummies (only if n_strata > 1)
    if g["STRATA"].nunique() > 1:
        Z_df = pd.concat([Z_df, pd.get_dummies(g["STRATA"].astype(str), prefix="ST", drop_first=True, dtype=float).reset_index(drop=True)], axis=1)
    # PSU cluster means for multi-stage clustered populations (n_psu < 0.5*n and n_psu >= 10)
    psu_key = g["STRATA"].astype(str) + "___" + g["PSU"].astype(str)
    n_psu = psu_key.nunique()
    if 10 <= n_psu < 0.5 * len(g):
        Z_df["psu_mean_lon1"] = g.groupby(psu_key)["lonely_y1_sev"].transform("mean").to_numpy(float)
        Z_df["psu_mean_help"] = g.groupby(psu_key)["PEOPLE_HELP_Y1"].transform("mean").to_numpy(float)
    Z_df = Z_df.loc[:, Z_df.nunique(dropna=False) > 1]
    if "Intercept" not in Z_df.columns:
        Z_df.insert(0, "Intercept", 1.0)

    return (X_m1_df.to_numpy(float), X_m1_df.columns.tolist(),
            X_m2_df.to_numpy(float), X_m2_df.columns.tolist(),
            Z_df.to_numpy(float), Z_df.columns.tolist())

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

def taylor_fast(X, y, w, codes, npsu, groupidx):
    XtW = X.T * w
    A = np.linalg.pinv(XtW @ X, hermitian=True)
    beta = A @ (XtW @ y)
    scores = np.zeros((npsu, X.shape[1]), float)
    np.add.at(scores, codes, X * (w * (y - X @ beta))[:, None])
    meat = np.zeros((X.shape[1], X.shape[1]), float)
    for ix in groupidx:
        nn = len(ix)
        if nn < 2:
            continue
        z = scores[ix]
        z = z - z.mean(axis=0, keepdims=True)
        meat += (nn / (nn - 1.0)) * (z.T @ z)
    var = np.maximum(np.diag(A @ meat @ A), 0.0)
    return beta, var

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

# Storage across countries
mar_rows = []
trace_rows = []
dist_rows = []
anchor_rows = []
mnar_country_rows = []
shift_diag_rows = []

SCENARIOS = ["all_missing", "orig_low", "orig_high", "orig_high_eq_n", "equal_low_50", "equal_high_50"]

print(f"[T10/T11] Starting Design-Aware PMM (M={M}, sweeps={SWEEPS}) + Bidirectional Delta ({len(DELTA_GRID)} pts x {len(SCENARIOS)} scenarios)...", flush=True)

for ic, (cid, g0) in enumerate(d.groupby("COUNTRY", sort=True), 1):
    g = g0.reset_index(drop=True)
    n = len(g)
    X1, cX1, X2, cX2, Z, cZ = build_matrices(g)
    idx1 = [cX1.index("help_c"), cX1.index("no_close")]
    idx2 = [cX2.index("help_c"), cX2.index("no_close")]

    # Observed masks for 3 W2 outcomes
    orig_y = g[ycols].to_numpy(float)
    q_y = (np.isfinite(orig_y) & (orig_y >= 0) & (orig_y <= 10) &
           g.WAVE_Y2.eq(2).to_numpy()[:, None] & g.ANNUAL_WEIGHT_L2.gt(0).to_numpy()[:, None])
    y0 = orig_y.copy(); y0[~q_y] = np.nan

    # Observed masks for marital, num_household, num_children (for M1+/M2+ MI check)
    mar_raw = g["MARITAL_STATUS_Y1"].to_numpy(float)
    nhh_raw = g["NUM_HOUSEHOLD_Y1"].to_numpy(float)
    nch_raw = g["NUM_CHILDREN_Y1"].to_numpy(float)
    q_mar = np.isin(mar_raw, [1,2,3,4,5,6])
    q_nhh = np.isfinite(nhh_raw) & (nhh_raw >= 1) & (nhh_raw <= 96)
    q_nch = np.isfinite(nch_raw) & (nch_raw >= 0) & (nch_raw <= 97)

    wrect = g.ANNUAL_WEIGHT_R2.to_numpy(float)
    wl2 = g.ANNUAL_WEIGHT_L2.to_numpy(float)

    # Pre-fit R2-weighted multinomial logistic model for unordered MARITAL_STATUS_Y1 (when any missing)
    mar_probs_miss = None
    mar_classes = None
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

    # Empirical calibration anchor: baseline lonely_y1_sev diff (non-included vs included)
    miss_lon = ~q_y[:, 0]
    y1_sev = g["lonely_y1_sev"].to_numpy(float)
    sd_y1 = w_sd(y1_sev, wrect)
    diff_raw = w_mean(y1_sev[miss_lon], wrect[miss_lon]) - w_mean(y1_sev[~miss_lon], wrect[~miss_lon])
    # Covariate-adjusted diff (regressing lonely_y1_sev on miss_lon + demographics + mental health)
    X_anc = np.column_stack([np.ones(n), miss_lon.astype(float), g[["MENTAL_HEALTH_Y1","age10","age10_sq"]].to_numpy(float)])
    b_anc = np.linalg.lstsq(X_anc * np.sqrt(wrect)[:, None], y1_sev * np.sqrt(wrect), rcond=None)[0]
    anchor_rows.append({
        "country_code": int(cid), "country": COUNTRY_MAP[int(cid)],
        "n_miss": int(miss_lon.sum()), "n_obs": int((~miss_lon).sum()),
        "y1_diff_unadj": diff_raw, "y1_diff_unadj_sd": diff_raw / sd_y1,
        "y1_diff_adj": float(b_anc[1]), "y1_diff_adj_sd": float(b_anc[1] / sd_y1)
    })

    # Scenario masks among missing LONELY_Y2 cases
    orig_low = miss_lon & ((g.PEOPLE_HELP_Y1 <= 4).to_numpy() | (g.CLOSE_TO_Y1 == 2).to_numpy())
    orig_high = miss_lon & ((g.PEOPLE_HELP_Y1 >= 7).to_numpy() & (g.CLOSE_TO_Y1 == 1).to_numpy())

    # Equal-size (weighted 50% vs 50% of missing) using composite resource score
    hz = (g.PEOPLE_HELP_Y1.to_numpy(float) - w_mean(g.PEOPLE_HELP_Y1.to_numpy(float), wrect)) / max(1e-8, w_sd(g.PEOPLE_HELP_Y1.to_numpy(float), wrect))
    cz = (g.no_close.to_numpy(float) - w_mean(g.no_close.to_numpy(float), wrect)) / max(1e-8, w_sd(g.no_close.to_numpy(float), wrect))
    comp_score = hz - cz
    # Deterministic tiny tie-breaker by index so weighted split is exact 50/50
    miss_idx = np.where(miss_lon)[0]
    order_m = np.lexsort((miss_idx, comp_score[miss_idx]))
    cw = np.cumsum(wrect[miss_idx[order_m]])
    cut = 0.5 * cw[-1]
    eq_low = np.zeros(n, dtype=bool); eq_high = np.zeros(n, dtype=bool)
    eq_low[miss_idx[order_m[cw <= cut]]] = True
    eq_high[miss_idx[order_m[cw > cut]]] = True

    scen_masks = {
        "all_missing": miss_lon,
        "orig_low": orig_low,
        "orig_high": orig_high,
        "orig_high_eq_n": None,  # drawn per imputation m to match min(n_orig_low, n_orig_high)
        "equal_low_50": eq_low,
        "equal_high_50": eq_high
    }
    orig_high_idx = np.where(orig_high)[0]
    n_eq_orig = int(min(orig_low.sum(), orig_high.sum()))
    orig_high_eq_wpct_list = []

    # Precompute bread matrix & 2-row focal influence projection H2 = A2[idx2] @ XtW2 for 50x faster exact Taylor SE!
    XtW2 = X2.T * wrect
    A2 = np.linalg.pinv(XtW2 @ X2, hermitian=True)
    H2 = A2[idx2, :] @ XtW2  # shape (2, n): exact linear map y -> beta[idx2]; psi_i = H2[:, i] * r_i
    is_1to1_psu = (len(uu) == n) and (len(groupidx) == 1)
    # Containers for M imputations
    mar_B = {"M1_MAR": [], "M2_MAR": [], "M1plus_MAR": [], "M2plus_MAR": []}
    mar_V = {"M1_MAR": [], "M2_MAR": [], "M1plus_MAR": [], "M2plus_MAR": []}
    # MNAR containers: (scenario, delta_idx) -> list of M betas (2,) and vars (2,)
    mnar_B = {sc: np.zeros((len(DELTA_GRID), M, 2), float) for sc in SCENARIOS}
    mnar_V = {sc: np.zeros((len(DELTA_GRID), M, 2), float) for sc in SCENARIOS}
    mnar_realized = {sc: np.zeros((len(DELTA_GRID), M), float) for sc in SCENARIOS}
    mnar_clipped  = {sc: np.zeros((len(DELTA_GRID), M), float) for sc in SCENARIOS}
    imp_y2_means = []

    for m in range(M):
        rng = np.random.default_rng(20261205 + int(cid) * 1000 + m)
        Y = y0.copy()
        # Init 3 W2 variables
        for j in range(3):
            sel = q_y[:, j]
            Y[~sel, j] = pmm_draw(Z[sel], Z[~sel], Y[sel, j], wl2[sel], rng)
        # Chained sweeps
        for sw in range(SWEEPS):
            for j in range(3):
                sel = q_y[:, j]
                ZZ = np.column_stack((Z, Y[:, [v for v in range(3) if v != j]]))
                Y[~sel, j] = pmm_draw(ZZ[sel], ZZ[~sel], Y[sel, j], wl2[sel], rng)
            if sw in (0, 4, 9, 14, SWEEPS - 1):
                imp_sev = 10.0 - Y[miss_lon, 0]
                trace_rows.append({
                    "country_code": int(cid), "country": COUNTRY_MAP[int(cid)],
                    "m": m + 1, "sweep": sw + 1,
                    "imp_mean_sev": float(imp_sev.mean()), "imp_sd_sev": float(imp_sev.std())
                })

        y2_sev_mar = 10.0 - Y[:, 0]
        imp_y2_means.append(float(y2_sev_mar[miss_lon].mean()))

        # Impute small missingness in marital (multinomial logistic), nhh, nch for M1+/M2+ MI check
        mar_m = mar_raw.copy()
        if not q_mar.all():
            # Draw from multinomial predicted probabilities per missing case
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
        # Build marital dummies (ref = 2 Married)
        mar_int = np.rint(mar_m).astype(int)
        mar_levels = sorted(set(mar_int) - {2})
        mar_dums = np.column_stack([(mar_int == lv).astype(float) for lv in mar_levels]) if mar_levels else np.empty((n, 0))
        X1p = np.column_stack([X1, mar_dums, living_alone_m])
        X2p = np.column_stack([X2, mar_dums, living_alone_m])

        # MAR regressions (M1, M2, M1+, M2+)
        b, v = taylor_fast(X1, y2_sev_mar, wrect, codes, len(uu), groupidx)
        mar_B["M1_MAR"].append(b[idx1]); mar_V["M1_MAR"].append(v[idx1])
        b, v = taylor_fast(X2, y2_sev_mar, wrect, codes, len(uu), groupidx)
        mar_B["M2_MAR"].append(b[idx2]); mar_V["M2_MAR"].append(v[idx2])
        b, v = taylor_fast(X1p, y2_sev_mar, wrect, codes, len(uu), groupidx)
        mar_B["M1plus_MAR"].append(b[idx1]); mar_V["M1plus_MAR"].append(v[idx1])
        b, v = taylor_fast(X2p, y2_sev_mar, wrect, codes, len(uu), groupidx)
        mar_B["M2plus_MAR"].append(b[idx2]); mar_V["M2plus_MAR"].append(v[idx2])

        # Equal-size subsample of orig_high matching min(n_orig_low, n_orig_high) with fixed seed per m
        eq_orig_mask = np.zeros(n, dtype=bool)
        if n_eq_orig > 0:
            sub_idx = rng.choice(orig_high_idx, size=n_eq_orig, replace=False)
            eq_orig_mask[sub_idx] = True
        orig_high_eq_wpct_list.append(100.0 * float(wrect[eq_orig_mask].sum()) / float(wrect[miss_lon].sum()))

        # T11 Bidirectional Delta-adjustment on M2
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
                beta_d = A2 @ (XtW2 @ yy)
                resid_d = yy - X2 @ beta_d
                # Exact 2-column influence scores: psi_i = (A2[idx2] @ X2_i) * w_i * r_i = H2[:, i] * r_i
                psi = (H2 * resid_d[None, :]).T  # shape (n, 2)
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
                mnar_B[sc][di, m, :] = beta_d[idx2]
                mnar_V[sc][di, m, :] = np.maximum(var_d, 0.0)

    # Distribution diagnostic
    obs_sev = 10.0 - orig_y[~miss_lon, 0]
    dist_rows.append({
        "country_code": int(cid), "country": COUNTRY_MAP[int(cid)],
        "n_obs": int((~miss_lon).sum()), "n_miss": int(miss_lon.sum()),
        "obs_mean_sev": float(obs_sev.mean()), "obs_sd_sev": float(obs_sev.std()),
        "imp_mean_sev_acrossM": float(np.mean(imp_y2_means)),
        "imp_mean_sd_acrossM": float(np.std(imp_y2_means, ddof=1))
    })

    # Rubin combine MAR models
    for mdl in mar_B:
        B = np.asarray(mar_B[mdl]); V = np.asarray(mar_V[mdl])
        est = B.mean(axis=0); W_v = V.mean(axis=0); B_v = B.var(axis=0, ddof=1)
        T_v = W_v + (1.0 + 1.0 / M) * B_v
        mcse = np.sqrt(B_v / M)
        for ti, tm in enumerate(["help_c", "no_close"]):
            mar_rows.append({
                "model": mdl, "country_code": int(cid), "country": COUNTRY_MAP[int(cid)],
                "term": tm, "estimate": float(est[ti]), "se_rubin": float(np.sqrt(T_v[ti])),
                "within_var": float(W_v[ti]), "between_var": float(B_v[ti]),
                "fmi": float((1.0 + 1.0 / M) * B_v[ti] / max(1e-15, T_v[ti])),
                "mcse": float(mcse[ti]), "mcse_ratio": float(mcse[ti] / max(1e-15, np.sqrt(T_v[ti])))
            })

    # Rubin combine MNAR grid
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

    print(f"  {ic:02d}/23 {COUNTRY_MAP[int(cid)]:<16s} n={n:6d} miss={miss_lon.sum():5d} elapsed={time.time()-START:.0f}s", flush=True)

# Save T10 outputs
mar_df = pd.DataFrame(mar_rows)
mar_meta = []
for (mdl, tm), grp in mar_df.groupby(["model", "term"]):
    res = pm_mhk(grp.estimate, grp.se_rubin)
    res.update({"model": mdl, "term": tm, "max_mcse_ratio": float(grp.mcse_ratio.max()), "med_fmi": float(grp.fmi.median())})
    mar_meta.append(res)
mar_meta_df = pd.DataFrame(mar_meta)

mar_df.to_csv(OUT_DIR / "T10_design_pmm_mar_by_country.csv", index=False)
mar_meta_df.to_csv(OUT_DIR / "T10_design_pmm_mar_meta.csv", index=False)
pd.DataFrame(trace_rows).to_csv(OUT_DIR / "T10_pmm_convergence_traces.csv", index=False)
pd.DataFrame(dist_rows).to_csv(OUT_DIR / "T10_pmm_distribution_check.csv", index=False)
anc_df = pd.DataFrame(anchor_rows)
anc_df.to_csv(OUT_DIR / "T11_empirical_baseline_anchor.csv", index=False)

# Meta-analyze T11 MNAR grid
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
mnar_meta_df.to_csv(OUT_DIR / "T11_mnar_tipping_curves_meta.csv", index=False)

# Extract exact tipping points (point estimate crosses 0, and 95% CI crosses 0)
def find_crossing(deltas, vals):
    for i in range(len(deltas) - 1):
        if vals[i] == 0.0:
            return float(deltas[i])
        if (vals[i] < 0 and vals[i+1] > 0) or (vals[i] > 0 and vals[i+1] < 0):
            # Linear interpolation
            frac = abs(vals[i]) / (abs(vals[i]) + abs(vals[i+1]))
            return float(deltas[i] + frac * (deltas[i+1] - deltas[i]))
    return np.nan

tp_rows = []
for (sc, tm), grp in mnar_meta_df.groupby(["scenario", "term"]):
    g = grp.sort_values("delta")
    dls = g.delta.to_numpy(float)
    b = g.beta.to_numpy(float)
    # CI bound closest to zero: for help_c (neg), ci_high crosses 0; for no_close (pos), ci_low crosses 0
    ci_edge = g.ci_high.to_numpy(float) if tm == "help_c" else g.ci_low.to_numpy(float)
    d_pt = find_crossing(dls, b)
    d_ci = find_crossing(dls, ci_edge)
    # Realized shift at crossing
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
tp_df.to_csv(OUT_DIR / "T11_tipping_points_summary.csv", index=False)

print("\n=== T10 DESIGN-AWARE PMM (MAR, M=40) META SUMMARY ===")
print(mar_meta_df[["model","term","beta","ci_low","ci_high","I2_pct","med_fmi","max_mcse_ratio"]].to_string(index=False))
print("\n=== T11 EMPIRICAL BASELINE ANCHOR (NON-INCLUDED MINUS INCLUDED LONELINESS Y1) ===")
print(f"  Mean unadjusted diff = {anc_df.y1_diff_unadj.mean():+.3f} pts ({anc_df.y1_diff_unadj_sd.mean():+.3f} SD); "
      f"Mean covariate-adjusted diff = {anc_df.y1_diff_adj.mean():+.3f} pts ({anc_df.y1_diff_adj_sd.mean():+.3f} SD)")
print("\n=== T11 TIPPING POINTS SUMMARY ===")
print(tp_df.to_string(index=False))
print(f"\n[DONE] Total elapsed: {time.time()-START:.1f}s")
