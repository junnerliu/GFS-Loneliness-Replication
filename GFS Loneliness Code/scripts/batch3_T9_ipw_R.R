#!/usr/bin/env Rscript
# Batch 3 Part 1 (T9): IPW Three-Way Weight Separation (L2 vs R2 vs R2*IPW),
# Post-Weighting SMD Balance Diagnostics, and Rao-Wu PSU Bootstrap (B=500)
# Propagating Inclusion-Model Uncertainty.
# Strictly follows Phase2_SAP.md. Uses R 4.6.2 (data.table, survey, parallel).

suppressPackageStartupMessages({
  library(data.table)
  library(survey)
  library(parallel)
})

options(survey.lonely.psu = "certainty")
setDTthreads(1L)

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1L) args[1] else getwd()
B_BOOT <- if (length(args) >= 2L) as.integer(args[2]) else 500L
SRC_CSV <- file.path(ROOT, "data/gfs_all_countries_wave2.csv")
OUT_DIR <- file.path(ROOT, "R1_analysis/outputs")
LOG_DIR <- file.path(ROOT, "R1_analysis/logs")

COUNTRY_MAP <- c(
  `1`="Argentina", `2`="Australia", `3`="Brazil", `4`="Egypt", `5`="Germany",
  `6`="India", `7`="Indonesia", `8`="Israel", `9`="Japan", `10`="Kenya",
  `11`="Mexico", `12`="Nigeria", `13`="Philippines", `14`="Poland", `16`="South Africa",
  `17`="Spain", `18`="Tanzania", `19`="Turkiye", `20`="United Kingdom", `22`="United States",
  `23`="Sweden", `24`="Hong Kong", `25`="China"
)

cols <- c("COUNTRY","WAVE_Y2","ANNUAL_WEIGHT_L2","ANNUAL_WEIGHT_R2","STRATA","PSU",
          "PEOPLE_HELP_Y1","CLOSE_TO_Y1","LONELY_Y1","LONELY_Y2","MENTAL_HEALTH_Y1",
          "AGE_Y1","GENDER","EDUCATION_3_Y1","INCOME_FEELINGS_Y1","CONTENT_Y1","SAT_RELATNSHP_Y1",
          "MARITAL_STATUS_Y1","NUM_HOUSEHOLD_Y1","NUM_CHILDREN_Y1")
d <- fread(SRC_CSV, select = cols, colClasses = "character")
for (v in setdiff(cols, c("STRATA","PSU"))) set(d, j = v, value = suppressWarnings(as.numeric(d[[v]])))
d[STRATA == "", STRATA := NA]; d[PSU == "", PSU := NA]

base_ok <- with(d,
  PEOPLE_HELP_Y1 %between% c(0,10) & CLOSE_TO_Y1 %in% 1:2 & LONELY_Y1 %between% c(0,10) &
  MENTAL_HEALTH_Y1 %between% c(0,10) & AGE_Y1 %between% c(18,99) & GENDER %in% 1:3 &
  EDUCATION_3_Y1 %in% 1:3 & INCOME_FEELINGS_Y1 %in% 1:4 & CONTENT_Y1 %between% c(0,10) &
  SAT_RELATNSHP_Y1 %between% c(0,10) & !is.na(ANNUAL_WEIGHT_R2) & ANNUAL_WEIGHT_R2 > 0 &
  !is.na(STRATA) & !is.na(PSU)
)
base_ok[is.na(base_ok)] <- FALSE
B201 <- copy(d[base_ok])
stopifnot(nrow(B201) == 201537L)

B201[, elig := as.integer((WAVE_Y2 %in% 2) & (LONELY_Y2 %between% c(0,10)) & !is.na(ANNUAL_WEIGHT_L2) & (ANNUAL_WEIGHT_L2 > 0))]
B201[is.na(elig), elig := 0L]
B201[, lonely_y1_sev := 10 - LONELY_Y1]
B201[, lonely_y2_sev := fifelse(elig == 1L, 10 - LONELY_Y2, NA_real_)]
B201[, help_c := PEOPLE_HELP_Y1 - 5]
B201[, no_close := as.integer(CLOSE_TO_Y1 == 2)]
B201[, age10 := (AGE_Y1 - 45) / 10]
B201[, age10_sq := age10^2]

meta_pm_mhk <- function(beta, se) {
  k <- length(beta); v <- se^2
  qm <- function(tau) { w <- 1/(v+tau); mu <- sum(w*beta)/sum(w); sum(w*(beta-mu)^2) }
  if (qm(0) <= k - 1) {
    tau <- 0
  } else {
    top <- 0.01
    while (qm(top) > k - 1) top <- top * 2
    tau <- uniroot(function(x) qm(x) - (k - 1), c(0, top), tol = 1e-13)$root
  }
  w <- 1 / (v + tau); mu <- sum(w * beta) / sum(w)
  qr <- sum(w * (beta - mu)^2)
  sehk <- sqrt(max(1, qr / (k - 1)) / sum(w))
  tcrit <- qt(0.975, k - 1)
  pval <- 2 * pt(-abs(mu / sehk), df = k - 1)
  fw <- 1 / v; fmu <- sum(fw * beta) / sum(fw)
  q0 <- sum(fw * (beta - fmu)^2)
  i2 <- if (q0 > 0) 100 * max(0, (q0 - (k - 1)) / q0) else 0
  halfpi <- qt(0.975, k - 2) * sqrt(tau + sehk^2)
  data.table(k=k, beta=mu, se_mhk=sehk, ci_low=mu-tcrit*sehk, ci_high=mu+tcrit*sehk,
             p_value=pval, tau2=tau, I2_pct=i2, pi_low=mu-halfpi, pi_high=mu+halfpi)
}

w_mean <- function(x, w) sum(w * x) / sum(w)
w_sd   <- function(x, w) { m <- w_mean(x, w); sqrt(sum(w * (x - m)^2) / sum(w)) }

fit_taylor_fast <- function(X, y, w, st, psu) {
  # Drop zero-variance columns in eligible subset (e.g., GENDER==3 with 0 retained cases)
  keep_col <- c(TRUE, apply(X[, -1, drop = FALSE], 2, function(z) length(unique(z)) > 1L))
  X <- X[, keep_col, drop = FALSE]
  sw <- sqrt(w)
  fit <- lm.fit(X * sw, y * sw)
  beta <- fit$coefficients
  ok <- !is.na(beta)
  X <- X[, ok, drop = FALSE]; beta <- beta[ok]
  resid <- y - as.vector(X %*% beta)
  bread <- solve(crossprod(X * sw))
  p <- ncol(X)
  Udt <- cbind(data.table(st = st, psu = psu), as.data.table(X * (w * resid)))
  psus <- Udt[, lapply(.SD, sum), by = .(st, psu)]
  M_psu <- as.matrix(psus[, -(1:2), with = FALSE])
  st_idx <- split(seq_len(nrow(M_psu)), psus$st)
  meat <- matrix(0, p, p)
  for (idx in st_idx) {
    nh <- length(idx)
    if (nh < 2L) next
    mat <- M_psu[idx, , drop = FALSE]
    uc <- sweep(mat, 2, colMeans(mat), "-")
    meat <- meat + (nh / (nh - 1)) * crossprod(uc)
  }
  se <- sqrt(diag(bread %*% meat %*% bread))
  names(beta) <- colnames(X); names(se) <- colnames(X)
  list(beta = beta, se = se)
}

# Balance covariates (all M2 baseline predictors)
bal_vars <- c("lonely_y1_sev","MENTAL_HEALTH_Y1","AGE_Y1","PEOPLE_HELP_Y1","no_close",
              "CONTENT_Y1","SAT_RELATNSHP_Y1","female","edu_high","inc_diff")

f_rhs <- ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 +
           help_c + no_close + GENDER_f + EDU_f + INC_f

ncores <- max(1L, min(6L, detectCores() - 1L))
cat(sprintf("[T9] Running IPW 3-way decomposition, SMD balance, and Rao-Wu Bootstrap (B=%d, cores=%d)...\n", B_BOOT, ncores))

run_country_ipw <- function(cid) {
  set.seed(20261205L + cid * 100L)
  g <- copy(B201[COUNTRY == cid])
  g[, GENDER_f := droplevels(factor(GENDER))]
  g[, EDU_f := droplevels(factor(EDUCATION_3_Y1))]
  g[, INC_f := droplevels(factor(INCOME_FEELINGS_Y1))]
  g[, female := as.integer(GENDER == 2)]
  g[, edu_high := as.integer(EDUCATION_3_Y1 == 3)]
  g[, inc_diff := as.integer(INCOME_FEELINGS_Y1 %in% c(3, 4))]

  X_all <- model.matrix(f_rhs, data = g)
  e_vec <- g$elig
  w_r2  <- g$ANNUAL_WEIGHT_R2
  elig_idx <- which(e_vec == 1L)
  X_e <- X_all[elig_idx, , drop = FALSE]
  y_e <- g$lonely_y2_sev[elig_idx]
  w_l2_e <- g$ANNUAL_WEIGHT_L2[elig_idx]
  w_r2_e <- w_r2[elig_idx]
  st_e <- g$STRATA[elig_idx]; psu_e <- g$PSU[elig_idx]

  # 1. Fit R2-weighted logistic inclusion model
  fit_p <- suppressWarnings(glm.fit(x = X_all, y = e_vec, weights = w_r2, family = binomial()))
  phat <- fit_p$fitted.values
  pclip <- pmin(pmax(phat, 0.05), 0.95)
  pbar <- sum(w_r2 * e_vec) / sum(w_r2)
  w_ipw_e <- w_r2_e * pbar / pclip[elig_idx]
  q01 <- quantile(w_ipw_e, 0.01); q99 <- quantile(w_ipw_e, 0.99)
  w_ipw_win_e <- pmin(pmax(w_ipw_e, q01), q99)

  # 2. Point estimates & Taylor SEs under 4 weight schemes
  r_l2  <- fit_taylor_fast(X_e, y_e, w_l2_e, st_e, psu_e)
  r_r2  <- fit_taylor_fast(X_e, y_e, w_r2_e, st_e, psu_e)
  r_ipw <- fit_taylor_fast(X_e, y_e, w_ipw_e, st_e, psu_e)
  r_win <- fit_taylor_fast(X_e, y_e, w_ipw_win_e, st_e, psu_e)

  # 3. Balance SMD diagnostics (Target = full baseline cohort weighted by R2)
  bal_rows <- list()
  for (bv in bal_vars) {
    x_all <- g[[bv]]; x_e <- x_all[elig_idx]
    m_tgt <- w_mean(x_all, w_r2); sd_tgt <- w_sd(x_all, w_r2)
    if (sd_tgt <= 1e-12) next
    bal_rows[[length(bal_rows)+1L]] <- data.table(
      country_code = cid, country = unname(COUNTRY_MAP[as.character(cid)]),
      variable = bv,
      smd_R2_retained = (w_mean(x_e, w_r2_e) - m_tgt) / sd_tgt,
      smd_L2_official = (w_mean(x_e, w_l2_e) - m_tgt) / sd_tgt,
      smd_IPW_stab    = (w_mean(x_e, w_ipw_e) - m_tgt) / sd_tgt,
      smd_IPW_win     = (w_mean(x_e, w_ipw_win_e) - m_tgt) / sd_tgt
    )
  }

  # 4. Rao-Wu PSU Rescaling Bootstrap (B=500) propagating inclusion-model uncertainty
  # Vectorized integer PSU indexing (100x faster for 1-person=1-PSU countries like US/Japan/Sweden)
  g[, psu_key := paste(STRATA, PSU, sep = "___")]
  psu_meta <- unique(g[, .(STRATA, psu_key)])
  psu_meta[, psu_id := seq_len(.N)]
  obs_psu_id <- match(g$psu_key, psu_meta$psu_key)
  st_psu_ids <- split(psu_meta$psu_id, psu_meta$STRATA)
  n_psu_tot <- nrow(psu_meta)

  j_h <- match("help_c", colnames(X_all)); j_c <- match("no_close", colnames(X_all))
  boot_ipw <- matrix(NA_real_, B_BOOT, 2)
  boot_win <- matrix(NA_real_, B_BOOT, 2)

  for (b in seq_len(B_BOOT)) {
    psu_mult <- numeric(n_psu_tot)
    for (pids in st_psu_ids) {
      nh <- length(pids)
      if (nh < 2L) {
        psu_mult[pids] <- 1.0
      } else {
        mh <- nh - 1L
        cnt <- tabulate(sample.int(nh, mh, replace = TRUE), nbins = nh)
        psu_mult[pids] <- cnt * (nh / mh)
      }
    }
    mult <- psu_mult[obs_psu_id]
    wb <- w_r2 * mult
    pos <- which(wb > 0)
    fp_b <- tryCatch(
      suppressWarnings(glm.fit(x = X_all[pos, , drop = FALSE], y = e_vec[pos], weights = wb[pos], family = binomial())),
      error = function(e) NULL
    )
    if (is.null(fp_b)) next
    ph_b <- pmin(pmax(fp_b$fitted.values, 0.05), 0.95)
    pbar_b <- sum(wb[pos] * e_vec[pos]) / sum(wb[pos])
    sel_e <- which(e_vec[pos] == 1L)
    if (length(sel_e) < ncol(X_all) + 5L) next
    idx_e_b <- pos[sel_e]
    wipw_b <- wb[idx_e_b] * pbar_b / ph_b[sel_e]
    q01_b <- quantile(wipw_b, 0.01); q99_b <- quantile(wipw_b, 0.99)
    wwin_b <- pmin(pmax(wipw_b, q01_b), q99_b)
    Xe_b <- X_all[idx_e_b, , drop = FALSE]; ye_b <- g$lonely_y2_sev[idx_e_b]
    b1 <- lm.fit(Xe_b * sqrt(wipw_b), ye_b * sqrt(wipw_b))$coefficients
    b2 <- lm.fit(Xe_b * sqrt(wwin_b), ye_b * sqrt(wwin_b))$coefficients
    boot_ipw[b, ] <- c(b1[j_h], b1[j_c])
    boot_win[b, ] <- c(b2[j_h], b2[j_c])
  }

  se_boot_ipw <- apply(boot_ipw, 2, sd, na.rm = TRUE)
  se_boot_win <- apply(boot_win, 2, sd, na.rm = TRUE)
  names(se_boot_ipw) <- c("help_c", "no_close")
  names(se_boot_win) <- c("help_c", "no_close")

  ess <- function(w) (sum(w)^2) / sum(w^2)
  diag_row <- data.table(
    country_code = cid, country = unname(COUNTRY_MAP[as.character(cid)]),
    n_base = nrow(g), n_elig = length(elig_idx),
    n_p_lt05 = sum(phat < 0.05), n_p_gt95 = sum(phat > 0.95),
    ess_L2 = ess(w_l2_e), ess_R2 = ess(w_r2_e), ess_IPW = ess(w_ipw_e), ess_IPW_win = ess(w_ipw_win_e),
    boot_valid = sum(complete.cases(boot_ipw))
  )

  est_rows <- rbindlist(list(
    data.table(scheme="L2_official", country_code=cid, country=unname(COUNTRY_MAP[as.character(cid)]),
               term=c("help_c","no_close"), beta=unname(r_l2$beta[c("help_c","no_close")]),
               se_taylor=unname(r_l2$se[c("help_c","no_close")]), se_boot=NA_real_),
    data.table(scheme="R2_base_only", country_code=cid, country=unname(COUNTRY_MAP[as.character(cid)]),
               term=c("help_c","no_close"), beta=unname(r_r2$beta[c("help_c","no_close")]),
               se_taylor=unname(r_r2$se[c("help_c","no_close")]), se_boot=NA_real_),
    data.table(scheme="R2_IPW_stab", country_code=cid, country=unname(COUNTRY_MAP[as.character(cid)]),
               term=c("help_c","no_close"), beta=unname(r_ipw$beta[c("help_c","no_close")]),
               se_taylor=unname(r_ipw$se[c("help_c","no_close")]), se_boot=unname(se_boot_ipw)),
    data.table(scheme="R2_IPW_win1_99", country_code=cid, country=unname(COUNTRY_MAP[as.character(cid)]),
               term=c("help_c","no_close"), beta=unname(r_win$beta[c("help_c","no_close")]),
               se_taylor=unname(r_win$se[c("help_c","no_close")]), se_boot=unname(se_boot_win))
  ))

  list(est = est_rows, bal = rbindlist(bal_rows), diag = diag_row)
}

cids <- sort(unique(B201$COUNTRY))
res_list <- mclapply(cids, run_country_ipw, mc.cores = ncores)

est_byc  <- rbindlist(lapply(res_list, `[[`, "est"))
bal_byc  <- rbindlist(lapply(res_list, `[[`, "bal"))
diag_byc <- rbindlist(lapply(res_list, `[[`, "diag"))

# Meta-analyze using Taylor SE and (for IPW) Bootstrap SE
meta_taylor <- est_byc[, meta_pm_mhk(beta, se_taylor), by = .(scheme, term)]
meta_taylor[, se_type := "Taylor_fixed_propensity"]
meta_boot <- est_byc[!is.na(se_boot), meta_pm_mhk(beta, se_boot), by = .(scheme, term)]
meta_boot[, se_type := "RaoWu_PSU_Bootstrap_B500"]
meta_all <- rbind(meta_taylor, meta_boot)

# Balance summary across 23 countries
bal_summary <- bal_byc[, .(
  max_abs_R2   = max(abs(smd_R2_retained)),
  max_abs_L2   = max(abs(smd_L2_official)),
  max_abs_IPW  = max(abs(smd_IPW_stab)),
  n_gt01_R2    = sum(abs(smd_R2_retained) > 0.10),
  n_gt01_L2    = sum(abs(smd_L2_official) > 0.10),
  n_gt01_IPW   = sum(abs(smd_IPW_stab) > 0.10)
), by = .(country_code, country)]

fwrite(est_byc,     file.path(OUT_DIR, "T9_ipw_3way_by_country.csv"))
fwrite(meta_all,    file.path(OUT_DIR, "T9_ipw_3way_meta.csv"))
fwrite(bal_byc,     file.path(OUT_DIR, "T9_ipw_balance_smd_by_country_var.csv"))
fwrite(bal_summary, file.path(OUT_DIR, "T9_ipw_balance_summary_by_country.csv"))
fwrite(diag_byc,    file.path(OUT_DIR, "T9_ipw_weight_diagnostics.csv"))

cat("\n=== T9 IPW 3-WAY DECOMPOSITION & BOOTSTRAP META SUMMARY ===\n")
print(meta_all[, .(scheme, se_type, term, beta = round(beta, 4),
                   se = round(se_mhk, 4),
                   ci = sprintf("[%.4f, %.4f]", ci_low, ci_high), I2 = round(I2_pct, 1))])

cat("\n=== T9 BALANCE SUMMARY (TOTAL CELLS WITH |SMD| > 0.10 ACROSS 23 COUNTRIES x 10 VARS = 230) ===\n")
cat(sprintf("  R2 retained (no attrition adj): %d / %d cells > 0.10 (max |SMD| = %.3f)\n",
            sum(abs(bal_byc$smd_R2_retained) > 0.10), nrow(bal_byc), max(abs(bal_byc$smd_R2_retained))))
cat(sprintf("  L2 official longitudinal      : %d / %d cells > 0.10 (max |SMD| = %.3f)\n",
            sum(abs(bal_byc$smd_L2_official) > 0.10), nrow(bal_byc), max(abs(bal_byc$smd_L2_official))))
cat(sprintf("  R2 * Stabilized IPW           : %d / %d cells > 0.10 (max |SMD| = %.3f)\n",
            sum(abs(bal_byc$smd_IPW_stab) > 0.10), nrow(bal_byc), max(abs(bal_byc$smd_IPW_stab))))
