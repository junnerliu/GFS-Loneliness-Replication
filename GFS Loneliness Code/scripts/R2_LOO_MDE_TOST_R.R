#!/usr/bin/env Rscript
# Round 2 frozen additions (R2 #2 and R2 #3):
#   1. Full Leave-One-Out (LOO) meta-analytic diagnostics (beta, 95% CI, tau2, I2, 95% PI)
#      across M1, M2, M1+, and M2+ from frozen 23-population estimates.
#   2. Minimum Detectable Effects (MDE, 80% power, alpha = 0.05, df = 22) and
#      Two One-Sided Tests (TOST, alpha = 0.05, df = 22) equivalence bounds.
suppressPackageStartupMessages({
  library(data.table)
  library(metafor)
})

out_dir <- "R1_analysis/outputs"
raw_c   <- fread(file.path(out_dir, "T1_T2_core_raw_by_country.csv"))
raw_m   <- fread(file.path(out_dir, "T1_T2_core_raw_meta.csv"))
std_m   <- fread(file.path(out_dir, "T1_core_std_meta.csv"))

pm_mhk_r <- function(yi, sei) {
  k <- length(yi)
  fit <- rma(yi = yi, sei = sei, method = "PM", test = "knha")
  tau2 <- as.numeric(fit$tau2)
  # Modified Hartung-Knapp (variance inflation bounded below by 1)
  w <- 1 / (sei^2 + tau2)
  mu <- sum(w * yi) / sum(w)
  q_re <- sum(w * (yi - mu)^2)
  se_mhk <- sqrt(max(1.0, q_re / (k - 1)) / sum(w))
  t_ci <- qt(0.975, df = k - 1)
  t_pi <- qt(0.975, df = k - 2)
  h_pi <- t_pi * sqrt(tau2 + se_mhk^2)
  fw <- 1 / (sei^2)
  fmu <- sum(fw * yi) / sum(fw)
  q0 <- sum(fw * (yi - fmu)^2)
  i2 <- if (q0 > 0) max(0, (q0 - (k - 1)) / q0) * 100 else 0
  list(
    k = k, beta = mu, se_mhk = se_mhk,
    ci_low = mu - t_ci * se_mhk, ci_high = mu + t_ci * se_mhk,
    p_value = 2 * pt(abs(mu / se_mhk), df = k - 1, lower.tail = FALSE),
    tau2 = tau2, I2_pct = i2,
    pi_low = mu - h_pi, pi_high = mu + h_pi
  )
}

# ---- 1. Full LOO diagnostics across M1, M2, M1+, M2+ ----
models <- c("M1_raw", "M2_raw", "M1plus_raw", "M2plus_raw")
terms  <- c("help_c", "no_close")
loo_list <- list()
idx <- 1L

for (m in models) {
  for (tm in terms) {
    sub <- raw_c[model == m & term == tm][order(country_code)]
    stopifnot(nrow(sub) == 23L)
    for (j in seq_len(nrow(sub))) {
      keep <- sub[-j]
      res <- pm_mhk_r(keep$beta, keep$se)
      loo_list[[idx]] <- data.table(
        model = m, term = tm,
        omitted_code = sub$country_code[j],
        omitted_country = sub$country[j],
        k = res$k, beta = res$beta, se_mhk = res$se_mhk,
        ci_low = res$ci_low, ci_high = res$ci_high, p_value = res$p_value,
        tau2 = res$tau2, I2_pct = res$I2_pct,
        pi_low = res$pi_low, pi_high = res$pi_high,
        pi_excludes_zero = (res$pi_low > 0) | (res$pi_high < 0),
        ci_excludes_zero = (res$ci_low > 0) | (res$ci_high < 0)
      )
      idx <- idx + 1L
    }
  }
}

loo_dt <- rbindlist(loo_list)
fwrite(loo_dt, file.path(out_dir, "R2_LOO_by_country.csv"))

# Full-sample baseline + LOO min/max summary
loo_sum <- loo_dt[, .(
  n_ci_sig      = sum(ci_excludes_zero),
  n_pi_excl0    = sum(pi_excludes_zero),
  beta_min      = min(beta),
  beta_max      = max(beta),
  tau2_min      = min(tau2),
  tau2_max      = max(tau2),
  I2_min        = min(I2_pct),
  I2_max        = max(I2_pct),
  pi_low_min    = min(pi_low),
  pi_low_max    = max(pi_low),
  pi_high_min   = min(pi_high),
  pi_high_max   = max(pi_high),
  min_tau2_omit = omitted_country[which.min(tau2)],
  max_tau2_omit = omitted_country[which.max(tau2)]
), by = .(model, term)]

# Merge full-sample tau2, I2, PI for direct comparison
base_sub <- raw_m[model %in% models & term %in% terms,
                  .(model, term, full_beta = beta, full_tau2 = tau2,
                    full_I2 = I2_pct, full_pi_low = pi_low, full_pi_high = pi_high)]
loo_sum <- merge(base_sub, loo_sum, by = c("model", "term"), sort = FALSE)
fwrite(loo_sum, file.path(out_dir, "R2_LOO_summary.csv"))

cat("=== R2 LEAVE-ONE-OUT SUMMARY (k = 22 each) ===\n")
print(loo_sum[, .(model, term,
                  full_tau2 = round(full_tau2, 5),
                  loo_tau2  = sprintf("%.5f–%.5f", tau2_min, tau2_max),
                  loo_I2    = sprintf("%.1f–%.1f%%", I2_min, I2_max),
                  loo_PI    = sprintf("[%.4f..%.4f, %.4f..%.4f]", pi_low_min, pi_low_max, pi_high_min, pi_high_max),
                  n_ci_sig, n_pi_excl0, min_tau2_omit)])

# ---- 2. MDE (80% power, alpha = 0.05, df = 22) & TOST (alpha = 0.05, df = 22) ----
df_re <- 22
t_crit_95 <- qt(0.975, df = df_re)
t_crit_80 <- qt(0.80,  df = df_re)
t_crit_90 <- qt(0.95,  df = df_re)
mde_mult  <- t_crit_95 + t_crit_80  # ~2.9316

tost_p <- function(est, se, delta, df = 22) {
  # H0: est <= -delta OR est >= +delta; reject H0 (declare equivalence within [-delta, +delta]) iff both one-sided p < 0.05
  p_lo <- pt((est - (-delta)) / se, df = df, lower.tail = FALSE)
  p_hi <- pt((est - delta) / se,    df = df, lower.tail = TRUE)
  max(p_lo, p_hi)
}

# Raw MDE
raw_mde <- raw_m[model %in% models & term %in% terms, .(
  scale = "Unstandardized (0-10 pts)",
  model, term, beta, se_mhk,
  ci95_low = ci_low, ci95_high = ci_high,
  ci90_low = beta - t_crit_90 * se_mhk,
  ci90_high = beta + t_crit_90 * se_mhk,
  mde_80 = mde_mult * se_mhk,
  min_equiv_bound_90 = pmax(abs(beta - t_crit_90 * se_mhk), abs(beta + t_crit_90 * se_mhk)),
  p_tost_003 = NA_real_, p_tost_005 = NA_real_, p_tost_010 = NA_real_, p_tost_012 = NA_real_
)]

# Standardized MDE & TOST
std_models <- c("M1_std", "M2_std", "M1plus_std", "M2plus_std")
std_terms  <- c("help_z", "no_close")
std_mde <- std_m[model %in% std_models & term %in% std_terms, .(
  scale = "Standardized (SD)",
  model, term, beta, se_mhk,
  ci95_low = ci_low, ci95_high = ci_high,
  ci90_low = beta - t_crit_90 * se_mhk,
  ci90_high = beta + t_crit_90 * se_mhk,
  mde_80 = mde_mult * se_mhk,
  min_equiv_bound_90 = pmax(abs(beta - t_crit_90 * se_mhk), abs(beta + t_crit_90 * se_mhk)),
  p_tost_003 = mapply(tost_p, beta, se_mhk, MoreArgs = list(delta = 0.03, df = df_re)),
  p_tost_005 = mapply(tost_p, beta, se_mhk, MoreArgs = list(delta = 0.05, df = df_re)),
  p_tost_010 = mapply(tost_p, beta, se_mhk, MoreArgs = list(delta = 0.10, df = df_re)),
  p_tost_012 = mapply(tost_p, beta, se_mhk, MoreArgs = list(delta = 0.12, df = df_re))
)]

mde_tost_dt <- rbindlist(list(raw_mde, std_mde))
fwrite(mde_tost_dt, file.path(out_dir, "R2_MDE_and_TOST.csv"))

cat("\n=== R2 MDE (80% power, alpha=0.05, df=22, mult=", round(mde_mult, 4), ") & TOST EQUIVALENCE ===\n")
print(mde_tost_dt[, .(scale, model, term,
                      beta = round(beta, 4),
                      mde_80 = round(mde_80, 4),
                      ci90 = sprintf("[%+.4f, %+.4f]", ci90_low, ci90_high),
                      eq_bound = round(min_equiv_bound_90, 4),
                      p003 = round(p_tost_003, 4),
                      p005 = round(p_tost_005, 4),
                      p010 = round(p_tost_010, 4),
                      p012 = round(p_tost_012, 4))])
