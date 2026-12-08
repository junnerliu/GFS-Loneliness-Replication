#!/usr/bin/env Rscript
# Batch 2: T7 (Population-size-weighted FE, Non-probability exclusion, Fielding windows) & T8 (3 Meta-regressions)
# Strictly follows Phase2_SAP.md. Uses R 4.6.2 (data.table, metafor).

suppressPackageStartupMessages({
  library(data.table)
  library(metafor)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1L) args[1] else getwd()
WPP_GZ <- if (length(args) >= 2L) args[2] else "/tmp/WPP2024_PopulationBySingleAgeSex_Medium_1950-2023.csv.gz"
SRC_CSV <- file.path(ROOT, "data/gfs_all_countries_wave2.csv")
OUT_DIR <- file.path(ROOT, "R1_analysis/outputs")
LOG_DIR <- file.path(ROOT, "R1_analysis/logs")

COUNTRY_ISO <- data.table(
  country_code = c(1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,22,23,24,25),
  country = c("Argentina","Australia","Brazil","Egypt","Germany","India","Indonesia","Israel",
              "Japan","Kenya","Mexico","Nigeria","Philippines","Poland","South Africa","Spain",
              "Tanzania","Turkiye","United Kingdom","United States","Sweden","Hong Kong","China"),
  ISO3 = c("ARG","AUS","BRA","EGY","DEU","IND","IDN","ISR","JPN","KEN","MEX","NGA","PHL",
           "POL","ZAF","ESP","TZA","TUR","GBR","USA","SWE","HKG","CHN"),
  sampling_frame = c("Probability","Probability","Probability","Probability","Probability",
                     "Probability","Probability","Probability","Non-probability (opt-in panel)",
                     "Probability","Probability","Probability","Probability","Probability",
                     "Probability","Probability","Probability","Probability","Probability",
                     "Probability (Gallup Panel)","Non-probability (opt-in panel)",
                     "Non-probability (opt-in panel)","Probability/Mixed (W2 rollout)")
)

# ==============================================================================
# 1. Extract UN WPP 2024 (2023 18+ adult population) from official CSV.gz
# ==============================================================================
wpp_out <- file.path(OUT_DIR, "T7_UN_WPP2024_2023_adult18plus.csv")
if (file.exists(WPP_GZ)) {
  cat("[1] Extracting 2023 18+ adult population from UN WPP 2024...\n")
  wpp <- fread(cmd = sprintf("gzip -dc '%s'", WPP_GZ),
               select = c("ISO3_code", "Location", "Time", "AgeGrpStart", "PopTotal"),
               showProgress = FALSE)
  wpp23 <- wpp[Time == 2023 & ISO3_code %in% COUNTRY_ISO$ISO3]
  wpp23[, AgeGrpStart := as.numeric(AgeGrpStart)]
  wpp23[, PopTotal := as.numeric(PopTotal)]
  pop_tbl <- wpp23[, .(
    un_location = Location[1],
    pop_total_2023_k = sum(PopTotal, na.rm = TRUE),
    pop_18plus_2023_k = sum(PopTotal[AgeGrpStart >= 18], na.rm = TRUE)
  ), by = .(ISO3 = ISO3_code)]
  pop_tbl <- merge(COUNTRY_ISO, pop_tbl, by = "ISO3", all.x = TRUE)[order(country_code)]
  stopifnot(nrow(pop_tbl) == 23L, !anyNA(pop_tbl$pop_18plus_2023_k))
  pop_tbl[, pop_weight := pop_18plus_2023_k / sum(pop_18plus_2023_k)]
  fwrite(pop_tbl, wpp_out)
  cat(sprintf("[OK] UN WPP 2024 18+ extracted for 23 populations. Total 18+ = %.2f million.\n",
              sum(pop_tbl$pop_18plus_2023_k) / 1000))
} else {
  stopifnot(file.exists(wpp_out))
  pop_tbl <- fread(wpp_out)
}

# ==============================================================================
# 2. Compute 23-population fielding windows & population-level moderators
# ==============================================================================
cat("[2] Computing fielding windows and population moderators...\n")
cols <- c("COUNTRY","WAVE_Y2","ANNUAL_WEIGHT_L2","ANNUAL_WEIGHT_R2","STRATA","PSU",
          "PEOPLE_HELP_Y1","CLOSE_TO_Y1","LONELY_Y1","LONELY_Y2","MENTAL_HEALTH_Y1",
          "AGE_Y1","GENDER","EDUCATION_3_Y1","INCOME_FEELINGS_Y1","CONTENT_Y1","SAT_RELATNSHP_Y1",
          "DOI_ANNUAL_Y1","DOI_ANNUAL_Y2","MODE_ANNUAL","MODE_RECRUIT","RECRUIT_TYPE")
d <- fread(SRC_CSV, select = cols, colClasses = "character")
for (v in setdiff(cols, c("STRATA","PSU","DOI_ANNUAL_Y1","DOI_ANNUAL_Y2"))) {
  set(d, j = v, value = suppressWarnings(as.numeric(d[[v]])))
}
d[STRATA == "", STRATA := NA]; d[PSU == "", PSU := NA]
base_ok <- with(d,
  PEOPLE_HELP_Y1 %between% c(0,10) & CLOSE_TO_Y1 %in% 1:2 & LONELY_Y1 %between% c(0,10) &
  MENTAL_HEALTH_Y1 %between% c(0,10) & AGE_Y1 %between% c(18,99) & GENDER %in% 1:3 &
  EDUCATION_3_Y1 %in% 1:3 & INCOME_FEELINGS_Y1 %in% 1:4 & CONTENT_Y1 %between% c(0,10) &
  SAT_RELATNSHP_Y1 %between% c(0,10) & !is.na(ANNUAL_WEIGHT_R2) & ANNUAL_WEIGHT_R2 > 0 &
  !is.na(STRATA) & !is.na(PSU)
)
base_ok[is.na(base_ok)] <- FALSE
elig <- base_ok & (d$WAVE_Y2 %in% 2) & (d$LONELY_Y2 %between% c(0,10)) &
        !is.na(d$ANNUAL_WEIGHT_L2) & (d$ANNUAL_WEIGHT_L2 > 0)
elig[is.na(elig)] <- FALSE
d[, base_ok := base_ok]; d[, elig := elig]
d[, t1 := as.IDate(DOI_ANNUAL_Y1, format = "%m/%d/%Y")]
d[, t2 := as.IDate(DOI_ANNUAL_Y2, format = "%m/%d/%Y")]
d[, gap_days := as.numeric(t2 - t1)]

mods <- d[, .(
  w1_total_n = .N,
  w2_part_n = sum(WAVE_Y2 %in% 2),
  w2_followup_rate_all_pct = 100 * mean(WAVE_Y2 %in% 2),
  base_n = sum(base_ok),
  w2_followup_rate_base_pct = 100 * mean(WAVE_Y2[base_ok] %in% 2),
  elig_n = sum(elig),
  inclusion_rate_pct = 100 * mean(elig[base_ok]),
  non_inclusion_pct = 100 * (1 - mean(elig[base_ok])),
  age_wmean = weighted.mean(AGE_Y1[elig], ANNUAL_WEIGHT_L2[elig]),
  age60_wpct = 100 * weighted.mean(AGE_Y1[elig] >= 60, ANNUAL_WEIGHT_L2[elig]),
  gap_mean_days = weighted.mean(gap_days[elig], ANNUAL_WEIGHT_L2[elig], na.rm = TRUE),
  gap_mean_yr = weighted.mean(gap_days[elig], ANNUAL_WEIGHT_L2[elig], na.rm = TRUE) / 365.25,
  gap_min_days = min(gap_days[elig], na.rm = TRUE),
  gap_max_days = max(gap_days[elig], na.rm = TRUE),
  W1_start = as.character(min(t1[elig], na.rm = TRUE)),
  W1_end = as.character(max(t1[elig], na.rm = TRUE)),
  W2_start = as.character(min(t2[elig], na.rm = TRUE)),
  W2_end = as.character(max(t2[elig], na.rm = TRUE)),
  mode_annual_capi_pct = round(100 * mean(MODE_ANNUAL[elig] == 1, na.rm = TRUE), 1),
  mode_annual_cati_pct = round(100 * mean(MODE_ANNUAL[elig] == 2, na.rm = TRUE), 1),
  mode_annual_cawi_pct = round(100 * mean(MODE_ANNUAL[elig] == 3, na.rm = TRUE), 1)
), by = .(country_code = COUNTRY)]
mods <- merge(pop_tbl, mods, by = "country_code")[order(country_code)]
fwrite(mods, file.path(OUT_DIR, "T7_fielding_windows_and_moderators.csv"))

# ==============================================================================
# 3. T7: RE vs IV-FE vs Pop-weighted FE & Non-probability exclusion
# ==============================================================================
cat("[3] Running T7 syntheses (RE, IV-FE, Pop-FE) and non-probability exclusions...\n")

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
  data.table(k = k, est = mu, se = sehk, ci_low = mu - tcrit*sehk, ci_high = mu + tcrit*sehk,
             p_value = pval, tau2 = tau, I2_pct = i2, pi_low = mu - halfpi, pi_high = mu + halfpi)
}

meta_iv_fe <- function(beta, se) {
  w <- 1 / (se^2); mu <- sum(w * beta) / sum(w); s <- sqrt(1 / sum(w))
  z <- qnorm(0.975); p <- 2 * pnorm(-abs(mu / s))
  data.table(k = length(beta), est = mu, se = s, ci_low = mu - z*s, ci_high = mu + z*s,
             p_value = p, tau2 = NA_real_, I2_pct = NA_real_, pi_low = NA_real_, pi_high = NA_real_)
}

meta_pop_fe <- function(beta, se, pop_w) {
  w <- pop_w / sum(pop_w); mu <- sum(w * beta); s <- sqrt(sum((w^2) * (se^2)))
  z <- qnorm(0.975); p <- 2 * pnorm(-abs(mu / s))
  data.table(k = length(beta), est = mu, se = s, ci_low = mu - z*s, ci_high = mu + z*s,
             p_value = p, tau2 = NA_real_, I2_pct = NA_real_, pi_low = NA_real_, pi_high = NA_real_)
}

raw_byc <- fread(file.path(OUT_DIR, "T1_T2_core_raw_by_country.csv"))
std_byc <- fread(file.path(OUT_DIR, "T1_core_std_by_country.csv"))
all_byc <- rbind(
  raw_byc[model %in% c("M1_raw","M2_raw","M1plus_raw","M2plus_raw") & term %in% c("help_c","no_close")],
  std_byc[model %in% c("M1_std","M2_std","M1plus_std","M2plus_std") & term %in% c("help_z","no_close")]
)
all_byc <- merge(all_byc, mods[, .(country_code, pop_18plus_2023_k, pop_weight, w2_followup_rate_all_pct, w2_followup_rate_base_pct, inclusion_rate_pct, age_wmean, age60_wpct, gap_mean_yr)], by = "country_code")

synth_rows <- list()
for (mdl in unique(all_byc$model)) {
  for (tm in unique(all_byc[model == mdl, term])) {
    sub <- all_byc[model == mdl & term == tm][order(country_code)]
    # 1. RE (k=23)
    synth_rows[[length(synth_rows)+1L]] <- cbind(data.table(model=mdl, term=tm, synthesis="RE_PM_mHK_k23"), meta_pm_mhk(sub$beta, sub$se))
    # 2. IV-FE (k=23)
    synth_rows[[length(synth_rows)+1L]] <- cbind(data.table(model=mdl, term=tm, synthesis="IV_FE_k23"), meta_iv_fe(sub$beta, sub$se))
    # 3. Pop-weighted FE (k=23, UN WPP 2024 18+)
    synth_rows[[length(synth_rows)+1L]] <- cbind(data.table(model=mdl, term=tm, synthesis="Pop_FE_WPP2024_k23"), meta_pop_fe(sub$beta, sub$se, sub$pop_18plus_2023_k))
    # 4. RE excluding Sweden (23), Japan (9), Hong Kong (24) [k=20, US retained]
    sub20 <- sub[!(country_code %in% c(9, 23, 24))]
    synth_rows[[length(synth_rows)+1L]] <- cbind(data.table(model=mdl, term=tm, synthesis="RE_excl_SWE_JPN_HKG_k20"), meta_pm_mhk(sub20$beta, sub20$se))
    # 5. RE excluding Hong Kong (24) only [k=22]
    sub22 <- sub[country_code != 24]
    synth_rows[[length(synth_rows)+1L]] <- cbind(data.table(model=mdl, term=tm, synthesis="RE_excl_HKG_k22"), meta_pm_mhk(sub22$beta, sub22$se))
  }
}
synth_dt <- rbindlist(synth_rows)
fwrite(synth_dt, file.path(OUT_DIR, "T7_syntheses_and_exclusions.csv"))

# ==============================================================================
# 4. T8: Strictly 3 pre-specified univariate random-effects meta-regressions
# ==============================================================================
cat("[4] Running T8: 3 pre-specified univariate meta-regressions (PM + KNHA + 1000 perms)...\n")
set.seed(20261205)

mod_specs <- list(
  list(name = "w2_followup_all_per10pp",  col = "w2_followup_rate_all_pct",  scale = 10, label = "Actual W2 follow-up rate, all W1 (per +10 pp)"),
  list(name = "w2_followup_base_per10pp", col = "w2_followup_rate_base_pct", scale = 10, label = "Actual W2 follow-up rate, baseline-complete (per +10 pp)"),
  list(name = "inclusion_rate_per10pp",   col = "inclusion_rate_pct",        scale = 10, label = "Analytic inclusion rate (per +10 pp)"),
  list(name = "age_wmean_per10yr",        col = "age_wmean",                 scale = 10, label = "Weighted mean age (per +10 years)"),
  list(name = "age60_wpct_per10pp",       col = "age60_wpct",                scale = 10, label = "Weighted % aged 60+ (per +10 pp)"),
  list(name = "gap_mean_per1yr",          col = "gap_mean_yr",               scale = 1,  label = "Mean interview interval (per +1 year)")
)

mr_rows <- list()
for (mdl in c("M1_raw","M2_raw","M1plus_raw","M2plus_raw")) {
  for (tm in c("help_c","no_close")) {
    sub <- all_byc[model == mdl & term == tm][order(country_code)]
    for (ms in mod_specs) {
      x <- sub[[ms$col]] / ms$scale
      fit <- rma(yi = sub$beta, sei = sub$se, mods = ~ x, method = "PM", test = "knha")
      pt  <- permutest(fit, iter = 1000, exact = FALSE)
      mr_rows[[length(mr_rows)+1L]] <- data.table(
        model = mdl, term = tm, moderator = ms$name, moderator_label = ms$label,
        slope = as.numeric(fit$b[2]), se_knha = as.numeric(fit$se[2]),
        ci_low = as.numeric(fit$ci.lb[2]), ci_high = as.numeric(fit$ci.ub[2]),
        p_knha = as.numeric(fit$pval[2]), p_perm1000 = as.numeric(pt$pval[2]),
        tau2_resid = as.numeric(fit$tau2), I2_resid = as.numeric(fit$I2),
        R2_pct = as.numeric(fit$R2)
      )
    }
  }
}
mr_dt <- rbindlist(mr_rows)
fwrite(mr_dt, file.path(OUT_DIR, "T8_metaregression_results.csv"))

cat("\n=== T7 SYNTHESES & EXCLUSIONS (RAW MODELS) ===\n")
print(synth_dt[model %in% c("M1_raw","M2_raw","M1plus_raw","M2plus_raw"),
               .(model, term, synthesis, k, est = round(est, 4),
                 ci = sprintf("[%.4f, %.4f]", ci_low, ci_high),
                 I2 = round(I2_pct, 1), p = signif(p_value, 3))], nrows = 50)

cat("\n=== T7 SYNTHESES & EXCLUSIONS (STANDARDIZED M1+ & M2+) ===\n")
print(synth_dt[model %in% c("M1plus_std","M2plus_std"),
               .(model, term, synthesis, k, est = round(est, 4),
                 ci = sprintf("[%.4f, %.4f]", ci_low, ci_high),
                 I2 = round(I2_pct, 1))], nrows = 25)

cat("\n=== T8 META-REGRESSION SUMMARY (M1+, M2+, M2) ===\n")
print(mr_dt[model %in% c("M2_raw","M1plus_raw","M2plus_raw"),
            .(model, term, moderator, slope = round(slope, 4),
              ci = sprintf("[%.4f, %.4f]", ci_low, ci_high),
              p_knha = round(p_knha, 4), p_perm = round(p_perm1000, 4),
              R2 = round(R2_pct, 1))], nrows = 40)
