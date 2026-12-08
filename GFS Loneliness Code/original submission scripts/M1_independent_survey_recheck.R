#!/usr/bin/env Rscript
# R survey INDEPENDENT replication for the NEW M1 (core resource) model only.
# Adapted from the archived validated M2 R script, using identical 125754-person eligibility.
# IMPORTANT: THIS NEW M1 R SCRIPT HAS NOT YET BEEN EXECUTED; author to run on Mac.
# Does not re-fit M2.
# Usage: Rscript independent_survey_recheck.R gfs_all_countries_wave2.csv output_dir [corrected_complete_country.csv]
# Source outcome is ORIGINAL GFS LONELY (0=Always, 10=Never); reverse signs for severity.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) stop('Usage: Rscript independent_survey_recheck.R source.csv output_dir [reference.csv]')
if (!requireNamespace('survey', quietly = TRUE)) stop('The R package "survey" is required. Run install.packages("survey") first.')
source_file <- normalizePath(args[[1L]], mustWork = TRUE)
out_dir <- args[[2L]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
ref_file <- if (length(args) >= 3L) args[[3L]] else NA_character_
options(survey.lonely.psu = 'certainty', survey.adjust.domain.lonely = TRUE)

vars <- c('COUNTRY', 'WAVE_Y2', 'ANNUAL_WEIGHT_L2', 'ANNUAL_WEIGHT_R2', 'STRATA', 'PSU',
          'PEOPLE_HELP_Y1', 'CLOSE_TO_Y1', 'LONELY_Y1', 'LONELY_Y2',
          'MENTAL_HEALTH_Y1', 'AGE_Y1', 'GENDER', 'EDUCATION_3_Y1',
          'INCOME_FEELINGS_Y1', 'CONTENT_Y1', 'SAT_RELATNSHP_Y1')
if (requireNamespace('data.table', quietly = TRUE)) {
  dat <- as.data.frame(data.table::fread(source_file, select = vars, na.strings = c('', 'NA'), showProgress = FALSE))
} else {
  message('data.table not installed; using base read.csv (may take longer).')
  raw <- utils::read.csv(source_file, check.names = FALSE, strip.white = TRUE,
                         na.strings = c('', 'NA'), stringsAsFactors = FALSE)
  if (!all(vars %in% names(raw))) stop('Missing required source columns: ', paste(setdiff(vars, names(raw)), collapse = ', '))
  dat <- raw[, vars, drop = FALSE]
  rm(raw)
}
if (!all(vars %in% names(dat))) stop('Missing required source columns: ', paste(setdiff(vars, names(dat)), collapse = ', '))
for (v in setdiff(vars, c('STRATA', 'PSU'))) {
  dat[[v]] <- suppressWarnings(as.numeric(as.character(dat[[v]])))
}
keep <- with(dat,
  PEOPLE_HELP_Y1 >= 0 & PEOPLE_HELP_Y1 <= 10 &
  CLOSE_TO_Y1 %in% c(1, 2) &
  LONELY_Y1 >= 0 & LONELY_Y1 <= 10 &
  LONELY_Y2 >= 0 & LONELY_Y2 <= 10 &
  MENTAL_HEALTH_Y1 >= 0 & MENTAL_HEALTH_Y1 <= 10 &
  AGE_Y1 >= 18 & AGE_Y1 <= 99 &
  GENDER %in% c(1, 2, 3) &
  EDUCATION_3_Y1 %in% c(1, 2, 3) &
  INCOME_FEELINGS_Y1 %in% c(1, 2, 3, 4) &
  CONTENT_Y1 >= 0 & CONTENT_Y1 <= 10 &
  SAT_RELATNSHP_Y1 >= 0 & SAT_RELATNSHP_Y1 <= 10 &
  WAVE_Y2 == 2 & ANNUAL_WEIGHT_L2 > 0 & ANNUAL_WEIGHT_R2 > 0 &
  !is.na(STRATA) & !is.na(PSU))
keep[is.na(keep)] <- FALSE
eligible <- dat[keep, , drop = FALSE]
message('N eligible = ', nrow(eligible), '; populations = ', length(unique(eligible$COUNTRY)))
if (nrow(eligible) != 125754L) stop('FAILED SAMPLE ASSERTION: expected 125754, observed ', nrow(eligible))
if (length(unique(eligible$COUNTRY)) != 23L) stop('FAILED COUNTRY ASSERTION: expected 23, observed ', length(unique(eligible$COUNTRY)))

names_cntry <- c('1'='Argentina', '2'='Australia', '3'='Brazil', '4'='Egypt',
                 '5'='Germany', '6'='India', '7'='Indonesia', '8'='Israel',
                 '9'='Japan', '10'='Kenya', '11'='Mexico', '12'='Nigeria',
                 '13'='Philippines', '14'='Poland', '16'='South Africa',
                 '17'='Spain', '18'='Tanzania', '19'='Turkiye',
                 '20'='United Kingdom', '22'='United States', '23'='Sweden',
                 '24'='Hong Kong', '25'='China')
eligible$help_c <- eligible$PEOPLE_HELP_Y1 - 5
eligible$no_close <- as.integer(eligible$CLOSE_TO_Y1 == 2)
eligible$age10 <- (eligible$AGE_Y1 - 45) / 10
eligible$age10_sq <- eligible$age10 ^ 2

by_country <- list()
checks <- list()
for (cid in sort(unique(eligible$COUNTRY))) {
  g <- eligible[eligible$COUNTRY == cid, , drop = FALSE]
  g$GENDER <- factor(g$GENDER)
  g$EDUCATION_3_Y1 <- factor(g$EDUCATION_3_Y1)
  g$INCOME_FEELINGS_Y1 <- factor(g$INCOME_FEELINGS_Y1)
  des <- survey::svydesign(id = ~PSU, strata = ~STRATA,
                           weights = ~ANNUAL_WEIGHT_L2, data = g, nest = TRUE)
  fit <- survey::svyglm(
    LONELY_Y2 ~ LONELY_Y1 + MENTAL_HEALTH_Y1 + age10 + age10_sq +
      help_c + no_close +
      GENDER + EDUCATION_3_Y1 + INCOME_FEELINGS_Y1,
    design = des, family = stats::gaussian())
  country_name <- unname(names_cntry[as.character(cid)])
  if (is.na(country_name)) stop('Unmapped country code ', cid)
  betas <- stats::coef(fit)
  cov_mat <- stats::vcov(fit)
  for (term in c('help_c', 'no_close')) {
    if (is.na(betas[term]) || is.na(cov_mat[term, term])) stop('NA beta/SE in ', country_name, ' for ', term)
    by_country[[length(by_country) + 1L]] <- data.frame(
      country = country_name, country_code = cid, term = term, n = nrow(g),
      beta_original = unname(betas[term]), SE_survey = sqrt(unname(cov_mat[term, term])),
      beta_severity = -unname(betas[term]), stringsAsFactors = FALSE)
  }
  checks[[length(checks) + 1L]] <- data.frame(
    country = country_name, country_code = cid, n = nrow(g),
    design_df = survey::degf(des), parameters = length(betas),
    strata = length(unique(g$STRATA)), psus = nrow(unique(g[, c('STRATA', 'PSU')])),
    stringsAsFactors = FALSE)
  message(sprintf('%02d %-18s n=%6d design df=%d', cid, country_name, nrow(g), survey::degf(des)))
}
country_df <- do.call(rbind, by_country)
country_check <- do.call(rbind, checks)
utils::write.csv(country_df, file.path(out_dir, 'M1_R_survey_by_country.csv'), row.names = FALSE)
utils::write.csv(country_check, file.path(out_dir, 'M1_R_design_check.csv'), row.names = FALSE)
if (nrow(country_df) != 46L) stop('FAILED ESTIMATE COUNT: expected 46, observed ', nrow(country_df))

# Paule-Mandel random-effects meta-analysis with modified Hartung-Knapp variance:
# implemented in base R to avoid a separate dependency and match the archived Python definition.
meta_pm_mhk <- function(beta, se) {
  k <- length(beta)
  v <- se ^ 2
  qm <- function(tau2) {
    w <- 1 / (v + tau2)
    mu <- sum(w * beta) / sum(w)
    sum(w * (beta - mu) ^ 2)
  }
  if (qm(0) <= k - 1) {
    tau2 <- 0
  } else {
    upper <- 0.01
    while (qm(upper) > k - 1) {
      upper <- upper * 2
      if (upper > 1e7) stop('Paule-Mandel root not bounded')
    }
    tau2 <- stats::uniroot(function(t2) qm(t2) - (k - 1), c(0, upper), tol = 1e-12)$root
  }
  w <- 1 / (v + tau2)
  mu <- sum(w * beta) / sum(w)
  q_re <- sum(w * (beta - mu) ^ 2)
  se_mhk <- sqrt(max(1, q_re / (k - 1)) / sum(w))
  tcrit <- stats::qt(.975, k - 1)
  fixedw <- 1 / v
  fixedmu <- sum(fixedw * beta) / sum(fixedw)
  q0 <- sum(fixedw * (beta - fixedmu) ^ 2)
  i2 <- if (q0 > 0) 100 * max(0, (q0 - (k - 1)) / q0) else 0
  picrit <- stats::qt(.975, k - 2)
  c(k = k, meta_beta_original = mu, se_modified_HK = se_mhk,
    CI_original_low = mu - tcrit * se_mhk,
    CI_original_high = mu + tcrit * se_mhk,
    tau2_PM = tau2, I2_pct = i2,
    PI_original_low = mu - picrit * sqrt(tau2 + se_mhk ^ 2),
    PI_original_high = mu + picrit * sqrt(tau2 + se_mhk ^ 2))
}
meta_data <- list()
for (term in c('help_c', 'no_close')) {
  x <- country_df[country_df$term == term, ]
  re <- meta_pm_mhk(x$beta_original, x$SE_survey)
  meta_data[[length(meta_data) + 1L]] <- data.frame(
    term = term, as.list(re),
    beta_severity = -unname(re['meta_beta_original']),
    CI_severity_low = -unname(re['CI_original_high']),
    CI_severity_high = -unname(re['CI_original_low']),
    stringsAsFactors = FALSE)
}
meta_df <- do.call(rbind, meta_data)
utils::write.csv(meta_df, file.path(out_dir, 'M1_R_survey_meta.csv'), row.names = FALSE)

if (!is.na(ref_file) && file.exists(ref_file)) {
  prev <- utils::read.csv(ref_file, check.names = FALSE, stringsAsFactors = FALSE)
  if (!all(c('country', 'term', 'beta_original', 'SE_taylor_python') %in% names(prev))) {
    stop('Python reference must have columns country, term, beta_original, SE_taylor_python.')
  }
  comp <- merge(country_df,
                prev[, c('country', 'term', 'beta_original', 'SE_taylor_python')],
                by=c('country','term'), all=TRUE,
                suffixes=c('_R','_Python'))
  if (nrow(comp) != 46L || anyNA(comp)) stop('M1 R/Python matching incomplete.')
  comp$diff_beta <- comp$beta_original_R - comp$beta_original_Python
  comp$diff_se <- comp$SE_survey - comp$SE_taylor_python
  utils::write.csv(comp, file.path(out_dir, 'M1_R_vs_Python_country_comparison.csv'), row.names=FALSE)
  message(sprintf('M1 max absolute beta difference: %.10g', max(abs(comp$diff_beta))))
  message(sprintf('M1 max absolute SE difference: %.10g', max(abs(comp$diff_se))))
  if (max(abs(comp$diff_beta)) > 1e-6 || max(abs(comp$diff_se)) > 1e-4) {
    stop('M1 R/Python cross-software comparison exceeds validation thresholds.')
  }
}
message('M1 R SURVEY DONE; verify output files and preserve Mac terminal log.')
message('M1 uses original GFS loneliness direction. Severity coefficients are sign-reversed.')
