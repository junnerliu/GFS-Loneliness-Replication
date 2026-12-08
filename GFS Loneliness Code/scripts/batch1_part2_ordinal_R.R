#!/usr/bin/env Rscript
# Batch 1 Part 2: T5 Ordinal Outcome Sensitivity (survey::svyolr on 11-category loneliness)
# Runs on M2 (N=125,754) and M1+ / M2+ (N=123,987).

suppressPackageStartupMessages({
  library(data.table)
  library(survey)
  library(digest)
})

options(survey.lonely.psu = "certainty")

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1L) args[1] else getwd()
SRC_CSV <- file.path(ROOT, "data/gfs_all_countries_wave2.csv")
OUT_DIR <- file.path(ROOT, "R1_analysis/outputs")
LOG_DIR <- file.path(ROOT, "R1_analysis/logs")

cols <- c("COUNTRY","WAVE_Y2","ANNUAL_WEIGHT_L2","ANNUAL_WEIGHT_R2","STRATA","PSU",
          "PEOPLE_HELP_Y1","CLOSE_TO_Y1","LONELY_Y1","LONELY_Y2","MENTAL_HEALTH_Y1",
          "AGE_Y1","GENDER","EDUCATION_3_Y1","INCOME_FEELINGS_Y1","CONTENT_Y1","SAT_RELATNSHP_Y1",
          "MARITAL_STATUS_Y1","NUM_HOUSEHOLD_Y1","NUM_CHILDREN_Y1")
d <- fread(SRC_CSV, select = cols, colClasses = "character")
for (v in setdiff(cols, c("STRATA","PSU"))) set(d, j = v, value = suppressWarnings(as.numeric(d[[v]])))
d[STRATA == "", STRATA := NA]; d[PSU == "", PSU := NA]

COUNTRY_MAP <- c(
  `1`="Argentina", `2`="Australia", `3`="Brazil", `4`="Egypt", `5`="Germany",
  `6`="India", `7`="Indonesia", `8`="Israel", `9`="Japan", `10`="Kenya",
  `11`="Mexico", `12`="Nigeria", `13`="Philippines", `14`="Poland", `16`="South Africa",
  `17`="Spain", `18`="Tanzania", `19`="Turkiye", `20`="United Kingdom", `22`="United States",
  `23`="Sweden", `24`="Hong Kong", `25`="China"
)

base_ok <- with(d,
  PEOPLE_HELP_Y1 %between% c(0,10) & CLOSE_TO_Y1 %in% 1:2 & LONELY_Y1 %between% c(0,10) &
  MENTAL_HEALTH_Y1 %between% c(0,10) & AGE_Y1 %between% c(18,99) & GENDER %in% 1:3 &
  EDUCATION_3_Y1 %in% 1:3 & INCOME_FEELINGS_Y1 %in% 1:4 & CONTENT_Y1 %between% c(0,10) &
  SAT_RELATNSHP_Y1 %between% c(0,10) & !is.na(ANNUAL_WEIGHT_R2) & ANNUAL_WEIGHT_R2 > 0 &
  !is.na(STRATA) & !is.na(PSU)
)
base_ok[is.na(base_ok)] <- FALSE
elig_125 <- base_ok & (d$WAVE_Y2 %in% 2) & (d$LONELY_Y2 %between% c(0,10)) &
            !is.na(d$ANNUAL_WEIGHT_L2) & (d$ANNUAL_WEIGHT_L2 > 0)
elig_125[is.na(elig_125)] <- FALSE

E125 <- copy(d[elig_125])
E125[, lonely_y1_sev := 10 - LONELY_Y1]
E125[, lonely_y2_sev := 10 - LONELY_Y2]
E125[, help_c := PEOPLE_HELP_Y1 - 5]
E125[, no_close := as.integer(CLOSE_TO_Y1 == 2)]
E125[, age10 := (AGE_Y1 - 45) / 10]
E125[, age10_sq := age10^2]

ext_ok <- (E125$MARITAL_STATUS_Y1 %in% 1:6) &
          !is.na(E125$NUM_HOUSEHOLD_Y1) & (E125$NUM_HOUSEHOLD_Y1 %between% c(1, 96)) &
          !is.na(E125$NUM_CHILDREN_Y1) & (E125$NUM_CHILDREN_Y1 %between% c(0, 97))
ext_ok[is.na(ext_ok)] <- FALSE
E124 <- copy(E125[ext_ok])
stopifnot(nrow(E124) == 123991L)
E124[, living_alone := as.integer(NUM_HOUSEHOLD_Y1 == 1 & NUM_CHILDREN_Y1 == 0)]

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
  data.table(
    k = k, log_or = mu, se_mhk = sehk,
    or = exp(mu), or_ci_low = exp(mu - tcrit * sehk), or_ci_high = exp(mu + tcrit * sehk),
    ci_low = mu - tcrit * sehk, ci_high = mu + tcrit * sehk,
    p_value = pval, tau2 = tau, I2_pct = i2,
    pi_low = mu - halfpi, pi_high = mu + halfpi
  )
}

run_svyolr <- function(dt, formula_obj, label) {
  rows <- list()
  for (cid in sort(unique(dt$COUNTRY))) {
    g <- copy(dt[COUNTRY == cid])
    g[, y_ord := ordered(lonely_y2_sev)]
    g[, GENDER_f := droplevels(factor(GENDER))]
    g[, EDU_f := droplevels(factor(EDUCATION_3_Y1))]
    g[, INC_f := droplevels(factor(INCOME_FEELINGS_Y1))]
    if ("MARITAL_STATUS_Y1" %in% names(g)) {
      lv <- c(2, setdiff(sort(unique(g$MARITAL_STATUS_Y1)), 2))
      g[, MAR_f := droplevels(factor(MARITAL_STATUS_Y1, levels = lv))]
    }
    des <- svydesign(id = ~PSU, strata = ~STRATA, weights = ~ANNUAL_WEIGHT_L2, data = g, nest = TRUE)
    fit <- tryCatch(
      svyolr(formula_obj, design = des, method = "logistic"),
      error = function(e) NULL
    )
    if (is.null(fit)) {
      for (tm in c("help_c", "no_close")) {
        rows[[length(rows)+1L]] <- data.table(model=label, country=unname(COUNTRY_MAP[as.character(cid)]),
                                              country_code=cid, n=nrow(g), term=tm, log_or=NA_real_, se=NA_real_, converged=FALSE)
      }
      next
    }
    cf <- coef(fit); vc <- vcov(fit)
    for (tm in c("help_c", "no_close")) {
      rows[[length(rows)+1L]] <- data.table(
        model = label, country = unname(COUNTRY_MAP[as.character(cid)]),
        country_code = cid, n = nrow(g), term = tm,
        log_or = unname(cf[tm]), se = sqrt(unname(vc[tm, tm])),
        converged = isTRUE(fit$convergence == 0)
      )
    }
    cat(sprintf("  [%s] %02d %-15s done (conv=%s)\n", label, cid, COUNTRY_MAP[as.character(cid)], fit$convergence == 0))
  }
  rbindlist(rows)
}

f_M2_ord  <- y_ord ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + GENDER_f + EDU_f + INC_f
f_M1p_ord <- y_ord ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone
f_M2p_ord <- y_ord ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone

ord_byc <- rbindlist(list(
  run_svyolr(E125, f_M2_ord,  "M2_svyolr"),
  run_svyolr(E124, f_M1p_ord, "M1plus_svyolr"),
  run_svyolr(E124, f_M2p_ord, "M2plus_svyolr")
))
ord_meta <- ord_byc[!is.na(log_or) & !is.na(se) & se > 0, meta_pm_mhk(log_or, se), by = .(model, term)]
fwrite(ord_byc,  file.path(OUT_DIR, "T5_ordinal_svyolr_by_country.csv"))
fwrite(ord_meta, file.path(OUT_DIR, "T5_ordinal_svyolr_meta.csv"))

cat("\n=== T5 ORDINAL LOGIT (svyolr) META SUMMARY ===\n")
print(ord_meta[, .(model, term, k, log_or = round(log_or, 4), or = round(or, 4),
                   or_ci = sprintf("[%.4f, %.4f]", or_ci_low, or_ci_high),
                   I2 = round(I2_pct, 1), p = signif(p_value, 3))])

# Proportional-odds direction consistency check at 3 pre-specified thresholds (>=3, >=5, >=7)
run_thresh_logit <- function(dt, rhs_str, label, cutoffs = c(3L, 5L, 7L)) {
  rows <- list()
  for (cut_v in cutoffs) {
    form_c <- as.formula(paste0("y_bin ~ ", rhs_str))
    for (cid in sort(unique(dt$COUNTRY))) {
      g <- copy(dt[COUNTRY == cid])
      g[, y_bin := as.integer(lonely_y2_sev >= cut_v)]
      g[, GENDER_f := droplevels(factor(GENDER))]
      g[, EDU_f := droplevels(factor(EDUCATION_3_Y1))]
      g[, INC_f := droplevels(factor(INCOME_FEELINGS_Y1))]
      if ("MARITAL_STATUS_Y1" %in% names(g)) {
        lv <- c(2, setdiff(sort(unique(g$MARITAL_STATUS_Y1)), 2))
        g[, MAR_f := droplevels(factor(MARITAL_STATUS_Y1, levels = lv))]
      }
      des <- svydesign(id = ~PSU, strata = ~STRATA, weights = ~ANNUAL_WEIGHT_L2, data = g, nest = TRUE)
      fit <- suppressWarnings(svyglm(form_c, design = des, family = quasibinomial()))
      cf <- coef(fit); vc <- vcov(fit)
      for (tm in c("help_c", "no_close")) {
        rows[[length(rows)+1L]] <- data.table(
          model = label, cutoff = paste0(">=", cut_v), country_code = cid,
          country = unname(COUNTRY_MAP[as.character(cid)]), term = tm,
          log_or = unname(cf[tm]), se = sqrt(unname(vc[tm, tm]))
        )
      }
    }
  }
  rbindlist(rows)
}

rhs_M2  <- "lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + GENDER_f + EDU_f + INC_f"
rhs_M1p <- "lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq + help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone"

thr_byc <- rbindlist(list(
  run_thresh_logit(E125, rhs_M2,  "M2_thresh_logit"),
  run_thresh_logit(E124, rhs_M1p, "M1plus_thresh_logit")
))
thr_meta <- thr_byc[!is.na(log_or) & !is.na(se) & se > 0, meta_pm_mhk(log_or, se), by = .(model, cutoff, term)]
fwrite(thr_byc,  file.path(OUT_DIR, "T5_ordinal_threshold_check_by_country.csv"))
fwrite(thr_meta, file.path(OUT_DIR, "T5_ordinal_threshold_check_meta.csv"))

cat("\n=== T5 PROPORTIONAL-ODDS DIRECTION CHECK (THRESHOLDS >=3, >=5, >=7) ===\n")
print(thr_meta[, .(model, cutoff, term, log_or = round(log_or, 4), or = round(or, 4),
                   or_ci = sprintf("[%.4f, %.4f]", or_ci_low, or_ci_high), p = signif(p_value, 3))])

