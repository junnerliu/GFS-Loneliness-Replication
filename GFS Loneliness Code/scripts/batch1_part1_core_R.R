#!/usr/bin/env Rscript
# Batch 1 Part 1: Core R Analysis (T1, T2, T3, T4, T5-EIV, T6-Holm)
# Strictly follows Phase2_SAP.md. Does NOT modify any original data or outputs.

suppressPackageStartupMessages({
  library(data.table)
  library(survey)
  library(digest)
  library(jsonlite)
})

options(survey.lonely.psu = "certainty")

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1L) args[1] else getwd()
SRC_CSV <- file.path(ROOT, "data/gfs_all_countries_wave2.csv")
OUT_DIR <- file.path(ROOT, "R1_analysis/outputs")
LOG_DIR <- file.path(ROOT, "R1_analysis/logs")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(LOG_DIR, recursive = TRUE, showWarnings = FALSE)

# 1. Verify source SHA256
expected_sha <- "3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47"
actual_sha <- digest(file = SRC_CSV, algo = "sha256")
stopifnot(identical(actual_sha, expected_sha))
cat("[OK] Source CSV SHA256 verified:", actual_sha, "\n")

# 2. Load data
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
d[, country := unname(COUNTRY_MAP[as.character(COUNTRY)])]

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
stopifnot(nrow(E125) == 125754L, uniqueN(E125$COUNTRY) == 23L)

# Reverse-coded loneliness severity (0 = never, 10 = always)
E125[, lonely_y1_sev := 10 - LONELY_Y1]
E125[, lonely_y2_sev := 10 - LONELY_Y2]
E125[, help_c := PEOPLE_HELP_Y1 - 5]
E125[, no_close := as.integer(CLOSE_TO_Y1 == 2)]
E125[, interaction_5 := help_c * no_close]
E125[, age10 := (AGE_Y1 - 45) / 10]
E125[, age10_sq := age10^2]
E125[, help_cat := factor(
  fifelse(PEOPLE_HELP_Y1 <= 4, "0-4",
  fifelse(PEOPLE_HELP_Y1 <= 6, "5-6",
  fifelse(PEOPLE_HELP_Y1 <= 8, "7-8",
  fifelse(PEOPLE_HELP_Y1 == 9, "9", "10")))),
  levels = c("10", "9", "7-8", "5-6", "0-4")
)]

# Extended complete-case sample (N = 123,991; NUM_CHILDREN_Y1 top-code is 97 = 97+)
ext_ok <- (E125$MARITAL_STATUS_Y1 %in% 1:6) &
          !is.na(E125$NUM_HOUSEHOLD_Y1) & (E125$NUM_HOUSEHOLD_Y1 %between% c(1, 96)) &
          !is.na(E125$NUM_CHILDREN_Y1) & (E125$NUM_CHILDREN_Y1 %between% c(0, 97))
ext_ok[is.na(ext_ok)] <- FALSE
E124 <- copy(E125[ext_ok])
stopifnot(nrow(E124) == 123991L, uniqueN(E124$COUNTRY) == 23L)

E124[, living_alone := as.integer(NUM_HOUSEHOLD_Y1 == 1 & NUM_CHILDREN_Y1 == 0)]
E124[, hh_total := NUM_HOUSEHOLD_Y1 + NUM_CHILDREN_Y1]
E124[, hh_size_cat := factor(
  fifelse(hh_total == 1, "1",
  fifelse(hh_total == 2, "2",
  fifelse(hh_total <= 4, "3-4", "5+"))),
  levels = c("2", "1", "3-4", "5+")
)]

cat(sprintf("[OK] Samples built: E125 = %d, E124 = %d (loss = %d, %.2f%%)\n",
            nrow(E125), nrow(E124), nrow(E125) - nrow(E124), 100 * (1 - nrow(E124)/nrow(E125))))

# 3. Helper functions
w_sd <- function(x, w) {
  m <- sum(w * x) / sum(w)
  sqrt(sum(w * (x - m)^2) / sum(w))
}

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
    k = k, beta = mu, se_mhk = sehk,
    ci_low = mu - tcrit * sehk, ci_high = mu + tcrit * sehk,
    p_value = pval, tau2 = tau, I2_pct = i2,
    pi_low = mu - halfpi, pi_high = mu + halfpi
  )
}

prep_country <- function(dt_c) {
  g <- copy(dt_c)
  g[, GENDER_f := droplevels(factor(GENDER))]
  g[, EDU_f := droplevels(factor(EDUCATION_3_Y1))]
  g[, INC_f := droplevels(factor(INCOME_FEELINGS_Y1))]
  if ("MARITAL_STATUS_Y1" %in% names(g)) {
    # Reference = 2 (Married)
    lv <- unique(g$MARITAL_STATUS_Y1)
    lv <- c(2, setdiff(sort(lv), 2))
    g[, MAR_f := droplevels(factor(MARITAL_STATUS_Y1, levels = lv))]
  }
  w <- g$ANNUAL_WEIGHT_L2
  mh <- sum(w * g$PEOPLE_HELP_Y1) / sum(w)
  g[, help_c_mean := PEOPLE_HELP_Y1 - mh]
  g[, help_c_mean_sq := help_c_mean^2]
  g[, interaction_mean := help_c_mean * no_close]
  # Standardized variables (within-population L2-weighted SD)
  sd_y2 <- w_sd(g$lonely_y2_sev, w)
  sd_y1 <- w_sd(g$lonely_y1_sev, w)
  sd_h  <- w_sd(g$PEOPLE_HELP_Y1, w)
  g[, y2_z := lonely_y2_sev / sd_y2]
  g[, y1_z := lonely_y1_sev / sd_y1]
  g[, help_z := PEOPLE_HELP_Y1 / sd_h]
  attr(g, "sds") <- c(sd_y2 = sd_y2, sd_y1 = sd_y1, sd_h = sd_h, mean_h = mh)
  g
}

fit_svy_by_country <- function(dt, formula_obj, terms, model_label) {
  rows <- list()
  for (cid in sort(unique(dt$COUNTRY))) {
    g <- prep_country(dt[COUNTRY == cid])
    des <- svydesign(id = ~PSU, strata = ~STRATA, weights = ~ANNUAL_WEIGHT_L2, data = g, nest = TRUE)
    fit <- svyglm(formula_obj, design = des, family = gaussian())
    cf <- coef(fit); vc <- vcov(fit)
    for (tm in terms) {
      if (tm %in% names(cf)) {
        b <- unname(cf[tm]); s <- sqrt(unname(vc[tm, tm]))
      } else {
        b <- NA_real_; s <- NA_real_
      }
      rows[[length(rows) + 1L]] <- data.table(
        model = model_label, country = unname(COUNTRY_MAP[as.character(cid)]),
        country_code = cid, n = nrow(g), term = tm, beta = b, se = s
      )
    }
  }
  rbindlist(rows)
}

summarize_meta <- function(byc_dt) {
  byc_dt[!is.na(beta) & !is.na(se) & se > 0, meta_pm_mhk(beta, se), by = .(model, term)]
}

# ==============================================================================
# T1 & T2: Unstandardized & Standardized M1, M2, M1+, M2+, plus hh_size_cat & India check
# ==============================================================================
cat("\n--- Running T1 & T2: M1, M2, M1+, M2+ (raw & standardized) ---\n")

f_M1_raw  <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             help_c + no_close + GENDER_f + EDU_f + INC_f
f_M2_raw  <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + GENDER_f + EDU_f + INC_f
f_M1p_raw <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone
f_M2p_raw <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone

f_M1p_hh  <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + hh_size_cat
f_M2p_hh  <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + GENDER_f + EDU_f + INC_f + MAR_f + hh_size_cat

f_M1_std  <- y2_z ~ y1_z + MENTAL_HEALTH_Y1 + age10 + age10_sq + help_z + no_close + GENDER_f + EDU_f + INC_f
f_M2_std  <- y2_z ~ y1_z + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_z + no_close + GENDER_f + EDU_f + INC_f
f_M1p_std <- y2_z ~ y1_z + MENTAL_HEALTH_Y1 + age10 + age10_sq + help_z + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone
f_M2p_std <- y2_z ~ y1_z + MENTAL_HEALTH_Y1 + age10 + age10_sq + CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_z + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone

raw_list <- list(
  fit_svy_by_country(E125, f_M1_raw,  c("help_c","no_close","lonely_y1_sev"), "M1_raw"),
  fit_svy_by_country(E125, f_M2_raw,  c("help_c","no_close","lonely_y1_sev"), "M2_raw"),
  fit_svy_by_country(E124, f_M1_raw,  c("help_c","no_close","lonely_y1_sev"), "M1_on_E124_raw"),
  fit_svy_by_country(E124, f_M2_raw,  c("help_c","no_close","lonely_y1_sev"), "M2_on_E124_raw"),
  fit_svy_by_country(E124, f_M1p_raw, c("help_c","no_close","lonely_y1_sev","living_alone"), "M1plus_raw"),
  fit_svy_by_country(E124, f_M2p_raw, c("help_c","no_close","lonely_y1_sev","living_alone"), "M2plus_raw"),
  fit_svy_by_country(E124, f_M1p_hh,  c("help_c","no_close"), "M1plus_hhcat_raw"),
  fit_svy_by_country(E124, f_M2p_hh,  c("help_c","no_close"), "M2plus_hhcat_raw")
)
core_raw_byc <- rbindlist(raw_list)
core_raw_meta <- summarize_meta(core_raw_byc)

std_list <- list(
  fit_svy_by_country(E125, f_M1_std,  c("help_z","no_close","y1_z"), "M1_std"),
  fit_svy_by_country(E125, f_M2_std,  c("help_z","no_close","y1_z"), "M2_std"),
  fit_svy_by_country(E124, f_M1p_std, c("help_z","no_close","y1_z"), "M1plus_std"),
  fit_svy_by_country(E124, f_M2p_std, c("help_z","no_close","y1_z"), "M2plus_std")
)
core_std_byc <- rbindlist(std_list)
core_std_meta <- summarize_meta(core_std_byc)

# Holm-Bonferroni correction on 4 primary focal tests (M1plus & M2plus x help_c, no_close) and M1/M2
prim4 <- core_raw_meta[model %in% c("M1plus_raw","M2plus_raw") & term %in% c("help_c","no_close")]
prim4[, p_holm_4 := p.adjust(p_value, method = "holm")]
orig4 <- core_raw_meta[model %in% c("M1_raw","M2_raw") & term %in% c("help_c","no_close")]
orig4[, p_holm_4 := p.adjust(p_value, method = "holm")]

fwrite(core_raw_byc,  file.path(OUT_DIR, "T1_T2_core_raw_by_country.csv"))
fwrite(core_raw_meta, file.path(OUT_DIR, "T1_T2_core_raw_meta.csv"))
fwrite(core_std_byc,  file.path(OUT_DIR, "T1_core_std_by_country.csv"))
fwrite(core_std_meta, file.path(OUT_DIR, "T1_core_std_meta.csv"))
fwrite(rbind(prim4, orig4), file.path(OUT_DIR, "T6_holm_multiplicity.csv"))

# India sparse living_alone diagnostic (COUNTRY == 6)
g_in <- prep_country(E124[COUNTRY == 6])
des_in <- svydesign(id = ~PSU, strata = ~STRATA, weights = ~ANNUAL_WEIGHT_L2, data = g_in, nest = TRUE)
f_M1p_noalone <- update(f_M1p_raw, . ~ . - living_alone)
f_M2p_noalone <- update(f_M2p_raw, . ~ . - living_alone)
in_models <- list(
  M1p_with_alone = svyglm(f_M1p_raw, design = des_in),
  M1p_marital_only = svyglm(f_M1p_noalone, design = des_in),
  M1p_hh_cat = svyglm(f_M1p_hh, design = des_in),
  M2p_with_alone = svyglm(f_M2p_raw, design = des_in),
  M2p_marital_only = svyglm(f_M2p_noalone, design = des_in),
  M2p_hh_cat = svyglm(f_M2p_hh, design = des_in)
)
india_diag <- rbindlist(lapply(names(in_models), function(mn) {
  fit <- in_models[[mn]]; cf <- coef(fit); vc <- vcov(fit)
  data.table(
    spec = mn, n_india = nrow(g_in), n_living_alone = sum(g_in$living_alone),
    help_beta = unname(cf["help_c"]), help_se = sqrt(unname(vc["help_c","help_c"])),
    noclose_beta = unname(cf["no_close"]), noclose_se = sqrt(unname(vc["no_close","no_close"])),
    alone_beta = if ("living_alone" %in% names(cf)) unname(cf["living_alone"]) else NA_real_,
    alone_se = if ("living_alone" %in% names(cf)) sqrt(unname(vc["living_alone","living_alone"])) else NA_real_
  )
}))
fwrite(india_diag, file.path(OUT_DIR, "T2_india_living_alone_diagnostic.csv"))

# ==============================================================================
# T3: Non-linearity in help (quadratic & categorical) + M3 recentered at sample mean
# ==============================================================================
cat("--- Running T3: Help non-linearity & M3 recentered ---\n")

f_M2_quad  <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
              CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c_mean + help_c_mean_sq + no_close + GENDER_f + EDU_f + INC_f
f_M1p_quad <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
              help_c_mean + help_c_mean_sq + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone
f_M2_cat   <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
              CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_cat + no_close + GENDER_f + EDU_f + INC_f
f_M1p_cat  <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
              help_cat + no_close + GENDER_f + EDU_f + INC_f + MAR_f + living_alone

cat_terms <- c("help_cat9", "help_cat7-8", "help_cat5-6", "help_cat0-4")
nonlin_byc <- rbindlist(list(
  fit_svy_by_country(E125, f_M2_quad,  c("help_c_mean","help_c_mean_sq"), "M2_quad"),
  fit_svy_by_country(E124, f_M1p_quad, c("help_c_mean","help_c_mean_sq"), "M1plus_quad"),
  fit_svy_by_country(E125, f_M2_cat,   cat_terms, "M2_cat"),
  fit_svy_by_country(E124, f_M1p_cat,  cat_terms, "M1plus_cat")
))
nonlin_meta <- summarize_meta(nonlin_byc)
fwrite(nonlin_byc,  file.path(OUT_DIR, "T3_nonlinearity_by_country.csv"))
fwrite(nonlin_meta, file.path(OUT_DIR, "T3_nonlinearity_meta.csv"))

# M3 recentered at within-population weighted mean vs original centering at 5
f_M3_orig <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + interaction_5 + GENDER_f + EDU_f + INC_f
f_M3_mean <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
             CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c_mean + no_close + interaction_mean + GENDER_f + EDU_f + INC_f
f_M3p_mean <- lonely_y2_sev ~ lonely_y1_sev + MENTAL_HEALTH_Y1 + age10 + age10_sq +
              CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c_mean + no_close + interaction_mean + GENDER_f + EDU_f + INC_f + MAR_f + living_alone

m3_byc <- rbindlist(list(
  fit_svy_by_country(E125, f_M3_orig,  c("help_c","no_close","interaction_5"), "M3_center5"),
  fit_svy_by_country(E125, f_M3_mean,  c("help_c_mean","no_close","interaction_mean"), "M3_centerMean"),
  fit_svy_by_country(E124, f_M3p_mean, c("help_c_mean","no_close","interaction_mean"), "M3plus_centerMean")
))
m3_meta <- summarize_meta(m3_byc)
fwrite(m3_byc,  file.path(OUT_DIR, "T3_M3_recentered_by_country.csv"))
fwrite(m3_meta, file.path(OUT_DIR, "T3_M3_recentered_meta.csv"))

# ==============================================================================
# T4: M1->M2 attenuation under fixed common meta-analytic weights & paired within-country diff
# ==============================================================================
cat("--- Running T4: Fixed common weights & exact paired M1-M2 difference ---\n")

paired_diff_pair <- function(dt, f_small, f_large, label) {
  rows <- list()
  for (cid in sort(unique(dt$COUNTRY))) {
    g <- prep_country(dt[COUNTRY == cid])
    w <- g$ANNUAL_WEIGHT_L2; sw <- sqrt(w)
    # Fit both WLS models
    X1 <- model.matrix(f_small, data = g); y <- g$lonely_y2_sev
    X2 <- model.matrix(f_large, data = g)
    b1 <- lm.fit(X1 * sw, y * sw)$coefficients; r1 <- y - as.vector(X1 %*% b1)
    b2 <- lm.fit(X2 * sw, y * sw)$coefficients; r2 <- y - as.vector(X2 %*% b2)
    B1 <- solve(crossprod(X1 * sw)); B2 <- solve(crossprod(X2 * sw))
    # Influence functions for help_c and no_close: psi_i = w_i * r_i * (X_i %*% B)[, j]
    for (tm in c("help_c", "no_close")) {
      j1 <- match(tm, colnames(X1)); j2 <- match(tm, colnames(X2))
      psi1 <- as.vector((X1 %*% B1[, j1]) * (w * r1))
      psi2 <- as.vector((X2 %*% B2[, j2]) * (w * r2))
      dpsi <- psi1 - psi2
      # Aggregate by (STRATA, PSU) and compute certainty-lonely-PSU variance
      pdt <- data.table(st = g$STRATA, psu = g$PSU, u = dpsi)[, .(u = sum(u)), by = .(st, psu)]
      var_d <- 0
      for (st_u in split(pdt$u, pdt$st)) {
        nh <- length(st_u)
        if (nh < 2L) next
        var_d <- var_d + (nh / (nh - 1)) * sum((st_u - mean(st_u))^2)
      }
      rows[[length(rows) + 1L]] <- data.table(
        comparison = label, country = unname(COUNTRY_MAP[as.character(cid)]),
        country_code = cid, term = tm,
        beta_small = unname(b1[j1]), beta_large = unname(b2[j2]),
        diff_beta = unname(b1[j1] - b2[j2]), diff_se = sqrt(var_d)
      )
    }
  }
  rbindlist(rows)
}

t4_125 <- paired_diff_pair(E125, f_M1_raw,  f_M2_raw,  "M1_minus_M2_E125")
t4_124 <- paired_diff_pair(E124, f_M1p_raw, f_M2p_raw, "M1plus_minus_M2plus_E124")
t4_byc <- rbind(t4_125, t4_124)
t4_paired_meta <- t4_byc[, meta_pm_mhk(diff_beta, diff_se), by = .(comparison, term)]

# Fixed common meta-analytic weights comparison (M1 vs M2 on E125)
fixed_w_rows <- list()
for (tm in c("help_c", "no_close")) {
  d1 <- core_raw_byc[model == "M1_raw" & term == tm][order(country_code)]
  d2 <- core_raw_byc[model == "M2_raw" & term == tm][order(country_code)]
  tau1 <- core_raw_meta[model == "M1_raw" & term == tm, tau2]
  tau2 <- core_raw_meta[model == "M2_raw" & term == tm, tau2]
  w1 <- 1 / (d1$se^2 + tau1); w1 <- w1 / sum(w1)
  w2 <- 1 / (d2$se^2 + tau2); w2 <- w2 / sum(w2)
  fixed_w_rows[[length(fixed_w_rows) + 1L]] <- data.table(
    term = tm,
    M1_own_w = sum(w1 * d1$beta), M2_own_w = sum(w2 * d2$beta), diff_own_w = sum(w1 * d1$beta) - sum(w2 * d2$beta),
    M1_at_M2w = sum(w2 * d1$beta), M2_at_M2w = sum(w2 * d2$beta), diff_at_M2w = sum(w2 * (d1$beta - d2$beta)),
    M1_at_M1w = sum(w1 * d1$beta), M2_at_M1w = sum(w1 * d2$beta), diff_at_M1w = sum(w1 * (d1$beta - d2$beta))
  )
}
t4_fixed_w <- rbindlist(fixed_w_rows)
fwrite(t4_byc,         file.path(OUT_DIR, "T4_paired_diff_by_country.csv"))
fwrite(t4_paired_meta, file.path(OUT_DIR, "T4_paired_diff_meta.csv"))
fwrite(t4_fixed_w,     file.path(OUT_DIR, "T4_fixed_common_weights_M1_M2.csv"))

# ==============================================================================
# T5 Part A: Baseline loneliness measurement error sensitivity (Errors-in-Variables)
# ==============================================================================
cat("--- Running T5-EIV: Baseline loneliness reliability grid (1.0, 0.8, 0.7, 0.6) ---\n")

fit_eiv_by_country <- function(dt, formula_obj, rhos, label) {
  rows <- list()
  for (cid in sort(unique(dt$COUNTRY))) {
    g <- prep_country(dt[COUNTRY == cid])
    X <- model.matrix(formula_obj, data = g); y <- g$lonely_y2_sev
    w <- g$ANNUAL_WEIGHT_L2; sumw <- sum(w)
    j_y1 <- match("lonely_y1_sev", colnames(X))
    stopifnot(!is.na(j_y1))
    var_y1 <- w_sd(g$lonely_y1_sev, w)^2
    XtWX <- crossprod(X * sqrt(w))
    XtWy <- crossprod(X, w * y)
    p <- ncol(X)
    for (rho in rhos) {
      Delta <- matrix(0, p, p)
      Delta[j_y1, j_y1] <- sumw * (1 - rho) * var_y1
      A <- XtWX - Delta
      # Guard against non-PD if rho is very low
      ev_min <- min(eigen(A, symmetric = TRUE, only.values = TRUE)$values)
      if (ev_min <= 1e-8) {
        for (tm in c("help_c","no_close","lonely_y1_sev")) {
          rows[[length(rows)+1L]] <- data.table(model=label, rho=rho, country=unname(COUNTRY_MAP[as.character(cid)]),
                                                country_code=cid, term=tm, beta=NA_real_, se=NA_real_, pd_ok=FALSE)
        }
        next
      }
      bread <- solve(A)
      beta <- as.vector(bread %*% XtWy); names(beta) <- colnames(X)
      resid <- y - as.vector(X %*% beta)
      # Estimating equation score per respondent: w_i * (X_i * resid_i + e_{y1} * (1-rho)*var_y1 * beta_{y1})
      U <- X * (w * resid)
      U[, j_y1] <- U[, j_y1] + w * (1 - rho) * var_y1 * beta[j_y1]
      Udt <- cbind(data.table(st = g$STRATA, psu = g$PSU), as.data.table(U))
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
      se <- sqrt(diag(bread %*% meat %*% bread)); names(se) <- colnames(X)
      for (tm in c("help_c","no_close","lonely_y1_sev")) {
        rows[[length(rows)+1L]] <- data.table(model=label, rho=rho, country=unname(COUNTRY_MAP[as.character(cid)]),
                                              country_code=cid, term=tm, beta=unname(beta[tm]), se=unname(se[tm]), pd_ok=TRUE)
      }
    }
  }
  rbindlist(rows)
}

eiv_byc <- rbindlist(list(
  fit_eiv_by_country(E125, f_M2_raw,  c(1.0, 0.8, 0.7, 0.6), "M2_EIV"),
  fit_eiv_by_country(E124, f_M1p_raw, c(1.0, 0.8, 0.7, 0.6), "M1plus_EIV"),
  fit_eiv_by_country(E124, f_M2p_raw, c(1.0, 0.8, 0.7, 0.6), "M2plus_EIV")
))
eiv_meta <- eiv_byc[pd_ok == TRUE, meta_pm_mhk(beta, se), by = .(model, rho, term)]
fwrite(eiv_byc,  file.path(OUT_DIR, "T5_eiv_by_country.csv"))
fwrite(eiv_meta, file.path(OUT_DIR, "T5_eiv_meta.csv"))

# Save session info
writeLines(capture.output(sessionInfo()), file.path(LOG_DIR, "batch1_part1_R_sessionInfo.txt"))

cat("\n=== BATCH 1 PART 1 SUMMARY ===\n")
cat("\n[1] Core Raw Meta (help_c, no_close, lonely_y1_sev):\n")
print(core_raw_meta[term %in% c("help_c","no_close","lonely_y1_sev"),
                    .(model, term, beta = round(beta, 4), ci = sprintf("[%.4f, %.4f]", ci_low, ci_high),
                      I2 = round(I2_pct, 1), pi = sprintf("[%.4f, %.4f]", pi_low, pi_high))], nrows = 40)
cat("\n[2] Core Standardized Meta (help_z, no_close in Y2-SD, y1_z):\n")
print(core_std_meta[, .(model, term, beta = round(beta, 4), ci = sprintf("[%.4f, %.4f]", ci_low, ci_high),
                        I2 = round(I2_pct, 1), pi = sprintf("[%.4f, %.4f]", pi_low, pi_high))], nrows = 20)
cat("\n[3] Holm-Bonferroni Multiplicity:\n")
print(rbind(prim4, orig4)[, .(model, term, beta = round(beta, 4), p_raw = signif(p_value, 3), p_holm = signif(p_holm_4, 3))])
cat("\n[4] India Living Alone Diagnostic:\n")
print(india_diag[, .(spec, n_alone = n_living_alone, help_b = round(help_beta, 4), help_se = round(help_se, 4),
                     noclose_b = round(noclose_beta, 4), noclose_se = round(noclose_se, 4),
                     alone_b = round(alone_beta, 4), alone_se = round(alone_se, 4))])
cat("\n[5] Non-linearity Meta:\n")
print(nonlin_meta[, .(model, term, beta = round(beta, 4), ci = sprintf("[%.4f, %.4f]", ci_low, ci_high), p = signif(p_value, 3))])
cat("\n[6] M3 Recentered Meta:\n")
print(m3_meta[, .(model, term, beta = round(beta, 4), ci = sprintf("[%.4f, %.4f]", ci_low, ci_high), p = signif(p_value, 3))])
cat("\n[7] T4 Fixed Common Weights & Paired Diff Meta:\n")
print(t4_fixed_w)
print(t4_paired_meta[, .(comparison, term, diff = round(beta, 4), ci = sprintf("[%.4f, %.4f]", ci_low, ci_high), p = signif(p_value, 3))])
cat("\n[8] T5 Measurement Error EIV Meta (help_c & no_close):\n")
print(eiv_meta[term %in% c("help_c","no_close"), .(model, rho, term, k, beta = round(beta, 4), ci = sprintf("[%.4f, %.4f]", ci_low, ci_high))])
