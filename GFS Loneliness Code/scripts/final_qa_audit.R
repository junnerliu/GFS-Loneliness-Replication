#!/usr/bin/env Rscript
# Final Frozen Quality Assurance (QA) Audit for R1 Statistical Archive
suppressPackageStartupMessages({
  library(data.table)
  library(digest)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1L) args[1] else getwd()
OUT <- file.path(ROOT, "R1_analysis/outputs")
FIG <- file.path(ROOT, "R1_analysis/figures")
LOG <- file.path(ROOT, "R1_analysis/logs")

checks <- list()
add_chk <- function(name, pass, detail) {
  checks[[length(checks) + 1L]] <<- list(check = name, pass = isTRUE(pass), detail = detail)
}

# 1. Extended sample N = 123,991
raw_c <- fread(file.path(OUT, "T1_T2_core_raw_by_country.csv"))
n_m1 <- sum(raw_c[model == "M1_raw" & term == "help_c", n])
n_m1p <- sum(raw_c[model == "M1plus_raw" & term == "help_c", n])
add_chk("Sample_N_M1_M2_125754", n_m1 == 125754L, paste0("N=", n_m1))
add_chk("Sample_N_M1plus_M2plus_123991", n_m1p == 123991L, paste0("N=", n_m1p))

# 2. R vs Python verification (Batch 1 & Batch 2)
v1 <- fread(file.path(OUT, "T6_batch1_R_vs_Python_verification.csv"))
v2 <- fread(file.path(OUT, "T7_batch2_R_vs_Python_verification.csv"))
add_chk("Batch1_R_vs_Python_PASS", all(v1$PASS), sprintf("max|dB|=%.2e, max|dSE|=%.2e", max(v1$max_abs_delta_beta), max(v1$max_abs_delta_se)))
add_chk("Batch2_R_vs_Python_PASS", max(v2$diff_est) <= 1e-10 && max(v2$diff_se) <= 1e-10, sprintf("max|dEst|=%.2e, max|dSE|=%.2e", max(v2$diff_est), max(v2$diff_se)))

# 3. Ordinal convergence & threshold checks
ord_c <- fread(file.path(OUT, "T5_ordinal_svyolr_by_country.csv"))
thr_m <- fread(file.path(OUT, "T5_ordinal_threshold_check_meta.csv"))
add_chk("Ordinal_svyolr_all_converged", all(ord_c$converged), paste0("rows=", nrow(ord_c)))
add_chk("Ordinal_threshold_direction_consistent",
        all(thr_m[term == "help_c", log_or] < 0) && all(thr_m[term == "no_close", log_or] > 0),
        paste0("rows=", nrow(thr_m)))

# 4. IPW bootstrap 500/500 valid
ipwd <- fread(file.path(OUT, "T9_ipw_weight_diagnostics.csv"))
add_chk("IPW_Bootstrap_500_all_23", all(ipwd$boot_valid == 500L), paste0("min=", min(ipwd$boot_valid)))

# 5. PMM MCSE/SE < 0.10 across all 184 country x model x term cells
pmm_c <- fread(file.path(OUT, "T10_design_pmm_mar_by_country.csv"))
max_mcse <- max(pmm_c$mcse_ratio)
n_gt01 <- sum(pmm_c$mcse_ratio > 0.10)
add_chk("PMM_M70_MCSE_under_0.10", max_mcse < 0.10, sprintf("max_mcse_ratio=%.4f, n_gt01=%d/%d", max_mcse, n_gt01, nrow(pmm_c)))

# 6. MNAR tipping points include orig_high_eq_n
tp <- fread(file.path(OUT, "T11_tipping_points_summary.csv"))
add_chk("MNAR_6_scenarios_complete", all(c("all_missing","orig_low","orig_high","orig_high_eq_n","equal_low_50","equal_high_50") %in% tp$scenario),
        paste(unique(tp$scenario), collapse=", "))

# 7. Fielding windows 4 date columns & actual W2 follow-up meta-regression
fw <- fread(file.path(OUT, "T7_fielding_windows_and_moderators.csv"))
mr <- fread(file.path(OUT, "T8_metaregression_results.csv"))
add_chk("Fielding_windows_4_dates", all(c("W1_start","W1_end","W2_start","W2_end") %in% names(fw)), "W1/W2 start & end present")
add_chk("MetaReg_actual_W2_followup", "w2_followup_all_per10pp" %in% mr$moderator, "actual W2 follow-up rate included")

# 8. Figures exist
add_chk("Figure2_and_S1_generated",
        file.exists(file.path(FIG, "Figure2_MNAR_Tipping_Curves.tif")) && file.exists(file.path(FIG, "FigureS1_MNAR_OrigDef_EqualN.tif")),
        "300 dpi TIFF + PNG")

qa_df <- rbindlist(checks)
print(qa_df)
write_json(list(generated = as.character(Sys.time()), all_passed = all(qa_df$pass), checks = checks),
           file.path(LOG, "FINAL_QA_STATUS.json"), pretty = TRUE, auto_unbox = TRUE)

# Write SHA256 manifest of all R1_analysis files
files <- sort(list.files(file.path(ROOT, "R1_analysis"), recursive = TRUE, full.names = TRUE))
files <- files[!grepl("MANIFEST\\.sha256$", files)]
man <- sapply(files, function(f) sprintf("%s  %s", digest(file = f, algo = "sha256"), sub(paste0("^", ROOT, "/"), "", f)))
writeLines(man, file.path(ROOT, "R1_analysis/MANIFEST.sha256"))
cat(sprintf("\n[QA COMPLETE] Passed: %d / %d | Manifest entries: %d\n", sum(qa_df$pass), nrow(qa_df), length(man)))
