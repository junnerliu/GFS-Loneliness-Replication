#!/usr/bin/env Rscript
# Generate Publication-Grade Figure 2 (Bidirectional MNAR Tipping-Point Curves, Equal-Size 50/50 + All Missing)
# and Supplementary Figure S1 (Original Resource Definitions: orig_low, orig_high, orig_high_eq_n).
# Output: 300 dpi TIFF + PNG in R1_analysis/figures/.

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(ragg)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1L) args[1] else getwd()
OUT_DIR <- file.path(ROOT, "R1_analysis/outputs")
FIG_DIR <- file.path(ROOT, "R1_analysis/figures")
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)

mn <- fread(file.path(OUT_DIR, "T11_mnar_tipping_curves_meta.csv"))
tp <- fread(file.path(OUT_DIR, "T11_tipping_points_summary.csv"))

mn[, term_label := fifelse(term == "help_c",
  "Perceived help availability (per point)",
  "Absence of a very close person (vs. present)")]

plot_tipping <- function(df_sub, scen_levels, scen_labels, scen_colors, scen_ltypes, title_str = NULL) {
  d <- copy(df_sub[scenario %in% scen_levels])
  d[, scen_f := factor(scenario, levels = scen_levels, labels = scen_labels)]
  ggplot(d, aes(x = delta, y = beta, color = scen_f, fill = scen_f, linetype = scen_f)) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "grey35", linewidth = 0.45) +
    geom_vline(xintercept = 0, linetype = "dotted", color = "grey45", linewidth = 0.45) +
    geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = 0.14, color = NA) +
    geom_line(linewidth = 0.85) +
    facet_wrap(~ term_label, scales = "free_y", ncol = 2) +
    scale_x_continuous(breaks = seq(-3, 3, by = 1), limits = c(-3, 3)) +
    scale_color_manual(values = scen_colors, name = "MNAR shift target group") +
    scale_fill_manual(values = scen_colors, name = "MNAR shift target group") +
    scale_linetype_manual(values = scen_ltypes, name = "MNAR shift target group") +
    labs(
      x = expression(paste("Imposed MNAR shift ", delta, " on Wave 2 loneliness severity (0-10 scale; + = more lonely than MAR)")),
      y = "Pooled M2 coefficient (95% CI)",
      title = title_str
    ) +
    theme_classic(base_size = 10.5) +
    theme(
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", size = 10.5),
      legend.position = "bottom",
      legend.title = element_text(face = "bold", size = 9.5),
      legend.text = element_text(size = 9),
      axis.title = element_text(size = 9.5),
      panel.spacing = unit(1.2, "lines")
    )
}

# Main Figure 2: All missing + Equal-size 50% High vs 50% Low resource missing
p2 <- plot_tipping(
  mn,
  scen_levels = c("all_missing", "equal_high_50", "equal_low_50"),
  scen_labels = c("All missing (100%)", "High-resource missing (equal-size 50%)", "Low-resource missing (equal-size 50%)"),
  scen_colors = c("grey45", "#B83A2D", "#1E4E79"),
  scen_ltypes = c("dashed", "solid", "solid")
)

agg_tiff(file.path(FIG_DIR, "Figure2_MNAR_Tipping_Curves.tif"), width = 9.5, height = 4.6, units = "in", res = 300, compression = "lzw")
print(p2); dev.off()
agg_png(file.path(FIG_DIR, "Figure2_MNAR_Tipping_Curves.png"), width = 9.5, height = 4.6, units = "in", res = 300)
print(p2); dev.off()

# Supplementary Figure S1: Original resource definitions + equal-n high-resource subsample
pS1 <- plot_tipping(
  mn,
  scen_levels = c("orig_high", "orig_high_eq_n", "orig_low"),
  scen_labels = c("Original high-resource (n=44,883)", "Original high-resource, equal-n subsample", "Original low-resource (n=21,328)"),
  scen_colors = c("#B83A2D", "#D97B29", "#1E4E79"),
  scen_ltypes = c("solid", "twodash", "solid")
)

agg_tiff(file.path(FIG_DIR, "FigureS1_MNAR_OrigDef_EqualN.tif"), width = 9.5, height = 4.6, units = "in", res = 300, compression = "lzw")
print(pS1); dev.off()
agg_png(file.path(FIG_DIR, "FigureS1_MNAR_OrigDef_EqualN.png"), width = 9.5, height = 4.6, units = "in", res = 300)
print(pS1); dev.off()

cat("[OK] Saved Figure2_MNAR_Tipping_Curves (.tif/.png) and FigureS1_MNAR_OrigDef_EqualN (.tif/.png)\n")
