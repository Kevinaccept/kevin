# ============================================================
# 02_response_surface_analysis.R
#
# Purpose:
#   Reproduce the response surface analysis (RSA) using the KNN-imputed
#   analysis dataset created by 01_data_cleaning_and_knn_imputation.py.
# ============================================================

# install.packages(c("readr", "dplyr", "boot", "RSA"))

library(readr)
library(dplyr)
library(boot)

# RSA is used for the optional 3D and contour plots.
if (!requireNamespace("RSA", quietly = TRUE)) {
  message("Package 'RSA' is not installed. Numerical RSA results will still be produced.")
}

# ----------------------------
# 1. Paths and settings
# ----------------------------

project_dir <- normalizePath(file.path(getwd()), winslash = "/", mustWork = FALSE)
data_path <- file.path(project_dir, "outputs", "analysis_dataset_knn.csv")
output_dir <- file.path(project_dir, "outputs")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

BOOT_R <- 10000
set.seed(2026)

if (!file.exists(data_path)) {
  stop(
    paste0(
      "Cannot find ", data_path, "\n",
      "Please run code/01_data_cleaning_and_knn_imputation.py first, ",
      "or edit data_path in this script."
    )
  )
}

# ----------------------------
# 2. Read and prepare data
# ----------------------------

raw <- read_csv(data_path, show_col_types = FALSE)

pick_first <- function(df, candidates) {
  found <- candidates[candidates %in% names(df)]
  if (length(found) == 0) {
    stop(paste("None of these columns were found:", paste(candidates, collapse = ", ")))
  }
  found[1]
}

cfe_var <- pick_first(raw, c("CFE", "CPFE_score", "CPFE_SCO"))
cse_var <- pick_first(raw, c("CSE", "CSCE_score", "CSCE_SCO"))
outcome_var <- pick_first(raw, c("CSEff", "CREA_score", "CREA_SCO"))

df <- raw %>%
  transmute(
    CFE = as.numeric(.data[[cfe_var]]),
    CSE = as.numeric(.data[[cse_var]]),
    CSEff = as.numeric(.data[[outcome_var]])
  ) %>%
  tidyr::drop_na(CFE, CSE, CSEff)

cat("RSA analytic N:", nrow(df), "\n")

# Grand-mean centering of the two predictors.
grand_mean <- mean(c(df$CFE, df$CSE), na.rm = TRUE)

df <- df %>%
  mutate(
    CFE_c = CFE - grand_mean,
    CSE_c = CSE - grand_mean
  )

# ----------------------------
# 3. Full second-order polynomial regression
# ----------------------------

rsa_lm <- lm(
  CSEff ~ CFE_c + CSE_c + I(CFE_c^2) + I(CFE_c * CSE_c) + I(CSE_c^2),
  data = df
)

model_summary <- summary(rsa_lm)
print(model_summary)

# ----------------------------
# 4. Bootstrap polynomial and surface parameters
# ----------------------------

surface_fun <- function(data, indices) {
  d <- data[indices, ]

  fit <- lm(
    CSEff ~ CFE_c + CSE_c + I(CFE_c^2) + I(CFE_c * CSE_c) + I(CSE_c^2),
    data = d
  )

  b <- coef(fit)

  b0 <- b["(Intercept)"]
  b1 <- b["CFE_c"]
  b2 <- b["CSE_c"]
  b3 <- b["I(CFE_c^2)"]
  b4 <- b["I(CFE_c * CSE_c)"]
  b5 <- b["I(CSE_c^2)"]

  a1 <- b1 + b2
  a2 <- b3 + b4 + b5
  a3 <- b1 - b2
  a4 <- b3 - b4 + b5

  c(
    b0 = b0,
    b1 = b1,
    b2 = b2,
    b3 = b3,
    b4 = b4,
    b5 = b5,
    a1_LOC_slope = a1,
    a2_LOC_curvature = a2,
    a3_LOIC_slope = a3,
    a4_LOIC_curvature = a4
  )
}

rsa_boot <- boot(data = df, statistic = surface_fun, R = BOOT_R)
rsa_estimates <- surface_fun(df, seq_len(nrow(df)))

rsa_results <- data.frame(
  Parameter = names(rsa_estimates),
  Estimate = as.numeric(rsa_estimates),
  CI_lower = NA_real_,
  CI_upper = NA_real_
)

for (i in seq_along(rsa_estimates)) {
  ci <- boot.ci(rsa_boot, type = "perc", index = i)
  rsa_results$CI_lower[i] <- ci$percent[4]
  rsa_results$CI_upper[i] <- ci$percent[5]
}

r2_results <- data.frame(
  Statistic = c("N", "R_squared", "Adjusted_R_squared", "F_statistic", "df1", "df2", "p_value"),
  Value = c(
    nrow(df),
    model_summary$r.squared,
    model_summary$adj.r.squared,
    unname(model_summary$fstatistic[1]),
    unname(model_summary$fstatistic[2]),
    unname(model_summary$fstatistic[3]),
    pf(
      model_summary$fstatistic[1],
      model_summary$fstatistic[2],
      model_summary$fstatistic[3],
      lower.tail = FALSE
    )
  )
)

print(rsa_results)
print(r2_results)

write_csv(rsa_results, file.path(output_dir, "RSA_polynomial_surface_parameters.csv"))
write_csv(r2_results, file.path(output_dir, "RSA_model_fit.csv"))

# ----------------------------
# 5. Optional RSA package output and plots
# ----------------------------

if (requireNamespace("RSA", quietly = TRUE)) {
  rsa_mod <- RSA::RSA(
    formula = CSEff ~ CFE_c * CSE_c,
    data = df,
    models = "full",
    na.rm = TRUE,
    out.rm = FALSE,
    missing = "listwise"
  )

  sink(file.path(output_dir, "RSA_package_summary.txt"))
  print(summary(rsa_mod))
  sink()

  png(file.path(output_dir, "RSA_3D_plot.png"), width = 1800, height = 1400, res = 200)
  plot(
    rsa_mod,
    model = "full",
    type = "3d",
    xlab = "Creative family environment",
    ylab = "Creative school environment",
    zlab = "Creative self-efficacy",
    surface = "predict",
    rotation = list(x = -63, y = 32, z = 15),
    legend = TRUE,
    param = TRUE,
    coefs = FALSE,
    points = FALSE,
    axes = c("LOC", "LOIC"),
    axesStyles = list(
      LOC = list(lty = "dotted", lwd = 3, col = "red"),
      LOIC = list(lty = "solid", lwd = 3, col = "blue")
    )
  )
  dev.off()

  png(file.path(output_dir, "RSA_contour_plot.png"), width = 1800, height = 1400, res = 200)
  plot(
    rsa_mod,
    model = "full",
    type = "contour",
    xlab = "Creative family environment",
    ylab = "Creative school environment",
    legend = TRUE,
    axes = c("LOC", "LOIC"),
    axesStyles = list(
      LOC = list(lty = "dotted", lwd = 2, col = "red"),
      LOIC = list(lty = "solid", lwd = 2, col = "blue")
    )
  )
  dev.off()
}

cat("\nResponse surface analysis finished.\n")
cat("Output files were saved to:", output_dir, "\n")
