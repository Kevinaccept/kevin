# ============================================================
# 03_non_knn_sensitivity_analysis.R
#
# Purpose:
#   Conduct a non-KNN sensitivity analysis using the raw PISA SPSS file.
#
# Rationale:
#   The main analysis used item-level KNN imputation. This script checks whether
#   the main findings are robust to a non-KNN approach: available-item scale
#   scoring with minimum valid-item rules, followed by complete-case analysis at
#   the scale-score level.
# ============================================================

# install.packages(c("haven", "dplyr", "tidyr", "readr", "lavaan", "boot"))

library(haven)
library(dplyr)
library(tidyr)
library(readr)
library(lavaan)
library(boot)

# ----------------------------
# 1. Paths and settings
# ----------------------------

project_dir <- normalizePath(file.path(getwd()), winslash = "/", mustWork = FALSE)
output_dir <- file.path(project_dir, "outputs")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Default location for the raw public-use file.
data_path <- file.path(project_dir, "pisa", "environment", "1.sav")

# Alternative locations, useful when the raw file is placed in /data.
if (!file.exists(data_path)) {
  alt_path <- file.path(project_dir, "data", "1.sav")
  if (file.exists(alt_path)) {
    data_path <- alt_path
  }
}

BOOT_R <- 10000
set.seed(2026)

if (!file.exists(data_path)) {
  stop(
    paste0(
      "Cannot find the raw SPSS file. Expected: ", data_path, "\n",
      "Place the public PISA file at pisa/environment/1.sav or edit data_path."
    )
  )
}

# ----------------------------
# 2. Read SPSS data
# ----------------------------

df_raw <- read_sav(data_path, user_na = FALSE) %>%
  zap_labels() %>%
  as.data.frame()

# Standardize gender variable name.
if (!"GENDER" %in% names(df_raw) && "gender" %in% names(df_raw)) {
  names(df_raw)[names(df_raw) == "gender"] <- "GENDER"
}

cat("Raw N:", nrow(df_raw), "\n")
cat("Raw variables:", ncol(df_raw), "\n")

# ----------------------------
# 3. Define variables
# ----------------------------

# CPFE1-CPFE3 are peer-environment items.
# CPFE4-CPFE6 are family-environment items and are used for CFE.
cfe_items <- paste0("CPFE", 4:6)
cse_items <- paste0("CSCE", 1:6)
gm_raw_items <- paste0("GM", 1:4)
cseff_items <- paste0("CREA", 1:10)
mloe_items <- paste0("MLOE", 1:6)
floe_items <- paste0("FLOE", 1:6)

analysis_items <- c(
  cfe_items,
  cse_items,
  gm_raw_items,
  cseff_items,
  mloe_items,
  floe_items,
  "GENDER"
)

missing_vars <- setdiff(analysis_items, names(df_raw))
if (length(missing_vars) > 0) {
  stop(
    paste(
      "These variables are missing from the SPSS file:",
      paste(missing_vars, collapse = ", ")
    )
  )
}

# ----------------------------
# 4. Recode missing values and invalid values
# ----------------------------

# PISA/SPSS special missing codes used in this file include 95, 97, and 99.
df <- df_raw %>%
  mutate(across(all_of(analysis_items), as.numeric)) %>%
  mutate(across(all_of(analysis_items), ~ na_if(.x, 95))) %>%
  mutate(across(all_of(analysis_items), ~ na_if(.x, 97))) %>%
  mutate(across(all_of(analysis_items), ~ na_if(.x, 99)))

# Likert items are coded from 1 to 4.
likert_1_4_items <- c(cfe_items, cse_items, gm_raw_items, cseff_items)

df <- df %>%
  mutate(across(all_of(likert_1_4_items), ~ ifelse(.x >= 1 & .x <= 4, .x, NA_real_)))

# Parental education items are binary in this file after removing special codes.
parent_items <- c(mloe_items, floe_items)

df <- df %>%
  mutate(across(all_of(parent_items), ~ ifelse(.x >= 1 & .x <= 2, .x, NA_real_))) %>%
  mutate(GENDER = ifelse(GENDER %in% c(1, 2), GENDER, NA_real_))

# ----------------------------
# 5. Reverse-code growth mindset items
# ----------------------------

# Compute reverse-coded growth mindset items on the 1-4 scale.
for (i in 1:4) {
  raw_name <- paste0("GM", i)
  rev_name <- paste0("GM", i, "R_cc")
  df[[rev_name]] <- ifelse(!is.na(df[[raw_name]]), 5 - df[[raw_name]], NA_real_)
}

gm_rev_items <- paste0("GM", 1:4, "R_cc")

# ----------------------------
# 6. Missingness summary and strict complete-case check
# ----------------------------

missing_summary_vars <- c(
  cfe_items,
  cse_items,
  gm_raw_items,
  gm_rev_items,
  cseff_items,
  mloe_items,
  floe_items,
  "GENDER"
)

missing_summary <- df %>%
  summarise(across(all_of(missing_summary_vars), ~ sum(is.na(.x)))) %>%
  pivot_longer(cols = everything(), names_to = "Variable", values_to = "Missing_N") %>%
  arrange(desc(Missing_N))

print(missing_summary)
write_csv(missing_summary, file.path(output_dir, "complete_case_missing_summary.csv"))

strict_item_vars <- c(
  cfe_items,
  cse_items,
  gm_rev_items,
  cseff_items,
  mloe_items,
  floe_items,
  "GENDER"
)

strict_item_N <- df %>%
  drop_na(all_of(strict_item_vars)) %>%
  nrow()

cat("Strict item-level complete-case N:", strict_item_N, "\n")

# ----------------------------
# 7. Available-item scale scoring with minimum valid-item rules
# ----------------------------

row_mean_min <- function(data, items, min_valid) {
  valid_n <- rowSums(!is.na(data[, items, drop = FALSE]))
  score <- rowMeans(data[, items, drop = FALSE], na.rm = TRUE)
  score[valid_n < min_valid] <- NA_real_
  score
}

df_scores <- df %>%
  mutate(
    CFE = row_mean_min(., cfe_items, min_valid = 2),
    CSE = row_mean_min(., cse_items, min_valid = 3),
    GM = row_mean_min(., gm_rev_items, min_valid = 2),
    CSEff = row_mean_min(., cseff_items, min_valid = 5),
    MLOE_SCO = row_mean_min(., mloe_items, min_valid = 1),
    FLOE_SCO = row_mean_min(., floe_items, min_valid = 1)
  )

scale_vars <- c("CFE", "CSE", "GM", "CSEff", "GENDER", "MLOE_SCO", "FLOE_SCO")

df_cc <- df_scores %>%
  drop_na(all_of(scale_vars))

cat("Scale-level complete-case N:", nrow(df_cc), "\n")
cat("Removed cases:", nrow(df_scores) - nrow(df_cc), "\n")

write_csv(df_cc, file.path(output_dir, "complete_case_sensitivity_dataset.csv"))

# ----------------------------
# 8. Descriptive statistics and correlations
# ----------------------------

desc_stats <- df_cc %>%
  summarise(
    N = n(),
    CFE_M = mean(CFE), CFE_SD = sd(CFE),
    CSE_M = mean(CSE), CSE_SD = sd(CSE),
    GM_M = mean(GM), GM_SD = sd(GM),
    CSEff_M = mean(CSEff), CSEff_SD = sd(CSEff)
  )

print(desc_stats)
write_csv(desc_stats, file.path(output_dir, "complete_case_descriptive_statistics.csv"))

cor_matrix <- cor(df_cc[, c("CFE", "CSE", "GM", "CSEff")], use = "complete.obs")
print(cor_matrix)
write.csv(cor_matrix, file.path(output_dir, "complete_case_correlation_matrix.csv"))

# ============================================================
# 9. RSA sensitivity analysis
# ============================================================

df_cc <- df_cc %>%
  mutate(
    CFE_c = as.numeric(scale(CFE, center = TRUE, scale = FALSE)),
    CSE_c = as.numeric(scale(CSE, center = TRUE, scale = FALSE))
  )

rsa_lm <- lm(
  CSEff ~ CFE_c + CSE_c + I(CFE_c^2) + I(CFE_c * CSE_c) + I(CSE_c^2),
  data = df_cc
)

print(summary(rsa_lm))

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

rsa_boot <- boot(data = df_cc, statistic = surface_fun, R = BOOT_R)
rsa_estimates <- surface_fun(df_cc, seq_len(nrow(df_cc)))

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

print(rsa_results)
write_csv(rsa_results, file.path(output_dir, "complete_case_RSA_results.csv"))

# ============================================================
# 10. SEM/path sensitivity analysis using observed scale scores
# ============================================================

sem_model_scores <- '
  GM ~ a1*CFE + a2*CSE
  CSEff ~ c1*CFE + c2*CSE + b*GM + GENDER + MLOE_SCO + FLOE_SCO

  indirect_CFE := a1*b
  indirect_CSE := a2*b

  total_CFE := c1 + (a1*b)
  total_CSE := c2 + (a2*b)
'

fit_scores <- sem(
  model = sem_model_scores,
  data = df_cc,
  estimator = "ML",
  se = "bootstrap",
  bootstrap = BOOT_R,
  missing = "listwise"
)

print(summary(fit_scores, standardized = TRUE, fit.measures = TRUE, rsquare = TRUE, ci = TRUE))

sem_parameters <- parameterEstimates(
  fit_scores,
  standardized = TRUE,
  ci = TRUE,
  boot.ci.type = "perc"
)

sem_fit <- fitMeasures(fit_scores, c("chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr"))

print(sem_parameters)
print(sem_fit)

write_csv(sem_parameters, file.path(output_dir, "complete_case_SEM_parameters.csv"))

sem_fit_df <- data.frame(
  Fit_Index = names(sem_fit),
  Value = as.numeric(sem_fit)
)

write_csv(sem_fit_df, file.path(output_dir, "complete_case_SEM_fit_indices.csv"))

cat("\nSensitivity analysis finished.\n")
cat("Raw N:", nrow(df_raw), "\n")
cat("Strict item-level complete-case N:", strict_item_N, "\n")
cat("Scale-level complete-case N:", nrow(df_cc), "\n")
cat("Output files were saved to:", output_dir, "\n")
