pkgs <- c(
  "readr", "dplyr", "tibble", "stringr",
  "tidyr", "forcats",
  "rsample", "recipes", "yardstick"
)

to_install <- pkgs[!pkgs %in% installed.packages()[,"Package"]]
if (length(to_install) > 0) install.packages(to_install)

library(readr)
library(dplyr)
library(tibble)
library(stringr)
library(tidyr)
library(forcats)
library(rsample)
library(recipes)
library(yardstick)

data_path <- "E:/BelgianStudy/UHasselt Data Science MSci Oct 24Jaar/2025-2026/first semester/Inference for Statistics and Data Science/prediction_data.csv"
df_raw <- read_csv(data_path, show_col_types = FALSE)

names(df_raw)

## 1) convert into NA：unknown
to_na_unknown <- function(x) {
  if (is.character(x) || is.factor(x)) {
    x2 <- str_trim(str_to_lower(as.character(x)))
    x2[x2 %in% c("", "na", "n/a", "unknown", "unk", "missing", "not known")] <- NA
    return(x2)
  }
  x
}

df1 <- df_raw %>%
  mutate(across(everything(), to_na_unknown))

## 2) convert into numeric variables
num_should <- c("Age","Height","Weight","ST_elevation_leads","Killip_class")
num_should <- intersect(num_should, names(df1))

df2 <- df1 %>%
  mutate(across(all_of(num_should), ~ suppressWarnings(as.numeric(.x))))

## 3) Killip_class：-1 -> NA，and limited only between 1 and 4
if ("Killip_class" %in% names(df2)) {
  df2 <- df2 %>%
    mutate(
      Killip_class = ifelse(Killip_class %in% 1:4, Killip_class, NA_real_)
    )
}

## 4) Height
if ("Height" %in% names(df2)) {
  df2 <- df2 %>%
    mutate(
      Height = case_when(
        is.na(Height) ~ NA_real_,
        
        ### 1) meter -> centimeter
        Height > 0 & Height < 3 ~ Height * 100,
        
        ### 2) mm -> cm
        Height >= 1000 & Height <= 2500 ~ Height / 10,
        
        ### 3) other situations
        TRUE ~ Height
      ),
      
      ### 4) ranging
      Height = ifelse(Height >= 140 & Height <= 212, Height, NA_real_),
      
      ### 5) unifying
      Height = round(Height, 0)
    )
}

## 5)
if ("Age" %in% names(df2)) {
  df2 <- df2 %>% mutate(Age = ifelse(Age >= 19 & Age <= 110, Age, NA_real_))
}

if ("Weight" %in% names(df2)) {
  df2 <- df2 %>%
    mutate(
      Weight = ifelse(Weight >= 36 & Weight <= 213, Weight, NA_real_),
      Weight = round(Weight, 0)
    )
}

if ("ST_elevation_leads" %in% names(df2)) {
  df2 <- df2 %>%
    mutate(ST_elevation_leads = ifelse(ST_elevation_leads >= 0 & ST_elevation_leads <= 11, ST_elevation_leads, NA_real_))
}

## 6) binary variable
bin_vars <- c("Day30_mortality","Gender","Diabetes","Hypothension","Heart_rate",
              "Anterior_infarct_location","Previous_myocardial_infarction",
              "Hyperthension","Hypercholesterolaemia","Previous_angina_pectoris",
              "Family_history_of_MI","Time_To_Relief")
bin_vars <- intersect(bin_vars, names(df2))

df_clean <- df2 %>%
  mutate(across(all_of(bin_vars), ~ ifelse(.x %in% c(0,1), .x, NA_real_)))

## 7) Smoking
if ("Smoking" %in% names(df_clean)) {
  df_clean <- df_clean %>% mutate(Smoking = ifelse(Smoking %in% c(1,2,3), Smoking, NA_real_))
}

## 8)
n_total_clean <- nrow(df_clean)

missing_table_clean <- data.frame(
  variable    = names(df_clean),
  n_missing   = sapply(df_clean, function(x) sum(is.na(x))),
  pct_missing = round(100 * sapply(df_clean, function(x) sum(is.na(x))) / n_total_clean, 2)
)

missing_table_clean <- missing_table_clean[order(-missing_table_clean$pct_missing), ]

missing_table_clean

df_cc <- tidyr::drop_na(df_clean) %>%
  mutate(
    Day30_mortality = factor(Day30_mortality, levels = c(0,1), labels = c("Alive","Dead")),
    Gender = factor(Gender, levels = c(0,1)),
    Diabetes = factor(Diabetes, levels = c(0,1)),
    Hypothension = factor(Hypothension, levels = c(0,1)),
    Heart_rate = factor(Heart_rate, levels = c(0,1)),
    Anterior_infarct_location = factor(Anterior_infarct_location, levels = c(0,1)),
    Previous_myocardial_infarction = factor(Previous_myocardial_infarction, levels = c(0,1)),
    Hyperthension = factor(Hyperthension, levels = c(0,1)),
    Hypercholesterolaemia = factor(Hypercholesterolaemia, levels = c(0,1)),
    Previous_angina_pectoris = factor(Previous_angina_pectoris, levels = c(0,1)),
    Family_history_of_MI = factor(Family_history_of_MI, levels = c(0,1)),
    Time_To_Relief = factor(Time_To_Relief, levels = c(0,1)),
    Killip_class = as.numeric(Killip_class),
    Smoking = readr::parse_number(as.character(Smoking)),
    Smoking = factor(Smoking, levels = c(1,2,3), labels = c("Never","Ex","Current"), ordered = TRUE)
  )

df_cc <- df_cc %>%
  mutate(
    Killip_class = ifelse(Killip_class %in% c(3,4), 3, Killip_class)
  )


nrow(df_clean)
nrow(df_cc)
prop.table(table(df_clean$Day30_mortality))
prop.table(table(df_cc$Day30_mortality))

library(purrr)

set.seed(20251226)

# 10-fold CV, repeat 5 times, stratified by outcome
folds <- vfold_cv(df_cc, v = 10, repeats = 5, strata = Day30_mortality)

# Define one-fold evaluation: fit on training, evaluate on validation
one_split_eval <- function(split) {
  train <- analysis(split)
  test  <- assessment(split)
  
  cols_to_scale <- c("Age", "Height", "Weight", "ST_elevation_leads")
  cols_to_scale <- intersect(cols_to_scale, names(train))
  
  for (v in cols_to_scale) {
    mu <- mean(train[[v]], na.rm = TRUE)
    s  <- sd(train[[v]], na.rm = TRUE)
    
    if (is.na(s) || s == 0) {
      train[[v]] <- 0
      test[[v]]  <- 0
    } else {
      train[[v]] <- (train[[v]] - mu) / s
      test[[v]]  <- (test[[v]] - mu) / s
    }
  }
  
  fit <- glm(Day30_mortality ~ ., data = train, family = binomial())
  
  p_dead <- predict(fit, newdata = test, type = "response")
  
  tibble(
    auc   = roc_auc_vec(truth = test$Day30_mortality, estimate = p_dead, event_level = "second"),
    brier = mean((p_dead - as.numeric(test$Day30_mortality == "Dead"))^2)
  )
}

# Run across all splits (10*5 = 50 evaluations)
cv_results <- map_dfr(folds$splits, one_split_eval)

# Summarise performance
cv_summary <- cv_results %>%
  summarise(
    mean_auc   = mean(auc),
    sd_auc     = sd(auc),
    mean_brier = mean(brier),
    sd_brier   = sd(brier),
    n_folds    = n()
  )

cv_summary




# LASSO CV, Ridge CV, Model Comparison, and Selection of One Final Models



library(glmnet)


logit <- function(p) log(p / (1 - p))

calc_calibration <- function(truth_factor, p_dead) {
  y <- as.numeric(truth_factor == "Dead")
  p_dead <- pmin(pmax(p_dead, 1e-6), 1 - 1e-6)
  lp <- logit(p_dead)
  
  # calibration intercept and slope
  cal_fit <- glm(y ~ lp, family = binomial())
  cal_intercept <- unname(coef(cal_fit)[1])
  cal_slope <- unname(coef(cal_fit)[2])
  
  # calibration-in-the-large (intercept with slope fixed at 1)
  cal_large_fit <- glm(y ~ offset(lp), family = binomial())
  cal_in_large <- unname(coef(cal_large_fit)[1])
  
  tibble(
    cal_intercept = cal_intercept,
    cal_slope = cal_slope,
    cal_in_large = cal_in_large
  )
}

pct_ci <- function(x) as.numeric(quantile(x, probs = c(0.025, 0.975), na.rm = TRUE))


# Baseline logistic


one_split_eval_baseline_full <- function(split) {
  train <- analysis(split)
  test  <- assessment(split)
  
  cols_to_scale <- c("Age", "Height", "Weight", "ST_elevation_leads")
  cols_to_scale <- intersect(cols_to_scale, names(train))
  
  for (v in cols_to_scale) {
    mu <- mean(train[[v]], na.rm = TRUE)
    s  <- sd(train[[v]], na.rm = TRUE)
    
    if (is.na(s) || s == 0) {
      train[[v]] <- 0
      test[[v]]  <- 0
    } else {
      train[[v]] <- (train[[v]] - mu) / s
      test[[v]]  <- (test[[v]] - mu) / s
    }
  }
  
  fit <- glm(Day30_mortality ~ ., data = train, family = binomial())
  p_dead <- predict(fit, newdata = test, type = "response")
  
  tibble(
    auc   = roc_auc_vec(truth = test$Day30_mortality, estimate = p_dead, event_level = "second"),
    brier = mean((p_dead - as.numeric(test$Day30_mortality == "Dead"))^2)
  ) %>%
    bind_cols(calc_calibration(test$Day30_mortality, p_dead))
}

cv_results_baseline_full <- map_dfr(folds$splits, one_split_eval_baseline_full)

baseline_summary_ext <- cv_results_baseline_full %>%
  summarise(
    model = "Baseline logistic",
    mean_auc = mean(auc), sd_auc = sd(auc),
    mean_brier = mean(brier), sd_brier = sd(brier),
    mean_cal_slope = mean(cal_slope), sd_cal_slope = sd(cal_slope),
    mean_cal_large = mean(cal_in_large), sd_cal_large = sd(cal_in_large),
    n_folds = n()
  )

baseline_ci_ext <- tibble(
  model = "Baseline logistic",
  auc_lo = pct_ci(cv_results_baseline_full$auc)[1],
  auc_hi = pct_ci(cv_results_baseline_full$auc)[2],
  brier_lo = pct_ci(cv_results_baseline_full$brier)[1],
  brier_hi = pct_ci(cv_results_baseline_full$brier)[2],
  slope_lo = pct_ci(cv_results_baseline_full$cal_slope)[1],
  slope_hi = pct_ci(cv_results_baseline_full$cal_slope)[2],
  cal_large_lo = pct_ci(cv_results_baseline_full$cal_in_large)[1],
  cal_large_hi = pct_ci(cv_results_baseline_full$cal_in_large)[2]
)

baseline_summary_ext
baseline_ci_ext


# LASSO logistic


align_to_train_matrix <- function(x_train, x_test) {
  miss <- setdiff(colnames(x_train), colnames(x_test))
  if (length(miss) > 0) {
    add <- matrix(0, nrow = nrow(x_test), ncol = length(miss))
    colnames(add) <- miss
    x_test <- cbind(x_test, add)
  }
  x_test <- x_test[, colnames(x_train), drop = FALSE]
  x_test
}

one_split_eval_lasso_full <- function(split) {
  train <- analysis(split)
  test  <- assessment(split)
  
  # standardisation internally
  x_train <- model.matrix(Day30_mortality ~ ., data = train)[, -1, drop = FALSE]
  y_train <- as.numeric(train$Day30_mortality == "Dead")
  
  x_test <- model.matrix(Day30_mortality ~ ., data = test)[, -1, drop = FALSE]
  x_test <- align_to_train_matrix(x_train, x_test)
  
  set.seed(20251226)
  cvfit <- cv.glmnet(
    x = x_train, y = y_train,
    family = "binomial",
    alpha = 1,
    nfolds = 10,
    type.measure = "auc",
    standardize = TRUE
  )
  
  
  p_dead <- as.numeric(predict(cvfit, newx = x_test, s = "lambda.min", type = "response"))
  
  out <- tibble(
    auc   = roc_auc_vec(truth = test$Day30_mortality, estimate = p_dead, event_level = "second"),
    brier = mean((p_dead - as.numeric(test$Day30_mortality == "Dead"))^2),
    lambda_min = cvfit$lambda.min
  ) %>%
    bind_cols(calc_calibration(test$Day30_mortality, p_dead))
  
  out
}

cv_results_lasso_full <- map_dfr(folds$splits, one_split_eval_lasso_full)

lasso_summary_ext <- cv_results_lasso_full %>%
  summarise(
    model = "LASSO logistic",
    mean_auc = mean(auc), sd_auc = sd(auc),
    mean_brier = mean(brier), sd_brier = sd(brier),
    mean_cal_slope = mean(cal_slope), sd_cal_slope = sd(cal_slope),
    mean_cal_large = mean(cal_in_large), sd_cal_large = sd(cal_in_large),
    mean_lambda = mean(lambda_min), sd_lambda = sd(lambda_min),
    n_folds = n()
  )

lasso_ci_ext <- tibble(
  model = "LASSO logistic",
  auc_lo = pct_ci(cv_results_lasso_full$auc)[1],
  auc_hi = pct_ci(cv_results_lasso_full$auc)[2],
  brier_lo = pct_ci(cv_results_lasso_full$brier)[1],
  brier_hi = pct_ci(cv_results_lasso_full$brier)[2],
  slope_lo = pct_ci(cv_results_lasso_full$cal_slope)[1],
  slope_hi = pct_ci(cv_results_lasso_full$cal_slope)[2],
  cal_large_lo = pct_ci(cv_results_lasso_full$cal_in_large)[1],
  cal_large_hi = pct_ci(cv_results_lasso_full$cal_in_large)[2]
)

lasso_summary_ext
lasso_ci_ext


# Ridge logistic


one_split_eval_ridge_full <- function(split) {
  train <- analysis(split)
  test  <- assessment(split)
  
  # model matrices (glmnet handles standardisation when standardize=TRUE)
  x_train <- model.matrix(Day30_mortality ~ ., data = train)[, -1, drop = FALSE]
  y_train <- as.numeric(train$Day30_mortality == "Dead")
  
  x_test <- model.matrix(Day30_mortality ~ ., data = test)[, -1, drop = FALSE]
  x_test <- align_to_train_matrix(x_train, x_test)
  
  set.seed(20251226)
  cvfit <- cv.glmnet(
    x = x_train, y = y_train,
    family = "binomial",
    alpha = 0,              # Ridge
    nfolds = 10,
    type.measure = "auc",
    standardize = TRUE
  )
  
  p_dead <- as.numeric(predict(cvfit, newx = x_test, s = "lambda.min", type = "response"))
  
  tibble(
    auc   = roc_auc_vec(truth = test$Day30_mortality, estimate = p_dead, event_level = "second"),
    brier = mean((p_dead - as.numeric(test$Day30_mortality == "Dead"))^2),
    lambda_min = cvfit$lambda.min
  ) %>%
    bind_cols(calc_calibration(test$Day30_mortality, p_dead))
}

cv_results_ridge_full <- map_dfr(folds$splits, one_split_eval_ridge_full)

ridge_summary_ext <- cv_results_ridge_full %>%
  summarise(
    model = "Ridge logistic",
    mean_auc = mean(auc), sd_auc = sd(auc),
    mean_brier = mean(brier), sd_brier = sd(brier),
    mean_cal_slope = mean(cal_slope), sd_cal_slope = sd(cal_slope),
    mean_cal_large = mean(cal_in_large), sd_cal_large = sd(cal_in_large),
    mean_lambda = mean(lambda_min), sd_lambda = sd(lambda_min),
    n_folds = n()
  )

ridge_ci_ext <- tibble(
  model = "Ridge logistic",
  auc_lo = pct_ci(cv_results_ridge_full$auc)[1],
  auc_hi = pct_ci(cv_results_ridge_full$auc)[2],
  brier_lo = pct_ci(cv_results_ridge_full$brier)[1],
  brier_hi = pct_ci(cv_results_ridge_full$brier)[2],
  slope_lo = pct_ci(cv_results_ridge_full$cal_slope)[1],
  slope_hi = pct_ci(cv_results_ridge_full$cal_slope)[2],
  cal_large_lo = pct_ci(cv_results_ridge_full$cal_in_large)[1],
  cal_large_hi = pct_ci(cv_results_ridge_full$cal_in_large)[2]
)
ridge_summary_ext
ridge_ci_ext

# comparisons

compare_summary <- bind_rows(baseline_summary_ext, lasso_summary_ext, ridge_summary_ext)
compare_ci <- bind_rows(baseline_ci_ext, lasso_ci_ext, ridge_ci_ext)

compare_summary
compare_ci



# Visualisation: Calibration plot (3 models) ----
library(dplyr)
library(purrr)
library(tibble)
library(rsample)
library(glmnet)

dir.create("figures", showWarnings = FALSE)

# 0) Add stable row id
df_cc_id <- df_cc %>% mutate(id = row_number())

# Recreate folds on df_cc_id to preserve id mapping
set.seed(20251226)
folds_id <- vfold_cv(df_cc_id, v = 10, repeats = 5, strata = Day30_mortality)

# helper: align model.matrix columns
align_to_train_matrix <- function(x_train, x_test) {
  miss <- setdiff(colnames(x_train), colnames(x_test))
  if (length(miss) > 0) {
    add <- matrix(0, nrow = nrow(x_test), ncol = length(miss))
    colnames(add) <- miss
    x_test <- cbind(x_test, add)
  }
  x_test <- x_test[, colnames(x_train), drop = FALSE]
  x_test
}

# Baseline OOF (with within-fold scaling for continuous vars)
oof_pred_baseline <- function(split) {
  train <- analysis(split)
  test  <- assessment(split)
  
  cols_to_scale <- c("Age", "Height", "Weight", "ST_elevation_leads")
  cols_to_scale <- intersect(cols_to_scale, names(train))
  
  for (v in cols_to_scale) {
    mu <- mean(train[[v]], na.rm = TRUE)
    s  <- sd(train[[v]], na.rm = TRUE)
    if (is.na(s) || s == 0) {
      train[[v]] <- 0
      test[[v]]  <- 0
    } else {
      train[[v]] <- (train[[v]] - mu) / s
      test[[v]]  <- (test[[v]] - mu) / s
    }
  }
  
  fit <- glm(Day30_mortality ~ . - id, data = train, family = binomial())
  p <- predict(fit, newdata = test, type = "response")
  
  tibble(
    id = test$id,
    y  = as.numeric(test$Day30_mortality == "Dead"),
    p  = as.numeric(p),
    model = "Baseline"
  )
}

# Penalised OOF (LASSO or Ridge depending on alpha)
oof_pred_glmnet <- function(split, alpha_value = 1, model_name = "LASSO") {
  train <- analysis(split)
  test  <- assessment(split)
  
  x_train <- model.matrix(Day30_mortality ~ . - id, data = train)[, -1, drop = FALSE]
  y_train <- as.numeric(train$Day30_mortality == "Dead")
  
  x_test <- model.matrix(Day30_mortality ~ . - id, data = test)[, -1, drop = FALSE]
  x_test <- align_to_train_matrix(x_train, x_test)
  
  set.seed(20251226)
  cvfit <- cv.glmnet(
    x = x_train, y = y_train,
    family = "binomial",
    alpha = alpha_value,
    nfolds = 10,
    type.measure = "auc",
    standardize = TRUE
  )
  
  p <- as.numeric(predict(cvfit, newx = x_test, s = "lambda.min", type = "response"))
  
  tibble(
    id = test$id,
    y  = as.numeric(test$Day30_mortality == "Dead"),
    p  = p,
    model = model_name
  )
}

pred_baseline_all <- map_dfr(folds_id$splits, oof_pred_baseline)
pred_lasso_all    <- map_dfr(folds_id$splits, ~ oof_pred_glmnet(.x, alpha_value = 1, model_name = "LASSO"))
pred_ridge_all    <- map_dfr(folds_id$splits, ~ oof_pred_glmnet(.x, alpha_value = 0, model_name = "Ridge"))

pred_all <- bind_rows(pred_baseline_all, pred_lasso_all, pred_ridge_all)

# Average repeated predictions per subject for stable calibration curve
pred_avg <- pred_all %>%
  group_by(model, id) %>%
  summarise(
    y = first(y),
    p = mean(p),
    .groups = "drop"
  )

# Decile calibration table
cal_by_decile <- pred_avg %>%
  group_by(model) %>%
  mutate(bin = ntile(p, 10)) %>%
  group_by(model, bin) %>%
  summarise(
    mean_pred = mean(p),
    obs_rate  = mean(y),
    n = n(),
    .groups = "drop"
  )

# Plot calibration (PNG) with LOESS smooth on decile summaries ----
dir.create("figures", showWarnings = FALSE)

# 1) Determine plotting limits based on the actual decile summaries
xmax <- max(cal_by_decile$mean_pred, na.rm = TRUE)
ymax <- max(cal_by_decile$obs_rate,  na.rm = TRUE)

# Add a small margin so points/lines are not stuck on the border
xlim_max <- min(1, xmax * 1.15)
ylim_max <- min(1, ymax * 1.15)

# 2) Open PNG device
png("figures/calibration_oof_3models.png", width = 900, height = 900, res = 150)

# 3) Create an empty canvas FIRST (this is what you were missing)
plot(
  x = c(0, xlim_max), y = c(0, ylim_max),
  type = "n",
  xlab = "Mean Predicted Probability",
  ylab = "Observed Event Rate",
  main = "Calibration Plot"
)

# Perfect calibration line
abline(0, 1, lty = 2)

# 4) Add model-specific points + LOESS smooth
pch_map <- c(Baseline = 16, LASSO = 17, Ridge = 15)

for (m in names(pch_map)) {
  dat <- cal_by_decile[cal_by_decile$model == m, ]
  dat <- dat[order(dat$mean_pred), ]
  
  points(dat$mean_pred, dat$obs_rate, pch = pch_map[[m]])
  lines(dat$mean_pred, dat$obs_rate, lwd = 2)
}


legend("topleft", legend = names(pch_map), pch = unname(pch_map), bty = "n")

# 5) Close device (writes the PNG file)
dev.off()










# 4D) Final model fits on full df_cc


# Final baseline logistic: standardise using full df_cc mean/sd (store parameters)
cols_to_scale <- c("Age", "Height", "Weight", "ST_elevation_leads")
cols_to_scale <- intersect(cols_to_scale, names(df_cc))

scale_params <- lapply(cols_to_scale, function(v) {
  c(mu = mean(df_cc[[v]], na.rm = TRUE), sd = sd(df_cc[[v]], na.rm = TRUE))
})
names(scale_params) <- cols_to_scale

df_cc_std <- df_cc
for (v in cols_to_scale) {
  mu <- scale_params[[v]]["mu"]
  s  <- scale_params[[v]]["sd"]
  if (is.na(s) || s == 0) {
    df_cc_std[[v]] <- 0
  } else {
    df_cc_std[[v]] <- (df_cc_std[[v]] - mu) / s
  }
}

fit_final_baseline <- glm(Day30_mortality ~ ., data = df_cc_std, family = binomial())

beta <- coef(fit_final_baseline)
ci_beta <- suppressMessages(confint(fit_final_baseline))

final_baseline_table <- tibble(
  term = names(beta),
  beta = as.numeric(beta),
  OR = exp(as.numeric(beta)),
  OR_lo = exp(ci_beta[, 1]),
  OR_hi = exp(ci_beta[, 2])
)

final_baseline_table




# Final LASSO logistic on full df_cc
x_full <- model.matrix(Day30_mortality ~ ., data = df_cc)[, -1, drop = FALSE]
y_full <- as.numeric(df_cc$Day30_mortality == "Dead")

set.seed(20251226)
cvfit_full <- cv.glmnet(
  x = x_full, y = y_full,
  family = "binomial",
  alpha = 1,
  nfolds = 10,
  type.measure = "auc",
  standardize = TRUE
)

while (dev.cur() > 1) dev.off()

# Visualization

dir.create("figures", showWarnings = FALSE)

png("figures/lasso_lambda_curve.png", width = 1400, height = 1000, res = 200)
plot(cvfit_full)
title("LASSO logistic: CV AUC vs log(lambda)")
dev.off()


coef_min <- coef(cvfit_full, s = "lambda.min")
final_lasso_table <- tibble(
  term = rownames(coef_min),
  beta = as.numeric(coef_min)
) %>% filter(beta != 0)

lambda_min_final <- cvfit_full$lambda.min






# Final Ridge logistic on full df_cc
set.seed(20251226)
cvfit_ridge_full <- cv.glmnet(
  x = x_full, y = y_full,
  family = "binomial",
  alpha = 0,
  nfolds = 10,
  type.measure = "auc",
  standardize = TRUE
)

# Ridge lambda curve
png("figures/ridge_lambda_curve.png", width = 1400, height = 1000, res = 200)
plot(cvfit_ridge_full)
title("Ridge logistic: CV AUC vs log(lambda)")
dev.off()


coef_ridge_min <- coef(cvfit_ridge_full, s = "lambda.min")
final_ridge_table <- tibble(
  term = rownames(coef_ridge_min),
  beta = as.numeric(coef_ridge_min)
)

lambda_min_ridge_final <- cvfit_ridge_full$lambda.min



# ---- Show outputs in console ----
cat("\n=== Final baseline logistic (glm) ===\n")
print(final_baseline_table)

cat("\n=== Final LASSO logistic (glmnet) ===\n")
cat("Selected lambda (lambda.min): ", lambda_min_final, "\n")
print(final_lasso_table)

cat("\n=== Final Ridge logistic (glmnet) ===\n")
cat("Selected lambda (lambda.min): ", lambda_min_ridge_final, "\n")
# ridge usually keeps all coefficients; show the largest ones
print(final_ridge_table %>% arrange(desc(abs(beta))) %>% head(20))



# ===============================
# Ablation study: Apparent vs CV
# ===============================

library(dplyr)
library(tibble)
library(glmnet)
library(yardstick)

# ---- helpers ----
logit <- function(p) log(p / (1 - p))

calc_calibration <- function(truth_factor, p_dead) {
  y <- as.numeric(truth_factor == "Dead")
  p_dead <- pmin(pmax(p_dead, 1e-6), 1 - 1e-6)
  lp <- logit(p_dead)
  
  cal_fit <- glm(y ~ lp, family = binomial())
  cal_intercept <- unname(coef(cal_fit)[1])
  cal_slope <- unname(coef(cal_fit)[2])
  
  cal_large_fit <- glm(y ~ offset(lp), family = binomial())
  cal_in_large <- unname(coef(cal_large_fit)[1])
  
  tibble(cal_slope = cal_slope, cal_in_large = cal_in_large)
}

perf_from_pred <- function(truth_factor, p_dead) {
  tibble(
    auc   = roc_auc_vec(truth = truth_factor, estimate = p_dead, event_level = "second"),
    brier = mean((p_dead - as.numeric(truth_factor == "Dead"))^2)
  ) %>% bind_cols(calc_calibration(truth_factor, p_dead))
}

# ---------------------------------------
# 1) APPARENT performance on full df_cc
#    (fit on df_cc, evaluate on df_cc)
# ---------------------------------------

# (A) Baseline logistic: we standardise using FULL df_cc, then fit glm on FULL df_cc
cols_to_scale <- c("Age", "Height", "Weight", "ST_elevation_leads")
cols_to_scale <- intersect(cols_to_scale, names(df_cc))

scale_params <- lapply(cols_to_scale, function(v) {
  c(mu = mean(df_cc[[v]], na.rm = TRUE), sd = sd(df_cc[[v]], na.rm = TRUE))
})
names(scale_params) <- cols_to_scale

df_cc_std_full <- df_cc
for (v in cols_to_scale) {
  mu <- scale_params[[v]]["mu"]
  s  <- scale_params[[v]]["sd"]
  df_cc_std_full[[v]] <- if (is.na(s) || s == 0) 0 else (df_cc_std_full[[v]] - mu) / s
}

fit_app_baseline <- glm(Day30_mortality ~ ., data = df_cc_std_full, family = binomial())
p_app_baseline <- predict(fit_app_baseline, newdata = df_cc_std_full, type = "response")

app_baseline <- perf_from_pred(df_cc$Day30_mortality, p_app_baseline) %>%
  mutate(model = "Baseline logistic")

# (B) Penalised models: fit glmnet on FULL df_cc, pick lambda.min (internal CV), evaluate on FULL df_cc

x_full <- model.matrix(Day30_mortality ~ ., data = df_cc)[, -1, drop = FALSE]
y_full <- as.numeric(df_cc$Day30_mortality == "Dead")

set.seed(20251226)
cvfit_app_lasso <- cv.glmnet(
  x = x_full, y = y_full,
  family = "binomial", alpha = 1,
  nfolds = 10,
  type.measure = "auc",
  standardize = TRUE
)
p_app_lasso <- as.numeric(predict(cvfit_app_lasso, newx = x_full, s = "lambda.min", type = "response"))

app_lasso <- perf_from_pred(df_cc$Day30_mortality, p_app_lasso) %>%
  mutate(model = "LASSO logistic") %>%
  mutate(lambda_min = cvfit_app_lasso$lambda.min)

set.seed(20251226)
cvfit_app_ridge <- cv.glmnet(
  x = x_full, y = y_full,
  family = "binomial", alpha = 0,
  nfolds = 10, 
  type.measure = "auc",
  standardize = TRUE
)
p_app_ridge <- as.numeric(predict(cvfit_app_ridge, newx = x_full, s = "lambda.min", type = "response"))

app_ridge <- perf_from_pred(df_cc$Day30_mortality, p_app_ridge) %>%
  mutate(model = "Ridge logistic") %>%
  mutate(lambda_min = cvfit_app_ridge$lambda.min)

apparent_table <- bind_rows(
  app_baseline %>% mutate(lambda_min = NA_real_),
  app_lasso,
  app_ridge
) %>%
  select(model, auc, brier, cal_slope, cal_in_large, lambda_min)

cat("\n=== APPARENT (fit on df_cc, evaluated on df_cc) ===\n")
print(apparent_table)

# ---------------------------------------
# 2) CV performance (your existing outer CV)
# ---------------------------------------

stopifnot(exists("cv_results_baseline_full"),
          exists("cv_results_lasso_full"),
          exists("cv_results_ridge_full"))

cv_mean_table <- bind_rows(
  cv_results_baseline_full %>% summarise(model = "Baseline logistic",
                                         auc = mean(auc), brier = mean(brier),
                                         cal_slope = mean(cal_slope),
                                         cal_in_large = mean(cal_in_large),
                                         lambda_min = NA_real_),
  cv_results_lasso_full %>% summarise(model = "LASSO logistic",
                                      auc = mean(auc), brier = mean(brier),
                                      cal_slope = mean(cal_slope),
                                      cal_in_large = mean(cal_in_large),
                                      lambda_min = mean(lambda_min)),
  cv_results_ridge_full %>% summarise(model = "Ridge logistic",
                                      auc = mean(auc), brier = mean(brier),
                                      cal_slope = mean(cal_slope),
                                      cal_in_large = mean(cal_in_large),
                                      lambda_min = mean(lambda_min))
)

cat("\n=== CV MEAN (outer repeated CV, 50 validations) ===\n")
print(cv_mean_table)

# ---------------------------------------
# 3) Optimism = Apparent - CV
# ---------------------------------------

ablation_table <- apparent_table %>%
  rename(app_auc = auc, app_brier = brier, app_slope = cal_slope, app_citl = cal_in_large) %>%
  left_join(cv_mean_table %>%
              rename(cv_auc = auc, cv_brier = brier, cv_slope = cal_slope, cv_citl = cal_in_large),
            by = "model") %>%
  mutate(
    optimism_auc   = app_auc - cv_auc,
    optimism_brier = app_brier - cv_brier,
    optimism_slope = app_slope - cv_slope,
    optimism_citl  = app_citl - cv_citl
  )

cat("\n=== Ablation: optimism (Apparent - CV) ===\n")
print(ablation_table)

# Optional export
dir.create("tables", showWarnings = FALSE)
write.csv(ablation_table, "tables/ablation_apparent_vs_cv.csv", row.names = FALSE)






# 3: Statistical tests (univariable comparisons)

df_test <- df_cc

cont_vars <- c("Age","Height","Weight","ST_elevation_leads")
cont_vars <- intersect(cont_vars, names(df_test))

cat_vars <- c("Gender","Killip_class","Diabetes","Hypothension","Heart_rate",
              "Anterior_infarct_location","Previous_myocardial_infarction",
              "Hyperthension","Hypercholesterolaemia","Previous_angina_pectoris",
              "Family_history_of_MI","Time_To_Relief","Smoking")
cat_vars <- intersect(cat_vars, names(df_test))

# Continuous: t-test
cont_tests <- lapply(cont_vars, function(v) {
  p <- tryCatch(t.test(df_test[[v]] ~ df_test$Day30_mortality)$p.value, error = function(e) NA_real_)
  data.frame(variable = v, test = "t-test", p_value = p)
}) |> dplyr::bind_rows()

# Categorical: chi-square
cat_tests <- lapply(cat_vars, function(v) {
  tab <- table(df_test[[v]], df_test$Day30_mortality)
  p <- if (any(tab < 5)) fisher.test(tab)$p.value else chisq.test(tab)$p.value
  data.frame(variable = v, test = if (any(tab < 5)) "Fisher" else "Chi-square", p_value = p)
}) |> dplyr::bind_rows()

test_table <- dplyr::bind_rows(cont_tests, cat_tests) |>
  dplyr::arrange(p_value)

test_table


# # Table 1 (Descriptive stats by outcome)

df_desc <- df_cc %>% mutate(y = Day30_mortality)

# 1) Continuous variables (you decide the list)
cont_vars <- c("Age","Height","Weight","ST_elevation_leads")
cont_vars <- intersect(cont_vars, names(df_desc))

cont_table <- df_desc %>%
  group_by(y) %>%
  summarise(
    n = n(),
    across(all_of(cont_vars),
           list(mean = ~mean(.x), sd = ~sd(.x)),
           .names = "{.col}_{.fn}"),
    .groups = "drop"
  )

cont_table

# 2) Binary (0/1) variables -> report n and % of level "1"
bin_vars <- c("Gender","Diabetes","Hypothension","Heart_rate",
              "Anterior_infarct_location","Previous_myocardial_infarction",
              "Hyperthension","Hypercholesterolaemia","Previous_angina_pectoris",
              "Family_history_of_MI","Time_To_Relief")
bin_vars <- intersect(bin_vars, names(df_desc))

bin_table <- purrr::map_dfr(bin_vars, function(v){
  df_desc %>%
    group_by(y) %>%
    summarise(
      variable = v,
      n = n(),
      n1 = sum(.data[[v]] == 1, na.rm = TRUE),
      pct1 = 100 * n1 / n,
      .groups = "drop"
    )
})

bin_table

# 3) Multiclass variables (e.g., Smoking) -> n and % by category
if ("Smoking" %in% names(df_desc)) {
  multi_table <- df_desc %>%
    count(y, Smoking) %>%
    group_by(y) %>%
    mutate(pct = 100 * n / sum(n)) %>%
    ungroup()
  
  multi_table
}

# 4) Killip_class: n (%) by outcome (preferred over mean/sd)
if ("Killip_class" %in% names(df_desc)) {
  killip_table <- df_desc %>%
    mutate(Killip_class = factor(Killip_class, levels = sort(unique(Killip_class)))) %>%
    count(y, Killip_class) %>%
    group_by(y) %>%
    mutate(pct = 100 * n / sum(n)) %>%
    ungroup()
  
  killip_table
}


library(glmnet)
library(dplyr)
library(tibble)

x_full <- model.matrix(Day30_mortality ~ ., data = df_cc)[, -1, drop = FALSE]
y_full <- as.numeric(df_cc$Day30_mortality == "Dead")

set.seed(20251226)
cvfit_full_lasso <- cv.glmnet(
  x = x_full, y = y_full,
  family = "binomial",
  alpha = 1,
  nfolds = 10,
  type.measure = "auc",
  standardize = TRUE
)

lambda_lasso_min <- cvfit_full_lasso$lambda.min
cat("Selected lambda.min (AUC):", lambda_lasso_min, "\n\n")

coef_lasso_min <- coef(cvfit_full_lasso, s = "lambda.min")

final_lasso_table <- tibble(
  term = rownames(coef_lasso_min),
  beta = as.numeric(coef_lasso_min)
) %>%
  filter(abs(beta) > 1e-8)


print(final_lasso_table, n = Inf)



final_lasso_table %>%
  mutate(abs_beta = abs(beta)) %>%
  arrange(desc(abs_beta)) %>%
  select(-abs_beta) %>%
  print(n = Inf)


idx <- which(cvfit_full_lasso$lambda == cvfit_full_lasso$lambda.min)
cv_auc <- cvfit_full_lasso$cvm[idx]
cv_se  <- cvfit_full_lasso$cvsd[idx]

# ---- CV AUC at lambda.min
idx_min <- which(cvfit_full_lasso$lambda == cvfit_full_lasso$lambda.min)

cv_auc_min <- cvfit_full_lasso$cvm[idx_min]
cv_se_min  <- cvfit_full_lasso$cvsd[idx_min]

cat("lambda.min =", cvfit_full_lasso$lambda.min, "\n")
cat("CV AUC at lambda.min =", round(cv_auc_min, 3),
    "(SE =", round(cv_se_min, 3), ")\n")

