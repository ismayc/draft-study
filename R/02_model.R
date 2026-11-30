# Draft model: independent R implementation (tidyverse).
# Same definitions as ../python/02_model.py, built from the same raw inputs
# (data/), never from Python's tables. 03_reconcile.py compares every output
# table: point estimates to 1e-6, bootstrap interval endpoints within the
# tolerances it states (each language draws its own resamples).
# Run: Rscript R/02_model.R (after python/01_harvest.py)

suppressPackageStartupMessages(library(tidyverse))

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=",
  commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(root, "R", "functions.R"))
out <- file.path(root, "output")

tv <- readr::read_csv(file.path(root, "data", "torvik_2011_2022.csv"),
                      col_types = readr::cols(.default = "c"))

final <- tv |>
  mutate(year = as.integer(year), raw_n = norm_name(player_name)) |>
  # Torvik's pick column filters to drafted players; the alias table admits
  # the few drafted players whose pick is blank, by (name, year).
  filter((pick != "" & !is.na(pick)) |
           paste(raw_n, year, sep = "|") %in% ADMIT_BLANK_PICK) |>
  arrange(year) |>
  group_by(pid) |>
  slice_tail(n = 1) |>
  ungroup() |>
  mutate(name_n = apply_aliases(raw_n))

dh <- readr::read_csv(file.path(root, "data", "draft_history.csv"),
                      show_col_types = FALSE) |>
  filter(between(SEASON, 2011, 2022)) |>
  mutate(name_n = norm_name(PLAYER_NAME))

by_name <- final |>
  # many-to-many is expected: cross-class name collisions (two players, same
  # normalized name) are resolved by the year == SEASON filter below.
  inner_join(dh |> select(name_n, PERSON_ID, SEASON, OVERALL_PICK),
             by = "name_n", relationship = "many-to-many")
joined <- by_name |> filter(year == SEASON)

# Join diagnostics for the validation gates.
lottery <- dh |>
  filter(ORGANIZATION_TYPE == "College/University", OVERALL_PICK <= 14)
year_agree <- nrow(joined) / nrow(by_name)
lottery_matched <- mean(lottery$PERSON_ID %in% joined$PERSON_ID)

min_files <- list.files(file.path(root, "data", "nba_min"),
                        full.names = TRUE, pattern = "^min_")
mins <- purrr::map_dfr(min_files, function(p) {
  readr::read_csv(p, show_col_types = FALSE) |>
    mutate(start_year = as.integer(substr(sub("min_", "", basename(p)), 1, 4)))
})

first3 <- joined |>
  select(PERSON_ID, SEASON) |>
  left_join(mins |> rename(PERSON_ID = PLAYER_ID), by = "PERSON_ID") |>
  filter(start_year >= SEASON, start_year <= SEASON + 2) |>
  group_by(PERSON_ID) |>
  summarise(min3 = sum(MIN), .groups = "drop")

df <- joined |>
  left_join(first3, by = "PERSON_ID") |>
  mutate(min3 = replace_na(min3, 0),
         rotation = as.numeric(min3 >= ROTATION_MIN),
         log_pick = log(as.numeric(OVERALL_PICK)),
         ht_in = ht_inches(ht),
         age = age_at_draft(dob, SEASON),
         class_num = as.numeric(CLASS_NUM[yr]),
         three_a_pg = as.numeric(three_a) / as.numeric(g),
         across(c(obpm, dbpm, usg, ts_per, orb_per, drb_per, ast_per,
                  to_per, blk_per, stl_per, ftr), as.numeric)) |>
  drop_na(all_of(FEATURES)) |>
  arrange(SEASON, OVERALL_PICK, PERSON_ID)

cat(sprintf("%d drafted college players modeled (base rate %.3f)\n",
            nrow(df), mean(df$rotation)))
df |>
  select(PERSON_ID, player_name, team, SEASON, OVERALL_PICK, min3, rotation,
         all_of(FEATURES)) |>
  readr::write_csv(file.path(out, "model_frame_r.csv"))

fit_and_score <- function(df, features) {
  train <- df |> filter(SEASON %in% TRAIN_YEARS)
  test <- df |> filter(SEASON %in% TEST_YEARS)
  Xtr <- cbind(1, as.matrix(train[features]))
  Xte <- cbind(1, as.matrix(test[features]))
  beta <- logistic_irls(Xtr, train$rotation)
  ptr <- predict_prob(Xtr, beta)
  pte <- predict_prob(Xte, beta)
  list(beta = beta, names = c("intercept", features),
       train_auc = auc(ptr, train$rotation), test_auc = auc(pte, test$rotation),
       train_logloss = log_loss(ptr, train$rotation),
       test_logloss = log_loss(pte, test$rotation),
       pred_test = pte, y_test = test$rotation, test = test)
}

m0 <- fit_and_score(df, "log_pick")
m1 <- fit_and_score(df, FEATURES)

tibble(term = m0$names, coef = m0$beta) |>
  readr::write_csv(file.path(out, "coefficients_m0_r.csv"))
tibble(term = m1$names, coef = m1$beta) |>
  readr::write_csv(file.path(out, "coefficients_m1_r.csv"))
tibble(model = c("pick_only", "pick_plus_college"),
       train_auc = c(m0$train_auc, m1$train_auc),
       test_auc = c(m0$test_auc, m1$test_auc),
       train_logloss = c(m0$train_logloss, m1$train_logloss),
       test_logloss = c(m0$test_logloss, m1$test_logloss)) |>
  readr::write_csv(file.path(out, "metrics_r.csv"))
quintile_calibration(m1$pred_test, m1$y_test) |>
  readr::write_csv(file.path(out, "calibration_test_r.csv"))
quintile_calibration(m0$pred_test, m0$y_test) |>
  readr::write_csv(file.path(out, "calibration_test_m0_r.csv"))

# Every test player's forecast from each model; shift > 0 means the college
# stats raised the forecast.
m1$test |>
  mutate(p_pick_only = m0$pred_test, p_pick_plus_college = m1$pred_test,
         shift = p_pick_plus_college - p_pick_only) |>
  select(PERSON_ID, player_name, SEASON, OVERALL_PICK, min3, rotation,
         p_pick_only, p_pick_plus_college, shift) |>
  arrange(desc(shift), PERSON_ID) |>
  readr::write_csv(file.path(out, "test_predictions_r.csv"))

# The same two models scored four ways: does the null depend on the split?
score_split <- function(fold) {
  p0 <- out_of_fold(df, "log_pick", fold)
  p1 <- out_of_fold(df, FEATURES, fold)
  c(auc(p0, df$rotation), auc(p1, df$rotation),
    log_loss(p0, df$rotation), log_loss(p1, df$rotation))
}
splits <- list(
  in_sample_train = c(m0$train_auc, m1$train_auc, m0$train_logloss,
                      m1$train_logloss),
  random_rows = score_split(df$PERSON_ID %% CV_FOLDS),
  leave_one_class_out = score_split(df$SEASON),
  era_holdout = c(m0$test_auc, m1$test_auc, m0$test_logloss, m1$test_logloss)
)
splits |>
  enframe(name = "split", value = "v") |>
  mutate(auc_pick_only = map_dbl(v, 1), auc_pick_plus_college = map_dbl(v, 2),
         logloss_pick_only = map_dbl(v, 3),
         logloss_pick_plus_college = map_dbl(v, 4),
         auc_gain = auc_pick_plus_college - auc_pick_only) |>
  select(-v) |>
  readr::write_csv(file.path(out, "split_comparison_r.csv"))

# Observed rotation rate by pick band (all classes, Wilson interval) next to
# the pick-only curve's mean fitted value for the same players.
fitted_all <- predict_prob(cbind(1, df$log_pick), m0$beta)
PICK_BANDS |>
  mutate(band = paste(pick_lo, pick_hi, sep = "-"),
         rows = map2(pick_lo, pick_hi, \(lo, hi)
                     which(df$OVERALL_PICK >= lo & df$OVERALL_PICK <= hi)),
         n = map_int(rows, length),
         made = map_dbl(rows, \(r) sum(df$rotation[r])),
         observed = made / n,
         obs_lo = map2_dbl(made, n, \(k, n) wilson(k, n)[["lo"]]),
         obs_hi = map2_dbl(made, n, \(k, n) wilson(k, n)[["hi"]]),
         fitted = map_dbl(rows, \(r) mean(fitted_all[r]))) |>
  select(band, pick_lo, pick_hi, n, made, observed, obs_lo, obs_hi, fitted) |>
  readr::write_csv(file.path(out, "pick_bands_r.csv"))

# Player bootstrap of the held-out classes: resample test players and
# rescore the fixed predictions (paired for the differences).
set.seed(SEED)
y_te <- m0$y_test
n_te <- length(y_te)
test_draws <- map(seq_len(N_BOOT), function(i) {
  idx <- sample.int(n_te, n_te, replace = TRUE)
  yi <- y_te[idx]
  a0 <- auc(m0$pred_test[idx], yi)
  a1 <- auc(m1$pred_test[idx], yi)
  l0 <- log_loss(m0$pred_test[idx], yi)
  l1 <- log_loss(m1$pred_test[idx], yi)
  tibble(test_auc_pick_only = a0, test_auc_pick_plus_college = a1,
         test_auc_gain = a1 - a0, test_logloss_pick_only = l0,
         test_logloss_change = l1 - l0)
}) |> list_rbind()
estimates <- c(test_auc_pick_only = m0$test_auc,
               test_auc_pick_plus_college = m1$test_auc,
               test_auc_gain = m1$test_auc - m0$test_auc,
               test_logloss_pick_only = m0$test_logloss,
               test_logloss_change = m1$test_logloss - m0$test_logloss)

# Player bootstrap of the training classes: refit the pick-only curve.
train <- df |> filter(SEASON %in% TRAIN_YEARS)
X_tr <- cbind(1, train$log_pick)
grid <- cbind(1, log(1:60))
curves <- map(seq_len(N_BOOT), function(i) {
  idx <- sample.int(nrow(train), nrow(train), replace = TRUE)
  predict_prob(grid, logistic_irls(X_tr[idx, ], train$rotation[idx]))
})
curve_mat <- do.call(rbind, curves)
flips <- map_int(curves, coin_flip_pick)

picks <- 1:60
curve <- predict_prob(cbind(1, log(picks)), m0$beta)
gap <- abs(curve - 0.5)
tibble(pick = picks, p_rotation = curve, coin_flip = as.integer(gap == min(gap))) |>
  readr::write_csv(file.path(out, "pick_curve_r.csv"))
band <- tibble(pick = picks,
               lo = apply(curve_mat, 2, \(x) percentile_ci(x)[1]),
               hi = apply(curve_mat, 2, \(x) percentile_ci(x)[2]))
readr::write_csv(band, file.path(out, "pick_curve_band_r.csv"))

intervals <- names(estimates) |>
  map(\(s) {
    ci <- percentile_ci(test_draws[[s]])
    tibble(stat = s, estimate = estimates[[s]], lo = ci[1], hi = ci[2],
           unit = "test player", draws = N_BOOT)
  }) |>
  list_rbind() |>
  bind_rows(tibble(stat = "coin_flip_pick", estimate = coin_flip_pick(curve),
                   lo = percentile_ci(flips)[1], hi = percentile_ci(flips)[2],
                   unit = "train player", draws = N_BOOT))
readr::write_csv(intervals, file.path(out, "intervals_r.csv"))
print(intervals)

base_rate <- mean(df$rotation)
tibble(
  check = c("inferred draft year agrees with DraftHistory (share of name matches)",
            "lottery picks from colleges matched to Torvik",
            "base rate of rotation outcome in a sane band",
            "pick-only test AUC beats coin flip decisively",
            "base rate bounded above"),
  value = c(year_agree, lottery_matched, base_rate, m0$test_auc, base_rate),
  threshold = c(0.97, 0.98, 0.25, 0.65, 0.60),
  direction = c(">=", ">=", ">=", ">=", "<=")
) |>
  mutate(passed = if_else(direction == ">=", value >= threshold,
                          value <= threshold)) |>
  readr::write_csv(file.path(out, "validation_r.csv"))

# ggplot mirror of the pick curve, its bootstrap band, and the observed
# share by pick band.
bands_r <- readr::read_csv(file.path(out, "pick_bands_r.csv"),
                           show_col_types = FALSE) |>
  mutate(mid = (pick_lo + pick_hi) / 2)
fig1 <- ggplot(band, aes(pick)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), fill = "#1E3A5F", alpha = 0.18) +
  geom_line(aes(y = curve), colour = "#1E3A5F", linewidth = 1) +
  geom_pointrange(data = bands_r,
                  aes(x = mid, y = observed, ymin = obs_lo, ymax = obs_hi),
                  colour = "#C8102E", size = 0.3) +
  geom_hline(yintercept = 0.5, linetype = "dashed", colour = "#898781") +
  labs(title = "Base rate of a rotation player (2,000+ min in 3 seasons) by draft slot",
       subtitle = "Line: pick-only fit (2011-2018) with bootstrap band. Points: observed share by pick band.",
       x = "overall pick", y = "P(rotation)") +
  theme_minimal()
ggsave(file.path(root, "figures", "fig1_pick_curve_r.png"), fig1,
       width = 7, height = 5, dpi = 150)

cat("R outputs written\n")
