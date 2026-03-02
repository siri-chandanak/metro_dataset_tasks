# Golden Workflow - Task 1: Air Compressor Failure

## Data Sanity Checks

**Steps:** Load train.csv and check: (1) class balance of `will_fail_next_6h`, (2) the timestamp range and continuity, (3) sensor value distributions for clear out-of-range readings, (4) correlation matrix of sensor features.

**Rationale:** The failure class is expected to be very rare, less than 1% of 10-minute windows. Confirming the exact imbalance ratio helps inform the choice of sampling strategy and how to interpret model outputs. Checking the continuity of timestamps shows whether any windows are missing, which is important for rolling-feature engineering.

**Dataset nuance:** The four failure events are close together in time, each lasting hours to a maximum of 2 days. Since the label is given based on whether a failure starts within 6 hours, the number of positive windows is small but predictable. If the positive count is unexpectedly low, such as 0, it likely means the failure timestamps were not parsed correctly.

## Validation Strategy

**Steps:** Use a **time-series cross-validation** strategy with 3 folds. Each fold will advance the training cutoff by one month and evaluate the next month. Do not shuffle.

**Rationale:** Shuffling the k-fold would lead to look-ahead leakage. Future sensor patterns, including pre-failure signs, would show up in the training fold. Time-series cross-validation provides a realistic estimate of how the model performs on future months.

**Dataset nuance:** Each of the 4 failures happens in a different month: April, May, June, and July. This means each cross-validation fold only sees 1 or 2 failure events. Expect high variance in fold-level F1 scores; report the mean and standard deviation. A fold with no positive test examples should be removed from the average.


## Preprocessing Plan

**Steps:**
1. Parse `timestamp` and extract hour-of-day, day-of-week, and month.
2. Calculate rolling statistics (mean, std, min, max) over 30-minute and 2-hour lookback windows for all analogue sensors (TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current).
3. Compute rate-of-change (difference over 1 window) for TP2 and Motor_current; sudden changes in pressure or current may signal failure.
4. Do **not** impute; the dataset has no missing values according to the dataset card.
5. Apply StandardScaler to all continuous features; digital signals (COMP, DV_electric, etc.) can stay as they are.

**Rationale:** Raw 10-minute mean values do not capture temporal dynamics. Rolling features show recent trends, volatility, and acceleration, which are significant indicators of potential failures (e.g., pressure dropping over 2 hours or a steady increase in motor current).

**Dataset nuance:** DV_pressure is 0 when the compressor is under load and non-zero during unloaded/discharge states. A rolling standard deviation of DV_pressure indicates how often load/unload cycles occur, which might increase before an air leak.

## Baseline Model

**Steps:** Train a `LogisticRegression` with `class_weight='balanced'` and `C=0.1` using the raw sensor features (no rolling features). Evaluate on the first time-series CV fold.

**Rationale:** A balanced logistic regression provides a baseline and checks if the validation pipeline works. It also identifies which raw sensors are most predictive.

**Dataset nuance:** Expect the baseline F1 around 0.1 to 0.3; the task is genuinely difficult. A model achieving F1 greater than 0.5 on the CV set is performing well. If the baseline F1 equals 0, ensure the positive class is present in both the training and validation folds.

## Iteration Plan

**Steps:**
1. Add rolling features (30-minute and 2-hour windows) and expect a meaningful increase in F1.
2. Switch to `GradientBoostingClassifier` or `XGBoostClassifier` with `scale_pos_weight = n_negative / n_positive`.
3. Adjust the decision threshold; instead of 0.5, pick the threshold that maximizes F1 on the CV validation fold using `precision_recall_curve`.
4. Use SMOTE oversampling on the training fold only and compare it to the `scale_pos_weight` method.
5. Test a 12-hour and 3-hour horizon to check sensitivity.

**Rationale:** Tree ensembles capture non-linear interactions between sensors (e.g., high temperature and dropping pressure equals danger). Adjusting the threshold is crucial for imbalanced classification; the default 0.5 threshold often results in poor recall for rare events.

**Dataset nuance:** The 6-hour prediction horizon means windows 6 hours before a failure are marked positive. In practice, sensor anomalies usually begin 1 to 3 hours before failure, so the positive window may display a weaker signal at its start. Consider using a shorter 2-hour horizon for a stronger signal, at the expense of less lead time.

## Error Analysis

**Steps:** After training the best model, gather all false negatives (missed failures) and false positives. For each false negative, plot the sensor time series in the 12 hours before the failure window to identify what patterns the model missed.

**Rationale:** With only 4 failure events, each missed failure is significant and informative. Looking at false negatives often shows specific sensor patterns (e.g., DV_pressure oscillation, slow Motor_current decline) that can be transformed into explicit features.

**Dataset nuance:** Some failure events last several days (e.g., failure #3: June 5 to 7). False positives that happen during failure periods but outside the exact labeled window may not be true errors; the compressor was likely degraded during that time. Consider extending the positive label window by ±6 hours for robustness.

## Leaderboard Safety

**Steps:** Before final submission: (1) ensure predictions are binary integers (0 or 1), (2) confirm that the submission ID column matches test.csv exactly, (3) check that the positive rate in predictions is reasonable (e.g., 0.5% to 5%).

**Rationale:** The submission format requires integer labels, not probabilities. A well-calibrated model should predict a small portion of positives; if your submission shows 50% positives, the threshold was likely not set correctly.

**Dataset nuance:** The test set (May to August) includes 3 out of 4 failure events. Expect around 10 to 30 positive windows in the test set. If the scorer returns 0.0 and you think your model is working, verify that positive IDs are correctly aligned.

## Submission Checks

**Steps:** Run `python score_submission.py --submission-path submission.csv --solution-path solution.csv` locally using the provided solution.csv to confirm the script returns a valid float and matches expectations.

Check: (1) all test IDs are present, (2) no null values in `will_fail_next_6h`, (3) values are only 0 or 1, (4) the file has exactly 2 columns.