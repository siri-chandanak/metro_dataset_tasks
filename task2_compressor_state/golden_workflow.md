# Golden Workflow - Task 2: Compressor Operating State Classification

## Data Sanity Checks

**Steps:** Load train.csv and check: (1) class distribution of `compressor_state`, (2) that `Motor_current` is not in the feature columns, (3) value ranges for each sensor, (4) correlation between `DV_electric`, `DV_pressure`, and the state label.

**Rationale:** The state label comes from Motor_current thresholds, and Motor_current is purposely left out. Checking the correlation of remaining sensors with the label ensures that the task can be completed. If DV_electric and DV_pressure show very low correlation with the state, there may be a data problem.

**Dataset nuance:** State 3 (starting) is very rare. The compressor mostly operates in state 1 (offloaded) or 2 (under load). State 0 (off) is also not common. Check the actual row counts for each class to set class weights properly.



## Validation Strategy

**Steps:** Use a time-based validation split. Hold out the last 2 weeks of the training data (mid-to-late March 2020) as a local validation set. Do not use shuffled k-fold.

**Rationale:** The compressor's behavior changes over time due to seasonal temperature changes and gradual equipment wear. A temporal holdout better represents generalization to the test period (April to August) compared to random splits.

**Dataset nuance:** Operating cycles (on/off/load patterns) may follow daily and weekly patterns related to metro service schedules. A 2-week holdout at the boundary captures end-of-winter behavior, which shifts toward early spring conditions seen in the test set.



## Preprocessing Plan

**Steps:**
1. Parse `timestamp` and extract: hour-of-day and day-of-week. Metro trains run on schedules, so these cyclical features (encoded as sin/cos) reflect demand patterns.
2. Compute 1-minute rolling means for TP2, TP3, DV_pressure, and Reservoirs. These smooth out noisy pressure readings and clarify state boundaries.
3. Compute the difference between `TP3` and `Reservoirs`. When they diverge, it indicates a state transition.
4. Encode hour-of-day cyclically: `hour_sin = sin(2π × hour / 24)`, `hour_cos = cos(2π × hour / 24)`.
5. Apply StandardScaler to continuous features. Keep binary digital signals as integers.

**Rationale:** Pressure sensors are the main differentiator between offloaded (state 1) and under-load (state 2) states. DV_pressure drops to near 0 under load - this is the most important feature after removing Motor_current. Rolling means lessen the noise from 1-second readings and sharpen this boundary.

**Dataset nuance:** DV_electric is also a strong signal (it is 1 when under load), but combining DV_pressure, COMP, and DV_electric nearly perfectly represents the state. A model using just these three should achieve over 90% accuracy. The challenge is in properly classifying the rare starting (state 3) and off (state 0) states and handling sensor noise at state boundaries.



## Baseline Model

**Steps:** Train a `RandomForestClassifier` with `class_weight='balanced'` and 100 trees on the raw features (no rolling features or temporal features). Assess macro F1 on the local validation set.

**Rationale:** Random forests deal well with mixed feature types (continuous and binary), are robust against scale differences, and can support class weighting. They also provide feature importances to inform the next iteration.

**Dataset nuance:** The baseline should already achieve macro F1 above 0.85 because the digital signals (DV_electric, COMP, DV_pressure) are very discriminative. If the baseline F1 is below 0.7, confirm that Motor_current was not mistakenly included in the feature set.



## Iteration Plan

**Steps:**
1. Review feature importances from the baseline. DV_electric, DV_pressure, and COMP should be at the top.
2. Add rolling means for TP2, TP3, and DV_pressure (1-minute window). Re-evaluate - expect improved detection of state 2 (active).
3. Switch to `XGBoostClassifier` with `sample_weight` inversely related to class frequency. Tune `max_depth` (3-6) and `n_estimators` (200-500) using CV.
4. Specifically check confusion between state 0 (off) and state 1 (offloaded): add a feature `motor_off_proxy = (COMP == 1) & (DV_electric == 0)` which indicates state 0.
5. Evaluate per-class F1 scores along with macro F1 to identify class-specific weaknesses.

**Rationale:** The rare classes (0 and 3) usually have lower F1 scores in tree models. Adding crafted proxy features for rare states uses domain knowledge to directly address training data scarcity.

**Dataset nuance:** State 0 (off) transitions can be sudden. The MPG signal activates just before the compressor restarts. A feature `restart_imminent = (MPG == 1) & (DV_electric == 0)` might help clarify state boundaries.



## Error Analysis

**Steps:** After training the final model, plot the confusion matrix. For the most common error (likely confusion between state 1 and state 2), visualize the time series of TP2, DV_pressure, and DV_electric around the misclassified periods.

**Rationale:** State boundary errors are likely driven by noise. The model sees sensor values exactly at a transition point. Understanding whether errors cluster at transitions (inevitable) or mid-state (correctable with better features) helps decide if more feature engineering is necessary.

**Dataset nuance:** Because the data is sampled at 10-second intervals and state transitions happen quickly, some rows will genuinely sit at state boundaries. Accept roughly 1-2% boundary ambiguity as unavoidable noise.



## Leaderboard Safety

**Steps:** Confirm: (1) all predicted labels are integers in {0, 1, 2, 3}, (2) the class distribution in predictions is similar to the training distribution (within 2x), (3) there are no null values in the submission.

**Rationale:** A model that only predicts state 1 and 2 will score 0.5 macro F1 (zero on states 0 and 3). Ensure that all 3 states are represented in your submission.



## Submission Checks

**Steps:** Run the scorer locally with the provided solution.csv. Confirm the output is a single float between 0 and 1. Verify the submission has exactly 2 columns (`id`, `compressor_state`) and the same row count as test.csv.