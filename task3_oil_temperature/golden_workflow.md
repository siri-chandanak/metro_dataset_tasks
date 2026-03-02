# Golden Workflow - Task 3: Oil Temperature Regression

## Data Sanity Checks

**Steps:** Load train.csv and check: (1) distribution of `Oil_temperature` using a histogram and percentiles, (2) correlation of all features with the target, (3) scatter plots of TP2/Motor_current versus Oil_temperature, (4) look for any constant or nearly-constant features.

**Rationale:** Oil temperature strongly relates to compressor pressure and load. Visualizing these relationships shows that the task is solvable and highlights which features to prioritize. Any near-constant feature, like a digital signal that doesn't change in the training window, should be excluded.

**Dataset nuance:** Oil temperature fluctuates between 60°C and 90°C in this dataset. It follows a clear day/night pattern, where the compressor runs less at night and temperature drops, and a seasonal trend with higher temperatures in the summer months. Since the test set runs from May to August, expect its distribution to be a bit warmer than the training set.



## Validation Strategy

**Steps:** Use a time-series holdout. Hold out the last 3 weeks of training data (mid-April 2020) as the local validation set and train on data from February to early April.

**Rationale:** Shuffling the cross-validation would let the model interpolate between timestamps, easily reaching near-zero RMSE by memorizing temporal trends. A proper temporal holdout genuinely tests whether the model can perform under future conditions.

**Dataset nuance:** Oil temperature has high autocorrelation; consecutive readings are nearly identical. A naive model predicting the previous observation's temperature would score well in shuffled CV but would struggle in temporal CV. The temporal holdout effectively penalizes this.



## Preprocessing Plan

**Steps:**
1. Parse `timestamp` and extract the hour of the day (encoded as sin/cos), the day of the year (to capture seasonal trends), and whether the timestamp is during peak metro hours (6–9am, 4–8pm).
2. Use the existing `TP2_roll5m`, `TP3_roll5m`, and `Reservoirs_roll5m` features directly.
3. Create additional features: `load_intensity = Motor_current × TP2` (a proxy for compression work that leads to heat generation) and `offload_duration` (the count of consecutive DV_pressure=0 windows, indicating prolonged idle cooling).
4. Apply StandardScaler to continuous features.
5. Do not use lag values of `Oil_temperature` since the target is missing in the test set.

**Rationale:** Oil temperature is a result of compression work. The `Motor_current × TP2` variable estimates instant heat generation. Idle duration tracks the cooling effect during prolonged offloading. These features, informed by domain knowledge, should perform better than random feature selection.

**Dataset nuance:** The rolling features provided (`_roll5m`) capture pressure data over 5 minutes, reflecting sustained load conditions rather than brief spikes. This is crucial because oil temperature reacts slowly; a sudden increase in current has less thermal effect than sustained elevated pressure over 5 minutes.



## Baseline Model

**Steps:** Train a `Ridge` regression model using all raw features, excluding the timestamp and rolling features. Measure RMSE on the temporal holdout.

**Rationale:** A linear baseline helps identify the linear signal strength and catch any obvious preprocessing problems, like unscaled features skewing coefficients. Ridge regression is more suitable than ordinary least squares for high-dimensional, correlated sensor data.

**Dataset nuance:** Expect a baseline RMSE of about 3–5°C. The main non-linearity arises from the interaction between Motor_current and load state. Oil heats up faster with sustained high load, which a linear model may approximate but cannot fully capture.



## Iteration Plan

**Steps:**
1. Add the engineered features (`load_intensity`, seasonal/time features). Anticipate an RMSE improvement of about 0.5–1°C.
2. Switch to `GradientBoostingRegressor` or `LightGBM`. Adjust `learning_rate` (0.05–0.1), `max_depth` (4–6), and `n_estimators` (300–800) using the temporal holdout.
3. Test whether including `compressor_state` as a feature (if you completed Task 2) improves predictions. The oil temperature should rise more steeply in state 2 (under load) than in state 1 (offloaded).
4. Test a simple exponential smoothing model to ensure the ML model learns more than just smoothing the signal.

**Rationale:** Tree ensembles naturally handle the non-linear relationships between compressor load and oil temperature. LightGBM is preferred for large-scale time-series data due to its speed with histogram binning.

**Dataset nuance:** Summer months (June–August) in the test set will likely have higher ambient temperatures, leading to a consistent upward shift in oil temperature compared to training. Consider adding `sin(2π × day_of_year / 365)` as a seasonal feature to help the model adjust to this trend.



## Error Analysis

**Steps:** Plot residuals (`y_pred - y_true`) over time on the validation set. Look for: (1) systematic drift (residuals increasing over the holdout period), (2) spikes connected with state transitions, (3) periods of consistent over- or under-prediction.

**Rationale:** Temporal residual plots show whether errors are random (a good sign) or systematic (indicating a need for adjustments). A drift pattern suggests the model is missing the seasonal temperature trend. Spikes at state transitions imply the model struggles to respond to rapid operational changes.

**Dataset nuance:** When the compressor starts from a cool idle period, oil temperature lags behind the predicted value due to the gradual heating process. Residuals may be consistently negative in the initial minutes following a cold start. This lag is expected and hard to reduce without introducing lag features.



## Leaderboard Safety

**Steps:** Verify: (1) all predictions are finite floats (no NaN, no inf), (2) the predicted temperature range is reasonable (about 55–95°C), (3) the submission row count matches test.csv.

**Rationale:** Tree models can sometimes produce extreme predictions when test features differ from the training distribution, like very high summer temperatures. Clip predictions to [50, 100] as a precaution.



## Submission Checks

**Steps:** Run the scorer locally. Confirm that RMSE is within the expected range. Ensure that perfect_submission.csv scores close to 0.0 and that sample_submission.csv scores around 3–5°C RMSE (since it predicts the training mean).