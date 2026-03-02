# Task 3: Oil Temperature Regression

## Objective

Predict the oil temperature (°C) of a metro train's air compressor at each timestep. Use all other sensor readings along with engineered rolling-window pressure features.

This is a regression task. Predicting the oil temperature accurately helps with thermal monitoring and alerts for overheating conditions.

## Background

Oil temperature in the APU compressor is affected by the thermal dynamics of compression work, surrounding conditions, and oil circulation. It generally rises gradually under continuous load and recovers during idle or offloaded periods. Since it responds slowly to operational changes, there is significant temporal autocorrelation, but the task requires predictions based on cross-sectional sensor snapshots, not past temperature values.

## Inputs

- **train.csv** - Sensor readings sampled at about 30-second intervals from February to April 2020. It includes `Oil_temperature` as the target.
- **test.csv** - Sensor readings from May to August 2020, without `Oil_temperature`.

### Features

| Column | Type | Description |
|---|---|---|
| `id` | int | Unique row identifier |
| `timestamp` | datetime | Measurement timestamp |
| `TP2` | float | Compressor pressure (bar) |
| `TP3` | float | Pneumatic panel pressure (bar) |
| `H1` | float | Cyclonic separator pressure drop (bar) |
| `DV_pressure` | float | Air dryer tower pressure drop (bar) |
| `Reservoirs` | float | Reservoir downstream pressure (bar) |
| `Motor_current` | float | Motor phase current (A) |
| `COMP` | int | Air intake valve signal |
| `DV_electric` | int | Outlet valve signal |
| `TOWERS` | int | Active tower indicator |
| `MPG` | int | Load-start signal |
| `LPS` | int | Low-pressure alarm signal |
| `Pressure_switch` | int | Tower discharge signal |
| `Oil_level` | int | Oil level alarm |
| `Caudal_impulse` | int | Air flow pulse counter |
| `TP2_roll5m` | float | 5-minute rolling mean of TP2 |
| `TP3_roll5m` | float | 5-minute rolling mean of TP3 |
| `Reservoirs_roll5m` | float | 5-minute rolling mean of Reservoirs |

## Target

| Column | Type | Description |
|---|---|---|
| `Oil_temperature` | float | Oil temperature in °C (target) |

## Output

Generate **submission.csv** with predicted oil temperatures for all test rows.

## Submission Format

```
id,Oil_temperature
80000,71.34
80001,71.41
80002,70.98
...
```

- `id`: must match test.csv exactly.
- `Oil_temperature`: predicted float value in °C.

## Metric

**RMSE (Root Mean Squared Error)** - lower values are better.

```
Score = sqrt(mean((y_true - y_pred)^2))
```

A simple baseline predicting the training set mean achieves about 3 to 5°C RMSE. A strong model should reach below 1°C RMSE.

## Important Notes

- The train/test split is time-based (train: Feb–Apr; test: May–Aug). Summer months (Jun–Aug) may have higher baseline temperatures due to heat.
- `Oil_temperature` is not available in test.csv; do not use past temperature values as a feature.
- The rolling features (`_roll5m`) were calculated from the full dataset before splitting and are safe to use. Be careful not to create additional rolling features that could cause look-ahead leakage.
- `timestamp` can be used for feature engineering (time-of-day, day-of-week) but should not be used to retrieve ground-truth temperatures.