# Task 1: Air Compressor Failure Prediction

## Objective

Predict whether an air compressor on a metro train will fail within the next **6 hours**. This prediction is based on sensor readings collected every 10 minutes.

This is a **binary classification** task. The target column is `will_fail_next_6h`. A value of `1` indicates a failure is likely within the next 6 hours, while `0` means the compressor is operating normally.

## Background

The dataset comes from a real metro train's Air Production Unit (APU) compressor in Lisbon, Portugal. It was collected between February and August 2020. The compressor is monitored by 7 analogue and 8 digital sensors. During the data collection period, four severe air leak failures occurred, leading to an imbalanced prediction target.

## Inputs

- **train.csv** - Sensor readings collected every 10 minutes from February to April 2020, which includes the target label.
- **test.csv** - Sensor readings collected every 10 minutes from May to August 2020, without the target label.

### Features

| Column | Type | Description |
|---|---|---|
| `id` | int | Unique row identifier |
| `timestamp` | datetime | Start of the 10-minute window (UTC) |
| `TP2` | float | Compressor pressure (bar) |
| `TP3` | float | Pneumatic panel pressure (bar) |
| `H1` | float | Pressure drop at cyclonic separator filter (bar) |
| `DV_pressure` | float | Pressure drop at air dryer towers (bar) |
| `Reservoirs` | float | Downstream reservoir pressure (bar) |
| `Oil_temperature` | float | Compressor oil temperature (°C) |
| `Motor_current` | float | Motor phase current (A) |
| `COMP` | float | Air intake valve signal (digital, mean over window) |
| `DV_electric` | float | Compressor outlet valve signal (digital, mean) |
| `TOWERS` | float | Active drying tower indicator (digital, mean) |
| `MPG` | float | Load-start signal (digital, mean) |
| `LPS` | float | Low-pressure switch signal (digital, mean) |
| `Pressure_switch` | float | Tower discharge signal (digital, mean) |
| `Oil_level` | float | Oil level alarm signal (digital, mean) |
| `Caudal_impulse` | float | Air flow pulse count (digital, mean) |

## Output

Your model should create **submission.csv** with predictions for each row in test.csv.

## Submission Format

```
id,will_fail_next_6h
10000,0
10001,0
10002,1
...
```

- `id` must exactly match the `id` column in test.csv.
- `will_fail_next_6h` is an integer, either `0` (no failure) or `1` (failure expected within 6 hours).
- Provide one row for each test sample; the number of rows should match test.csv.

## Metric

**Binary F1-score** (positive class = 1).

```
Score = F1(y_true, y_pred, pos_label=1)
```

Higher scores are better. A perfect score is 1.0. A model that always predicts 0 has a score of 0.0.

## Important Notes

- The train/test split is **time-based**: training data ends before May 2020, and test data covers May to August 2020. Do not use any future data when creating features.
- The positive class (`will_fail_next_6h=1`) is **heavily imbalanced** since fewer than 1% of windows lead to a failure. Use appropriate sampling or class weighting methods to address this.
- The `timestamp` column is available for feature engineering, such as time-of-day or rolling windows, but should **not** be used to find failure windows directly from the dataset description.