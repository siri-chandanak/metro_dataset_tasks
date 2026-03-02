# Task 2: Classification of Compressor Operating States ## Goal


Using data from digital control, pressure, and temperature sensors, classify the **operating state** of a metro train's air compressor at each timestep **without access to the Motor_current sensor**, which directly encodes the state.

There are four possible states in this **multiclass classification** task. ## Background

Depending on system pressure and demand, a metro train's Air Production Unit (APU) compressor can run in a variety of modes. The most direct indicator of state is the motor current, but it might not be available in actual deployments due to sensor failure or cost savings. You must use the remaining 14 sensors to determine the operating mode in this task. ## Inputs

- **train.csv** - Timestamped sensor readings with state labels from February to March 2020 (every ~10 seconds).
- **test.csv** - Sensor readings from April–August 2020 without state labels. Predict the state for each test row.

### Features

| Column | Type | Description |
|---|---|---|
| `id` | int | Unique row identifier |
| `timestamp` | datetime | Measurement timestamp |
| `TP2` | float | Compressor pressure (bar) |
| `TP3` | float | Pneumatic panel pressure (bar) |
| `H1` | float | Cyclonic separator filter pressure drop (bar) |
| `DV_pressure` | float | Air dryer tower pressure drop (bar); 0 = compressor under load |
| `Reservoirs` | float | Reservoir downstream pressure (bar) |
| `Oil_temperature` | float | Oil temperature (°C) |
| `COMP` | int | Air intake valve signal: 1 = compressor off or offloaded |
| `DV_electric` | int | Outlet valve signal: 1 = under load, 0 = off/offloaded |
| `TOWERS` | int | Active tower indicator (0 = tower 1, 1 = tower 2) |
| `MPG` | int | Load-start signal |
| `LPS` | int | Low-pressure alarm (1 = pressure below 7 bar) |
| `Pressure_switch` | int | Tower discharge signal |
| `Oil_level` | int | Oil level alarm (1 = below threshold) |
| `Caudal_impulse` | int | Air flow pulse counter |

## State Label Definition

| Label | State | Motor_current range | Description |
|---|---|---|---|
| `0` | Off | < 1.0 A | Compressor fully off |
| `1` | Offloaded | 1.0 – 5.5 A | Running but not compressing (~4A) |
| `2` | Active | ≥ 5.5 A | Actively compressing or in startup surge |

## Output

Generate **submission.csv** with predicted state labels for all test rows.

## Submission Format

```
id,compressor_state
50000,2
50001,2
50002,1
...
```

- `id`: must match test.csv exactly
- `compressor_state`: integer in {0, 1, 2}

## Metric

**Macro F1-score** - equally weighted F1 across all 3 classes.

```
Score = F1(y_true, y_pred, average='macro')
```

Higher is better. Perfect score = 1.0. Macro averaging penalises poor performance on the minority class (state 0: off).

## Important Notes


- To make the task easier, **Motor_current** is purposefully left out of train.csv and test.csv.
- Time is the basis for the train/test split (train: February–March; test: April–August). Seasonal temperature variations and equipment wear can cause sensor behavior to change over time.
- The difficult classes are state `0` (off) and state `2` (active); state 0 transitions can be abrupt, and state 2 necessitates inferring high motor load solely from pressure signals. Think about training that is weighted by class.