# Dataset Card — MetroPT-3 (Air Compressor Sensor Data)

## Overview

The MetroPT-3 dataset contains multivariate time-series sensor readings collected from the Air Production Unit (APU) of a compressor aboard a metro train in Lisbon, Portugal. Data were logged continuously at 1 Hz (one reading per second) from February 2020 through August 2020, yielding approximately 1.5 million timestamped records. The APU compressor maintains air pressure for the train's pneumatic systems (braking, doors, suspension). The dataset captures real operational conditions including normal operation, maintenance events, and four high-severity air leak failures.

The data support predictive maintenance research including failure prediction, anomaly detection, operating state classification, and remaining useful life estimation.

## Source

- **Original repository:** UCI Machine Learning Repository — MetroPT-3 Dataset
- **URL:** https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
- **DOI:** https://doi.org/10.24432/C5VW3R
- **Collected by:** Narjes Davari, Bruno Veloso, Rita Ribeiro, João Gama — INESC TEC, University of Porto, Portugal
- **Funding:** CHIST-ERA grant CHIST-ERA-19-XAI-012 / FCT project CHIST-ERA/0004/2019
- **Introductory paper:** Davari et al. (2021). "Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry." *2021 IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA).*

## License
CC-BY-4.0

This dataset is licensed under Creative Commons Attribution 4.0 International.
https://creativecommons.org/licenses/by/4.0/legalcode
Sharing and adaptation permitted for any purpose with appropriate credit to the original creators.

**Citation:**
> Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). MetroPT-3 Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R

## Features

The dataset contains 15 sensor signals from 7 analogue and 8 digital sensors:

**Analogue sensors (continuous, real-valued):**

| Column | Unit | Description |
|---|---|---|
| `TP2` | bar | Pressure on the compressor |
| `TP3` | bar | Pressure generated at the pneumatic panel |
| `H1` | bar | Pressure drop at cyclonic separator filter discharge |
| `DV_pressure` | bar | Pressure drop at air dryer tower discharge; 0 when compressor is under load |
| `Reservoirs` | bar | Downstream reservoir pressure (should track TP3 closely) |
| `Motor_current` | A | Motor phase current: ~0A (off), ~4A (offloaded), ~7A (under load), ~9A (starting) |
| `Oil_temperature` | °C | Oil temperature inside the compressor |

**Digital sensors (binary electrical signals):**

| Column | Description |
|---|---|
| `COMP` | Air intake valve signal; active (1) when compressor is off or offloaded |
| `DV_eletric` | Outlet valve signal; active (1) when compressor is under load |
| `Towers` | Active drying tower indicator; 0 = tower 1, 1 = tower 2 |
| `MPG` | Load-start signal; activates when APU pressure falls below 8.2 bar |
| `LPS` | Low-pressure switch; activates when pressure falls below 7 bar |
| `Pressure_switch` | Detects air-drying tower discharge |
| `Oil_level` | Oil level alarm; active (1) when oil is below threshold |
| `Caudal_impulses` | Pulse counter for absolute air flow from APU to reservoirs |

**Known failure events (from company maintenance reports):**

| # | Start | End | Type | Severity |
|---|---|---|---|---|
| 1 | 2020-04-18 00:00 | 2020-04-18 23:59 | Air leak | High |
| 2 | 2020-05-29 23:30 | 2020-05-30 06:00 | Air leak | High |
| 3 | 2020-06-05 10:00 | 2020-06-07 14:30 | Air leak | High |
| 4 | 2020-07-15 14:30 | 2020-07-15 19:00 | Air leak | High |

## Splitting & Leakage

All three tasks derived from this dataset use a **time-based train/test split** (not random), reflecting the dataset authors' recommendation to use the first month(s) for training and the remainder for testing.

- **Task 1 (Failure Prediction):** Train = Feb–Apr 2020; Test = May–Aug 2020
- **Task 2 (State Classification):** Train = Feb–Mar 2020; Test = Apr–Aug 2020
- **Task 3 (Oil Temperature):** Train = Feb–Apr 2020; Test = May–Aug 2020

**Known leakage risks to watch for:**

1. **Motor_current → State label (Task 2):** The compressor state label in Task 2 was derived from Motor_current thresholds. Motor_current is therefore excluded from Task 2 features. Using it would make the task trivial.
2. **Failure timestamps in instructions:** The failure event timestamps are disclosed in the dataset description and this card. Models must not hard-code these timestamps to generate labels — predictions must come from learned sensor patterns.
3. **Rolling feature look-ahead (Task 3):** The pre-computed `_roll5m` features were constructed using only past values within each window. Any additional rolling features engineered at modelling time must also use only backward-looking windows.
4. **Temporal autocorrelation:** Oil temperature and pressure readings are strongly autocorrelated at 1-second resolution. Shuffled CV or using future observations as features would produce misleading validation scores.