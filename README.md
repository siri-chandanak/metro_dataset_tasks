# MetroPT-3 Project Learn Task
## 3 Tasks from the MetroPT-3 Air Compressor Dataset

## Setup

```bash
pip install -r requirements.txt
```

## Step 1: Download the Dataset

Download `MetroPT3(AirCompressor).csv` from:
https://archive.ics.uci.edu/dataset/791/metropt+3+dataset

(Click "Download (208.3 MB)")

## Step 2: Generate All Task Files

Place `MetroPT3(AirCompressor).csv` in this folder, then run:

```bash
python prep_all_tasks.py --input "MetroPT3(AirCompressor).csv" --out-dir .
```

This generates all CSV files for all 3 tasks:

```
task1_failure_prediction/
    train.csv
    test.csv
    solution.csv
    sample_submission.csv
    perfect_submission.csv
    score_submission.py      ← already included
    instruction.md           ← already included
    golden_workflow.md       ← already included
    dataset_card.md          ← already included

task2_compressor_state/      (same structure)
task3_oil_temperature/       (same structure)
```

## Step 3: Verify Scoring Works

```bash
# Task 1 should print ~1.0
python task1_failure_prediction/score_submission.py \
  --submission-path task1_failure_prediction/perfect_submission.csv \
  --solution-path task1_failure_prediction/solution.csv

# Task 2 should print ~1.0
python task2_compressor_state/score_submission.py \
  --submission-path task2_compressor_state/perfect_submission.csv \
  --solution-path task2_compressor_state/solution.csv

# Task 3 should print ~0.0
python task3_oil_temperature/score_submission.py \
  --submission-path task3_oil_temperature/perfect_submission.csv \
  --solution-path task3_oil_temperature/solution.csv
```

## Task Summary

| # | Task | Type | Metric | Train Period | Test Period |
|---|---|---|---|---|---|
| 1 | Failure Prediction | Binary Classification | F1 (binary) | Feb–Apr 2020 | May–Aug 2020 |
| 2 | Compressor State | Multiclass (4 classes) | Macro F1 | Feb–Mar 2020 | Apr–Aug 2020 |
| 3 | Oil Temperature | Regression | RMSE (°C) | Feb–Apr 2020 | May–Aug 2020 |
