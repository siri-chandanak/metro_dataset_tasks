import argparse
import sys
import pandas as pd
from sklearn.metrics import f1_score

def load_and_validate(submission_path, solution_path):
    try:
        sub = pd.read_csv(submission_path)
    except Exception as e:
        print(f"ERROR: Could not read submission file: {e}", file=sys.stderr)
        sys.exit(1)
    try:
        sol = pd.read_csv(solution_path)
    except Exception as e:
        print(f"ERROR: Could not read solution file: {e}", file=sys.stderr)
        sys.exit(1)
    required = {"id", "will_fail_next_6h"}
    missing_sub = required - set(sub.columns)
    missing_sol = required - set(sol.columns)
    if missing_sub:
        print(f"ERROR: Submission missing columns: {missing_sub}", file=sys.stderr)
        sys.exit(1)
    if missing_sol:
        print(f"ERROR: Solution missing columns: {missing_sol}", file=sys.stderr)
        sys.exit(1)
    if len(sub) != len(sol):  # Check row count
        print(f"ERROR: Row count mismatch — submission has {len(sub)}, solution has {len(sol)}", file=sys.stderr)
        sys.exit(1)
    sub_ids = set(sub["id"].tolist())
    sol_ids = set(sol["id"].tolist())
    if sub_ids != sol_ids: # Check IDs match
        print("ERROR: IDs in submission do not match solution.", file=sys.stderr)
        sys.exit(1)
    # Align on id
    sub = sub.sort_values("id").reset_index(drop=True)
    sol = sol.sort_values("id").reset_index(drop=True)
    # Validate label values
    valid_labels = {0, 1}
    invalid = set(sub["will_fail_next_6h"].unique()) - valid_labels
    if invalid:
        print(f"ERROR: Submission contains invalid label values: {invalid}. Must be 0 or 1.", file=sys.stderr)
        sys.exit(1)
    return sub, sol

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-path", required=True)
    parser.add_argument("--solution-path", required=True)
    args = parser.parse_args()
    sub, sol = load_and_validate(args.submission_path, args.solution_path)
    y_true = sol["will_fail_next_6h"].astype(int).values
    y_pred = sub["will_fail_next_6h"].astype(int).values
    score = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    print(round(float(score), 6))

if __name__ == "__main__":
    main()
