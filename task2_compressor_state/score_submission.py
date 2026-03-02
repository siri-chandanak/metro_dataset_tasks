import argparse
import sys
import pandas as pd
from sklearn.metrics import f1_score

def load_and_validate(submission_path: str, solution_path: str):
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
    required = {"id", "compressor_state"}
    for label, df in [("Submission", sub), ("Solution", sol)]:
        missing = required - set(df.columns)
        if missing:
            print(f"ERROR: {label} missing columns: {missing}", file=sys.stderr)
            sys.exit(1)
    if len(sub) != len(sol):
        print(f"ERROR: Row count mismatch — submission {len(sub)}, solution {len(sol)}", file=sys.stderr)
        sys.exit(1)
    if set(sub["id"].tolist()) != set(sol["id"].tolist()):
        print("ERROR: IDs do not match between submission and solution.", file=sys.stderr)
        sys.exit(1)
    sub = sub.sort_values("id").reset_index(drop=True)
    sol = sol.sort_values("id").reset_index(drop=True)
    valid_states = {0, 1, 2}
    invalid = set(sub["compressor_state"].unique()) - valid_states
    if invalid:
        print(f"ERROR: Invalid state values in submission: {invalid}. Must be in {{0, 1, 2}}.", file=sys.stderr)
        sys.exit(1)
    return sub, sol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-path", required=True)
    parser.add_argument("--solution-path", required=True)
    args = parser.parse_args()
    sub, sol = load_and_validate(args.submission_path, args.solution_path)
    y_true = sol["compressor_state"].astype(int).values
    y_pred = sub["compressor_state"].astype(int).values
    score = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(round(float(score), 6))

if __name__ == "__main__":
    main()
