from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"[_/\\-]+", " ", regex=True)
        .str.replace(r"\b\d+(\.\d+)?\b", " number ", regex=True)
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a synthetic-template submission by memorizing high-purity "
            "chief complaint -> acuity mappings from train and backing off to a "
            "model submission for unseen/low-purity complaints."
        )
    )
    parser.add_argument("--train-data", default=str(ROOT / "data" / "raw" / "train.csv"))
    parser.add_argument("--test-data", default=str(ROOT / "data" / "raw" / "test.csv"))
    parser.add_argument("--chief-complaints", default=str(ROOT / "data" / "raw" / "chief_complaints.csv"))
    parser.add_argument("--sample-submission", default=str(ROOT / "data" / "raw" / "sample_submission.csv"))
    parser.add_argument("--fallback-submission", default=str(ROOT / "reports" / "submission_kaggle_competitive.csv"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "submission_complaint_memory.csv"))
    parser.add_argument("--audit-output", default=str(ROOT / "reports" / "complaint_memory_audit.csv"))
    parser.add_argument("--id-column", default="patient_id")
    parser.add_argument("--target-column", default="triage_acuity")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--min-purity", type=float, default=1.0)
    parser.add_argument("--use-raw-text", action="store_true", help="Use exact raw complaint text instead of normalized text.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = pd.read_csv(args.train_data)
    test = pd.read_csv(args.test_data)
    complaints = pd.read_csv(args.chief_complaints)
    sample = pd.read_csv(args.sample_submission)

    complaint_col = "chief_complaint_raw" if "chief_complaint_raw" in complaints.columns else "chief_complaint"
    cc = complaints[[args.id_column, complaint_col]].copy()
    train = train.merge(cc, on=args.id_column, how="left")
    test = test.merge(cc, on=args.id_column, how="left")

    if args.use_raw_text:
        train["_complaint_key"] = train[complaint_col].fillna("").astype(str)
        test["_complaint_key"] = test[complaint_col].fillna("").astype(str)
    else:
        train["_complaint_key"] = normalize_text(train[complaint_col])
        test["_complaint_key"] = normalize_text(test[complaint_col])

    grouped = (
        train.groupby("_complaint_key")[args.target_column]
        .agg(
            n="count",
            mode=lambda values: int(values.mode().iloc[0]),
            purity=lambda values: float(values.value_counts(normalize=True).iloc[0]),
            nunique="nunique",
        )
        .reset_index()
    )
    grouped["use_memory"] = (grouped["n"] >= args.min_count) & (grouped["purity"] >= args.min_purity)
    mapping = grouped[grouped["use_memory"]].set_index("_complaint_key")["mode"].to_dict()

    fallback_path = Path(args.fallback_submission)
    if fallback_path.exists():
        fallback = pd.read_csv(fallback_path)
        fallback = fallback[[args.id_column, args.target_column]].copy()
    else:
        fallback = sample.copy()
        fallback[args.target_column] = int(train[args.target_column].mode().iloc[0])

    output = test[[args.id_column, "_complaint_key"]].merge(fallback, on=args.id_column, how="left")
    memory_pred = output["_complaint_key"].map(mapping)
    output["prediction_source"] = memory_pred.notna().map({True: "complaint_memory", False: "fallback"})
    output[args.target_column] = memory_pred.fillna(output[args.target_column]).astype(int)

    submission = output[[args.id_column, args.target_column]].copy()
    if list(sample.columns) == [args.id_column, args.target_column]:
        submission = submission[sample.columns]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    audit = grouped.sort_values(["use_memory", "purity", "n"], ascending=[False, False, False])
    audit_path = Path(args.audit_output)
    audit.to_csv(audit_path, index=False)

    coverage = float(output["prediction_source"].eq("complaint_memory").mean())
    print(f"Memory mappings kept: {len(mapping):,} / {len(grouped):,}")
    print(f"Test rows covered by memory: {coverage:.2%}")
    print(f"Fallback rows: {int(output['prediction_source'].eq('fallback').sum()):,}")
    print(f"Submission: {output_path}")
    print(f"Audit: {audit_path}")
    print("Prediction distribution:")
    print(submission[args.target_column].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
