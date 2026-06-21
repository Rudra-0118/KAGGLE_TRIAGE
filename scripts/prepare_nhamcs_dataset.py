from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triagegeist.config import TARGET_COLUMN
from triagegeist.data import audit_feature_leakage, load_triage_dataset, validate_required_columns
from triagegeist.modeling import FEATURE_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the leakage-safe NHAMCS table used by the Kaggle notebook.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "ed2021-spss.sav")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "nhamcs2021_triage.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_triage_dataset(args.input, use_demo=False)
    validate_required_columns(data)
    audit_feature_leakage(data, FEATURE_COLUMNS, strict=True)

    export_columns = list(dict.fromkeys([*FEATURE_COLUMNS, TARGET_COLUMN]))
    export = data[[column for column in export_columns if column in data.columns]].copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(args.output, index=False)
    print(f"Wrote {len(export):,} rows and {len(export.columns):,} columns to {args.output}")


if __name__ == "__main__":
    main()
