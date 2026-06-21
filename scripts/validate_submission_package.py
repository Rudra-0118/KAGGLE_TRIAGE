from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_WRITEUP_HEADINGS = [
    "Clinical Problem",
    "Data",
    "Methodology",
    "Results",
    "Limitations",
    "Reproducibility",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the local Triagegeist Kaggle submission package.")
    parser.add_argument("--root", type=Path, default=ROOT)
    return parser.parse_args()


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate_notebook(path: Path, errors: list[str]) -> None:
    check(path.exists(), f"Missing notebook: {path}", errors)
    if not path.exists():
        return
    notebook = json.loads(path.read_text(encoding="utf-8"))
    check(notebook.get("nbformat") == 4, "Notebook must use nbformat 4.", errors)
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    check(bool(code_cells), "Notebook has no code cells.", errors)
    for index, cell in enumerate(code_cells):
        source = "".join(cell.get("source", []))
        try:
            compile(source, f"{path.name}:cell-{index}", "exec")
        except SyntaxError as exc:
            errors.append(f"Notebook code cell {index} has a syntax error: {exc}")
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append(f"Notebook code cell {index} contains a saved error output.")
    all_code = "\n".join("".join(cell.get("source", [])) for cell in code_cells)
    check("SYNTHETIC DEMO DATA ONLY" not in all_code, "Submission notebook still permits a synthetic fallback.", errors)
    check(
        "cross_fit_probability_calibration" in (path.parent.parent / "triagegeist" / "competition.py").read_text(encoding="utf-8"),
        "Cross-fitted calibration implementation is missing.",
        errors,
    )


def validate_writeup(path: Path, errors: list[str]) -> None:
    check(path.exists(), f"Missing writeup: {path}", errors)
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    word_count = len(text.split())
    check(word_count <= 2000, f"Writeup is {word_count} words; Kaggle limit is 2,000.", errors)
    for heading in REQUIRED_WRITEUP_HEADINGS:
        check(f"## {heading}" in text, f"Writeup is missing the '{heading}' section.", errors)
    check("NHAMCS" in text and "CDC" in text, "Writeup must disclose and cite the NHAMCS data source.", errors)
    check(
        "public-use" in text.lower() and "consistent with" in text.lower(),
        "Writeup must confirm that dataset use complies with the public-use access terms.",
        errors,
    )


def validate_cover(path: Path, errors: list[str]) -> None:
    check(path.exists(), f"Missing cover image: {path}", errors)
    if not path.exists():
        return
    with Image.open(path) as image:
        check(image.size == (560, 280), f"Cover image must be 560x280, found {image.size}.", errors)


def validate_optional_submission(root: Path, errors: list[str]) -> None:
    sample_path = root / "data" / "raw" / "sample_submission.csv"
    submission_path = root / "reports" / "submission.csv"
    if not sample_path.exists() or not submission_path.exists():
        return
    sample = pd.read_csv(sample_path)
    submission = pd.read_csv(submission_path)
    check(list(submission.columns) == list(sample.columns), "Submission columns do not match sample_submission.csv.", errors)
    check(len(submission) == len(sample), "Submission row count does not match sample_submission.csv.", errors)
    if "patient_id" in sample.columns and "patient_id" in submission.columns:
        check(submission["patient_id"].equals(sample["patient_id"]), "Submission patient_id order differs from sample.", errors)
    if "triage_acuity" in submission.columns:
        check(
            submission["triage_acuity"].isin([1, 2, 3, 4, 5]).all(),
            "Submission contains acuity values outside 1-5.",
            errors,
        )


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    errors: list[str] = []

    validate_notebook(root / "notebooks" / "triagegeist_kaggle_notebook.ipynb", errors)
    validate_writeup(root / "WRITEUP.md", errors)
    validate_cover(root / "assets" / "triagegeist-cover.png", errors)
    validate_optional_submission(root, errors)
    check((root / "README.md").exists(), "Missing README.md.", errors)
    check((root / "requirements-kaggle.txt").exists(), "Missing requirements-kaggle.txt.", errors)
    notebook_text = (root / "notebooks" / "triagegeist_kaggle_notebook.ipynb").read_text(encoding="utf-8")
    check(
        "public-use" in notebook_text.lower() and "consistent with" in notebook_text.lower(),
        "Notebook must cite the dataset and confirm public-use terms compliance.",
        errors,
    )

    if errors:
        print("Submission package validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("Submission package validation passed.")


if __name__ == "__main__":
    main()
