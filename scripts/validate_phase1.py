"""Evaluate Step 4 with a held-out set and a training-only history index."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.mapper import HISTORY_FILE, embed_history_rows, normalize_input, run_mapping_step4
from codes import CODES

_TRUTH = "AEB Event Code"
_CODE_COLUMNS = {"Carrier Event Code": "Statuscode", "Reason Code": "Reasoncode"}


def split_validation_data(rows, group_column=None, test_size=0.2):
    required = {"Description", _TRUTH}
    if not required.issubset(rows.columns):
        raise ValueError(f"Missing evaluation columns: {', '.join(sorted(required - set(rows.columns)))}")
    rows = rows.dropna(subset=["Description", _TRUTH]).copy()
    descriptions = rows["Description"].map(normalize_input)
    rows = rows.loc[descriptions.ne("")]
    descriptions = descriptions.loc[descriptions.ne("")]

    groups = descriptions
    if group_column is not None:
        if group_column not in rows or rows[group_column].isna().any():
            raise ValueError("Every evaluation row must have a valid group identity.")
        groups = rows[group_column].str.strip().str.casefold()
        if groups.eq("").any():
            raise ValueError("Every evaluation row must have a valid group identity.")
    if groups.nunique() < 2:
        raise ValueError("At least two distinct groups are needed to create a holdout.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train, validation = next(splitter.split(rows, groups=groups))
    train_only = ~descriptions.iloc[train].isin(descriptions.iloc[validation])
    train = train[train_only.to_numpy()]
    if len(train) == 0:
        raise ValueError("The training index would be empty after removing overlapping descriptions.")
    return rows.iloc[train].reset_index(drop=True), rows.iloc[validation].reset_index(drop=True)


def run_validation(client, train, validation, model_name, threshold=0.60):
    vectors, history_usage = embed_history_rows(client, train)
    inputs = validation.rename(columns={old: new for old, new in _CODE_COLUMNS.items() if new not in validation})
    inputs = inputs[[col for col in ("Statuscode", "Reasoncode", "Description") if col in inputs]].copy()
    inputs = inputs.fillna("").reset_index(drop=True)
    decisions, usage = run_mapping_step4(
        client, inputs, model_name=model_name, threshold=threshold, history=(train, vectors),
    )
    decisions = decisions.copy().reset_index(drop=True)
    truth = validation[_TRUTH].reset_index(drop=True)
    decisions["expected_code"] = truth
    predicted = decisions["final_code"].fillna("")
    correct = truth.eq(predicted)
    automatic = ~decisions["needs_review"].fillna(True).astype(bool)
    labels = sorted(truth.unique())
    classification = classification_report(truth, predicted, labels=labels, output_dict=True, zero_division=0)
    report = {
        "training_rows": len(train),
        "validation_rows": len(validation),
        "accuracy": float(correct.mean()),
        "macro_f1": classification["macro avg"]["f1-score"],
        "per_code_recall": {label: classification[label]["recall"] for label in labels},
        "review_rate": float((~automatic).mean()),
        "automatic_error_rate": float((~correct[automatic]).mean()) if automatic.any() else None,
        "per_source": {
            source: {"rows": len(indices), "accuracy": float(correct.loc[indices].mean())}
            for source, indices in decisions.groupby("source").groups.items()
        },
        "history_embedding_usage": history_usage,
        "mapping_usage": usage,
    }
    return report, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(HISTORY_FILE), help="Labeled Excel workbook")
    parser.add_argument("--group-column", help="Carrier or document identity column. Defaults to normalized description groups.")
    parser.add_argument("--prepare-only", action="store_true", help="Check the split without calling a provider")
    parser.add_argument("--model", default="gpt-5.4-nano-2026-03-17")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--decisions", type=Path, help="Optional path for row-level decisions and expected codes")
    args = parser.parse_args()

    try:
        rows = pd.read_excel(args.data, dtype=str, keep_default_na=False)
        if _TRUTH not in rows:
            raise ValueError(f"Missing evaluation column: {_TRUTH}")
        valid = rows[_TRUTH].isin({code for code, _, _ in CODES})
        train, validation = split_validation_data(rows[valid], group_column=args.group_column)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    metadata = {
        "workbook_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "group_column": args.group_column or "normalized description",
        "excluded_missing_or_unsupported_labels": int((~valid).sum()),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "model": args.model,
        "llm_threshold": args.threshold,
    }
    if args.prepare_only:
        print(json.dumps(metadata, indent=2))
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("Set OPENAI_API_KEY or use --prepare-only.")
    with OpenAI(api_key=api_key) as client:
        report, decisions = run_validation(client, train, validation, args.model, args.threshold)
    print(json.dumps({**metadata, **report}, indent=2))
    if args.decisions:
        decisions.to_csv(args.decisions, index=False)


if __name__ == "__main__":
    main()
