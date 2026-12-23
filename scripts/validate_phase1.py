"""Evaluate Step 4 with a held-out set and a training-only history index.

Runs the real mapper (run_mapping_step4) with the app's MAPPER_CONFIG on a
normalized-description holdout: no validation description occurs in the
training index, so the exact lookup never fires and the run measures new
wording (k-NN, embedding/cross-encoder, LLM). Embeddings come from the history
cache in examples/ where the text matches, so the training index and the
description-only k-NN queries cost nothing; only the structured query template
and the 32 catalog texts are embedded (about one cent). LLM calls are the only
real cost: --max-llm-rows 0 defers every LLM row and keeps the run near-free.
"""

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.mapper import (CACHE_DF, CACHE_EMBEDDINGS, EMB_DIMENSIONS, EMB_MODEL, HISTORY_FILE, _history_texts,
                            _repair_mojibake, embed_history_rows, normalize_input, run_mapping_step4)
from codes import CODES
from backend.code_definitions import DEFAULT_DEFINITION_SET, DEFINITION_SETS
from scripts.offline_eval import app_mapper_config, cache_problem

_TRUTH = "AEB Event Code"
_CODE_COLUMNS = {"Carrier Event Code": "Statuscode", "Reason Code": "Reasoncode"}


class CachedEmbeddingClient:
    """OpenAI client stand-in: embeddings of known texts come from a cache, the rest from the API.

    Usage counts only the texts actually sent. LLM calls read `api_key` and open their own client."""

    def __init__(self, client, texts, vectors):
        self._client = client
        self._vectors = dict(zip(texts, vectors))
        self.api_key = client.api_key
        self.embeddings = self
        self.served = 0
        self.embedded = 0

    def create(self, *, model, input, dimensions=None):
        if model != EMB_MODEL or dimensions != EMB_DIMENSIONS:
            self.embedded += len(input)
            return self._client.embeddings.create(model=model, input=input, dimensions=dimensions)
        known = sum(text in self._vectors for text in input)
        missing = list(dict.fromkeys(text for text in input if text not in self._vectors))
        tokens = 0
        if missing:
            resp = self._client.embeddings.create(model=model, input=missing, dimensions=dimensions)
            self._vectors.update(zip(missing, (np.asarray(e.embedding) for e in resp.data)))
            tokens = resp.usage.prompt_tokens
        self.served += known
        self.embedded += len(missing)
        data = [SimpleNamespace(embedding=self._vectors[text]) for text in input]
        return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=tokens))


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


def _rate(mask, of=None):
    base = mask if of is None else mask[of]
    return float(base.mean()) if base.size else None


def run_validation(client, train, validation, model_name, threshold=0.60, config=None):
    vectors, history_usage = embed_history_rows(client, train)
    inputs = validation.rename(columns={old: new for old, new in _CODE_COLUMNS.items() if new not in validation})
    inputs = inputs[[col for col in ("Statuscode", "Reasoncode", "Description") if col in inputs]].copy()
    inputs = inputs.fillna("").reset_index(drop=True)
    decisions, usage = run_mapping_step4(
        client, inputs, model_name=model_name, threshold=threshold, config=config, history=(train, vectors),
    )
    decisions = decisions.copy().reset_index(drop=True)
    truth = validation[_TRUTH].reset_index(drop=True)
    decisions["expected_code"] = truth
    predicted = decisions["final_code"].fillna("")
    correct = truth.eq(predicted)
    automatic = ~decisions["needs_review"].fillna(True).astype(bool)
    labels = sorted(truth.unique())
    classification = classification_report(truth, predicted, labels=labels, output_dict=True, zero_division=0)
    wrong = ~correct
    report = {
        "training_rows": len(train),
        "validation_rows": len(validation),
        "accuracy": float(correct.mean()),
        "macro_f1": classification["macro avg"]["f1-score"],
        "per_code": {
            label: {
                "support": int(classification[label]["support"]),
                "precision": classification[label]["precision"],
                "recall": classification[label]["recall"],
            }
            for label in labels
        },
        "review_rate": float((~automatic).mean()),
        "automatic_error_rate": float((~correct[automatic]).mean()) if automatic.any() else None,
        # Wrong codes that reach the import file without a review flag, per validation row
        # (the gate's unreviewed_error_rate).
        "unreviewed_error_rate": float((automatic & wrong).mean()),
        "per_source": {
            source: {
                "rows": len(indices),
                "share": len(indices) / len(decisions),
                "accuracy": float(correct.loc[indices].mean()),
                "unreviewed_rows": int(automatic.loc[indices].sum()),
                "unreviewed_accuracy": _rate(correct.loc[indices].to_numpy(), automatic.loc[indices].to_numpy()),
            }
            for source, indices in decisions.groupby("source").groups.items()
        },
        "confusions": [
            {"expected": expected, "predicted": got, "rows": n}
            for (expected, got), n in collections.Counter(zip(truth[wrong], predicted[wrong])).most_common(15)
        ],
        "mapping_report": decisions.attrs.get("mapping_report"),
        "history_embedding_usage": history_usage,
        "mapping_usage": usage,
    }
    return report, decisions


def _cached_embeddings():
    """(texts, vectors) of the app's history cache, or None if it is missing or stale."""
    problem = cache_problem()
    if problem:
        print(f"Not using the history cache: {problem}", file=sys.stderr)
        return None
    # Local cache the app writes itself; never load a downloaded .pkl.
    return _history_texts(pd.read_pickle(CACHE_DF)), np.load(CACHE_EMBEDDINGS, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(HISTORY_FILE), help="Labeled Excel workbook")
    parser.add_argument("--group-column", help="Carrier or document identity column. Defaults to normalized description groups.")
    parser.add_argument("--prepare-only", action="store_true", help="Check the split without calling a provider")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--threshold", type=float, default=0.60, help="LLM threshold (the app's slider default)")
    parser.add_argument("--max-llm-rows", type=int, help="Cap LLM rows; the rest are 'llm-deferred'. 0 = no LLM calls.")
    parser.add_argument("--definitions", choices=sorted(DEFINITION_SETS),
                        help="LLM fallback definition set (overrides MAPPER_CONFIG's llm_definition_set)")
    parser.add_argument("--no-cache", action="store_true", help="Embed every text through the API")
    parser.add_argument("--decisions", type=Path, help="Optional CSV path for row-level decisions and expected codes")
    args = parser.parse_args()

    try:
        rows = pd.read_excel(args.data, dtype=str, keep_default_na=False)
        if _TRUTH not in rows:
            raise ValueError(f"Missing evaluation column: {_TRUTH}")
        if "Description" in rows:
            # Same repair as the app's history load, so the texts match the cache (audit Q1b).
            rows["Description"] = rows["Description"].map(_repair_mojibake)
        valid = rows[_TRUTH].isin({code for code, _, _ in CODES})
        train, validation = split_validation_data(rows[valid], group_column=args.group_column)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    config = dict(app_mapper_config())
    if args.max_llm_rows is not None:
        config["max_llm_rows"] = args.max_llm_rows
    if args.definitions is not None:
        config["llm_definition_set"] = args.definitions
    metadata = {
        "workbook_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "group_column": args.group_column or "normalized description",
        "excluded_missing_or_unsupported_labels": int((~valid).sum()),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "model": args.model,
        "llm_threshold": args.threshold,
        "llm_definition_set": config.get("llm_definition_set", DEFAULT_DEFINITION_SET),
        "mapper_config": config,
    }
    if args.prepare_only:
        print(json.dumps(metadata, indent=2))
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("Set OPENAI_API_KEY or use --prepare-only.")
    with OpenAI(api_key=api_key) as client:
        cached = None if args.no_cache else _cached_embeddings()
        mapper_client = client if cached is None else CachedEmbeddingClient(client, *cached)
        report, decisions = run_validation(mapper_client, train, validation, args.model, args.threshold, config)
    if isinstance(mapper_client, CachedEmbeddingClient):
        metadata["embeddings_from_cache"] = mapper_client.served
        metadata["embeddings_from_api"] = mapper_client.embedded
    print(json.dumps({**metadata, **report}, indent=2, default=str))
    if args.decisions:
        decisions.to_csv(args.decisions, index=False)


if __name__ == "__main__":
    main()
