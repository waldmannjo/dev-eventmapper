"""Free, offline checks of the Step-4 mapping signals. No OpenAI calls.

Uses the cached history embeddings (examples/history_embeddings.npy and
examples/history_df.pkl, written by the app's first Step-4 run).

    python scripts/offline_eval.py knn        # leave-one-out k-NN precision/coverage
    python scripts/offline_eval.py keywords   # keyword-boost and BM25 diagnostics

Caveat for `knn`: history vectors stand in for queries, so both sides use the
history template ("Carrier shipment event: Description: ..."). Production
queries add status and reason code, so treat the numbers as upper bounds.
"""
import argparse
import collections
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from codes import CODES

THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.93, 0.95, 0.97]
CONSENSUS_BANDS = [(0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]


def _load_history():
    from backend.mapper import CACHE_DF, CACHE_EMBEDDINGS, normalize_input

    if not (os.path.exists(CACHE_DF) and os.path.exists(CACHE_EMBEDDINGS)):
        sys.exit("History cache not found. Run one Step-4 mapping in the app to build it.")
    # Local cache the app writes itself (same load as backend.mapper); never load a downloaded .pkl.
    df = pd.read_pickle(CACHE_DF).reset_index(drop=True)
    vectors = np.load(CACHE_EMBEDDINGS)
    supported = df["AEB Event Code"].isin({code for code, _, _ in CODES}).to_numpy()
    df, vectors = df[supported].reset_index(drop=True), vectors[supported]
    normalized = df["Description"].astype(str).map(normalize_input).to_numpy()
    return df, vectors, normalized


def _neighbours(unit, exclude_group, k):
    """Top-k neighbours per row, excluding the row itself and, optionally, its group."""
    n = len(unit)
    idx = np.zeros((n, k), dtype=np.int64)
    sims = np.zeros((n, k), dtype=np.float32)
    for start in range(0, n, 1024):
        rows = np.arange(start, min(start + 1024, n))
        scores = unit[rows] @ unit.T
        scores[np.arange(len(rows)), rows] = -9
        if exclude_group is not None:
            scores[exclude_group[rows][:, None] == exclude_group[None, :]] = -9
        part = np.argpartition(-scores, k, axis=1)[:, :k]
        part_scores = np.take_along_axis(scores, part, 1)
        order = np.argsort(-part_scores, 1)
        idx[rows] = np.take_along_axis(part, order, 1)
        sims[rows] = np.take_along_axis(part_scores, order, 1)
    return idx, sims


def _vote(labels, idx, sims, k=5):
    """Production voting: similarity-weighted votes over the top k neighbours."""
    preds, consensus = [], []
    for row_idx, row_sims in zip(idx[:, :k], sims[:, :k]):
        votes = collections.defaultdict(float)
        for j, s in zip(row_idx, row_sims):
            votes[labels[j]] += s
        best = max(votes, key=votes.get)
        preds.append(best)
        consensus.append(votes[best] / sum(votes.values()))
    return np.array(preds), np.array(consensus)


def run_knn(args):
    df, vectors, normalized = _load_history()
    labels = df["AEB Event Code"].to_numpy()
    groups = pd.factorize(normalized)[0]

    noise = pd.DataFrame({"d": normalized, "y": labels})
    n_labels = noise.groupby("d")["y"].nunique()
    conflicting = n_labels[n_labels > 1]
    ceiling = noise.groupby("d")["y"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(noise)
    print(f"rows {len(df)}, unique normalized descriptions {len(set(normalized))}")
    print(f"descriptions with conflicting labels {len(conflicting)} "
          f"({noise['d'].isin(conflicting.index).sum()} rows), majority-vote ceiling {ceiling:.4f}")

    unit = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    for name, exclude in [("seen (row itself excluded)", None),
                          ("unseen (same normalized description excluded)", groups)]:
        idx, sims = _neighbours(unit, exclude, k=20)
        pred, cons = _vote(labels, idx, sims, k=args.k)
        correct = pred == labels
        print(f"\n== {name}")
        print(f"top-1 neighbour accuracy {(labels[idx[:, 0]] == labels).mean():.4f}, "
              f"vote accuracy {correct.mean():.4f} (full coverage)")
        for t in THRESHOLDS:
            fired = (sims[:, 0] >= t) & (cons >= args.consensus)
            prec = correct[fired].mean() if fired.any() else float("nan")
            print(f"  threshold {t:.2f}: coverage {fired.mean():.3f}  precision {prec:.4f}  n={fired.sum()}")
        top = sims[:, 0] >= args.threshold
        for lo, hi in CONSENSUS_BANDS:
            band = top & (cons >= lo) & (cons < hi)
            if band.any():
                print(f"  consensus [{lo}, {hi}) at {args.threshold}: n={band.sum()} "
                      f"({band.sum() / top.sum():.1%} of fired)  precision {correct[band].mean():.3f}")
        # Residual: rows k-NN does not decide today; what a history classifier would face.
        residual = ~(top & (cons >= args.consensus))
        print(f"  residual (not fired at {args.threshold}/{args.consensus}): n={residual.sum()}  "
              f"top-1 neighbour accuracy {(labels[idx[residual, 0]] == labels[residual]).mean():.3f}  "
              f"vote accuracy {correct[residual].mean():.3f}")
        for t in (0.90, 0.88, 0.85):
            unanimous = residual & (sims[:, 0] >= t) & (cons >= 1.0 - 1e-9)
            if unanimous.any():
                print(f"    unanimous vote, top-1 >= {t:.2f}: {unanimous.sum() / residual.sum():.1%} of residual  "
                      f"precision {correct[unanimous].mean():.3f}")


def _word_hit(keyword, text):
    return re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text) is not None


def run_keywords(args):
    from rank_bm25 import BM25Okapi

    from backend.mapper import (HISTORY_FILE, extract_keywords_from_code, get_keyword_boost,
                                normalize_input, tokenize_for_bm25)

    codes = [code for code, _, _ in CODES]
    keywords = [extract_keywords_from_code(c) for c in CODES]

    print("== keywords that normalize_input rewrites (can never match a normalized query)")
    for code, kws in zip(codes, keywords):
        dead = [k for k in kws if normalize_input(k) != k]
        if dead:
            print(f"  {code}: {dead}")
    trailing = [code for code, kws in zip(codes, keywords) if kws and kws[-1].endswith(".")]
    print(f"codes whose last keyword keeps a trailing '.': {len(trailing)}")

    hist = pd.read_excel(HISTORY_FILE, dtype=str, keep_default_na=False)
    hist = hist[hist["AEB Event Code"].isin(set(codes))].reset_index(drop=True)
    queries = [normalize_input(f"Status code: {s}. Reason code: {r}. Description: {d}")
               for s, r, d in zip(hist["Carrier Event Code"], hist["Reason Code"], hist["Description"])]
    gold = np.array([codes.index(c) for c in hist["AEB Event Code"]])
    print(f"\nrows {len(queries)} (production query template)")

    boost = np.array([[get_keyword_boost(q, k) for k in keywords] for q in queries])
    gold_boost = boost[np.arange(len(gold)), gold]
    wrong_ge_gold = np.array([(np.delete(b, g).max() >= b[g]) and b.max() > 0 for b, g in zip(boost, gold)])
    print(f"rows where the gold code is boosted {(gold_boost > 0).mean():.3f}")
    print(f"rows where a wrong code is boosted at least as much as gold {wrong_ge_gold.mean():.3f}")

    hits, substring_only = collections.Counter(), collections.Counter()
    correct = collections.Counter()
    for q, g in zip(queries, gold):
        for ci, kws in enumerate(keywords):
            for kw in kws:
                if kw in q:
                    hits[(codes[ci], kw)] += 1
                    correct[(codes[ci], kw)] += int(ci == g)
                    if not _word_hit(kw, q):
                        substring_only[(codes[ci], kw)] += 1
    frequent = {key: n for key, n in hits.items() if n >= args.min_hits}
    weighted = sum(correct[k] for k in frequent) / max(sum(frequent.values()), 1)
    print(f"\nkeyword precision (keywords with >= {args.min_hits} hits): hit-weighted {weighted:.3f}")
    worst = sorted(frequent, key=lambda k: (correct[k] / frequent[k], -frequent[k]))[:15]
    for key in worst:
        print(f"  {key[0]} '{key[1]}': {frequent[key]} hits, precision {correct[key] / frequent[key]:.3f}")
    print("top substring-only hits:", substring_only.most_common(10))

    bm25 = BM25Okapi([tokenize_for_bm25(f"{c[1]} {c[2]}") for c in CODES])
    label_only = normalize_input("Status code: . Reason code: . Description: ")
    label_scores = bm25.get_scores(tokenize_for_bm25(label_only))
    print("\nBM25 score of the field labels alone:",
          {codes[i]: round(float(label_scores[i]), 2) for i in np.argsort(label_scores)[::-1][:3]})
    argmax = np.array([bm25.get_scores(tokenize_for_bm25(q)).argmax() for q in queries])
    err = codes.index("ERR")
    print(f"BM25 argmax is ERR on {(argmax == err).mean():.3f} of rows (gold share {(gold == err).mean():.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    knn = sub.add_parser("knn", help="leave-one-out k-NN precision and coverage")
    knn.add_argument("--k", type=int, default=5, help="voting neighbours (production: 5)")
    knn.add_argument("--consensus", type=float, default=0.6, help="consensus threshold (production: 0.6)")
    knn.add_argument("--threshold", type=float, default=0.93, help="k-NN threshold for the band report")
    kw = sub.add_parser("keywords", help="keyword-boost and BM25 diagnostics")
    kw.add_argument("--min-hits", type=int, default=15)
    args = parser.parse_args()
    {"knn": run_knn, "keywords": run_keywords}[args.command](args)


if __name__ == "__main__":
    main()
