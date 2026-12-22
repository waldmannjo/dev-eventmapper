"""Free, offline checks of the Step-4 mapping signals. No OpenAI calls.

Uses the cached history embeddings (examples/history_embeddings.npy and
examples/history_df.pkl, written by the app's first Step-4 run).

    python scripts/offline_eval.py pipeline   # leave-one-out replay of exact lookup -> k-NN -> review rule
    python scripts/offline_eval.py knn        # k-NN precision/coverage per threshold and consensus band
    python scripts/offline_eval.py keywords   # keyword-boost and BM25 diagnostics

`pipeline` and `knn` use the production k-NN settings (app.py MAPPER_CONFIG over
the run_mapping_step4 defaults). History vectors stand in for queries: since 2.2.0
production k-NN queries use the history's own description-only template, so a
history vector is exactly the query vector its description would get.

Override --threshold/--k/--consensus to sweep a candidate setting.

`tests/test_offline_eval_gate.py` (pytest marker `eval`) asserts floors on the
`pipeline` and `keywords` metrics; it skips when the cache is missing or stale.
The replay takes the k-NN settings and the review rule (`_needs_review`) from
production, but reimplements the exact lookup and the vote: it tracks config,
history data and the review rule, not changes to the mapper's own k-NN code.
"""
import argparse
import ast
import collections
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from codes import CODES

THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.93, 0.95, 0.97]
CONSENSUS_BANDS = [(0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]
NEIGHBOURS = 20  # production ranks max(20, knn_voting_k) neighbours

# Defaults run_mapping_step4 applies when the config omits a key (backend/mapper.py).
_MAPPER_DEFAULTS = {"knn_threshold": 0.93, "knn_voting_k": 5, "knn_consensus_threshold": 0.60}


def production_knn_config(overrides=None):
    """k-NN settings the app passes to run_mapping_step4: app.MAPPER_CONFIG over the mapper defaults.

    Parsed from app.py rather than imported, so the Streamlit page does not run."""
    tree = ast.parse((REPO / "app.py").read_text(encoding="utf-8"))
    app_config = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MAPPER_CONFIG" for t in node.targets)
    )
    cfg = {**_MAPPER_DEFAULTS, **app_config}
    knn = {"threshold": cfg["knn_threshold"], "k": cfg["knn_voting_k"], "consensus": cfg["knn_consensus_threshold"]}
    return {**knn, **{key: value for key, value in (overrides or {}).items() if value is not None}}


def _config_from_args(args):
    cfg = production_knn_config({"threshold": args.threshold, "k": args.k, "consensus": args.consensus})
    note = "" if cfg == production_knn_config() else "  (NOT the production config)"
    print(f"k-NN: threshold {cfg['threshold']}, k {cfg['k']}, consensus {cfg['consensus']}{note}")
    return cfg


def cache_problem():
    """None if the history cache matches the workbook, else why it cannot be used."""
    import json

    from backend.mapper import (CACHE_DF, CACHE_EMBEDDINGS, CACHE_META, _compute_history_cache_hash,
                                _history_texts, _read_history_rows)

    if not all(os.path.exists(p) for p in (CACHE_DF, CACHE_EMBEDDINGS, CACHE_META)):
        return "history cache not found; run one Step-4 mapping in the app to build it"
    rows = _read_history_rows()
    with open(CACHE_META) as f:
        cached_hash = json.load(f).get("hash")
    if rows is None or cached_hash != _compute_history_cache_hash(rows, _history_texts(rows)):
        return "history cache is stale (workbook, template or embedding settings changed); run one Step-4 mapping in the app"
    return None


def load_history():
    """Cached history rows (as the app loaded them), their vectors and normalized descriptions."""
    from backend.mapper import CACHE_DF, CACHE_EMBEDDINGS, normalize_input

    problem = cache_problem()
    if problem:
        sys.exit(problem)
    # Local cache the app writes itself (same load as backend.mapper); never load a downloaded .pkl.
    df = pd.read_pickle(CACHE_DF).reset_index(drop=True)
    vectors = np.load(CACHE_EMBEDDINGS)
    supported = df["AEB Event Code"].isin({code for code, _, _ in CODES}).to_numpy()
    df, vectors = df[supported].reset_index(drop=True), vectors[supported]
    normalized = df["Description"].astype(str).map(normalize_input).to_numpy()
    return df, vectors, normalized


def neighbours(vectors, exclude_group=None, k=NEIGHBOURS):
    """Top-k neighbours per row, excluding the row itself and, optionally, its group."""
    unit = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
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


def vote(labels, idx, sims, k):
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


def _exact_lookup(normalized, labels):
    """Leave-one-out exact lookup: the label the other copies of a row's description agree on.

    Returns (prediction or None, number of other copies) per row; None when the description
    is blank, has no other copy, or its other copies disagree (production: not an exact match)."""
    counts = collections.defaultdict(collections.Counter)
    for key, label in zip(normalized, labels):
        counts[key][label] += 1
    preds, copies = [], []
    for key, label in zip(normalized, labels):
        others = counts[key].copy()
        others[label] -= 1
        others = +others  # drop zero counts
        n = sum(others.values())
        preds.append(next(iter(others)) if key and n and len(others) == 1 else None)
        copies.append(n)
    return np.array(preds, dtype=object), np.array(copies)


def _rate(mask, of=None):
    """Share of `mask` within `of` (all rows if None); NaN on an empty base."""
    base = mask if of is None else mask[of]
    return float(base.mean()) if base.size else float("nan")


def pipeline_metrics(df, vectors, normalized, knn_cfg, neighbour_cache=None):
    """Replay production's free tiers per row, leaving that row out of the history.

    seen:   the description may occur elsewhere in the history (a known carrier's wording):
            exact lookup first, then k-NN over every other row.
    unseen: every copy of the description is excluded (new wording): k-NN only.
    Rows neither tier decides go to the LLM in production and count as undecided here.
    """
    from backend.mapper import _needs_review

    labels = df["AEB Event Code"].to_numpy()
    groups = pd.factorize(normalized)[0]
    blank = normalized == ""
    exact_pred, exact_copies = _exact_lookup(normalized, labels)
    neighbour_cache = {} if neighbour_cache is None else neighbour_cache
    report = {"rows": int(len(df)), "config": dict(knn_cfg)}

    for scenario in ("seen", "unseen"):
        if scenario not in neighbour_cache:
            neighbour_cache[scenario] = neighbours(vectors, groups if scenario == "unseen" else None)
        idx, sims = neighbour_cache[scenario]
        knn_pred, consensus = vote(labels, idx, sims, knn_cfg["k"])
        knn_fires = ~blank & (sims[:, 0] >= knn_cfg["threshold"]) & (consensus >= knn_cfg["consensus"])

        exact = (exact_pred != None) if scenario == "seen" else np.zeros(len(df), bool)  # noqa: E711
        knn = knn_fires & ~exact
        pred = np.where(exact, exact_pred, np.where(knn, knn_pred, None))
        decided = exact | knn
        correct = decided & (pred == labels)
        # Production's own review rule; it gets no candidates for history-exact/-knn rows.
        unreviewed = np.array([
            (e or k) and not _needs_review("history-exact" if e else "history-knn", 1.0 if e else c, [], n)
            for e, k, c, n in zip(exact, knn, consensus, exact_copies)
        ])
        knn_unreviewed = knn & unreviewed

        m = {
            "decided_rate": _rate(decided),
            "decided_precision": _rate(correct, decided),
            "exact_rate": _rate(exact),
            "exact_precision": _rate(correct, exact),
            "exact_unreviewed_precision": _rate(correct, exact & unreviewed),
            "knn_rate": _rate(knn),
            "knn_precision": _rate(correct, knn),
            "knn_unreviewed_precision": _rate(correct, knn_unreviewed),
            "knn_reviewed_precision": _rate(correct, knn & ~knn_unreviewed),
            "unreviewed_rate": _rate(unreviewed),
            "unreviewed_precision": _rate(correct, unreviewed),
            # Wrong codes that reach the import file without a review flag, per input row.
            "unreviewed_error_rate": _rate(unreviewed & ~correct),
            "llm_rate": _rate(~decided),
        }
        if scenario == "seen":
            # Rows whose description has exactly one other copy: the closest proxy for
            # production's single-copy exact match (reviewed: EXACT_REVIEW_MIN_COPIES).
            single = exact & (exact_copies == 1)
            m["exact_single_copy_rate"] = _rate(single)
            m["exact_single_copy_precision"] = _rate(correct, single)
            m["exact_multi_copy_precision"] = _rate(correct, exact & (exact_copies > 1))
            # Each wrong single-copy row is one half of a pair of history copies with different codes.
            pairs = collections.Counter(
                (desc, tuple(sorted((gold, p))))
                for desc, gold, p in zip(normalized[single & ~correct], labels[single & ~correct], pred[single & ~correct])
            )
            m["single_copy_conflict_pairs"] = sorted(pairs)

        codes = sorted(set(labels))
        m["per_code"] = {
            code: {
                "support": int((labels == code).sum()),
                "predicted": int((decided & (pred == code)).sum()),
                "precision": _rate(correct, decided & (pred == code)),
                # Recall over all rows of the code: rows left to the LLM count as misses.
                "recall": _rate(correct, labels == code),
            }
            for code in codes
        }
        wrong = decided & ~correct
        m["confusions"] = collections.Counter(zip(labels[wrong], pred[wrong])).most_common(15)
        report[scenario] = m
    return report


def print_pipeline(report, show_pairs=False):
    print(f"rows {report['rows']}")
    for scenario in ("seen", "unseen"):
        m = report[scenario]
        print(f"\n== {scenario}")
        print(f"  decided {m['decided_rate']:.3f} at precision {m['decided_precision']:.4f}; "
              f"LLM {m['llm_rate']:.3f}")
        if scenario == "seen":
            print(f"  history-exact {m['exact_rate']:.3f}  precision {m['exact_precision']:.4f}  "
                  f"(single other copy: {m['exact_single_copy_rate']:.3f} of rows, precision "
                  f"{m['exact_single_copy_precision']:.4f}; 2+ copies {m['exact_multi_copy_precision']:.4f})")
            pairs = m["single_copy_conflict_pairs"]
            print(f"  descriptions with exactly 2 history copies that carry different codes: {len(pairs)}"
                  + ("" if show_pairs else " (list with --pairs)"))
            if show_pairs:
                for desc, codes in pairs:
                    print(f"    {'/'.join(codes)}  {desc}")
        if scenario == "seen":
            print(f"  history-exact without review (2+ copies) precision {m['exact_unreviewed_precision']:.4f}")
        print(f"  history-knn   {m['knn_rate']:.3f}  precision {m['knn_precision']:.4f}  "
              f"(unreviewed {m['knn_unreviewed_precision']:.4f}, reviewed {m['knn_reviewed_precision']:.4f})")
        print(f"  unreviewed    {m['unreviewed_rate']:.3f}  precision {m['unreviewed_precision']:.4f}  "
              f"unreviewed-error rate {m['unreviewed_error_rate']:.4f}")
        print("  per code (precision over decided rows, recall over all rows):")
        for code, c in m["per_code"].items():
            print(f"    {code}: support {c['support']:5d}  predicted {c['predicted']:5d}  "
                  f"P {c['precision']:.3f}  R {c['recall']:.3f}")
        print("  top confusions (gold -> predicted):",
              ", ".join(f"{g}->{p} {n}" for (g, p), n in m["confusions"]))


def run_pipeline(args):
    df, vectors, normalized = load_history()
    cfg = _config_from_args(args)
    print_pipeline(pipeline_metrics(df, vectors, normalized, cfg), show_pairs=args.pairs)


def run_knn(args):
    df, vectors, normalized = load_history()
    cfg = _config_from_args(args)
    labels = df["AEB Event Code"].to_numpy()
    groups = pd.factorize(normalized)[0]

    noise = pd.DataFrame({"d": normalized, "y": labels})
    n_labels = noise.groupby("d")["y"].nunique()
    conflicting = n_labels[n_labels > 1]
    ceiling = noise.groupby("d")["y"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(noise)
    print(f"rows {len(df)}, unique normalized descriptions {len(set(normalized))}")
    print(f"descriptions with conflicting labels {len(conflicting)} "
          f"({noise['d'].isin(conflicting.index).sum()} rows), majority-vote ceiling {ceiling:.4f}")

    for name, exclude in [("seen (row itself excluded)", None),
                          ("unseen (same normalized description excluded)", groups)]:
        idx, sims = neighbours(vectors, exclude)
        pred, cons = vote(labels, idx, sims, cfg["k"])
        correct = pred == labels
        print(f"\n== {name}")
        print(f"top-1 neighbour accuracy {(labels[idx[:, 0]] == labels).mean():.4f}, "
              f"vote accuracy {correct.mean():.4f} (full coverage)")
        for t in THRESHOLDS:
            fired = (sims[:, 0] >= t) & (cons >= cfg["consensus"])
            prec = correct[fired].mean() if fired.any() else float("nan")
            print(f"  threshold {t:.2f}: coverage {fired.mean():.3f}  precision {prec:.4f}  n={fired.sum()}")
        top = sims[:, 0] >= cfg["threshold"]
        for lo, hi in CONSENSUS_BANDS:
            band = top & (cons >= lo) & (cons < hi)
            if band.any():
                print(f"  consensus [{lo}, {hi}) at {cfg['threshold']}: n={band.sum()} "
                      f"({band.sum() / top.sum():.1%} of fired)  precision {correct[band].mean():.3f}")
        # Residual: rows k-NN does not decide today; what a history classifier would face.
        residual = ~(top & (cons >= cfg["consensus"]))
        print(f"  residual (not fired at {cfg['threshold']}/{cfg['consensus']}): n={residual.sum()}  "
              f"top-1 neighbour accuracy {(labels[idx[residual, 0]] == labels[residual]).mean():.3f}  "
              f"vote accuracy {correct[residual].mean():.3f}")
        for t in (0.90, 0.88, 0.85):
            unanimous = residual & (sims[:, 0] >= t) & (cons >= 1.0 - 1e-9)
            if unanimous.any():
                print(f"    unanimous vote, top-1 >= {t:.2f}: {unanimous.sum() / residual.sum():.1%} of residual  "
                      f"precision {correct[unanimous].mean():.3f}")


def _word_hit(keyword, text):
    return re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text) is not None


def keyword_metrics(min_hits=15):
    """Keyword-boost and BM25 diagnostics on the workbook rows in the production query template."""
    from rank_bm25 import BM25Okapi

    from backend.mapper import (HISTORY_FILE, _repair_mojibake, extract_keywords_from_code, get_keyword_boost,
                                normalize_input, tokenize_for_bm25)

    codes = [code for code, _, _ in CODES]
    keywords = [extract_keywords_from_code(c) for c in CODES]
    dead = {code: [k for k in kws if normalize_input(k) != k] for code, kws in zip(codes, keywords)}
    dead = {code: kws for code, kws in dead.items() if kws}
    trailing = [code for code, kws in zip(codes, keywords) if kws and kws[-1].endswith(".")]

    # dtype=str keeps status/reason codes as written ("01", not 1.0); the description gets
    # the same mojibake repair as the app's history (_read_history_rows).
    hist = pd.read_excel(HISTORY_FILE, dtype=str, keep_default_na=False)
    hist = hist[hist["AEB Event Code"].isin(set(codes))].reset_index(drop=True)
    hist["Description"] = hist["Description"].map(_repair_mojibake)
    queries = [normalize_input(f"Status code: {s}. Reason code: {r}. Description: {d}")
               for s, r, d in zip(hist["Carrier Event Code"], hist["Reason Code"], hist["Description"])]
    gold = np.array([codes.index(c) for c in hist["AEB Event Code"]])

    boost = np.array([[get_keyword_boost(q, k) for k in keywords] for q in queries])
    gold_boost = boost[np.arange(len(gold)), gold]
    wrong_ge_gold = np.array([(np.delete(b, g).max() >= b[g]) and b.max() > 0 for b, g in zip(boost, gold)])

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
    frequent = {key: n for key, n in hits.items() if n >= min_hits}
    worst = sorted(frequent, key=lambda k: (correct[k] / frequent[k], -frequent[k]))[:15]

    bm25 = BM25Okapi([tokenize_for_bm25(f"{c[1]} {c[2]}") for c in CODES])
    label_scores = bm25.get_scores(tokenize_for_bm25(normalize_input("Status code: . Reason code: . Description: ")))
    argmax = np.array([bm25.get_scores(tokenize_for_bm25(q)).argmax() for q in queries])
    err = codes.index("ERR")
    return {
        "rows": len(queries),
        "min_hits": min_hits,
        "dead_keywords": dead,
        "dead_keyword_count": sum(len(v) for v in dead.values()),
        "trailing_dot_codes": len(trailing),
        "gold_boosted_rate": float((gold_boost > 0).mean()),
        "wrong_ge_gold_rate": float(wrong_ge_gold.mean()),
        "keyword_precision": sum(correct[k] for k in frequent) / max(sum(frequent.values()), 1),
        "worst_keywords": [(key, frequent[key], correct[key] / frequent[key]) for key in worst],
        "substring_only_hits": substring_only.most_common(10),
        "bm25_label_scores": {codes[i]: round(float(label_scores[i]), 2) for i in np.argsort(label_scores)[::-1][:3]},
        "bm25_err_argmax_rate": float((argmax == err).mean()),
        "err_gold_share": float((gold == err).mean()),
    }


def run_keywords(args):
    m = keyword_metrics(args.min_hits)
    print("== keywords that normalize_input rewrites (can never match a normalized query)")
    for code, kws in m["dead_keywords"].items():
        print(f"  {code}: {kws}")
    print(f"codes whose last keyword keeps a trailing '.': {m['trailing_dot_codes']}")
    print(f"\nrows {m['rows']} (production query template)")
    print(f"rows where the gold code is boosted {m['gold_boosted_rate']:.3f}")
    print(f"rows where a wrong code is boosted at least as much as gold {m['wrong_ge_gold_rate']:.3f}")
    print(f"\nkeyword precision (keywords with >= {m['min_hits']} hits): hit-weighted {m['keyword_precision']:.3f}")
    for (code, kw), n, prec in m["worst_keywords"]:
        print(f"  {code} '{kw}': {n} hits, precision {prec:.3f}")
    print("top substring-only hits:", m["substring_only_hits"])
    print("\nBM25 score of the field labels alone:", m["bm25_label_scores"])
    print(f"BM25 argmax is ERR on {m['bm25_err_argmax_rate']:.3f} of rows (gold share {m['err_gold_share']:.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pipe = sub.add_parser("pipeline", help="leave-one-out replay of exact lookup, k-NN and the review rule")
    pipe.add_argument("--pairs", action="store_true", help="list 2-copy descriptions whose copies disagree")
    knn = sub.add_parser("knn", help="k-NN precision and coverage per threshold and consensus band")
    for sp in (pipe, knn):
        sp.add_argument("--threshold", type=float, help="k-NN top-1 threshold (default: production)")
        sp.add_argument("--k", type=int, help="voting neighbours (default: production)")
        sp.add_argument("--consensus", type=float, help="consensus threshold (default: production)")
    kw = sub.add_parser("keywords", help="keyword-boost and BM25 diagnostics")
    kw.add_argument("--min-hits", type=int, default=15)
    args = parser.parse_args()
    {"pipeline": run_pipeline, "knn": run_knn, "keywords": run_keywords}[args.command](args)


if __name__ == "__main__":
    main()
