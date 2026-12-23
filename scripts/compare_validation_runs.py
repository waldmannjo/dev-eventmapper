"""Paired comparison of two validate_phase1.py runs on the same split (audit Q2 A/B).

LLM rows are the rows the *baseline* run sent to the LLM (source llm-batch or
llm-failed); both runs are scored on exactly those rows. McNemar's exact test
compares the discordant pairs. Rows outside that set should be identical in both
runs (same split, same free tiers); differing ones are counted.

    python scripts/compare_validation_runs.py BASELINE.csv ARM.csv [--json ARM.json] [--cached-rate USD_PER_M]

--json reads the arm's validate_phase1.py report (stdout) and adds its Step-4 LLM
tokens and cost at app.py's PRICING rates (cached input tokens at --cached-rate when
given, else at the model's cached_input rate, else at the full input rate) and its
`LLM Error:` lines by kind
(connection, incomplete, other).
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
_KEYS = ["Statuscode", "Reasoncode", "Description"]
_COMPARED = ["source", "final_code", "needs_review"]
_LLM_SOURCES = {"llm-batch", "llm-failed"}


def _text(frame, column):
    return frame[column].fillna("").astype(str) if column in frame else pd.Series([""] * len(frame), index=frame.index)


def paired_comparison(baseline, arm, min_support=20):
    """Score `arm` against `baseline` on the baseline's LLM rows (see module docstring)."""
    if len(baseline) != len(arm):
        raise ValueError(f"Runs differ in length: {len(baseline)} vs {len(arm)} rows.")
    baseline = baseline.reset_index(drop=True)
    arm = arm.reset_index(drop=True)
    for key in _KEYS:
        if not _text(baseline, key).equals(_text(arm, key)):
            raise ValueError(f"Runs are not aligned: column {key} differs.")

    llm = _text(baseline, "source").isin(_LLM_SOURCES)
    expected = _text(baseline, "expected_code")
    base_right = (_text(baseline, "final_code") == expected)[llm]
    arm_right = (_text(arm, "final_code") == expected)[llm]
    only_base = int((base_right & ~arm_right).sum())
    only_arm = int((arm_right & ~base_right).sum())
    discordant = only_base + only_arm
    mcnemar_p = binomtest(only_arm, discordant, 0.5).pvalue if discordant else 1.0

    differs = pd.Series(False, index=baseline.index)
    for column in _COMPARED:
        differs |= _text(baseline, column) != _text(arm, column)

    per_code = {}
    for code, rows in expected[llm].groupby(expected[llm]).groups.items():
        if len(rows) >= min_support:
            base_acc = float(base_right[rows].mean())
            arm_acc = float(arm_right[rows].mean())
            per_code[code] = {"support": len(rows), "baseline": base_acc, "arm": arm_acc, "delta": arm_acc - base_acc}

    return {
        "llm_rows": int(llm.sum()),
        "baseline_accuracy": float(base_right.mean()) if llm.any() else None,
        "arm_accuracy": float(arm_right.mean()) if llm.any() else None,
        "only_baseline_right": only_base,
        "only_arm_right": only_arm,
        "mcnemar_p": float(mcnemar_p),
        "arm_llm_failed": int((_text(arm, "source")[llm] == "llm-failed").sum()),
        "non_llm_mismatches": int((differs & ~llm).sum()),
        "per_code": dict(sorted(per_code.items(), key=lambda item: item[1]["delta"])),
    }


def _app_pricing():
    """app.PRICING, parsed rather than imported so the Streamlit page does not run."""
    tree = ast.parse((REPO / "app.py").read_text(encoding="utf-8"))
    return next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PRICING" for t in node.targets)
    )


def _read_report(path):
    """The JSON report from a validate_phase1.py stdout file (may start with log lines)."""
    text = Path(path).read_text(encoding="utf-8")
    start = 0 if text.startswith("{") else text.index("\n{") + 1
    return json.loads(text[start:])


def count_llm_errors(path):
    """Count the mapper's `LLM Error:` lines in a validate_phase1.py stdout file, by kind.

    An invented code never prints (strict schema; `_apply_llm_result` marks it
    llm-failed silently), so llm-failed rows minus these lines are invalid answers."""
    counts = {"connection": 0, "incomplete": 0, "other": 0}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("LLM Error:"):
            continue
        message = line[len("LLM Error:"):].strip()
        kind = ("connection" if message.startswith("Connection error")
                else "incomplete" if message.startswith("incomplete response") else "other")
        counts[kind] += 1
    return counts


def llm_cost(report, cached_rate=None):
    usage = (report.get("mapping_usage") or {}).get("step4_llm") or {}
    model = usage.get("model") or report.get("model")
    rates = _app_pricing().get(model, {"input": 0.0, "output": 0.0})
    tokens_in = usage.get("input_tokens", 0)
    cached = usage.get("cached_input_tokens", 0)
    output = usage.get("output_tokens", 0)
    cached_price = rates.get("cached_input", rates["input"]) if cached_rate is None else cached_rate
    cost = ((tokens_in - cached) * rates["input"] + cached * cached_price + output * rates["output"]) / 1_000_000
    return {"model": model, "input_tokens": tokens_in, "cached_input_tokens": cached,
            "output_tokens": output, "cost_usd": cost, "cached_rate_usd_per_m": cached_price}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path, help="Baseline decisions CSV (validate_phase1.py --decisions)")
    parser.add_argument("arm", type=Path, help="Arm decisions CSV on the same split")
    parser.add_argument("--json", type=Path, help="The arm's validate_phase1.py report, for tokens and cost")
    parser.add_argument("--cached-rate", type=float, help="USD per million cached input tokens")
    parser.add_argument("--min-support", type=int, default=20, help="Per-code rows needed to report a code")
    args = parser.parse_args(argv)
    try:
        result = paired_comparison(pd.read_csv(args.baseline), pd.read_csv(args.arm), args.min_support)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        result["arm_llm_usage"] = llm_cost(_read_report(args.json), args.cached_rate)
        result["arm_llm_errors"] = count_llm_errors(args.json)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
