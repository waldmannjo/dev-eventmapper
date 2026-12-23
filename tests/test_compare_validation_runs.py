"""Paired comparison of two validate_phase1.py decision files (Q2 A/B)."""
import json

import pandas as pd
import pytest

from scripts.compare_validation_runs import paired_comparison


def frame(sources, codes, expected):
    n = len(codes)
    return pd.DataFrame({
        "Statuscode": [str(i) for i in range(n)], "Reasoncode": [""] * n,
        "Description": [f"d{i}" for i in range(n)], "source": sources,
        "final_code": codes, "needs_review": [True] * n, "expected_code": expected,
    })


def test_counts_only_baseline_llm_rows_and_discordant_pairs():
    base = frame(["llm-batch", "llm-batch", "llm-failed", "history-knn"], ["A", "B", "C", "D"], ["A", "X", "C", "D"])
    arm = frame(["llm-batch", "llm-batch", "llm-batch", "history-knn"], ["X", "X", "C", "D"], ["A", "X", "C", "D"])
    r = paired_comparison(base, arm, min_support=1)
    assert r["llm_rows"] == 3
    assert (r["only_baseline_right"], r["only_arm_right"]) == (1, 1)
    assert r["baseline_accuracy"] == r["arm_accuracy"] == pytest.approx(2 / 3)
    assert r["mcnemar_p"] == pytest.approx(1.0)
    assert r["non_llm_mismatches"] == 0
    assert r["arm_llm_failed"] == 0
    assert r["per_code"]["A"] == {"support": 1, "baseline": 1.0, "arm": 0.0, "delta": -1.0}


def test_per_code_respects_min_support():
    base = frame(["llm-batch"] * 3, ["A", "A", "B"], ["A", "A", "B"])
    assert set(paired_comparison(base, base, min_support=2)["per_code"]) == {"A"}


def test_lopsided_discordant_pairs_are_significant():
    n = 12
    base = frame(["llm-batch"] * n, ["X"] * n, ["A"] * n)
    arm = frame(["llm-failed"] + ["llm-batch"] * (n - 1), ["X"] + ["A"] * (n - 1), ["A"] * n)
    r = paired_comparison(base, arm, min_support=1)
    assert (r["only_baseline_right"], r["only_arm_right"]) == (0, 11)
    assert r["mcnemar_p"] < 0.01
    assert r["arm_llm_failed"] == 1


def test_non_llm_row_differences_are_counted():
    base = frame(["history-knn"], ["D"], ["D"])
    arm = frame(["history-knn"], ["E"], ["D"])
    assert paired_comparison(base, arm)["non_llm_mismatches"] == 1


def test_blank_codes_from_csv_compare_equal():
    base = frame(["llm-batch"], ["A"], ["A"]).assign(Reasoncode=[float("nan")])
    arm = frame(["llm-batch"], ["A"], ["A"])
    assert paired_comparison(base, arm)["llm_rows"] == 1


def test_misaligned_rows_are_rejected():
    base = frame(["llm-batch"], ["A"], ["A"])
    with pytest.raises(ValueError):
        paired_comparison(base, base.assign(Description=["other"]))
    with pytest.raises(ValueError):
        paired_comparison(base, frame(["llm-batch"] * 2, ["A", "A"], ["A", "A"]))


def test_llm_cost_charges_cached_tokens_at_the_given_rate(tmp_path):
    from scripts.compare_validation_runs import _read_report, llm_cost
    report = {"model": "gpt-6-luna", "mapping_usage": {"step4_llm": {
        "model": "gpt-6-luna", "input_tokens": 1_000_000, "cached_input_tokens": 600_000, "output_tokens": 100_000}}}
    path = tmp_path / "arm.json"
    path.write_text("LLM Error: Connection error.\n" + json.dumps(report, indent=2), encoding="utf-8")
    parsed = _read_report(path)
    default = llm_cost(parsed)
    override = llm_cost(parsed, cached_rate=0.10)
    # gpt-6-luna in app.PRICING: $0.10 in, $0.01 cached, $0.50 out per million
    assert default["cost_usd"] == pytest.approx(0.04 + 0.006 + 0.05)
    assert override["cost_usd"] == pytest.approx(0.10 + 0.05)


def test_llm_errors_in_the_report_are_counted_by_kind(tmp_path):
    from scripts.compare_validation_runs import count_llm_errors
    path = tmp_path / "arm.json"
    path.write_text("LLM Error: Connection error.\nLLM Error: Connection error.\n"
                    "LLM Error: incomplete response (content_filter)\nLLM Error: Expecting value: line 1\n{}",
                    encoding="utf-8")
    assert count_llm_errors(path) == {"connection": 2, "incomplete": 1, "other": 1}
