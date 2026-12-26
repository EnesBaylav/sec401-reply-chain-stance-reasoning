"""Unit tests for the Phase 4 reproducible analysis pipeline.

All synthetic datasets, raw JSONL files, tables, and figures are written under
pytest's ``tmp_path``; no mock outputs are placed in ``results/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_results as ar  # noqa: E402
import build_explorer as be  # noqa: E402
import diagnostics as diag  # noqa: E402
import scorer as strict_scorer  # noqa: E402

MODELS = ("qwen25_7b", "trendyol_7b", "qwen3_4b")
ALL_MODELS = (*MODELS, "cosmos_gemma_9b")
CONDITIONS = ("EN-Ordered", "TR-Ordered", "TR-Distractor")

CASES: list[dict[str, Any]] = [
    {
        "case_id": "case_001",
        "hop_depth": 3,
        "negation_count": 0,
        "ground_truth_en": "FAVOR",
        "ground_truth_tr": "DESTEK",
        "topic_en": "Test topic one",
        "topic_tr": "Test konu bir",
        "query_user": "Ali",
    },
    {
        "case_id": "case_002",
        "hop_depth": 4,
        "negation_count": 1,
        "ground_truth_en": "FAVOR",
        "ground_truth_tr": "DESTEK",
        "topic_en": "Test topic two",
        "topic_tr": "Test konu iki",
        "query_user": "Burak",
    },
    {
        "case_id": "case_003",
        "hop_depth": 4,
        "negation_count": 2,
        "ground_truth_en": "AGAINST",
        "ground_truth_tr": "KARŞI",
        "topic_en": "Test topic three",
        "topic_tr": "Test konu üç",
        "query_user": "Deniz",
    },
    {
        "case_id": "case_004",
        "hop_depth": 5,
        "negation_count": 3,
        "ground_truth_en": "AGAINST",
        "ground_truth_tr": "KARŞI",
        "topic_en": "Test topic four",
        "topic_tr": "Test konu dört",
        "query_user": "Ece",
    },
]
CASES_BY_ID = {case["case_id"]: case for case in CASES}


def _ground_truth(case: dict[str, Any], condition: str) -> str:
    return case["ground_truth_en"] if condition == "EN-Ordered" else case["ground_truth_tr"]


def _correct_raw(case: dict[str, Any], condition: str) -> str:
    lang = ar.CONDITION_LANG[condition]
    label = _ground_truth(case, condition)
    prefix = "ANSWER" if lang == "en" else "CEVAP"
    return f"{prefix}: {label}"


def _make_plan(
    models: tuple[str, ...] = MODELS,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Build the direct-run oracle, then apply explicit error/flip overrides."""
    plan: dict[tuple[str, str, str], dict[str, Any]] = {}
    for model in models:
        for condition in CONDITIONS:
            for case in CASES:
                plan[(model, condition, case["case_id"])] = {
                    "raw_output": _correct_raw(case, condition),
                    "output_tokens": 2,
                    "max_new_tokens": 64,
                }

    def override(
        model: str,
        condition: str,
        case_id: str,
        raw_output: str,
        output_tokens: int = 2,
        max_new_tokens: int = 64,
    ) -> None:
        plan[(model, condition, case_id)] = {
            "raw_output": raw_output,
            "output_tokens": output_tokens,
            "max_new_tokens": max_new_tokens,
        }

    # qwen25_7b: all six primary error categories and both flip directions.
    override("qwen25_7b", "EN-Ordered", "case_002", "ANSWER: AGAINST")
    override(
        "qwen25_7b",
        "EN-Ordered",
        "case_003",
        "The chain is ambiguous and the answer is",
        output_tokens=64,
    )
    override(
        "qwen25_7b",
        "EN-Ordered",
        "case_004",
        "ANSWER: AGAINST\nANSWER: FAVOR",
    )
    override("qwen25_7b", "TR-Ordered", "case_002", "  CEVAP: DESTEK\n")
    override("qwen25_7b", "TR-Ordered", "case_003", "CEVAP: DESTEK")
    override("qwen25_7b", "TR-Ordered", "case_004", "KARŞI")
    override("qwen25_7b", "TR-Distractor", "case_001", "ANSWER: FAVOR")
    override("qwen25_7b", "TR-Distractor", "case_003", "CEVAP: DESTEK")
    override("qwen25_7b", "TR-Distractor", "case_004", "CEVAP: DESTEK")

    # trendyol_7b: strong ordered conditions, truncated/wrong distractor.
    override("trendyol_7b", "EN-Ordered", "case_004", "ANSWER: FAVOR")
    override("trendyol_7b", "TR-Distractor", "case_003", "CEVAP: DESTEK")
    override(
        "trendyol_7b",
        "TR-Distractor",
        "case_004",
        "The response cannot be determined reliably",
        output_tokens=64,
    )

    # qwen3_4b: valid wrong low-negation EN, many invalid Turkish outputs.
    override("qwen3_4b", "EN-Ordered", "case_001", "ANSWER: AGAINST")
    override("qwen3_4b", "EN-Ordered", "case_002", "ANSWER: AGAINST")
    override("qwen3_4b", "TR-Ordered", "case_001", "ANSWER: FAVOR")
    override("qwen3_4b", "TR-Ordered", "case_002", "CEVAP DESTEK")
    override("qwen3_4b", "TR-Ordered", "case_004", "CEVAP: KARŞI\nCEVAP: DESTEK")
    override("qwen3_4b", "TR-Distractor", "case_001", "CEVAP: KARŞI")
    override(
        "qwen3_4b",
        "TR-Distractor",
        "case_004",
        "No clear answer can be found",
        output_tokens=64,
    )
    return plan


MODEL_LATENCY = {
    "qwen25_7b": 0.5,
    "trendyol_7b": 0.7,
    "qwen3_4b": 0.9,
    "cosmos_gemma_9b": 1.1,
}


def _raw_records(
    plan: dict[tuple[str, str, str], dict[str, Any]],
    *,
    prompt_mode: str = "direct",
    models: tuple[str, ...] = MODELS,
) -> dict[str, list[dict[str, Any]]]:
    by_model: dict[str, list[dict[str, Any]]] = {model: [] for model in models}
    for model in models:
        for condition in CONDITIONS:
            for case in CASES:
                spec = plan[(model, condition, case["case_id"])]
                by_model[model].append(
                    {
                        "case_id": case["case_id"],
                        "model_key": model,
                        "model_id": ar.MODEL_IDS[model],
                        "condition": condition,
                        "prompt_mode": prompt_mode,
                        "quantization": "8bit",
                        "lang": ar.CONDITION_LANG[condition],
                        "hops": case["hop_depth"],
                        "negation_count": case["negation_count"],
                        "ground_truth": _ground_truth(case, condition),
                        "raw_output": spec["raw_output"],
                        "input_tokens": 100,
                        "output_tokens": spec["output_tokens"],
                        "latency_sec": MODEL_LATENCY[model],
                        "timestamp_utc": "2026-01-01T00:00:00Z",
                        "max_new_tokens": spec["max_new_tokens"],
                    }
                )
    return by_model


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )
    path.write_text(content, encoding="utf-8", newline="\n")


def _write_raw_dir(
    raw_dir: Path,
    by_model: dict[str, list[dict[str, Any]]],
    models: tuple[str, ...] = MODELS,
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        _write_jsonl(raw_dir / f"{model}.jsonl", by_model[model])


def _write_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": "test", "mode": "test", "cases": CASES}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


@pytest.fixture
def synthetic_direct(tmp_path: Path) -> dict[str, Path]:
    dataset = tmp_path / "dataset.json"
    _write_dataset(dataset)
    raw_dir = tmp_path / "raw"
    _write_raw_dir(raw_dir, _raw_records(_make_plan()))
    return {
        "tmp_path": tmp_path,
        "dataset": dataset,
        "raw_dir": raw_dir,
        "scored_dir": tmp_path / "scored",
        "figures_dir": tmp_path / "figures",
    }


def _summary_row(summary: pd.DataFrame, model: str, condition: str) -> dict[str, Any]:
    matches = summary[
        (summary["model_key"] == model) & (summary["condition"] == condition)
    ]
    assert len(matches) == 1
    return matches.iloc[0].to_dict()


def _png_dpi(path: Path) -> int | None:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    position = 8
    while position + 12 <= len(data):
        length = int.from_bytes(data[position : position + 4], "big")
        chunk_type = data[position + 4 : position + 8]
        chunk_data = data[position + 8 : position + 8 + length]
        if chunk_type == b"pHYs":
            x_ppm = int.from_bytes(chunk_data[0:4], "big")
            unit = chunk_data[8]
            if unit == 1:
                return round(x_ppm * 0.0254)
        position += length + 12
    return None


# ---------------------------------------------------------------------------
# Required pipeline outputs and exact metrics (without CoT)
# ---------------------------------------------------------------------------


def test_pipeline_without_cot_creates_all_outputs_and_exact_metrics(
    synthetic_direct: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = ar.main(
        [
            "--dataset",
            str(synthetic_direct["dataset"]),
            "--raw-dir",
            str(synthetic_direct["raw_dir"]),
            "--scored-dir",
            str(synthetic_direct["scored_dir"]),
            "--figures-dir",
            str(synthetic_direct["figures_dir"]),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "Analysis complete." in captured.out

    scored_dir = synthetic_direct["scored_dir"]
    figures_dir = synthetic_direct["figures_dir"]
    expected_files = [
        scored_dir / "scored_records.csv",
        scored_dir / "summary_metrics.csv",
        scored_dir / "summary_metrics.md",
        scored_dir / "breakdown_hops_negations.csv",
        scored_dir / "flip_summary.csv",
        scored_dir / "case_flips.csv",
        scored_dir / "error_analysis_candidates.md",
        figures_dir / "fig1_accuracy_by_model_condition.png",
        figures_dir / "fig2_label_distribution_and_invalid.png",
        figures_dir / "fig3_accuracy_by_hops_and_negations.png",
        figures_dir / "fig4_condition_flips.png",
    ]
    for path in expected_files:
        assert path.is_file(), f"missing output: {path}"
        assert path.stat().st_size > 0
    assert not (scored_dir / "cot_comparison.csv").exists()
    assert not (figures_dir / "fig5_direct_vs_cot.png").exists()

    scored = pd.read_csv(scored_dir / "scored_records.csv", keep_default_na=False)
    assert len(scored) == len(MODELS) * len(CASES) * len(CONDITIONS)
    assert list(scored.columns) == list(ar.SCORED_COLUMNS)
    raw_entry = scored[
        (scored["model_key"] == "qwen25_7b")
        & (scored["case_id"] == "case_002")
        & (scored["condition"] == "TR-Ordered")
    ].iloc[0]
    assert raw_entry["raw_output"] == "  CEVAP: DESTEK\n"
    assert bool(raw_entry["is_valid"]) and bool(raw_entry["is_correct"])

    summary = pd.read_csv(scored_dir / "summary_metrics.csv")
    assert list(summary.columns) == list(ar.SUMMARY_COLUMNS)
    assert len(summary) == len(MODELS) * len(CONDITIONS)
    assert set(summary["majority_baseline_pct"]) == {50.0}

    qwen_en = _summary_row(summary, "qwen25_7b", "EN-Ordered")
    assert qwen_en["total"] == 4
    assert qwen_en["valid"] == 2
    assert qwen_en["invalid"] == 2
    assert qwen_en["correct"] == 1
    assert qwen_en["accuracy_pct"] == pytest.approx(25.0)
    assert qwen_en["majority_baseline_pct"] == pytest.approx(50.0)
    assert qwen_en["valid_only_accuracy_pct"] == pytest.approx(50.0)
    assert qwen_en["pred_positive_count"] == 1
    assert qwen_en["pred_negative_count"] == 1
    assert qwen_en["mean_output_tokens"] == pytest.approx((2 + 2 + 64 + 2) / 4)
    assert qwen_en["truncated_count"] == 1
    assert qwen_en["mean_latency_sec"] == pytest.approx(0.5)

    qwen_tr_ordered = _summary_row(summary, "qwen25_7b", "TR-Ordered")
    assert (qwen_tr_ordered["total"], qwen_tr_ordered["valid"]) == (4, 3)
    assert qwen_tr_ordered["invalid"] == 1
    assert qwen_tr_ordered["correct"] == 2
    assert qwen_tr_ordered["accuracy_pct"] == pytest.approx(50.0)
    assert qwen_tr_ordered["valid_only_accuracy_pct"] == pytest.approx(66.6667)
    assert qwen_tr_ordered["pred_positive_count"] == 3
    assert qwen_tr_ordered["pred_negative_count"] == 0
    assert qwen_tr_ordered["mean_output_tokens"] == pytest.approx(2.0)
    assert qwen_tr_ordered["truncated_count"] == 0

    trendyol_tr_ordered = _summary_row(summary, "trendyol_7b", "TR-Ordered")
    assert trendyol_tr_ordered["correct"] == 4
    assert trendyol_tr_ordered["accuracy_pct"] == pytest.approx(100.0)
    assert trendyol_tr_ordered["invalid"] == 0
    assert trendyol_tr_ordered["pred_positive_count"] == 2
    assert trendyol_tr_ordered["pred_negative_count"] == 2

    trendyol_tr_distractor = _summary_row(summary, "trendyol_7b", "TR-Distractor")
    assert trendyol_tr_distractor["valid"] == 3
    assert trendyol_tr_distractor["invalid"] == 1
    assert trendyol_tr_distractor["correct"] == 2
    assert trendyol_tr_distractor["accuracy_pct"] == pytest.approx(50.0)
    assert trendyol_tr_distractor["truncated_count"] == 1
    assert trendyol_tr_distractor["mean_output_tokens"] == pytest.approx(17.5)
    assert trendyol_tr_distractor["mean_latency_sec"] == pytest.approx(0.7)

    qwen3_tr_ordered = _summary_row(summary, "qwen3_4b", "TR-Ordered")
    assert qwen3_tr_ordered["valid"] == 1
    assert qwen3_tr_ordered["invalid"] == 3
    assert qwen3_tr_ordered["correct"] == 1
    assert qwen3_tr_ordered["accuracy_pct"] == pytest.approx(25.0)
    assert qwen3_tr_ordered["valid_only_accuracy_pct"] == pytest.approx(100.0)
    assert qwen3_tr_ordered["pred_negative_count"] == 1

    qwen3_en = _summary_row(summary, "qwen3_4b", "EN-Ordered")
    assert qwen3_en["invalid"] == 0
    assert qwen3_en["pred_positive_count"] == 0
    assert qwen3_en["pred_negative_count"] == 4
    assert qwen3_en["mean_latency_sec"] == pytest.approx(0.9)

    markdown = (scored_dir / "summary_metrics.md").read_text(encoding="utf-8")
    assert "Primary score" in markdown
    assert "secondary diagnostic" in markdown
    assert "Ground-truth label balance" in markdown
    assert "FAVOR" in markdown and "DESTEK" in markdown
    assert "25.0%" in markdown and "100.0%" in markdown

    # All four publication figures are real 300-DPI PNGs.
    for path in (figures_dir / "fig1_accuracy_by_model_condition.png",
                 figures_dir / "fig2_label_distribution_and_invalid.png",
                 figures_dir / "fig3_accuracy_by_hops_and_negations.png",
                 figures_dir / "fig4_condition_flips.png"):
        assert path.stat().st_size > 5000
        assert _png_dpi(path) == 300

    error_markdown = (scored_dir / "error_analysis_candidates.md").read_text(
        encoding="utf-8"
    )
    for category in ar.ERROR_CATEGORIES:
        assert category in error_markdown
    assert "The chain is ambiguous and the answer is" in error_markdown
    assert "ANSWER: AGAINST\nANSWER: FAVOR" in error_markdown
    assert "CEVAP DESTEK" in error_markdown
    assert "Total such degraded cases: **3**." in error_markdown
    assert "Degraded Example 1" in error_markdown
    assert "TR-Ordered Correct -> TR-Distractor Incorrect" in error_markdown


def test_breakdown_flips_and_error_bucket_counts_are_exact(
    synthetic_direct: dict[str, Path],
) -> None:
    cases = ar.load_dataset_cases(synthetic_direct["dataset"])
    records = ar.load_and_score_records(cases, synthetic_direct["raw_dir"])

    breakdown = ar.build_breakdown_dataframe(records)
    assert list(breakdown.columns) == list(ar.BREAKDOWN_COLUMNS)
    assert len(breakdown) == len(MODELS) * len(CONDITIONS) * (3 + 4)

    def breakdown_row(model: str, condition: str, kind: str, value: int) -> dict[str, Any]:
        matches = breakdown[
            (breakdown["model_key"] == model)
            & (breakdown["condition"] == condition)
            & (breakdown["breakdown_type"] == kind)
            & (breakdown["value"] == value)
        ]
        assert len(matches) == 1
        return matches.iloc[0].to_dict()

    qwen_hop3 = breakdown_row("qwen25_7b", "EN-Ordered", "hops", 3)
    assert (qwen_hop3["total"], qwen_hop3["correct"], qwen_hop3["invalid"]) == (1, 1, 0)
    assert qwen_hop3["accuracy_pct"] == pytest.approx(100.0)
    qwen_hop4 = breakdown_row("qwen25_7b", "EN-Ordered", "hops", 4)
    assert (qwen_hop4["total"], qwen_hop4["correct"], qwen_hop4["invalid"]) == (2, 0, 1)
    assert qwen_hop4["accuracy_pct"] == pytest.approx(0.0)
    qwen_neg2 = breakdown_row("qwen25_7b", "EN-Ordered", "negation_count", 2)
    assert (qwen_neg2["total"], qwen_neg2["invalid"]) == (1, 1)
    assert qwen_neg2["accuracy_pct"] == pytest.approx(0.0)
    qwen_neg0 = breakdown_row("qwen25_7b", "EN-Ordered", "negation_count", 0)
    assert qwen_neg0["accuracy_pct"] == pytest.approx(100.0)

    flips = ar.build_flip_summary_dataframe(records)
    assert list(flips.columns) == list(ar.FLIP_SUMMARY_COLUMNS)
    assert len(flips) == len(MODELS) * len(ar.PAIR_SPECS)

    def flip_row(model: str, pair_id: str) -> dict[str, Any]:
        matches = flips[
            (flips["model_key"] == model) & (flips["pair_id"] == pair_id)
        ]
        assert len(matches) == 1
        return matches.iloc[0].to_dict()

    expected_flips = {
        ("qwen25_7b", "EN-Ordered->TR-Ordered"): (1, 0, 1, 2, 1),
        ("qwen25_7b", "TR-Ordered->TR-Distractor"): (1, 1, 0, 2, -1),
        ("trendyol_7b", "EN-Ordered->TR-Ordered"): (3, 0, 1, 0, 1),
        ("trendyol_7b", "TR-Ordered->TR-Distractor"): (2, 2, 0, 0, -2),
        ("qwen3_4b", "EN-Ordered->TR-Ordered"): (1, 1, 0, 2, -1),
        ("qwen3_4b", "TR-Ordered->TR-Distractor"): (1, 0, 1, 2, 1),
    }
    for (model, pair_id), expected in expected_flips.items():
        row = flip_row(model, pair_id)
        assert row["total"] == 4
        observed = (
            row["C->C"],
            row["C->I"],
            row["I->C"],
            row["I->I"],
            row["net_flip"],
        )
        assert observed == expected
        assert row["C->C"] + row["C->I"] + row["I->C"] + row["I->I"] == 4
        assert row["net_flip"] == row["I->C"] - row["C->I"]

    case_flips = ar.build_case_flips_dataframe(records)
    assert list(case_flips.columns) == list(ar.CASE_FLIP_COLUMNS)
    assert len(case_flips) == 7

    def case_flip_row(model: str, pair_id: str, case_id: str) -> dict[str, Any]:
        matches = case_flips[
            (case_flips["model_key"] == model)
            & (case_flips["pair_id"] == pair_id)
            & (case_flips["case_id"] == case_id)
        ]
        assert len(matches) == 1
        return matches.iloc[0].to_dict()

    qwen_distractor_flip = case_flip_row(
        "qwen25_7b", "TR-Ordered->TR-Distractor", "case_001"
    )
    assert qwen_distractor_flip["direction"] == "C->I"
    assert qwen_distractor_flip["from_condition"] == "TR-Ordered"
    assert qwen_distractor_flip["to_condition"] == "TR-Distractor"
    assert qwen_distractor_flip["from_pred_label"] == "DESTEK"
    assert qwen_distractor_flip["to_pred_label"] is None
    assert qwen_distractor_flip["from_is_valid"] is True
    assert qwen_distractor_flip["to_is_valid"] is False
    assert qwen_distractor_flip["from_raw_output"] == "CEVAP: DESTEK"
    assert qwen_distractor_flip["to_raw_output"] == "ANSWER: FAVOR"

    qwen_improved_flip = case_flip_row(
        "qwen25_7b", "EN-Ordered->TR-Ordered", "case_002"
    )
    assert qwen_improved_flip["direction"] == "I->C"
    assert qwen_improved_flip["from_raw_output"] == "ANSWER: AGAINST"
    assert qwen_improved_flip["to_raw_output"] == "  CEVAP: DESTEK\n"
    assert qwen_improved_flip["from_is_correct"] is False
    assert qwen_improved_flip["to_is_correct"] is True

    error_counts = ar.build_error_category_dataframe(records)
    assert list(error_counts.columns) == [
        "model_key",
        "condition",
        *ar.ERROR_CATEGORIES,
        "total_incorrect",
    ]
    for _, row in error_counts.iterrows():
        assert sum(int(row[category]) for category in ar.ERROR_CATEGORIES) == int(
            row["total_incorrect"]
        )
    assert int(error_counts["total_incorrect"].sum()) == 18
    total_correct = sum(1 for record in records if record["is_correct"])
    assert len(records) == 36
    assert total_correct == 18
    assert int(error_counts["total_incorrect"].sum()) == len(records) - total_correct
    for category in ar.ERROR_CATEGORIES:
        assert int(error_counts[category].sum()) > 0

    def errors_row(model: str, condition: str) -> dict[str, Any]:
        matches = error_counts[
            (error_counts["model_key"] == model)
            & (error_counts["condition"] == condition)
        ]
        assert len(matches) == 1
        return matches.iloc[0].to_dict()

    qwen_en_errors = errors_row("qwen25_7b", "EN-Ordered")
    assert qwen_en_errors["truncated_no_label"] == 1
    assert qwen_en_errors["conflicting_labels"] == 1
    assert qwen_en_errors["valid_wrong_low_negation"] == 1
    assert qwen_en_errors["total_incorrect"] == 3
    qwen_tr_distractor_errors = errors_row("qwen25_7b", "TR-Distractor")
    assert qwen_tr_distractor_errors["wrong_language_label"] == 1
    assert qwen_tr_distractor_errors["valid_wrong_high_negation"] == 2
    assert qwen_tr_distractor_errors["total_incorrect"] == 3
    trendyol_tr_ordered_errors = errors_row("trendyol_7b", "TR-Ordered")
    assert trendyol_tr_ordered_errors["total_incorrect"] == 0
    qwen3_tr_ordered_errors = errors_row("qwen3_4b", "TR-Ordered")
    assert qwen3_tr_ordered_errors["wrong_language_label"] == 1
    assert qwen3_tr_ordered_errors["format_violation_other"] == 1
    assert qwen3_tr_ordered_errors["conflicting_labels"] == 1
    assert qwen3_tr_ordered_errors["total_incorrect"] == 3

    # Truncation has priority over an invalid-format reason; correct rows get None.
    assert (
        ar.assign_error_category(
            {
                "is_correct": False,
                "is_valid": False,
                "error_reason": "conflicting_labels",
                "output_tokens": 64,
                "max_new_tokens": 64,
            }
        )
        == "truncated_no_label"
    )
    assert (
        ar.assign_error_category(
            {
                "is_correct": False,
                "is_valid": False,
                "error_reason": "wrong_language_label",
                "output_tokens": 2,
                "max_new_tokens": 64,
            }
        )
        == "wrong_language_label"
    )
    assert (
        ar.assign_error_category(
            {"is_correct": True, "is_valid": True, "output_tokens": 2}
        )
        is None
    )


def _write_cot_dir(cot_dir: Path, models: tuple[str, ...] = MODELS) -> None:
    plan = {
        key: {**spec, "max_new_tokens": 512}
        for key, spec in _make_plan(models).items()
    }

    def override(model: str, condition: str, case_id: str, raw: str, tokens: int) -> None:
        plan[(model, condition, case_id)] = {
            "raw_output": raw,
            "output_tokens": tokens,
            "max_new_tokens": 512,
        }

    # Improvements for qwen25_7b (including one fewer invalid output).
    override("qwen25_7b", "EN-Ordered", "case_003", "ANSWER: AGAINST", 2)
    override("qwen25_7b", "TR-Distractor", "case_003", "CEVAP: KARŞI", 2)
    # Regressions for trendyol_7b (accuracy drops and invalid counts rise).
    override(
        "trendyol_7b",
        "EN-Ordered",
        "case_001",
        "The model ran out of tokens and could not answer",
        512,
    )
    override("trendyol_7b", "TR-Distractor", "case_001", "ANSWER: FAVOR", 2)
    # qwen3_4b intentionally stays unchanged, producing zero deltas.
    _write_raw_dir(
        cot_dir,
        _raw_records(plan, prompt_mode="cot", models=models),
        models=models,
    )


def test_pipeline_with_cot_adds_comparison_csv_and_figure(
    synthetic_direct: dict[str, Path],
) -> None:
    cot_dir = synthetic_direct["tmp_path"] / "raw_cot"
    _write_cot_dir(cot_dir)
    result = ar.run_analysis(
        dataset_path=synthetic_direct["dataset"],
        raw_dir=synthetic_direct["raw_dir"],
        scored_dir=synthetic_direct["scored_dir"],
        figures_dir=synthetic_direct["figures_dir"],
        cot_dir=cot_dir,
    )
    comparison_path = synthetic_direct["scored_dir"] / "cot_comparison.csv"
    fig5_path = synthetic_direct["figures_dir"] / "fig5_direct_vs_cot.png"
    assert result["cot_comparison_path"] == comparison_path
    assert result["fig5_path"] == fig5_path
    assert comparison_path.is_file()
    assert fig5_path.is_file()
    assert fig5_path.stat().st_size > 5000
    assert _png_dpi(fig5_path) == 300

    comparison = pd.read_csv(comparison_path)
    assert list(comparison.columns) == list(ar.COT_COMPARISON_COLUMNS)
    assert len(comparison) == len(MODELS) * len(CONDITIONS)

    def comparison_row(model: str, condition: str) -> dict[str, Any]:
        matches = comparison[
            (comparison["model_key"] == model)
            & (comparison["condition"] == condition)
        ]
        assert len(matches) == 1
        return matches.iloc[0].to_dict()

    qwen_en = comparison_row("qwen25_7b", "EN-Ordered")
    assert qwen_en["direct_accuracy_pct"] == pytest.approx(25.0)
    assert qwen_en["cot_accuracy_pct"] == pytest.approx(50.0)
    assert qwen_en["delta_acc_pp"] == pytest.approx(25.0)  # improvement
    assert qwen_en["direct_invalid"] == 2
    assert qwen_en["cot_invalid"] == 1
    assert qwen_en["delta_invalid"] == -1

    qwen_distractor = comparison_row("qwen25_7b", "TR-Distractor")
    assert qwen_distractor["delta_acc_pp"] == pytest.approx(25.0)
    assert qwen_distractor["delta_invalid"] == 0

    trendyol_en = comparison_row("trendyol_7b", "EN-Ordered")
    assert trendyol_en["direct_accuracy_pct"] == pytest.approx(75.0)
    assert trendyol_en["cot_accuracy_pct"] == pytest.approx(50.0)
    assert trendyol_en["delta_acc_pp"] == pytest.approx(-25.0)  # drop
    assert trendyol_en["direct_invalid"] == 0
    assert trendyol_en["cot_invalid"] == 1
    assert trendyol_en["delta_invalid"] == 1

    trendyol_distractor = comparison_row("trendyol_7b", "TR-Distractor")
    assert trendyol_distractor["direct_accuracy_pct"] == pytest.approx(50.0)
    assert trendyol_distractor["cot_accuracy_pct"] == pytest.approx(25.0)
    assert trendyol_distractor["delta_acc_pp"] == pytest.approx(-25.0)
    assert trendyol_distractor["direct_invalid"] == 1
    assert trendyol_distractor["cot_invalid"] == 2
    assert trendyol_distractor["delta_invalid"] == 1

    for condition in CONDITIONS:
        row = comparison_row("qwen3_4b", condition)
        assert row["delta_acc_pp"] == pytest.approx(0.0)
        assert row["delta_invalid"] == 0


def test_empty_cot_dir_skips_optional_comparison_outputs(
    synthetic_direct: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    empty_cot = synthetic_direct["tmp_path"] / "raw_cot_empty"
    empty_cot.mkdir()
    result = ar.run_analysis(
        dataset_path=synthetic_direct["dataset"],
        raw_dir=synthetic_direct["raw_dir"],
        scored_dir=synthetic_direct["scored_dir"],
        figures_dir=synthetic_direct["figures_dir"],
        cot_dir=empty_cot,
    )
    assert result["cot_comparison_path"] is None
    assert result["fig5_path"] is None
    assert not (synthetic_direct["scored_dir"] / "cot_comparison.csv").exists()
    assert not (
        synthetic_direct["figures_dir"] / "fig5_direct_vs_cot.png"
    ).exists()
    assert (synthetic_direct["scored_dir"] / "summary_metrics.csv").is_file()
    assert "skipping Direct vs CoT comparison" in capsys.readouterr().err


def test_missing_pairs_are_warned_and_stay_in_denominator_as_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "dataset.json"
    _write_dataset(dataset)
    raw_dir = tmp_path / "raw_partial"
    raw_dir.mkdir()
    first_record = _raw_records(_make_plan())["qwen25_7b"][0]
    assert first_record["case_id"] == "case_001"
    assert first_record["condition"] == "EN-Ordered"
    _write_jsonl(raw_dir / "qwen25_7b.jsonl", [first_record])

    result = ar.run_analysis(
        dataset_path=dataset,
        raw_dir=raw_dir,
        scored_dir=tmp_path / "scored_partial",
        figures_dir=tmp_path / "figures_partial",
    )
    stderr = capsys.readouterr().err
    assert "missing raw JSONL file for model 'trendyol_7b'" in stderr
    assert "missing raw JSONL file for model 'qwen3_4b'" in stderr
    assert "qwen25_7b EN-Ordered: missing 3/4 expected" in stderr
    assert "trendyol_7b EN-Ordered: missing 4/4 expected" in stderr

    scored = result["scored_records"]
    assert len(scored) == 36
    missing = scored[scored["is_missing"] == True]  # noqa: E712
    assert len(missing) == 35
    assert (missing["raw_output"] == "").all()
    assert (~missing["is_valid"].astype(bool)).all()
    assert (~missing["is_correct"].astype(bool)).all()
    assert set(missing["error_reason"]) == {"empty_output"}

    summary = result["summary"]
    qwen_en = _summary_row(summary, "qwen25_7b", "EN-Ordered")
    assert qwen_en["total"] == 4
    assert qwen_en["valid"] == 1
    assert qwen_en["invalid"] == 3
    assert qwen_en["correct"] == 1
    assert qwen_en["accuracy_pct"] == pytest.approx(25.0)
    trendyol_en = _summary_row(summary, "trendyol_7b", "EN-Ordered")
    assert trendyol_en["total"] == 4
    assert trendyol_en["valid"] == 0
    assert trendyol_en["invalid"] == 4
    assert trendyol_en["correct"] == 0
    assert trendyol_en["accuracy_pct"] == pytest.approx(0.0)

    error_counts = result["error_counts"]
    trendyol_en_errors = error_counts[
        (error_counts["model_key"] == "trendyol_7b")
        & (error_counts["condition"] == "EN-Ordered")
    ].iloc[0]
    assert trendyol_en_errors["format_violation_other"] == 4
    assert trendyol_en_errors["total_incorrect"] == 4
    assert (tmp_path / "scored_partial" / "case_flips.csv").is_file()
    assert (
        tmp_path / "figures_partial" / "fig1_accuracy_by_model_condition.png"
    ).is_file()


def test_duplicate_raw_record_key_raises_integrity_error(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_duplicate"
    _write_raw_dir(raw_dir, _raw_records(_make_plan()))
    qwen_path = raw_dir / "qwen25_7b.jsonl"
    first_line = qwen_path.read_text(encoding="utf-8").splitlines()[0]
    with qwen_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(first_line + "\n")
    with pytest.raises(ValueError, match="duplicate raw record key"):
        ar.load_and_score_records(CASES, raw_dir)


# ---------------------------------------------------------------------------
# Step 2: Statistical rigor, relaxed diagnostic, CoT trace audit, and Fig 6
# ---------------------------------------------------------------------------


def test_wilson_ci_bounds_and_known_values() -> None:
    assert diag.wilson_ci(0, 0) == (0.0, 0.0)

    lo_zero, hi_zero = diag.wilson_ci(0, 60)
    assert lo_zero == pytest.approx(0.0, abs=1e-9)
    assert 5.0 < hi_zero < 7.0

    lo_half, hi_half = diag.wilson_ci(30, 60)
    assert lo_half == pytest.approx(37.7350, abs=1e-3)
    assert hi_half == pytest.approx(62.2650, abs=1e-3)
    assert lo_half < 50.0 < hi_half

    lo_full, hi_full = diag.wilson_ci(60, 60)
    assert hi_full == pytest.approx(100.0, abs=1e-9)
    assert 93.0 < lo_full < 95.0

    with pytest.raises(ValueError):
        diag.wilson_ci(-1, 10)
    with pytest.raises(ValueError):
        diag.wilson_ci(11, 10)


def test_exact_mcnemar_pvalue_exact_binomial_cases() -> None:
    # Zero discordant pairs -> p = 1.0
    assert diag.exact_mcnemar_pvalue(0, 0) == 1.0
    # Symmetric discordant pairs -> p = 1.0
    assert diag.exact_mcnemar_pvalue(5, 5) == pytest.approx(1.0)
    assert diag.exact_mcnemar_pvalue(1, 1) == pytest.approx(1.0)
    # Asymmetric: b=0, c=10 -> 2 * C(10,0) / 2^10 = 2/1024
    assert diag.exact_mcnemar_pvalue(0, 10) == pytest.approx(2.0 / 1024.0)
    assert diag.significance_marker(diag.exact_mcnemar_pvalue(0, 10)) == "**"
    # Strong asymmetry: b=1, c=30 -> 2 * (1 + 31) / 2^31
    assert diag.exact_mcnemar_pvalue(1, 30) == pytest.approx(64.0 / (2**31))
    assert diag.significance_marker(diag.exact_mcnemar_pvalue(1, 30)) == "***"
    # Mild asymmetry: b=2, c=4 -> 2 * (1 + 6 + 15) / 64 = 44/64 = 0.6875
    assert diag.exact_mcnemar_pvalue(2, 4) == pytest.approx(44.0 / 64.0)
    assert diag.significance_marker(0.6875) == "ns"

    with pytest.raises(ValueError):
        diag.exact_mcnemar_pvalue(-1, 3)


def test_parse_diagnostic_relaxed_isolation_and_narrow_recovery() -> None:
    # Strict valid passes through unchanged
    strict_ok = diag.parse_diagnostic_relaxed("ANSWER: FAVOR", "en")
    assert strict_ok["is_valid"] is True
    assert strict_ok["pred_label"] == "FAVOR"
    assert strict_ok["recovery_rule"] == "strict"

    # Narrow English prefix & spelling drifts recovered
    for raw in ("ANSAYIN: FAVOR", "ANSAY: FAVOR", "ANSWER: FAVER", "ANSWER: FOR"):
        res = diag.parse_diagnostic_relaxed(raw, "en")
        assert res["is_valid"] is True
        assert res["pred_label"] == "FAVOR"
        assert res["recovery_rule"] == "en_prefix_or_spelling_drift"

    # Conflicting English label stays invalid
    conflict = diag.parse_diagnostic_relaxed("ANSWER: FOR AGAINST", "en")
    assert conflict["is_valid"] is False
    assert conflict["pred_label"] is None

    # Unrelated prose or non-covered word stays invalid
    assert diag.parse_diagnostic_relaxed("ANSWER: FAIR", "en")["is_valid"] is False
    assert diag.parse_diagnostic_relaxed("", "en")["is_valid"] is False

    # Turkish explicit stance phrasing and final arrow-trace line recovered
    tr_phrase = diag.parse_diagnostic_relaxed(
        "Selin kullanıcısının nihai tutumu: KARŞI", "tr"
    )
    assert tr_phrase["is_valid"] is True
    assert tr_phrase["pred_label"] == "KARŞI"

    tr_trace = diag.parse_diagnostic_relaxed("Deniz -> Mert -> (+1) -> Destek", "tr")
    assert tr_trace["is_valid"] is True
    assert tr_trace["pred_label"] == "DESTEK"

    # Turkish non-conclusive prose stays invalid
    tr_echo = diag.parse_diagnostic_relaxed(
        "Kerem: Kuzey Yurdu konusunda Deniz ile aynı görüşü paylaşıyorum.", "tr"
    )
    assert tr_echo["is_valid"] is False


def test_cot_trace_audit_mutual_exclusivity_and_categories() -> None:
    case = {
        "case_id": "c1",
        "hop_depth": 3,
        "chain": [
            {"user": "Mert", "target": "TOPIC", "rel": 1},
            {"user": "Selin", "target": "Mert", "rel": -1},
            {"user": "Zeynep", "target": "Selin", "rel": 1},
            {"user": "Burak", "target": "Zeynep", "rel": -1},
        ],
    }
    records = [
        # 1. format_or_typo_only_correct_label
        {
            "model_key": "qwen3_4b",
            "condition": "EN-Ordered",
            "case_id": "c1",
            "lang": "en",
            "hops": 3,
            "negation_count": 2,
            "ground_truth": "FAVOR",
            "pred_label": None,
            "is_valid": False,
            "is_correct": False,
            "raw_output": "Mert -> root -> (+1) -> FAVOR\nANSWER: FAVER",
        },
        # 2. incomplete_or_single_line_trace
        {
            "model_key": "trendyol_7b",
            "condition": "TR-Ordered",
            "case_id": "c1",
            "lang": "tr",
            "hops": 3,
            "negation_count": 2,
            "ground_truth": "DESTEK",
            "pred_label": None,
            "is_valid": False,
            "is_correct": False,
            "raw_output": "Burak -> Zeynep -> (-1) -> Karşı",
        },
        # 3. root_polarity_error (Mert is +1 in chain, trace marks Mert as AGAINST)
        {
            "model_key": "qwen25_7b",
            "condition": "EN-Ordered",
            "case_id": "c1",
            "lang": "en",
            "hops": 3,
            "negation_count": 2,
            "ground_truth": "FAVOR",
            "pred_label": "AGAINST",
            "is_valid": True,
            "is_correct": False,
            "raw_output": (
                "Mert -> TOPIC -> (-1) -> AGAINST\n"
                "Selin -> Mert -> (-1) -> FAVOR\n"
                "Zeynep -> Selin -> (+1) -> FAVOR\n"
                "Burak -> Zeynep -> (-1) -> AGAINST\n"
                "ANSWER: AGAINST"
            ),
        },
        # 4. intermediate_sign_propagation_error (Mert +1 correct, final wrong)
        {
            "model_key": "qwen25_7b",
            "condition": "TR-Ordered",
            "case_id": "c1",
            "lang": "tr",
            "hops": 3,
            "negation_count": 2,
            "ground_truth": "DESTEK",
            "pred_label": "KARŞI",
            "is_valid": True,
            "is_correct": False,
            "raw_output": (
                "Mert -> Kök -> (+1) -> DESTEK\n"
                "Selin -> Mert -> (-1) -> KARŞI\n"
                "Zeynep -> Selin -> (+1) -> KARŞI\n"
                "Burak -> Zeynep -> (-1) -> KARŞI\n"
                "CEVAP: KARŞI"
            ),
        },
        # 5. other_cot_error (4+ arrow lines, invalid, no label recovered, root ok)
        {
            "model_key": "trendyol_7b",
            "condition": "TR-Distractor",
            "case_id": "c1",
            "lang": "tr",
            "hops": 3,
            "negation_count": 2,
            "ground_truth": "DESTEK",
            "pred_label": None,
            "is_valid": False,
            "is_correct": False,
            "raw_output": (
                "Mert -> Kök -> (+1) -> olumlu\n"
                "Selin -> Mert -> (-1) -> olumsuz\n"
                "Zeynep -> Selin -> (+1) -> olumsuz\n"
                "Burak -> Zeynep -> (-1) -> belirsiz\n"
                "Sonuç belli değil."
            ),
        },
    ]

    assert diag.classify_cot_error(records[0], case) == "format_or_typo_only_correct_label"
    assert diag.classify_cot_error(records[1], case) == "incomplete_or_single_line_trace"
    assert diag.classify_cot_error(records[2], case) == "root_polarity_error"
    assert diag.classify_cot_error(records[3], case) == "intermediate_sign_propagation_error"
    assert diag.classify_cot_error(records[4], case) == "other_cot_error"

    audit_df, _ = diag.build_cot_trace_audit(records, [case])
    for _, row in audit_df.iterrows():
        bucket_sum = sum(int(row[cat]) for cat in diag.COT_AUDIT_CATEGORIES)
        assert bucket_sum == int(row["total_incorrect"])


def test_pipeline_with_cot_creates_diagnostics_and_fig6(
    synthetic_direct: dict[str, Path],
) -> None:
    cot_dir = synthetic_direct["tmp_path"] / "raw_cot_diag"
    cot_plan = _make_plan()
    cot_plan[("qwen3_4b", "EN-Ordered", "case_001")] = {
        "raw_output": "Ali -> TOPIC -> (+1) -> FAVER\nANSWER: FAVER",
        "output_tokens": 12,
        "max_new_tokens": 512,
    }
    _write_raw_dir(cot_dir, _raw_records(cot_plan, prompt_mode="cot"))

    scored_dir = synthetic_direct["tmp_path"] / "scored_diag"
    figures_dir = synthetic_direct["tmp_path"] / "figures_diag"
    result = ar.run_analysis(
        dataset_path=synthetic_direct["dataset"],
        raw_dir=synthetic_direct["raw_dir"],
        scored_dir=scored_dir,
        figures_dir=figures_dir,
        cot_dir=cot_dir,
    )

    for fname in (
        "wilson_ci_summary.csv",
        "statistical_tests.csv",
        "statistical_tests.md",
        "format_vs_reasoning_diagnostic.csv",
        "cot_trace_audit.csv",
        "cot_trace_audit.md",
    ):
        assert (scored_dir / fname).is_file(), f"missing {fname}"

    fig6 = figures_dir / "fig6_ci_and_significance.png"
    assert fig6.is_file() and fig6.stat().st_size > 10_000
    assert result["fig6_path"] == fig6

    # Check statistical_tests covers all 3 groups (6 + 6 + 9 = 21 rows)
    tests_df = result["statistical_tests"]
    assert len(tests_df) == 21
    assert set(tests_df["comparison_group"]) == {
        "direct_condition_shift",
        "cot_condition_shift",
        "direct_to_cot_shift",
    }

    # Check CoT audit bucket sums equal total_incorrect
    audit_df = result["cot_trace_audit"]
    assert audit_df is not None
    for _, row in audit_df.iterrows():
        assert sum(int(row[c]) for c in diag.COT_AUDIT_CATEGORIES) == int(
            row["total_incorrect"]
        )


# ---------------------------------------------------------------------------
# Step 3: Interactive Case Explorer data bundle & static HTML verification
# ---------------------------------------------------------------------------


def test_build_explorer_payload_and_js_bundle_parity(tmp_path: Path) -> None:
    dataset_path = ROOT / "data" / "test_60.json"
    raw_dir = ROOT / "results" / "raw"
    cot_dir = ROOT / "results" / "raw_cot"

    payload = be.build_explorer_payload(dataset_path, raw_dir, cot_dir=cot_dir)
    assert payload["meta"]["count"] == 60
    assert payload["meta"]["seed"] == 2026
    assert payload["meta"]["has_cot"] is True
    assert len(payload["cases"]) == 60

    # Verify strict scoring parity with src/scorer.py on every case x model x condition
    for case in payload["cases"]:
        gt_map = {
            "EN-Ordered": case["ground_truth_en"],
            "TR-Ordered": case["ground_truth_tr"],
            "TR-Distractor": case["ground_truth_tr"],
        }
        for mode in ("direct", "cot"):
            for model_key in MODELS:
                for condition in CONDITIONS:
                    pred = case["predictions"][mode][model_key][condition]
                    lang = "en" if condition == "EN-Ordered" else "tr"
                    expected = strict_scorer.parse_prediction(pred["raw_output"], lang)
                    assert pred["is_valid"] == expected["is_valid"]
                    assert pred["pred_label"] == expected["pred_label"]
                    assert pred["is_correct"] == (
                        expected["is_valid"] and expected["pred_label"] == gt_map[condition]
                    )

    # Verify JS output is parseable JSON after stripping header & window.EXPLORER_DATA = ...;
    out_js = be.write_explorer_js(payload, tmp_path / "explorer_data.js")
    text = out_js.read_text(encoding="utf-8")
    prefix = "window.EXPLORER_DATA = "
    idx = text.index(prefix)
    json_body = text[idx + len(prefix) :].strip()
    assert json_body.endswith(";")
    parsed = json.loads(json_body[:-1])
    assert parsed["meta"]["count"] == 60
    assert len(parsed["cases"]) == 60


def test_explorer_html_exists_and_references_data_bundle() -> None:
    html_path = ROOT / "docs" / "index.html"
    js_path = ROOT / "docs" / "explorer_data.js"
    assert html_path.is_file()
    assert js_path.is_file()
    html = html_path.read_text(encoding="utf-8")
    assert '<script src="explorer_data.js"></script>' in html
    assert "window.EXPLORER_DATA" in html


# ---------------------------------------------------------------------------
# Step 4: Optional 4th model (cosmos_gemma_9b) end-to-end support
# ---------------------------------------------------------------------------


def test_run_analysis_with_four_models_including_cosmos_gemma_9b(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset.json"
    _write_dataset(dataset)
    raw_dir = tmp_path / "raw_four"
    plan = _make_plan(ALL_MODELS)
    _write_raw_dir(
        raw_dir,
        _raw_records(plan, models=ALL_MODELS),
        models=ALL_MODELS,
    )
    cot_dir = tmp_path / "raw_cot_four"
    _write_cot_dir(cot_dir, models=ALL_MODELS)

    assert ar.resolve_expected_models(raw_dir) == ALL_MODELS
    assert ar.resolve_expected_models(cot_dir) == ALL_MODELS
    assert ar.resolve_expected_models(tmp_path / "no_such_dir") == MODELS

    scored_dir = tmp_path / "scored_four"
    figures_dir = tmp_path / "figures_four"
    result = ar.run_analysis(
        dataset_path=dataset,
        raw_dir=raw_dir,
        scored_dir=scored_dir,
        figures_dir=figures_dir,
        cot_dir=cot_dir,
    )

    assert result["expected_models"] == ALL_MODELS
    scored = result["scored_records"]
    assert len(scored) == len(ALL_MODELS) * len(CASES) * len(CONDITIONS) == 48
    assert set(scored["model_key"]) == set(ALL_MODELS)
    assert ar.MODEL_IDS["cosmos_gemma_9b"] == "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1"
    assert ar.MODEL_DISPLAY_NAMES["cosmos_gemma_9b"] == "Cosmos-Gemma-9B"
    assert len(set(ar.MODEL_COLORS.values())) == len(ar.MODEL_COLORS)
    assert "cosmos_gemma_9b" in ar.MODEL_COLORS

    summary = result["summary"]
    assert len(summary) == len(ALL_MODELS) * len(CONDITIONS) == 12
    assert set(summary["model_key"]) == set(ALL_MODELS)
    cosmos_tr = _summary_row(summary, "cosmos_gemma_9b", "TR-Ordered")
    assert cosmos_tr["total"] == len(CASES)
    assert cosmos_tr["correct"] == len(CASES)
    assert cosmos_tr["accuracy_pct"] == pytest.approx(100.0)
    assert cosmos_tr["mean_latency_sec"] == pytest.approx(1.1)

    assert len(result["breakdown"]) == len(ALL_MODELS) * len(CONDITIONS) * 7
    assert len(result["flip_summary"]) == len(ALL_MODELS) * len(ar.PAIR_SPECS)
    assert len(result["error_counts"]) == len(ALL_MODELS) * len(CONDITIONS)
    assert len(result["cot_comparison"]) == len(ALL_MODELS) * len(CONDITIONS)
    assert set(result["cot_comparison"]["model_key"]) == set(ALL_MODELS)
    assert len(result["wilson_ci"]) == 2 * len(ALL_MODELS) * len(CONDITIONS)
    assert len(result["statistical_tests"]) == len(ALL_MODELS) * 7 == 28
    assert set(result["statistical_tests"]["model_key"]) == set(ALL_MODELS)
    assert len(result["format_diagnostic"]) == 2 * len(ALL_MODELS) * len(CONDITIONS)
    assert len(result["cot_trace_audit"]) == len(ALL_MODELS) * len(CONDITIONS)

    for filename in (
        "scored_records.csv",
        "summary_metrics.csv",
        "summary_metrics.md",
        "breakdown_hops_negations.csv",
        "flip_summary.csv",
        "case_flips.csv",
        "error_analysis_candidates.md",
        "cot_comparison.csv",
        "cot_trace_audit.csv",
        "cot_trace_audit.md",
        "wilson_ci_summary.csv",
        "statistical_tests.csv",
        "statistical_tests.md",
        "format_vs_reasoning_diagnostic.csv",
    ):
        path = scored_dir / filename
        assert path.is_file(), f"missing {filename}"
        assert path.stat().st_size > 0

    for index in range(1, 7):
        path = result[f"fig{index}_path"]
        assert path is not None
        assert path.is_file(), f"missing fig{index}"
        assert path.stat().st_size > 5000
        assert _png_dpi(path) == 300


def _write_explorer_logs(
    directory: Path,
    dataset_cases: list[dict[str, Any]],
    models: tuple[str, ...],
    *,
    prompt_mode: str,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    max_tokens = 64 if prompt_mode == "direct" else 512
    for model in models:
        records: list[dict[str, Any]] = []
        for case in dataset_cases:
            for condition in CONDITIONS:
                is_en = condition == "EN-Ordered"
                ground_truth = case["ground_truth_en"] if is_en else case["ground_truth_tr"]
                prefix = "ANSWER" if is_en else "CEVAP"
                records.append(
                    {
                        "case_id": case["case_id"],
                        "model_key": model,
                        "model_id": ar.MODEL_IDS[model],
                        "condition": condition,
                        "prompt_mode": prompt_mode,
                        "lang": "en" if is_en else "tr",
                        "hops": case["hop_depth"],
                        "negation_count": case["negation_count"],
                        "ground_truth": ground_truth,
                        "raw_output": f"{prefix}: {ground_truth}",
                        "output_tokens": 2,
                        "max_new_tokens": max_tokens,
                    }
                )
        _write_jsonl(directory / f"{model}.jsonl", records)


def test_build_explorer_payload_with_four_models_and_cosmos_metadata(
    tmp_path: Path,
) -> None:
    dataset_path = ROOT / "data" / "test_60.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_cases = dataset["cases"]

    raw_dir = tmp_path / "raw_explorer_four"
    cot_dir = tmp_path / "raw_cot_explorer_four"
    _write_explorer_logs(
        raw_dir, dataset_cases, ALL_MODELS, prompt_mode="direct"
    )
    _write_explorer_logs(cot_dir, dataset_cases, ALL_MODELS, prompt_mode="cot")

    payload = be.build_explorer_payload(dataset_path, raw_dir, cot_dir=cot_dir)
    meta = payload["meta"]
    assert [model["key"] for model in meta["models"]] == list(ALL_MODELS)
    cosmos_meta = meta["models"][-1]
    assert cosmos_meta["label"] == "Cosmos-Gemma-9B"
    assert cosmos_meta["model_id"] == "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1"
    assert cosmos_meta["architecture"]
    assert meta["count"] == 60
    assert meta["has_cot"] is True
    assert set(meta["summary"]["direct"]) == set(ALL_MODELS)
    assert set(meta["summary"]["cot"]) == set(ALL_MODELS)
    cosmos_summary = meta["summary"]["direct"]["cosmos_gemma_9b"]["TR-Ordered"]
    assert cosmos_summary["correct"] == 60
    assert cosmos_summary["total"] == 60
    assert cosmos_summary["accuracy_pct"] == pytest.approx(100.0)
    assert cosmos_summary["invalid"] == 0

    first_case = payload["cases"][0]
    for mode in ("direct", "cot"):
        for condition in CONDITIONS:
            pred = first_case["predictions"][mode]["cosmos_gemma_9b"][condition]
            assert pred["is_valid"] is True
            assert pred["is_correct"] is True

    out_js = be.write_explorer_js(payload, tmp_path / "explorer_data.js")
    text = out_js.read_text(encoding="utf-8")
    prefix = "window.EXPLORER_DATA = "
    json_body = text[text.index(prefix) + len(prefix) :].strip()
    parsed = json.loads(json_body[:-1])
    assert [model["key"] for model in parsed["meta"]["models"]] == list(ALL_MODELS)
    assert parsed["meta"]["models"][-1]["architecture"]

    # When cosmos_gemma_9b.jsonl is absent, the bundle stays at 3 models.
    raw_three = tmp_path / "raw_explorer_three"
    cot_three = tmp_path / "raw_cot_explorer_three"
    _write_explorer_logs(raw_three, dataset_cases, MODELS, prompt_mode="direct")
    _write_explorer_logs(cot_three, dataset_cases, MODELS, prompt_mode="cot")
    payload_three = be.build_explorer_payload(
        dataset_path, raw_three, cot_dir=cot_three
    )
    assert [model["key"] for model in payload_three["meta"]["models"]] == list(MODELS)
