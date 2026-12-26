"""Reproducible scoring, flip analysis, error bucketing, and plotting pipeline.

The pipeline reads raw unedited JSONL outputs produced by ``src/run_eval.py``,
joins every ``(model_key, case_id, condition)`` against the locked dataset,
scores each output strictly with ``src/scorer.py``, and writes CSV/Markdown
tables plus publication-quality PNG figures.

Invalid, missing, or conflicting outputs stay in the denominator and count as
incorrect. Raw outputs are never modified or repaired.

Typical usage::

    python src/analyze_results.py \\
        --dataset data/test_60.json \\
        --raw-dir results/raw \\
        --scored-dir results/scored \\
        --figures-dir results/figures

Pass ``--cot-dir results/raw_cot`` to add the optional Direct vs. CoT
comparison CSV and figure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:  # Package import (e.g. ``from src import analyze_results``)
    from . import diagnostics, scorer
except ImportError:  # Direct CLI execution: ``python src/analyze_results.py``
    import diagnostics  # type: ignore[no-redef]
    import scorer  # type: ignore[no-redef]

BASELINE_MODELS: tuple[str, ...] = ("qwen25_7b", "trendyol_7b", "qwen3_4b")
OPTIONAL_MODELS: tuple[str, ...] = ("cosmos_gemma_9b",)
CANONICAL_MODELS: tuple[str, ...] = (*BASELINE_MODELS, *OPTIONAL_MODELS)
# Canonical order includes the optional 4th model; pipeline defaults detect
# which optional models have raw JSONL files present.
EXPECTED_MODELS: tuple[str, ...] = CANONICAL_MODELS
CONDITIONS: tuple[str, ...] = ("EN-Ordered", "TR-Ordered", "TR-Distractor")
CONDITION_LANG: dict[str, str] = {
    "EN-Ordered": "en",
    "TR-Ordered": "tr",
    "TR-Distractor": "tr",
}
MODEL_IDS: dict[str, str] = {
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "trendyol_7b": "Trendyol/Trendyol-LLM-7B-chat-v4.1.0",
    "qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
    "cosmos_gemma_9b": "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1",
}
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "qwen25_7b": "Qwen2.5-7B-Instruct",
    "trendyol_7b": "Trendyol-LLM-7B-v4.1",
    "qwen3_4b": "Qwen3-4B-Instruct-2507",
    "cosmos_gemma_9b": "Cosmos-Gemma-9B",
}
MODEL_LABELS = MODEL_DISPLAY_NAMES


def resolve_expected_models(*directories: Path | str | None) -> tuple[str, ...]:
    """Return the baseline 3 models plus any optional model JSONL present.

    The original three models are always expected (partial runs still report
    missing pairs in the denominator), while the optional ``cosmos_gemma_9b``
    model is included automatically as soon as its JSONL file appears.
    """
    models = list(BASELINE_MODELS)
    for optional_model in OPTIONAL_MODELS:
        filename = f"{optional_model}.jsonl"
        if any(
            directory is not None and (Path(directory) / filename).is_file()
            for directory in directories
        ):
            models.append(optional_model)
    return tuple(models)


detect_present_models = resolve_expected_models


def _ordered_models(
    records: Sequence[dict[str, Any]],
    expected_models: Sequence[str] | None = None,
) -> list[str]:
    if expected_models is not None:
        return list(expected_models)
    present = {
        record.get("model_key")
        for record in records
        if isinstance(record.get("model_key"), str)
    }
    ordered = [model for model in CANONICAL_MODELS if model in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered
EXPECTED_LABELS: dict[str, tuple[str, str]] = {
    "en": ("FAVOR", "AGAINST"),
    "tr": ("DESTEK", "KARŞI"),
}
POSITIVE_LABELS = frozenset({"FAVOR", "DESTEK"})
NEGATIVE_LABELS = frozenset({"AGAINST", "KARŞI"})

PAIR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("EN-Ordered->TR-Ordered", "EN-Ordered", "TR-Ordered"),
    ("TR-Ordered->TR-Distractor", "TR-Ordered", "TR-Distractor"),
)

ERROR_CATEGORIES: tuple[str, ...] = (
    "truncated_no_label",
    "wrong_language_label",
    "conflicting_labels",
    "format_violation_other",
    "valid_wrong_high_negation",
    "valid_wrong_low_negation",
)

SCORED_COLUMNS: tuple[str, ...] = (
    "model_key",
    "model_id",
    "case_id",
    "condition",
    "prompt_mode",
    "quantization",
    "lang",
    "hops",
    "negation_count",
    "ground_truth",
    "raw_output",
    "input_tokens",
    "output_tokens",
    "max_new_tokens",
    "latency_sec",
    "timestamp_utc",
    "pred_label",
    "is_valid",
    "is_correct",
    "error_reason",
    "is_missing",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "model_key",
    "condition",
    "total",
    "valid",
    "invalid",
    "correct",
    "accuracy_pct",
    "majority_baseline_pct",
    "valid_only_accuracy_pct",
    "pred_positive_count",
    "pred_negative_count",
    "mean_output_tokens",
    "truncated_count",
    "mean_latency_sec",
)

BREAKDOWN_COLUMNS: tuple[str, ...] = (
    "model_key",
    "condition",
    "breakdown_type",
    "value",
    "total",
    "valid",
    "invalid",
    "correct",
    "accuracy_pct",
    "valid_only_accuracy_pct",
)

FLIP_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model_key",
    "pair_id",
    "from_condition",
    "to_condition",
    "total",
    "C->C",
    "C->I",
    "I->C",
    "I->I",
    "net_flip",
)

CASE_FLIP_COLUMNS: tuple[str, ...] = (
    "model_key",
    "pair_id",
    "case_id",
    "direction",
    "from_condition",
    "from_pred_label",
    "from_is_valid",
    "from_is_correct",
    "from_error_reason",
    "from_raw_output",
    "to_condition",
    "to_pred_label",
    "to_is_valid",
    "to_is_correct",
    "to_error_reason",
    "to_raw_output",
    "from_ground_truth",
    "to_ground_truth",
    "hops",
    "negation_count",
)

COT_COMPARISON_COLUMNS: tuple[str, ...] = (
    "model_key",
    "condition",
    "total",
    "direct_accuracy_pct",
    "cot_accuracy_pct",
    "delta_acc_pp",
    "direct_invalid",
    "cot_invalid",
    "delta_invalid",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _warn(message: str, warnings_list: list[str] | None = None) -> None:
    print(f"WARNING: {message}", file=sys.stderr)
    if warnings_list is not None:
        warnings_list.append(message)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _number_or_none(value: Any) -> float | None:
    if _is_number(value):
        return float(value)
    return None


def _pct(numerator: int | float, denominator: int | float) -> float:
    if not denominator:
        return 0.0
    return round(100.0 * float(numerator) / float(denominator), 4)


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(float(sum(values)) / len(values), 4)


def is_truncated(record: dict[str, Any]) -> bool:
    """Return True when ``output_tokens >= max_new_tokens`` for a record."""
    output_tokens = _number_or_none(record.get("output_tokens"))
    max_new_tokens = _number_or_none(record.get("max_new_tokens"))
    return (
        output_tokens is not None
        and max_new_tokens is not None
        and output_tokens >= max_new_tokens
    )


def _ground_truth_for(condition: str, case: dict[str, Any]) -> str:
    if condition == "EN-Ordered":
        return case["ground_truth_en"]
    if condition in ("TR-Ordered", "TR-Distractor"):
        return case["ground_truth_tr"]
    raise ValueError(f"unsupported condition: {condition!r}")


# ---------------------------------------------------------------------------
# Dataset loading, raw JSONL integrity checks, and strict scoring
# ---------------------------------------------------------------------------


def load_dataset_cases(dataset_path: Path | str) -> list[dict[str, Any]]:
    """Load and validate the canonical locked cases from a dataset JSON file."""
    path = Path(dataset_path)
    if not path.is_file():
        raise ValueError(f"dataset file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read dataset JSON {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("dataset JSON root must be an object")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset JSON must contain a non-empty 'cases' list")

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{index}] must be an object")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"cases[{index}].case_id must be a non-empty string")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case_id in dataset: {case_id!r}")
        seen_ids.add(case_id)

        hop_depth = case.get("hop_depth")
        if isinstance(hop_depth, bool) or not isinstance(hop_depth, int):
            raise ValueError(f"cases[{index}].hop_depth must be an integer")
        if hop_depth < 1:
            raise ValueError(f"cases[{index}].hop_depth must be >= 1")
        negation_count = case.get("negation_count")
        if isinstance(negation_count, bool) or not isinstance(negation_count, int):
            raise ValueError(f"cases[{index}].negation_count must be an integer")
        if not 0 <= negation_count <= hop_depth:
            raise ValueError(
                f"cases[{index}].negation_count must be between 0 and hop_depth"
            )
        if case.get("ground_truth_en") not in EXPECTED_LABELS["en"]:
            raise ValueError(
                f"cases[{index}].ground_truth_en must be FAVOR or AGAINST"
            )
        if case.get("ground_truth_tr") not in EXPECTED_LABELS["tr"]:
            raise ValueError(
                f"cases[{index}].ground_truth_tr must be DESTEK or KARŞI"
            )
        validated.append(dict(case))
    return validated


def read_jsonl_records(
    path: Path | str, warnings_list: list[str] | None = None
) -> list[dict[str, Any]]:
    """Read valid JSON-object lines, warning and skipping malformed lines."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                _warn(
                    f"ignoring malformed JSONL line {line_number} in {path}",
                    warnings_list,
                )
                continue
            if not isinstance(record, dict):
                _warn(
                    f"ignoring non-object JSONL line {line_number} in {path}",
                    warnings_list,
                )
                continue
            records.append(record)
    return records


def load_and_score_records(
    dataset_cases: Sequence[dict[str, Any]],
    raw_dir: Path | str,
    expected_models: Sequence[str] | None = None,
    warnings_list: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Join raw JSONL outputs to the dataset, check integrity, and score strictly.

    * Duplicate ``(model_key, case_id, condition)`` keys raise ``ValueError``.
    * Unknown model/condition/case IDs raise ``ValueError``.
    * Missing expected pairs are synthesized as INVALID/incorrect rows
      (empty raw output) so they remain in every denominator.
    * By default, expects the three baseline models plus any optional model
      (``cosmos_gemma_9b``) whose JSONL file is present in ``raw_dir``.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise ValueError(f"raw directory not found: {raw_dir}")
    if expected_models is None:
        expected_models = resolve_expected_models(raw_dir)

    cases_by_id = {case["case_id"]: case for case in dataset_cases}
    expected_files = {f"{model_key}.jsonl" for model_key in expected_models}
    for path in sorted(raw_dir.glob("*.jsonl")):
        if path.name not in expected_files:
            _warn(
                f"ignoring unexpected JSONL file not matching expected model keys: "
                f"{path.name}",
                warnings_list,
            )

    loaded: dict[tuple[str, str, str], dict[str, Any]] = {}
    for model_key in expected_models:
        jsonl_path = raw_dir / f"{model_key}.jsonl"
        if not jsonl_path.is_file():
            _warn(
                f"missing raw JSONL file for model {model_key!r}: {jsonl_path}",
                warnings_list,
            )
            continue
        records = read_jsonl_records(jsonl_path, warnings_list)
        for line_index, record in enumerate(records, start=1):
            record_model = record.get("model_key")
            if record_model != model_key:
                raise ValueError(
                    f"{jsonl_path}: record {line_index} has model_key "
                    f"{record_model!r}, expected {model_key!r}"
                )
            case_id = record.get("case_id")
            condition = record.get("condition")
            if not isinstance(case_id, str) or case_id not in cases_by_id:
                raise ValueError(
                    f"{jsonl_path}: record {line_index} references unknown "
                    f"case_id {case_id!r}"
                )
            if condition not in CONDITIONS:
                raise ValueError(
                    f"{jsonl_path}: record {line_index} has unsupported "
                    f"condition {condition!r}"
                )
            key = (model_key, case_id, str(condition))
            if key in loaded:
                raise ValueError(
                    f"duplicate raw record key (model_key={model_key!r}, "
                    f"case_id={case_id!r}, condition={condition!r}) "
                    f"in {jsonl_path}"
                )
            loaded[key] = record

    scored: list[dict[str, Any]] = []
    missing_by_group: dict[tuple[str, str], list[str]] = defaultdict(list)
    for model_key in expected_models:
        for case in dataset_cases:
            case_id = case["case_id"]
            for condition in CONDITIONS:
                key = (model_key, case_id, condition)
                raw = loaded.get(key)
                lang = CONDITION_LANG[condition]
                ground_truth = _ground_truth_for(condition, case)
                if raw is None:
                    missing_by_group[(model_key, condition)].append(case_id)
                    raw_output: Any = ""
                    result = scorer.parse_prediction(raw_output, lang)
                    scored.append(
                        {
                            "model_key": model_key,
                            "model_id": MODEL_IDS.get(model_key),
                            "case_id": case_id,
                            "condition": condition,
                            "prompt_mode": None,
                            "quantization": None,
                            "lang": lang,
                            "hops": case["hop_depth"],
                            "negation_count": case["negation_count"],
                            "ground_truth": ground_truth,
                            "raw_output": raw_output,
                            "input_tokens": None,
                            "output_tokens": None,
                            "max_new_tokens": None,
                            "latency_sec": None,
                            "timestamp_utc": None,
                            "pred_label": result["pred_label"],
                            "is_valid": bool(result["is_valid"]),
                            "is_correct": False,
                            "error_reason": result["error_reason"],
                            "is_missing": True,
                        }
                    )
                    continue

                raw_output = raw.get("raw_output")
                result = scorer.parse_prediction(raw_output, lang)
                is_correct = bool(
                    result["is_valid"] and result["pred_label"] == ground_truth
                )
                scored.append(
                    {
                        "model_key": model_key,
                        "model_id": raw.get("model_id") or MODEL_IDS.get(model_key),
                        "case_id": case_id,
                        "condition": condition,
                        "prompt_mode": raw.get("prompt_mode"),
                        "quantization": raw.get("quantization"),
                        "lang": lang,
                        "hops": case["hop_depth"],
                        "negation_count": case["negation_count"],
                        "ground_truth": ground_truth,
                        "raw_output": raw_output,
                        "input_tokens": raw.get("input_tokens"),
                        "output_tokens": raw.get("output_tokens"),
                        "max_new_tokens": raw.get("max_new_tokens"),
                        "latency_sec": raw.get("latency_sec"),
                        "timestamp_utc": raw.get("timestamp_utc"),
                        "pred_label": result["pred_label"],
                        "is_valid": bool(result["is_valid"]),
                        "is_correct": is_correct,
                        "error_reason": result["error_reason"],
                        "is_missing": False,
                    }
                )

    total_cases = len(dataset_cases)
    for (model_key, condition), case_ids in sorted(missing_by_group.items()):
        preview = ", ".join(case_ids[:5])
        suffix = ", ..." if len(case_ids) > 5 else ""
        _warn(
            f"{model_key} {condition}: missing {len(case_ids)}/{total_cases} "
            f"expected (case_id, condition) pair(s), counted as INVALID/incorrect "
            f"(case_ids: {preview}{suffix})",
            warnings_list,
        )
    return scored


# ---------------------------------------------------------------------------
# CSV, summary, and breakdown tables
# ---------------------------------------------------------------------------


def _write_csv(
    dataframe: pd.DataFrame, path: Path, columns: Sequence[str] | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dataframe.copy()
    if columns is not None:
        for column in columns:
            if column not in out.columns:
                out[column] = pd.Series(dtype="object")
        out = out.loc[:, list(columns)]
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def build_scored_dataframe(scored_records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(scored_records), columns=list(SCORED_COLUMNS))


def _majority_baseline_pct(
    dataset_cases: Sequence[dict[str, Any]], condition: str
) -> float:
    labels = [_ground_truth_for(condition, case) for case in dataset_cases]
    if not labels:
        return 0.0
    counts = Counter(labels)
    return _pct(max(counts.values()), len(labels))


def _summarize_bucket(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid = sum(1 for row in records if row.get("is_valid"))
    invalid = total - valid
    correct = sum(
        1 for row in records if row.get("is_valid") and row.get("is_correct")
    )
    pred_positive = sum(
        1 for row in records if row.get("pred_label") in POSITIVE_LABELS
    )
    pred_negative = sum(
        1 for row in records if row.get("pred_label") in NEGATIVE_LABELS
    )
    output_tokens = [
        value
        for row in records
        if (value := _number_or_none(row.get("output_tokens"))) is not None
    ]
    latencies = [
        value
        for row in records
        if (value := _number_or_none(row.get("latency_sec"))) is not None
    ]
    return {
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "correct": correct,
        "accuracy_pct": _pct(correct, total),
        "valid_only_accuracy_pct": _pct(correct, valid),
        "pred_positive_count": pred_positive,
        "pred_negative_count": pred_negative,
        "mean_output_tokens": _mean_or_none(output_tokens),
        "truncated_count": sum(1 for row in records if is_truncated(row)),
        "mean_latency_sec": _mean_or_none(latencies),
    }


def build_summary_dataframe(
    scored_records: Sequence[dict[str, Any]],
    dataset_cases: Sequence[dict[str, Any]],
    expected_models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build the model x condition main summary table."""
    models = _ordered_models(scored_records, expected_models)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in scored_records:
        grouped[(record["model_key"], record["condition"])].append(record)

    rows: list[dict[str, Any]] = []
    for model_key in models:
        for condition in CONDITIONS:
            bucket = grouped.get((model_key, condition), [])
            metrics = _summarize_bucket(bucket)
            metrics["majority_baseline_pct"] = _majority_baseline_pct(
                dataset_cases, condition
            )
            rows.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    **metrics,
                }
            )
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def build_breakdown_dataframe(
    scored_records: Sequence[dict[str, Any]],
    expected_models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Accuracy and invalid counts grouped by hops and negations per condition."""
    models = _ordered_models(scored_records, expected_models)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in scored_records:
        grouped[(record["model_key"], record["condition"])].append(record)

    hop_values = sorted(
        {record["hops"] for record in scored_records if _is_number(record.get("hops"))}
    )
    negation_values = sorted(
        {
            record["negation_count"]
            for record in scored_records
            if _is_number(record.get("negation_count"))
        }
    )
    breakdown_specs = (
        ("hops", "hops", hop_values),
        ("negation_count", "negation_count", negation_values),
    )
    rows: list[dict[str, Any]] = []
    for model_key in models:
        for condition in CONDITIONS:
            bucket = grouped.get((model_key, condition), [])
            for breakdown_type, field, values in breakdown_specs:
                for value in values:
                    subset = [row for row in bucket if row.get(field) == value]
                    metrics = _summarize_bucket(subset)
                    rows.append(
                        {
                            "model_key": model_key,
                            "condition": condition,
                            "breakdown_type": breakdown_type,
                            "value": value,
                            "total": metrics["total"],
                            "valid": metrics["valid"],
                            "invalid": metrics["invalid"],
                            "correct": metrics["correct"],
                            "accuracy_pct": metrics["accuracy_pct"],
                            "valid_only_accuracy_pct": metrics[
                                "valid_only_accuracy_pct"
                            ],
                        }
                    )
    return pd.DataFrame(rows, columns=list(BREAKDOWN_COLUMNS))


def build_label_balance_dataframe(
    dataset_cases: Sequence[dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        labels = [_ground_truth_for(condition, case) for case in dataset_cases]
        counts = Counter(labels)
        for label in EXPECTED_LABELS[CONDITION_LANG[condition]]:
            count = counts.get(label, 0)
            rows.append(
                {
                    "condition": condition,
                    "label": label,
                    "count": count,
                    "pct": _pct(count, len(labels)),
                }
            )
    return pd.DataFrame(rows, columns=["condition", "label", "count", "pct"])


# ---------------------------------------------------------------------------
# Case-level condition flip analysis
# ---------------------------------------------------------------------------


def build_flip_summary_dataframe(
    scored_records: Sequence[dict[str, Any]],
    expected_models: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Count paired case-level transitions for the two adjacent condition pairs."""
    models = _ordered_models(scored_records, expected_models)
    by_key = {
        (row["model_key"], row["condition"], row["case_id"]): row
        for row in scored_records
    }
    if case_ids is None:
        case_ids = sorted({row["case_id"] for row in scored_records})

    rows: list[dict[str, Any]] = []
    for model_key in models:
        for pair_id, from_condition, to_condition in PAIR_SPECS:
            counts: Counter[str] = Counter()
            for case_id in case_ids:
                source = by_key.get((model_key, from_condition, case_id))
                target = by_key.get((model_key, to_condition, case_id))
                source_correct = bool(source and source.get("is_correct"))
                target_correct = bool(target and target.get("is_correct"))
                transition = (
                    ("C" if source_correct else "I")
                    + "->"
                    + ("C" if target_correct else "I")
                )
                counts[transition] += 1
            rows.append(
                {
                    "model_key": model_key,
                    "pair_id": pair_id,
                    "from_condition": from_condition,
                    "to_condition": to_condition,
                    "total": len(case_ids),
                    "C->C": counts.get("C->C", 0),
                    "C->I": counts.get("C->I", 0),
                    "I->C": counts.get("I->C", 0),
                    "I->I": counts.get("I->I", 0),
                    "net_flip": counts.get("I->C", 0) - counts.get("C->I", 0),
                }
            )
    return pd.DataFrame(rows, columns=list(FLIP_SUMMARY_COLUMNS))


def build_case_flips_dataframe(
    scored_records: Sequence[dict[str, Any]],
    expected_models: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """List every case whose correctness changes between paired conditions."""
    models = _ordered_models(scored_records, expected_models)
    by_key = {
        (row["model_key"], row["condition"], row["case_id"]): row
        for row in scored_records
    }
    if case_ids is None:
        case_ids = sorted({row["case_id"] for row in scored_records})

    rows: list[dict[str, Any]] = []
    for model_key in models:
        for pair_id, from_condition, to_condition in PAIR_SPECS:
            for case_id in case_ids:
                source = by_key.get((model_key, from_condition, case_id))
                target = by_key.get((model_key, to_condition, case_id))
                if source is None or target is None:
                    continue
                source_correct = bool(source.get("is_correct"))
                target_correct = bool(target.get("is_correct"))
                if source_correct == target_correct:
                    continue
                rows.append(
                    {
                        "model_key": model_key,
                        "pair_id": pair_id,
                        "case_id": case_id,
                        "direction": "C->I" if source_correct else "I->C",
                        "from_condition": from_condition,
                        "from_pred_label": source.get("pred_label"),
                        "from_is_valid": bool(source.get("is_valid")),
                        "from_is_correct": source_correct,
                        "from_error_reason": source.get("error_reason"),
                        "from_raw_output": source.get("raw_output"),
                        "to_condition": to_condition,
                        "to_pred_label": target.get("pred_label"),
                        "to_is_valid": bool(target.get("is_valid")),
                        "to_is_correct": target_correct,
                        "to_error_reason": target.get("error_reason"),
                        "to_raw_output": target.get("raw_output"),
                        "from_ground_truth": source.get("ground_truth"),
                        "to_ground_truth": target.get("ground_truth"),
                        "hops": source.get("hops"),
                        "negation_count": source.get("negation_count"),
                    }
                )
    return pd.DataFrame(rows, columns=list(CASE_FLIP_COLUMNS))


# ---------------------------------------------------------------------------
# Categorized error analysis
# ---------------------------------------------------------------------------


def assign_error_category(record: dict[str, Any]) -> str | None:
    """Assign exactly one primary error category to an incorrect record.

    Correct records return ``None``. The ordering implements the mutually
    exclusive rubric: truncation, wrong-language label, conflicting labels,
    remaining invalid formats, then valid wrong labels split by negation count.
    """
    if record.get("is_correct"):
        return None
    if not record.get("is_valid"):
        if is_truncated(record):
            return "truncated_no_label"
        reason = record.get("error_reason")
        if reason == "wrong_language_label":
            return "wrong_language_label"
        if reason == "conflicting_labels":
            return "conflicting_labels"
        return "format_violation_other"
    negation_count = _number_or_none(record.get("negation_count"))
    if negation_count is not None and negation_count >= 2:
        return "valid_wrong_high_negation"
    return "valid_wrong_low_negation"


def build_error_category_dataframe(
    scored_records: Sequence[dict[str, Any]],
    expected_models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Count primary error categories per model x condition (all six columns)."""
    models = _ordered_models(scored_records, expected_models)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in scored_records:
        if not record.get("is_correct"):
            grouped[(record["model_key"], record["condition"])].append(record)

    columns = ["model_key", "condition", *ERROR_CATEGORIES, "total_incorrect"]
    rows: list[dict[str, Any]] = []
    for model_key in models:
        for condition in CONDITIONS:
            bucket = grouped.get((model_key, condition), [])
            counts: Counter[str] = Counter()
            for record in bucket:
                category = assign_error_category(record)
                if category is None:
                    raise ValueError(
                        "incorrect record was assigned no error category: "
                        f"{model_key} {condition} {record.get('case_id')}"
                    )
                counts[category] += 1
            if sum(counts.values()) != len(bucket):
                raise ValueError("error categories are not mutually exclusive")
            rows.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    **{category: counts.get(category, 0) for category in ERROR_CATEGORIES},
                    "total_incorrect": len(bucket),
                }
            )
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Markdown rendering helpers
# ---------------------------------------------------------------------------


def _md_escape(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(_md_escape(header) for header in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(_md_escape(cell) for cell in row) + " |"
        )
    return lines


def _fmt_int(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return "—"
    return str(int(value))


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return "—"
    return f"{float(value):.1f}%"


def _fmt_float(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def write_summary_markdown(
    summary_df: pd.DataFrame,
    dataset_cases: Sequence[dict[str, Any]],
    path: Path,
) -> Path:
    """Write summary_metrics.md with primary/secondary labels and label balance."""
    headers = list(SUMMARY_COLUMNS)
    rows: list[list[Any]] = []
    for _, row in summary_df.iterrows():
        rows.append(
            [
                row["model_key"],
                row["condition"],
                _fmt_int(row["total"]),
                _fmt_int(row["valid"]),
                _fmt_int(row["invalid"]),
                _fmt_int(row["correct"]),
                _fmt_pct(row["accuracy_pct"]),
                _fmt_pct(row["majority_baseline_pct"]),
                _fmt_pct(row["valid_only_accuracy_pct"]),
                _fmt_int(row["pred_positive_count"]),
                _fmt_int(row["pred_negative_count"]),
                _fmt_float(row["mean_output_tokens"], 1),
                _fmt_int(row["truncated_count"]),
                _fmt_float(row["mean_latency_sec"], 3),
            ]
        )

    lines = [
        "# SEC 401.2 Main Summary Metrics",
        "",
        "**Primary score:** `accuracy_pct = 100 * correct / total`. Invalid, "
        "missing, truncated, wrong-language, and conflicting outputs stay in "
        "the denominator and count as incorrect.",
        "",
        "`valid_only_accuracy_pct` is a **secondary diagnostic** (correct / valid) "
        "and is **not** the primary score. `majority_baseline_pct` is computed "
        "from the dataset's true label counts per condition.",
        "",
        "## Per-model x condition summary",
        "",
        *_md_table(headers, rows),
        "",
        "Notes:",
        "- `pred_positive_count` counts predicted FAVOR/DESTEK; "
        "`pred_negative_count` counts predicted AGAINST/KARŞI.",
        "- `mean_output_tokens` and `mean_latency_sec` average non-missing numeric "
        "record fields.",
        "- `truncated_count` counts records with `output_tokens >= max_new_tokens`.",
        "",
        "## Ground-truth label balance",
        "",
    ]
    balance = build_label_balance_dataframe(dataset_cases)
    balance_rows = [
        [
            row["condition"],
            row["label"],
            _fmt_int(row["count"]),
            _fmt_pct(row["pct"]),
        ]
        for _, row in balance.iterrows()
    ]
    lines.extend(
        _md_table(["condition", "label", "count", "pct"], balance_rows)
    )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def _raw_output_block(raw_output: Any) -> list[str]:
    if raw_output is None:
        return ["- `raw_output`: `None` (no text returned)"]
    if raw_output == "":
        return ['- `raw_output`: the empty string `""`']
    if not isinstance(raw_output, str):
        return [f"- `raw_output` (non-string value, unedited): `{raw_output!r}`"]
    max_run = 0
    current = 0
    for char in raw_output:
        if char == "`":
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    fence = "`" * max(3, max_run + 1)
    return [
        "- `raw_output` (unedited):",
        "",
        f"{fence}text",
        raw_output,
        fence,
    ]


def write_error_analysis_markdown(
    scored_records: Sequence[dict[str, Any]],
    error_counts_df: pd.DataFrame,
    path: Path,
    expected_models: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
) -> Path:
    """Write the categorized error pack with counts and unedited examples."""
    models = _ordered_models(scored_records, expected_models)
    if case_ids is None:
        case_ids = sorted({row["case_id"] for row in scored_records})
    by_key = {
        (row["model_key"], row["condition"], row["case_id"]): row
        for row in scored_records
    }

    degraded_distractor: list[dict[str, Any]] = []
    degraded_keys: set[tuple[str, str]] = set()
    for model_key in models:
        for case_id in case_ids:
            source = by_key.get((model_key, "TR-Ordered", case_id))
            target = by_key.get((model_key, "TR-Distractor", case_id))
            if source is None or target is None:
                continue
            if source.get("is_correct") and not target.get("is_correct"):
                degraded_keys.add((model_key, case_id))
                degraded_distractor.append(
                    {"model_key": model_key, "case_id": case_id, "target": target}
                )

    category_rows: dict[str, list[dict[str, Any]]] = {
        category: [] for category in ERROR_CATEGORIES
    }
    for record in scored_records:
        category = assign_error_category(record)
        if category is not None:
            category_rows[category].append(record)

    lines = [
        "# SEC 401.2 Categorized Error Analysis Candidates",
        "",
        "Every incorrect prediction is assigned to exactly one mutually exclusive "
        "primary error category. Counts include invalid, missing, and conflicting "
        "outputs; raw outputs below are shown unedited.",
        "",
        "## Category rubric",
        "",
        "1. `truncated_no_label`: invalid output with `output_tokens >= max_new_tokens`.",
        "2. `wrong_language_label`: invalid output whose error reason is `wrong_language_label`.",
        "3. `conflicting_labels`: invalid output whose error reason is `conflicting_labels`.",
        "4. `format_violation_other`: remaining invalid outputs (e.g., prose, missing prefix, typo, empty/missing).",
        "5. `valid_wrong_high_negation`: valid format, wrong label, `negation_count >= 2`.",
        "6. `valid_wrong_low_negation`: valid format, wrong label, `negation_count <= 1`.",
        "",
        "## Counts per model x condition x error_category",
        "",
    ]
    count_headers = ["model_key", "condition", *ERROR_CATEGORIES, "total_incorrect"]
    count_rows = [
        [row[column] for column in count_headers]
        for _, row in error_counts_df.iterrows()
    ]
    lines.extend(_md_table(count_headers, count_rows))
    lines.extend(
        [
            "",
            "## Representative unedited raw examples per category",
            "",
            "Up to three examples are shown per category, prioritizing "
            "`TR-Ordered` correct -> `TR-Distractor` incorrect cases when present.",
            "",
        ]
    )

    for category in ERROR_CATEGORIES:
        rows = category_rows[category]
        preferred = [
            row
            for row in rows
            if not row.get("is_missing")
            and (row["model_key"], row["case_id"]) in degraded_keys
        ]
        non_missing = [
            row
            for row in rows
            if not row.get("is_missing") and row not in preferred
        ]
        remaining = [
            row
            for row in rows
            if row not in preferred and row not in non_missing
        ]
        selected = (preferred + non_missing + remaining)[:3]
        lines.extend([f"### {category} (n={len(rows)})", ""])
        if not selected:
            lines.extend(["No examples for this category.", ""])
            continue
        for index, row in enumerate(selected, start=1):
            lines.append(
                f"#### Example {index}: {row['model_key']} | {row['condition']} | "
                f"{row['case_id']}"
            )
            lines.append("")
            lines.append(
                f"- ground_truth: `{row.get('ground_truth')}`; "
                f"pred_label: `{row.get('pred_label')}`; "
                f"is_valid: `{bool(row.get('is_valid'))}`; "
                f"error_reason: `{row.get('error_reason')}`"
            )
            lines.append(
                f"- hops: `{row.get('hops')}`; "
                f"negation_count: `{row.get('negation_count')}`; "
                f"output_tokens: `{row.get('output_tokens')}`; "
                f"max_new_tokens: `{row.get('max_new_tokens')}`; "
                f"truncated: `{is_truncated(row)}`; "
                f"is_missing: `{bool(row.get('is_missing'))}`"
            )
            lines.extend(_raw_output_block(row.get("raw_output")))
            lines.append("")

    lines.extend(
        [
            "## TR-Ordered Correct -> TR-Distractor Incorrect cases",
            "",
            f"Total such degraded cases: **{len(degraded_distractor)}**.",
            "",
        ]
    )
    if not degraded_distractor:
        lines.extend(["None in these data.", ""])
    else:
        for index, item in enumerate(degraded_distractor[:3], start=1):
            model_key = item["model_key"]
            case_id = item["case_id"]
            source = by_key[(model_key, "TR-Ordered", case_id)]
            target = item["target"]
            lines.append(
                f"### Degraded Example {index}: {model_key} | {case_id}"
            )
            lines.append("")
            lines.append(
                f"- TR-Ordered: ground_truth `{source.get('ground_truth')}`, "
                f"pred_label `{source.get('pred_label')}`, "
                f"is_valid `{bool(source.get('is_valid'))}`"
            )
            lines.extend(_raw_output_block(source.get("raw_output")))
            lines.append("")
            lines.append(
                f"- TR-Distractor: ground_truth `{target.get('ground_truth')}`, "
                f"pred_label `{target.get('pred_label')}`, "
                f"is_valid `{bool(target.get('is_valid'))}`, "
                f"error_reason `{target.get('error_reason')}`"
            )
            lines.extend(_raw_output_block(target.get("raw_output")))
            lines.append("")
        if len(degraded_distractor) > 3:
            lines.extend(
                [
                    f"({len(degraded_distractor) - 3} additional degraded cases "
                    "are listed in `case_flips.csv`.)",
                    "",
                ]
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------
# Publication-quality figures (300 DPI)
# ---------------------------------------------------------------------------

CONDITION_COLORS: dict[str, str] = {
    "EN-Ordered": "#4C72B0",
    "TR-Ordered": "#DD8452",
    "TR-Distractor": "#55A868",
}
MODEL_COLORS: dict[str, str] = {
    "qwen25_7b": "#1F77B4",
    "trendyol_7b": "#D62728",
    "qwen3_4b": "#2CA02C",
    "cosmos_gemma_9b": "#8E44AD",
}
FLIP_COLORS: dict[str, str] = {
    "C->C": "#2E7D32",
    "C->I": "#C62828",
    "I->C": "#1565C0",
    "I->I": "#9E9E9E",
}


def _apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_accuracy_by_model_condition(
    summary_df: pd.DataFrame, path: Path, baseline_pct: float = 50.0
) -> Path:
    """Figure 1: grouped bars of primary accuracy with majority baseline."""
    _apply_plot_style()
    present = {
        row["model_key"]
        for _, row in summary_df.iterrows()
        if isinstance(row.get("model_key"), str)
    }
    models = [m for m in CANONICAL_MODELS if m in present]
    models.extend(sorted(present - set(models)))
    display_labels = [MODEL_DISPLAY_NAMES.get(model, model) for model in models]
    conditions = list(CONDITIONS)
    lookup = {
        (row["model_key"], row["condition"]): float(row["accuracy_pct"])
        for _, row in summary_df.iterrows()
    }
    x = np.arange(len(models))
    width = 0.8 / len(conditions)
    fig, ax = plt.subplots(
        figsize=(max(11.5, 2.9 * max(1, len(models)) + 2.6), 6.2),
        constrained_layout=True,
    )
    for index, condition in enumerate(conditions):
        offset = (index - (len(conditions) - 1) / 2.0) * width
        values = [lookup.get((model, condition), 0.0) for model in models]
        bars = ax.bar(
            x + offset,
            values,
            width=width * 0.92,
            label=condition,
            color=CONDITION_COLORS[condition],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#222222",
            )
    ax.axhline(
        baseline_pct,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label=f"Majority baseline ({baseline_pct:.1f}%)",
        zorder=4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, fontsize=9)
    ax.set_xlabel("Model")
    ax.set_ylabel("Primary accuracy (%)")
    max_value = max(list(lookup.values()) or [0.0])
    ax.set_ylim(0, max(108.0, max_value + 12.0))
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_title(
        "Primary accuracy by model and condition (invalid outputs count as incorrect)"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        frameon=False,
    )
    return _save_figure(fig, path)


def plot_label_distribution_and_invalid(
    summary_df: pd.DataFrame, path: Path
) -> Path:
    """Figure 2: 100% stacked predicted-label + INVALID shares vs 50/50 line."""
    _apply_plot_style()
    present = {
        row["model_key"]
        for _, row in summary_df.iterrows()
        if isinstance(row.get("model_key"), str)
    }
    ordered_models = [m for m in CANONICAL_MODELS if m in present]
    ordered_models.extend(sorted(present - set(ordered_models)))
    ordered_rows = []
    for model in ordered_models:
        for condition in CONDITIONS:
            matches = summary_df[
                (summary_df["model_key"] == model)
                & (summary_df["condition"] == condition)
            ]
            ordered_rows.extend(row for _, row in matches.iterrows())
    labels: list[str] = []
    positive: list[float] = []
    negative: list[float] = []
    invalid: list[float] = []
    for row in ordered_rows:
        total = float(row["total"])
        model_label = MODEL_DISPLAY_NAMES.get(row["model_key"], row["model_key"])
        labels.append(f"{model_label}\n{row['condition']}")
        if total > 0:
            positive.append(100.0 * float(row["pred_positive_count"]) / total)
            negative.append(100.0 * float(row["pred_negative_count"]) / total)
            invalid.append(100.0 * float(row["invalid"]) / total)
        else:
            positive.append(0.0)
            negative.append(0.0)
            invalid.append(0.0)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(
        figsize=(max(14.0, 1.05 * max(1, len(labels)) + 1.4), 6.4),
        constrained_layout=True,
    )
    series = (
        ("Positive (FAVOR / DESTEK)", positive, "#2E7D32"),
        ("Negative (AGAINST / KARŞI)", negative, "#C62828"),
        ("INVALID", invalid, "#9E9E9E"),
    )
    bottoms = np.zeros(len(labels))
    for legend_label, values, color in series:
        values_array = np.asarray(values, dtype=float)
        bars = ax.bar(
            x,
            values_array,
            bottom=bottoms,
            width=0.76,
            label=legend_label,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        for bar, value, bottom in zip(bars, values_array, bottoms):
            if value >= 6.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bottom + value / 2.0,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                    zorder=4,
                )
        bottoms = bottoms + values_array
    ax.axhline(
        50.0,
        color="#111111",
        linestyle="--",
        linewidth=1.5,
        label="True balance reference (50/50)",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontsize=8 if len(labels) <= 12 else 7.2,
        rotation=25,
        ha="right",
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of all expected cases (%)")
    ax.set_title("Predicted label distribution and INVALID share by model and condition")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=False,
    )
    return _save_figure(fig, path)


def plot_accuracy_by_hops_and_negations(
    breakdown_df: pd.DataFrame, path: Path
) -> Path:
    """Figure 3: two-panel accuracy vs hop depth and negation count per model."""
    _apply_plot_style()
    present = {
        row["model_key"]
        for _, row in breakdown_df.iterrows()
        if isinstance(row.get("model_key"), str)
    }
    models = [m for m in CANONICAL_MODELS if m in present]
    models.extend(sorted(present - set(models)))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(max(13.5, 3.2 * max(1, len(models)) + 4.0), 5.8),
        constrained_layout=True,
    )
    panel_specs = (
        ("hops", "Hop depth", axes[0]),
        ("negation_count", "Negation count", axes[1]),
    )
    handles = []
    legend_labels = []
    for breakdown_type, x_label, ax in panel_specs:
        subset = breakdown_df[breakdown_df["breakdown_type"] == breakdown_type]
        values = sorted({int(value) for value in subset["value"].dropna().tolist()})
        for model in models:
            model_subset = subset[subset["model_key"] == model]
            y_values: list[float] = []
            x_points: list[int] = []
            for value in values:
                bucket = model_subset[model_subset["value"] == value]
                if bucket.empty:
                    continue
                total = float(bucket["total"].sum())
                correct = float(bucket["correct"].sum())
                x_points.append(value)
                y_values.append(100.0 * correct / total if total > 0 else 0.0)
            model_label = MODEL_DISPLAY_NAMES.get(model, model)
            (line,) = ax.plot(
                x_points,
                y_values,
                marker="o",
                markersize=5.5,
                linewidth=2.0,
                color=MODEL_COLORS.get(model, "#7F7F7F"),
                label=model_label,
                zorder=3,
            )
            if model_label not in legend_labels:
                handles.append(line)
                legend_labels.append(model_label)
        ax.set_xticks(values if values else [0])
        ax.set_xlabel(x_label)
        ax.set_ylabel("Accuracy (%) — averaged across conditions")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25, zorder=0)
        ax.set_title(f"Accuracy by {x_label.lower()}")
    if handles:
        fig.legend(
            handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.04),
            ncol=len(handles),
            frameon=False,
        )
    fig.suptitle(
        "Accuracy across hop depth and negation count per model "
        "(pooled across conditions)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, path)


def plot_condition_flips(flip_summary_df: pd.DataFrame, path: Path) -> Path:
    """Figure 4: stacked transition counts for both condition pairs per model."""
    _apply_plot_style()
    pair_short = {
        "EN-Ordered->TR-Ordered": "EN->TR",
        "TR-Ordered->TR-Distractor": "TR->Distractor",
    }
    labels = [
        f"{MODEL_DISPLAY_NAMES.get(row['model_key'], row['model_key'])}\n"
        f"{pair_short.get(row['pair_id'], row['pair_id'])}"
        for _, row in flip_summary_df.iterrows()
    ]
    x = np.arange(len(labels))
    transitions = ("C->C", "C->I", "I->C", "I->I")
    fig, ax = plt.subplots(
        figsize=(max(12.5, 1.5 * max(1, len(labels)) + 3.5), 6.2),
        constrained_layout=True,
    )
    bottoms = np.zeros(len(labels))
    for transition in transitions:
        values = np.asarray(
            [float(value) for value in flip_summary_df[transition]], dtype=float
        )
        bars = ax.bar(
            x,
            values,
            bottom=bottoms,
            width=0.62,
            label=transition,
            color=FLIP_COLORS[transition],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for bar, value, bottom in zip(bars, values, bottoms):
            if value > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bottom + value / 2.0,
                    f"{int(value)}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                    zorder=4,
                )
        bottoms = bottoms + values
    totals = (
        flip_summary_df["total"].astype(float).tolist()
        if not flip_summary_df.empty
        else []
    )
    max_total = max(totals) if totals else 0.0
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5 if len(labels) <= 6 else 7.8)
    ax.set_ylabel("Number of cases")
    ax.set_ylim(0, max_total + 0.8 if max_total > 0 else 1.0)
    ax.set_title("Case-level correctness transitions across condition pairs")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=4,
        frameon=False,
    )
    return _save_figure(fig, path)


def plot_direct_vs_cot(cot_comparison_df: pd.DataFrame, path: Path) -> Path:
    """Figure 5: Direct vs CoT accuracy, signed delta, and invalid counts."""
    _apply_plot_style()
    short_models = {
        "qwen25_7b": "Qwen2.5-7B",
        "trendyol_7b": "Trendyol-7B",
        "qwen3_4b": "Qwen3-4B",
        "cosmos_gemma_9b": "Cosmos-9B",
    }
    short_conds = {
        "EN-Ordered": "EN-Ord",
        "TR-Ordered": "TR-Ord",
        "TR-Distractor": "TR-Dist",
    }
    labels = [
        f"{short_models.get(row['model_key'], row['model_key'])} · "
        f"{short_conds.get(row['condition'], row['condition'])}"
        for _, row in cot_comparison_df.iterrows()
    ]
    x = np.arange(len(labels))
    width = 0.38
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(max(19.0, 1.15 * max(1, len(labels)) + 5.5), 6.8),
        constrained_layout=True,
    )

    ax = axes[0]
    direct_acc = cot_comparison_df["direct_accuracy_pct"].astype(float).tolist()
    cot_acc = cot_comparison_df["cot_accuracy_pct"].astype(float).tolist()
    bars_direct = ax.bar(
        x - width / 2,
        direct_acc,
        width,
        label="Direct",
        color="#4C72B0",
        zorder=3,
    )
    bars_cot = ax.bar(
        x + width / 2,
        cot_acc,
        width,
        label="CoT",
        color="#DD8452",
        zorder=3,
    )
    for bars, values in ((bars_direct, direct_acc), (bars_cot, cot_acc)):
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Direct vs CoT accuracy")
    ax.legend(loc="upper right", frameon=False)

    ax = axes[1]
    deltas = cot_comparison_df["delta_acc_pp"].astype(float).tolist()
    delta_colors = [
        "#2E7D32" if value > 0 else "#C62828" if value < 0 else "#9E9E9E"
        for value in deltas
    ]
    bars_delta = ax.bar(x, deltas, width=0.62, color=delta_colors, zorder=3)
    max_abs = max([abs(value) for value in deltas] or [0.0])
    pad = max(2.0, max_abs * 0.25)
    ax.set_ylim(-(max_abs + pad), max_abs + pad)
    ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=4)
    for bar, value in zip(bars_delta, deltas):
        ax.annotate(
            f"{value:+.1f} pp",
            xy=(bar.get_x() + bar.get_width() / 2.0, value),
            xytext=(0, 4 if value >= 0 else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7.5,
        )
    ax.set_ylabel("CoT - Direct accuracy (percentage points)")
    ax.set_title("Accuracy change: green = gain, red = drop")
    ax.grid(axis="y", alpha=0.25, zorder=0)

    ax = axes[2]
    direct_invalid = cot_comparison_df["direct_invalid"].astype(float).tolist()
    cot_invalid = cot_comparison_df["cot_invalid"].astype(float).tolist()
    bars_direct = ax.bar(
        x - width / 2,
        direct_invalid,
        width,
        label="Direct invalid",
        color="#4C72B0",
        zorder=3,
    )
    bars_cot = ax.bar(
        x + width / 2,
        cot_invalid,
        width,
        label="CoT invalid",
        color="#DD8452",
        zorder=3,
    )
    for bars, values in ((bars_direct, direct_invalid), (bars_cot, cot_invalid)):
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{int(value)}",
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    max_invalid = max(direct_invalid + cot_invalid + [1.0])
    ax.set_ylim(0, max_invalid + max(1.0, max_invalid * 0.15))
    ax.set_ylabel("Invalid outputs (count)")
    ax.set_title("Invalid/failure count (lower is better)")
    ax.legend(loc="upper right", frameon=False)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(
            labels, fontsize=7.8 if len(labels) <= 12 else 6.8, rotation=40, ha="right"
        )
        ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.suptitle(
        "Optional Direct vs CoT comparison (improvements and regressions)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(fig, path)


# ---------------------------------------------------------------------------
# Optional Direct vs. CoT comparison
# ---------------------------------------------------------------------------


def build_cot_comparison_dataframe(
    direct_summary_df: pd.DataFrame, cot_summary_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare Direct and CoT summary rows on matched model x condition pairs."""
    cot_lookup = {
        (row["model_key"], row["condition"]): row
        for _, row in cot_summary_df.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for _, direct_row in direct_summary_df.iterrows():
        key = (direct_row["model_key"], direct_row["condition"])
        cot_row = cot_lookup.get(key)
        if cot_row is None:
            continue
        direct_acc = float(direct_row["accuracy_pct"])
        cot_acc = float(cot_row["accuracy_pct"])
        direct_invalid = int(direct_row["invalid"])
        cot_invalid = int(cot_row["invalid"])
        rows.append(
            {
                "model_key": direct_row["model_key"],
                "condition": direct_row["condition"],
                "total": int(direct_row["total"]),
                "direct_accuracy_pct": direct_acc,
                "cot_accuracy_pct": cot_acc,
                "delta_acc_pp": round(cot_acc - direct_acc, 4),
                "direct_invalid": direct_invalid,
                "cot_invalid": cot_invalid,
                "delta_invalid": cot_invalid - direct_invalid,
            }
        )
    return pd.DataFrame(rows, columns=list(COT_COMPARISON_COLUMNS))


def _cot_directory_has_jsonl(cot_dir: Path) -> bool:
    return (
        cot_dir.exists()
        and cot_dir.is_dir()
        and any(path.is_file() for path in cot_dir.glob("*.jsonl"))
    )


# ---------------------------------------------------------------------------
# End-to-end pipeline and CLI
# ---------------------------------------------------------------------------


def run_analysis(
    dataset_path: Path | str,
    raw_dir: Path | str,
    scored_dir: Path | str,
    figures_dir: Path | str,
    cot_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full scoring, table, error-pack, and figure pipeline."""
    dataset_cases = load_dataset_cases(dataset_path)
    expected_models = resolve_expected_models(raw_dir)
    scored_records = load_and_score_records(
        dataset_cases, raw_dir, expected_models=expected_models
    )
    case_ids = [case["case_id"] for case in dataset_cases]

    scored_path = Path(scored_dir)
    figures_path = Path(figures_dir)
    scored_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    scored_df = build_scored_dataframe(scored_records)
    scored_csv_path = _write_csv(
        scored_df, scored_path / "scored_records.csv", SCORED_COLUMNS
    )

    summary_df = build_summary_dataframe(
        scored_records, dataset_cases, expected_models=expected_models
    )
    summary_csv_path = _write_csv(
        summary_df, scored_path / "summary_metrics.csv", SUMMARY_COLUMNS
    )
    summary_md_path = write_summary_markdown(
        summary_df, dataset_cases, scored_path / "summary_metrics.md"
    )

    breakdown_df = build_breakdown_dataframe(
        scored_records, expected_models=expected_models
    )
    breakdown_csv_path = _write_csv(
        breakdown_df,
        scored_path / "breakdown_hops_negations.csv",
        BREAKDOWN_COLUMNS,
    )

    flip_summary_df = build_flip_summary_dataframe(
        scored_records, expected_models=expected_models, case_ids=case_ids
    )
    flip_summary_path = _write_csv(
        flip_summary_df,
        scored_path / "flip_summary.csv",
        FLIP_SUMMARY_COLUMNS,
    )
    case_flips_df = build_case_flips_dataframe(
        scored_records, expected_models=expected_models, case_ids=case_ids
    )
    case_flips_path = _write_csv(
        case_flips_df, scored_path / "case_flips.csv", CASE_FLIP_COLUMNS
    )

    error_counts_df = build_error_category_dataframe(
        scored_records, expected_models=expected_models
    )
    error_markdown_path = write_error_analysis_markdown(
        scored_records,
        error_counts_df,
        scored_path / "error_analysis_candidates.md",
        expected_models=expected_models,
        case_ids=case_ids,
    )

    baseline_pct = (
        round(float(summary_df["majority_baseline_pct"].mean()), 4)
        if not summary_df.empty
        else 50.0
    )
    fig1_path = plot_accuracy_by_model_condition(
        summary_df,
        figures_path / "fig1_accuracy_by_model_condition.png",
        baseline_pct=baseline_pct,
    )
    fig2_path = plot_label_distribution_and_invalid(
        summary_df, figures_path / "fig2_label_distribution_and_invalid.png"
    )
    fig3_path = plot_accuracy_by_hops_and_negations(
        breakdown_df, figures_path / "fig3_accuracy_by_hops_and_negations.png"
    )
    fig4_path = plot_condition_flips(
        flip_summary_df, figures_path / "fig4_condition_flips.png"
    )

    cot_records: list[dict[str, Any]] | None = None
    cot_comparison_path: Path | None = None
    fig5_path: Path | None = None
    cot_comparison_df: pd.DataFrame | None = None
    cot_trace_audit_csv_path: Path | None = None
    cot_trace_audit_md_path: Path | None = None
    cot_trace_audit_df: pd.DataFrame | None = None
    if cot_dir is not None:
        cot_path = Path(cot_dir)
        if _cot_directory_has_jsonl(cot_path):
            cot_expected_models = resolve_expected_models(cot_path)
            cot_records = load_and_score_records(
                dataset_cases, cot_path, expected_models=cot_expected_models
            )
            cot_summary_df = build_summary_dataframe(
                cot_records,
                dataset_cases,
                expected_models=cot_expected_models,
            )
            cot_comparison_df = build_cot_comparison_dataframe(
                summary_df, cot_summary_df
            )
            cot_comparison_path = _write_csv(
                cot_comparison_df,
                scored_path / "cot_comparison.csv",
                COT_COMPARISON_COLUMNS,
            )
            fig5_path = plot_direct_vs_cot(
                cot_comparison_df,
                figures_path / "fig5_direct_vs_cot.png",
            )
            cot_trace_audit_df, cot_audit_examples = (
                diagnostics.build_cot_trace_audit(cot_records, dataset_cases)
            )
            cot_trace_audit_csv_path = _write_csv(
                cot_trace_audit_df,
                scored_path / "cot_trace_audit.csv",
                diagnostics.COT_AUDIT_COLUMNS,
            )
            cot_trace_audit_md_path = diagnostics.write_cot_trace_audit_markdown(
                cot_trace_audit_df,
                cot_audit_examples,
                scored_path / "cot_trace_audit.md",
            )
        else:
            _warn(
                f"CoT directory is empty or missing; skipping Direct vs CoT "
                f"comparison: {cot_path}"
            )

    wilson_ci_df = diagnostics.build_wilson_ci_dataframe(
        scored_records, cot_records=cot_records
    )
    wilson_ci_path = _write_csv(
        wilson_ci_df,
        scored_path / "wilson_ci_summary.csv",
        diagnostics.WILSON_CI_COLUMNS,
    )
    statistical_tests_df = diagnostics.build_statistical_tests_dataframe(
        scored_records, case_ids=case_ids, cot_records=cot_records
    )
    statistical_tests_csv_path = _write_csv(
        statistical_tests_df,
        scored_path / "statistical_tests.csv",
        diagnostics.STATISTICAL_TEST_COLUMNS,
    )
    statistical_tests_md_path = diagnostics.write_statistical_tests_markdown(
        wilson_ci_df,
        statistical_tests_df,
        scored_path / "statistical_tests.md",
    )
    format_diagnostic_df = diagnostics.build_format_diagnostic_dataframe(
        scored_records, cot_records=cot_records
    )
    format_diagnostic_path = _write_csv(
        format_diagnostic_df,
        scored_path / "format_vs_reasoning_diagnostic.csv",
        diagnostics.FORMAT_DIAGNOSTIC_COLUMNS,
    )
    fig6_path = diagnostics.plot_ci_and_significance(
        wilson_ci_df,
        statistical_tests_df,
        figures_path / "fig6_ci_and_significance.png",
        baseline_pct=baseline_pct,
    )

    return {
        "expected_models": tuple(expected_models),
        "scored_records_path": scored_csv_path,
        "summary_csv_path": summary_csv_path,
        "summary_md_path": summary_md_path,
        "breakdown_path": breakdown_csv_path,
        "flip_summary_path": flip_summary_path,
        "case_flips_path": case_flips_path,
        "error_markdown_path": error_markdown_path,
        "wilson_ci_path": wilson_ci_path,
        "statistical_tests_csv_path": statistical_tests_csv_path,
        "statistical_tests_md_path": statistical_tests_md_path,
        "format_diagnostic_path": format_diagnostic_path,
        "cot_trace_audit_csv_path": cot_trace_audit_csv_path,
        "cot_trace_audit_md_path": cot_trace_audit_md_path,
        "fig1_path": fig1_path,
        "fig2_path": fig2_path,
        "fig3_path": fig3_path,
        "fig4_path": fig4_path,
        "cot_comparison_path": cot_comparison_path,
        "fig5_path": fig5_path,
        "fig6_path": fig6_path,
        "scored_records": scored_df,
        "summary": summary_df,
        "breakdown": breakdown_df,
        "flip_summary": flip_summary_df,
        "case_flips": case_flips_df,
        "error_counts": error_counts_df,
        "cot_comparison": cot_comparison_df,
        "wilson_ci": wilson_ci_df,
        "statistical_tests": statistical_tests_df,
        "format_diagnostic": format_diagnostic_df,
        "cot_trace_audit": cot_trace_audit_df,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible scoring, flip analysis, error bucketing, and "
            "publication-quality plotting for the SEC 401.2 benchmark."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/test_60.json"),
        help="Locked dataset JSON path (default: data/test_60.json)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("results/raw"),
        help="Directory containing raw <model_key>.jsonl logs (default: results/raw)",
    )
    parser.add_argument(
        "--scored-dir",
        type=Path,
        default=Path("results/scored"),
        help="Directory for CSV/Markdown analysis outputs (default: results/scored)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Directory for 300-DPI PNG figures (default: results/figures)",
    )
    parser.add_argument(
        "--cot-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory with CoT raw <model_key>.jsonl logs; when "
            "provided and non-empty, also writes cot_comparison.csv and "
            "fig5_direct_vs_cot.png"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_analysis(
            dataset_path=args.dataset,
            raw_dir=args.raw_dir,
            scored_dir=args.scored_dir,
            figures_dir=args.figures_dir,
            cot_dir=args.cot_dir,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    print("Analysis complete.")
    for key in (
        "scored_records_path",
        "summary_csv_path",
        "summary_md_path",
        "breakdown_path",
        "flip_summary_path",
        "case_flips_path",
        "error_markdown_path",
        "wilson_ci_path",
        "statistical_tests_csv_path",
        "statistical_tests_md_path",
        "format_diagnostic_path",
        "cot_trace_audit_csv_path",
        "cot_trace_audit_md_path",
        "fig1_path",
        "fig2_path",
        "fig3_path",
        "fig4_path",
        "cot_comparison_path",
        "fig5_path",
        "fig6_path",
    ):
        value = result.get(key)
        if value is not None:
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
