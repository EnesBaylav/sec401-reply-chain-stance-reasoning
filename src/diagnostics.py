"""Statistical rigor, secondary format-vs-reasoning diagnostics, and CoT trace audit.

All primary accuracy scores continue to come strictly from ``src/scorer.py``
(``100 * correct / total`` with invalid outputs in the denominator). Every
relaxed metric in this module is explicitly labeled as a **secondary diagnostic**
and never alters raw outputs or primary scores.

Lightweight dependencies only: Python standard library + ``pandas``, ``numpy``,
and ``matplotlib`` (no ``scipy`` or ``statsmodels`` required).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:  # Package import (e.g. ``from src import diagnostics``)
    from . import scorer
except ImportError:  # Direct CLI execution: ``python src/analyze_results.py``
    import scorer  # type: ignore[no-redef]

BASELINE_MODELS: tuple[str, ...] = ("qwen25_7b", "trendyol_7b", "qwen3_4b")
OPTIONAL_MODELS: tuple[str, ...] = ("cosmos_gemma_9b",)
CANONICAL_MODELS: tuple[str, ...] = (*BASELINE_MODELS, *OPTIONAL_MODELS)
EXPECTED_MODELS: tuple[str, ...] = CANONICAL_MODELS
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "qwen25_7b": "Qwen2.5-7B-Instruct",
    "trendyol_7b": "Trendyol-LLM-7B-v4.1",
    "qwen3_4b": "Qwen3-4B-Instruct-2507",
    "cosmos_gemma_9b": "Cosmos-Gemma-9B",
}
MODEL_LABELS = MODEL_DISPLAY_NAMES
MODEL_COLORS: dict[str, str] = {
    "qwen25_7b": "#1F77B4",
    "trendyol_7b": "#D62728",
    "qwen3_4b": "#2CA02C",
    "cosmos_gemma_9b": "#8E44AD",
}
CONDITIONS: tuple[str, ...] = ("EN-Ordered", "TR-Ordered", "TR-Distractor")
CONDITION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("EN-Ordered -> TR-Ordered", "EN-Ordered", "TR-Ordered"),
    ("TR-Ordered -> TR-Distractor", "TR-Ordered", "TR-Distractor"),
)

WILSON_CI_COLUMNS: tuple[str, ...] = (
    "mode",
    "model_key",
    "condition",
    "correct",
    "total",
    "accuracy_pct",
    "ci_low_pct",
    "ci_high_pct",
)

STATISTICAL_TEST_COLUMNS: tuple[str, ...] = (
    "comparison_group",
    "model_key",
    "pair_label",
    "acc_from_pct",
    "acc_to_pct",
    "delta_pp",
    "c_to_c",
    "c_to_i",
    "i_to_c",
    "i_to_i",
    "discordant_n",
    "exact_mcnemar_p",
    "sig_marker",
)

FORMAT_DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "mode",
    "model_key",
    "condition",
    "total",
    "strict_accuracy_pct",
    "strict_invalid",
    "diagnostic_relaxed_accuracy_pct",
    "diagnostic_recovered_correct",
    "diagnostic_still_invalid",
    "format_penalty_pp",
)

COT_AUDIT_CATEGORIES: tuple[str, ...] = (
    "format_or_typo_only_correct_label",
    "incomplete_or_single_line_trace",
    "root_polarity_error",
    "intermediate_sign_propagation_error",
    "other_cot_error",
)

COT_AUDIT_COLUMNS: tuple[str, ...] = (
    "model_key",
    "condition",
    *COT_AUDIT_CATEGORIES,
    "total_incorrect",
)

# Narrow, explicitly documented secondary-diagnostic regexes (only invoked when
# strict ``src/scorer.py`` returns ``is_valid=False``).
_EN_DRIFT_LINE_RE = re.compile(
    r"\b(?:[Aa][Nn][Ss][Aa][Yy][Ii][Nn]|[Aa][Nn][Ss][Aa][Yy]|[Aa][Nn][Ss][Ww][Ee][Rr])\s*:\s*"
    r"(?P<tail>[^\n\r]+)"
)
_EN_DRIFT_TOKEN_RE = re.compile(
    r"^\s*(?P<label>[Ff][Aa][Vv][Oo][Rr]|[Ff][Aa][Vv][Ee][Rr]|[Aa][Gg][Aa][Ii][Nn][Ss][Tt]|[Ff][Oo][Rr])"
    r"(?P<rest>.*)$"
)
_EN_CONFLICT_TAIL_RE = re.compile(
    r"\b(?:[Ff][Aa][Vv][Oo][Rr]|[Ff][Aa][Vv][Ee][Rr]|[Aa][Gg][Aa][Ii][Nn][Ss][Tt]|[Ff][Oo][Rr])\b"
)

_TR_EXPLICIT_STANCE_RE = re.compile(
    r"(?:nihai\s+tutum(?:u)?|son\s+tutum(?:u)?|tutum(?:u)?|sonu[çÇ])\s*[:\-]\s*"
    r"[`\"'*]?(?P<label>[Dd][Ee][Ss][Tt][Ee][Kk]|[Kk][Aa][Rr][Şş][Iı])\b"
)
_TR_FINAL_TRACE_LINE_RE = re.compile(
    r"(?:->|→)\s*[`\"'*]?(?P<label>[Dd][Ee][Ss][Tt][Ee][Kk]|[Kk][Aa][Rr][Şş][Iı])[`\"'*.\s]*$"
)

_ARROW_LINE_RE = re.compile(r"(?:->|→)")
_ROOT_POS_TR_RE = re.compile(
    r"\b(?:[Dd][Ee][Ss][Tt][Ee][Kk]|[Oo][Ll][Uu][Mm][Ll][Uu])\b|\(\s*\+1\s*\)|->\s*\+1\b"
)
_ROOT_NEG_TR_RE = re.compile(
    r"\b(?:[Kk][Aa][Rr][Şş][Iı]|[Oo][Ll][Uu][Mm][Ss][Uu][Zz])\b|\(\s*-1\s*\)|->\s*-1\b"
)
_ROOT_POS_EN_RE = re.compile(
    r"\b(?:[Ff][Aa][Vv][Oo][Rr]|[Ff][Aa][Vv][Ee][Rr]|[Ff][Oo][Rr]|[Ss][Uu][Pp][Pp][Oo][Rr][Tt])\b|\(\s*\+1\s*\)|->\s*\+1\b"
)
_ROOT_NEG_EN_RE = re.compile(
    r"\b(?:[Aa][Gg][Aa][Ii][Nn][Ss][Tt]|[Oo][Pp][Pp][Oo][Ss][Ee])\b|\(\s*-1\s*\)|->\s*-1\b"
)


# ---------------------------------------------------------------------------
# 1. Wilson 95% confidence intervals & exact two-sided McNemar's test
# ---------------------------------------------------------------------------


def wilson_ci(
    correct: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return the two-sided Wilson score CI ``(ci_low_pct, ci_high_pct)`` in ``[0.0, 100.0]``."""
    if isinstance(correct, bool) or not isinstance(correct, int):
        raise ValueError(f"correct must be an integer, got {correct!r}")
    if isinstance(total, bool) or not isinstance(total, int):
        raise ValueError(f"total must be an integer, got {total!r}")
    if total < 0 or correct < 0 or correct > total:
        raise ValueError(
            f"invalid counts for Wilson CI: correct={correct}, total={total}"
        )
    if total == 0:
        return (0.0, 0.0)

    p = correct / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt(
        (p * (1.0 - p)) / total + z2 / (4.0 * total * total)
    )
    low = max(0.0, min(1.0, center - half_width)) * 100.0
    high = max(0.0, min(1.0, center + half_width)) * 100.0
    return (low, high)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar's test p-value from discordant counts ``b = C->I``, ``c = I->C``."""
    if isinstance(b, bool) or not isinstance(b, int) or b < 0:
        raise ValueError(f"b must be a non-negative integer, got {b!r}")
    if isinstance(c, bool) or not isinstance(c, int) or c < 0:
        raise ValueError(f"c must be a non-negative integer, got {c!r}")
    n = b + c
    if n == 0:
        return 1.0
    k_min = min(b, c)
    tail = sum(math.comb(n, k) for k in range(0, k_min + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def significance_marker(p_value: float) -> str:
    """Map an exact McNemar p-value to standard significance stars or ``ns``."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# 2. Secondary format-vs-reasoning diagnostic parser
# ---------------------------------------------------------------------------


def _canonical_tr(raw_label: str) -> str:
    return raw_label.replace("ı", "I").upper()


def parse_diagnostic_relaxed(raw_text: str | None, lang: str) -> dict[str, Any]:
    """Secondary diagnostic parser isolating narrow format/spelling drift from reasoning.

    Always delegates to strict ``src/scorer.py`` first. Only when strict parsing
    returns ``is_valid=False`` does it inspect narrow, documented recovery rules:
    - EN: ``ANSAYIN:`` / ``ANSAY:`` -> ``ANSWER:``, ``FAVER`` -> ``FAVOR``,
      ``ANSWER: FOR`` -> ``FAVOR`` (rejected if conflicting labels appear).
    - TR: explicit final-stance phrasing (e.g. ``nihai tutumu: KARŞI``) or a
      final arrow-trace line ending cleanly in ``DESTEK`` / ``KARŞI``.

    This function is **strictly a secondary diagnostic** and never replaces
    ``src/scorer.py`` for primary benchmark scoring.
    """
    strict = scorer.parse_prediction(raw_text, lang)
    if strict["is_valid"]:
        return {**strict, "recovery_rule": "strict"}

    if not isinstance(raw_text, str) or not raw_text.strip():
        return {**strict, "recovery_rule": None}

    lang_key = lang.strip().lower()
    normalized = unicodedata.normalize("NFC", raw_text)

    if lang_key == "en":
        recovered: set[str] = set()
        for match in _EN_DRIFT_LINE_RE.finditer(normalized):
            tail = match.group("tail").strip()
            tok_match = _EN_DRIFT_TOKEN_RE.match(tail)
            if not tok_match:
                continue
            token = tok_match.group("label").upper()
            rest = tok_match.group("rest")
            # Reject compound/conflicting lines such as "ANSWER: FOR AGAINST".
            if _EN_CONFLICT_TAIL_RE.search(rest):
                return {**strict, "recovery_rule": None}
            mapped = "FAVOR" if token in ("FAVOR", "FAVER", "FOR") else "AGAINST"
            recovered.add(mapped)
        if len(recovered) == 1:
            return {
                "pred_label": next(iter(recovered)),
                "is_valid": True,
                "error_reason": None,
                "recovery_rule": "en_prefix_or_spelling_drift",
            }
        return {**strict, "recovery_rule": None}

    if lang_key == "tr":
        explicit_labels = {
            _canonical_tr(m.group("label"))
            for m in _TR_EXPLICIT_STANCE_RE.finditer(normalized)
        }
        if len(explicit_labels) == 1:
            return {
                "pred_label": next(iter(explicit_labels)),
                "is_valid": True,
                "error_reason": None,
                "recovery_rule": "tr_explicit_stance_phrase",
            }
        if len(explicit_labels) > 1:
            return {**strict, "recovery_rule": None}

        non_empty_lines = [
            line.strip() for line in normalized.splitlines() if line.strip()
        ]
        if non_empty_lines:
            last_line = non_empty_lines[-1]
            trace_match = _TR_FINAL_TRACE_LINE_RE.search(last_line)
            if trace_match:
                return {
                    "pred_label": _canonical_tr(trace_match.group("label")),
                    "is_valid": True,
                    "error_reason": None,
                    "recovery_rule": "tr_final_trace_line",
                }
        return {**strict, "recovery_rule": None}

    return {**strict, "recovery_rule": None}


# ---------------------------------------------------------------------------
# 3. Tables: Wilson CI summary, paired statistical tests, format diagnostic
# ---------------------------------------------------------------------------


def _records_by_key(
    records: Sequence[dict[str, Any]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (r["model_key"], r["condition"], r["case_id"]): r for r in records
    }


def _ordered_models(records: Sequence[dict[str, Any]]) -> list[str]:
    present = {r["model_key"] for r in records}
    ordered = [m for m in EXPECTED_MODELS if m in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def build_wilson_ci_dataframe(
    direct_records: Sequence[dict[str, Any]],
    cot_records: Sequence[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Compute 95% Wilson score CIs for every ``mode x model_key x condition``."""
    rows: list[dict[str, Any]] = []
    mode_sets: list[tuple[str, Sequence[dict[str, Any]]]] = [("direct", direct_records)]
    if cot_records is not None:
        mode_sets.append(("cot", cot_records))

    for mode, records in mode_sets:
        for model_key in _ordered_models(records):
            for condition in CONDITIONS:
                bucket = [
                    r
                    for r in records
                    if r["model_key"] == model_key and r["condition"] == condition
                ]
                if not bucket:
                    continue
                total = len(bucket)
                correct = sum(1 for r in bucket if bool(r["is_correct"]))
                acc = (100.0 * correct / total) if total else 0.0
                ci_low, ci_high = wilson_ci(correct, total)
                rows.append(
                    {
                        "mode": mode,
                        "model_key": model_key,
                        "condition": condition,
                        "correct": correct,
                        "total": total,
                        "accuracy_pct": round(acc, 4),
                        "ci_low_pct": round(ci_low, 4),
                        "ci_high_pct": round(ci_high, 4),
                    }
                )
    return pd.DataFrame(rows, columns=list(WILSON_CI_COLUMNS))


def _paired_test_row(
    *,
    comparison_group: str,
    model_key: str,
    pair_label: str,
    from_records: Sequence[dict[str, Any]],
    to_records: Sequence[dict[str, Any]],
    case_ids: Sequence[str],
) -> dict[str, Any]:
    from_map = {r["case_id"]: bool(r["is_correct"]) for r in from_records}
    to_map = {r["case_id"]: bool(r["is_correct"]) for r in to_records}
    c_to_c = c_to_i = i_to_c = i_to_i = 0
    for cid in case_ids:
        a = from_map.get(cid, False)
        b = to_map.get(cid, False)
        if a and b:
            c_to_c += 1
        elif a and not b:
            c_to_i += 1
        elif not a and b:
            i_to_c += 1
        else:
            i_to_i += 1
    total = len(case_ids)
    acc_from = (100.0 * (c_to_c + c_to_i) / total) if total else 0.0
    acc_to = (100.0 * (c_to_c + i_to_c) / total) if total else 0.0
    p_val = exact_mcnemar_pvalue(c_to_i, i_to_c)
    return {
        "comparison_group": comparison_group,
        "model_key": model_key,
        "pair_label": pair_label,
        "acc_from_pct": round(acc_from, 4),
        "acc_to_pct": round(acc_to, 4),
        "delta_pp": round(acc_to - acc_from, 4),
        "c_to_c": c_to_c,
        "c_to_i": c_to_i,
        "i_to_c": i_to_c,
        "i_to_i": i_to_i,
        "discordant_n": c_to_i + i_to_c,
        "exact_mcnemar_p": round(p_val, 6),
        "sig_marker": significance_marker(p_val),
    }


def build_statistical_tests_dataframe(
    direct_records: Sequence[dict[str, Any]],
    case_ids: Sequence[str],
    cot_records: Sequence[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Compute exact two-sided McNemar tests across conditions and prompt modes."""
    rows: list[dict[str, Any]] = []
    direct_models = _ordered_models(direct_records)

    # 1. Paired direct condition shifts
    for model_key in direct_models:
        for pair_label, cond_from, cond_to in CONDITION_PAIRS:
            from_bucket = [
                r
                for r in direct_records
                if r["model_key"] == model_key and r["condition"] == cond_from
            ]
            to_bucket = [
                r
                for r in direct_records
                if r["model_key"] == model_key and r["condition"] == cond_to
            ]
            rows.append(
                _paired_test_row(
                    comparison_group="direct_condition_shift",
                    model_key=model_key,
                    pair_label=pair_label,
                    from_records=from_bucket,
                    to_records=to_bucket,
                    case_ids=case_ids,
                )
            )

    if cot_records is not None:
        cot_models = _ordered_models(cot_records)
        # 2. Paired CoT condition shifts
        for model_key in cot_models:
            for pair_label, cond_from, cond_to in CONDITION_PAIRS:
                from_bucket = [
                    r
                    for r in cot_records
                    if r["model_key"] == model_key and r["condition"] == cond_from
                ]
                to_bucket = [
                    r
                    for r in cot_records
                    if r["model_key"] == model_key and r["condition"] == cond_to
                ]
                rows.append(
                    _paired_test_row(
                        comparison_group="cot_condition_shift",
                        model_key=model_key,
                        pair_label=pair_label,
                        from_records=from_bucket,
                        to_records=to_bucket,
                        case_ids=case_ids,
                    )
                )

        # 3. Paired Direct -> CoT prompt shifts (9 pairs)
        shared_models = [m for m in direct_models if m in set(cot_models)]
        for model_key in shared_models:
            for condition in CONDITIONS:
                from_bucket = [
                    r
                    for r in direct_records
                    if r["model_key"] == model_key and r["condition"] == condition
                ]
                to_bucket = [
                    r
                    for r in cot_records
                    if r["model_key"] == model_key and r["condition"] == condition
                ]
                rows.append(
                    _paired_test_row(
                        comparison_group="direct_to_cot_shift",
                        model_key=model_key,
                        pair_label=f"{condition}: direct -> cot",
                        from_records=from_bucket,
                        to_records=to_bucket,
                        case_ids=case_ids,
                    )
                )

    return pd.DataFrame(rows, columns=list(STATISTICAL_TEST_COLUMNS))


def write_statistical_tests_markdown(
    wilson_df: pd.DataFrame,
    tests_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Write a readable Markdown report of Wilson 95% CIs and Exact McNemar tests."""
    lines: list[str] = [
        "# Statistical Significance & 95% Wilson Confidence Intervals",
        "",
        "All primary accuracy estimates use strict automatic scoring (`src/scorer.py`), "
        "keeping invalid/truncated outputs in the denominator as incorrect. "
        "Confidence intervals are two-sided **95% Wilson score intervals** ($z = 1.9600$). "
        "Paired comparisons use the **exact two-sided McNemar test** computed from discordant counts "
        "(`C->I` vs. `I->C`): `***` $p < 0.001$, `**` $p < 0.01$, `*` $p < 0.05$, `ns` $p \\ge 0.05$.",
        "",
        "## 1. 95% Wilson Score Confidence Intervals",
        "",
        "| mode | model_key | condition | correct/total | accuracy_pct | 95% Wilson CI |",
        "|---|---|---|---:|---:|---|",
    ]
    for _, row in wilson_df.iterrows():
        lines.append(
            f"| {row['mode']} | {row['model_key']} | {row['condition']} | "
            f"{int(row['correct'])}/{int(row['total'])} | "
            f"{float(row['accuracy_pct']):.1f}% | "
            f"[{float(row['ci_low_pct']):.1f}%, {float(row['ci_high_pct']):.1f}%] |"
        )

    group_titles = {
        "direct_condition_shift": "2. Paired Exact McNemar Tests — Direct Condition Shifts",
        "cot_condition_shift": "3. Paired Exact McNemar Tests — CoT Condition Shifts",
        "direct_to_cot_shift": "4. Paired Exact McNemar Tests — Direct -> CoT Prompt Shifts",
    }
    for group_key, heading in group_titles.items():
        sub = tests_df[tests_df["comparison_group"] == group_key]
        if sub.empty:
            continue
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| model_key | pair_label | acc_from | acc_to | delta_pp | C->C | C->I | I->C | I->I | discordant_n | exact_mcnemar_p | sig |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for _, row in sub.iterrows():
            p_val = float(row["exact_mcnemar_p"])
            p_str = f"{p_val:.6f}" if p_val >= 1e-6 else "<0.000001"
            lines.append(
                f"| {row['model_key']} | {row['pair_label']} | "
                f"{float(row['acc_from_pct']):.1f}% | {float(row['acc_to_pct']):.1f}% | "
                f"{float(row['delta_pp']):+.1f} | "
                f"{int(row['c_to_c'])} | {int(row['c_to_i'])} | "
                f"{int(row['i_to_c'])} | {int(row['i_to_i'])} | "
                f"{int(row['discordant_n'])} | {p_str} | `{row['sig_marker']}` |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def build_format_diagnostic_dataframe(
    direct_records: Sequence[dict[str, Any]],
    cot_records: Sequence[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build secondary format-vs-reasoning diagnostic table across modes and conditions."""
    rows: list[dict[str, Any]] = []
    mode_sets: list[tuple[str, Sequence[dict[str, Any]]]] = [("direct", direct_records)]
    if cot_records is not None:
        mode_sets.append(("cot", cot_records))

    for mode, records in mode_sets:
        for model_key in _ordered_models(records):
            for condition in CONDITIONS:
                bucket = [
                    r
                    for r in records
                    if r["model_key"] == model_key and r["condition"] == condition
                ]
                if not bucket:
                    continue
                total = len(bucket)
                strict_correct = sum(1 for r in bucket if bool(r["is_correct"]))
                strict_invalid = sum(1 for r in bucket if not bool(r["is_valid"]))

                relaxed_correct = 0
                recovered_correct = 0
                still_invalid = 0
                for r in bucket:
                    parsed = parse_diagnostic_relaxed(r.get("raw_output"), r["lang"])
                    if not parsed["is_valid"]:
                        still_invalid += 1
                    elif parsed["pred_label"] == r["ground_truth"]:
                        relaxed_correct += 1
                        if not bool(r["is_valid"]):
                            recovered_correct += 1

                strict_acc = (100.0 * strict_correct / total) if total else 0.0
                relaxed_acc = (100.0 * relaxed_correct / total) if total else 0.0
                rows.append(
                    {
                        "mode": mode,
                        "model_key": model_key,
                        "condition": condition,
                        "total": total,
                        "strict_accuracy_pct": round(strict_acc, 4),
                        "strict_invalid": strict_invalid,
                        "diagnostic_relaxed_accuracy_pct": round(relaxed_acc, 4),
                        "diagnostic_recovered_correct": recovered_correct,
                        "diagnostic_still_invalid": still_invalid,
                        "format_penalty_pp": round(relaxed_acc - strict_acc, 4),
                    }
                )
    return pd.DataFrame(rows, columns=list(FORMAT_DIAGNOSTIC_COLUMNS))


# ---------------------------------------------------------------------------
# 4. Step-level CoT trace audit
# ---------------------------------------------------------------------------


def _detect_root_polarity_error(
    raw_output: str, lang: str, case: dict[str, Any] | None
) -> bool:
    """Return True if the CoT trace explicitly assigns the opposite stance to ``chain[0]``."""
    if not case or not isinstance(case.get("chain"), list) or not case["chain"]:
        return False
    root_node = case["chain"][0]
    root_user = root_node.get("user")
    root_rel = root_node.get("rel")
    if not isinstance(root_user, str) or root_rel not in (-1, 1):
        return False

    normalized = unicodedata.normalize("NFC", raw_output)
    user_re = re.compile(rf"\b{re.escape(root_user)}\b")
    pos_re = _ROOT_POS_EN_RE if lang == "en" else _ROOT_POS_TR_RE
    neg_re = _ROOT_NEG_EN_RE if lang == "en" else _ROOT_NEG_TR_RE

    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped or not user_re.search(stripped):
            continue
        # Only inspect the first trace line for the root user; skip final answer lines.
        if re.match(r"^(?:ANSWER|CEVAP)\s*:", stripped, flags=re.IGNORECASE):
            continue
        # Inspect the stance/polarity segment (preferring the last arrow segment if present).
        segment = stripped.split("->")[-1] if "->" in stripped else stripped
        has_pos = bool(pos_re.search(segment))
        has_neg = bool(neg_re.search(segment))
        # Fall back to the whole line if the final segment had no polarity keyword.
        if not has_pos and not has_neg:
            has_pos = bool(pos_re.search(stripped))
            has_neg = bool(neg_re.search(stripped))
        if has_pos and not has_neg:
            return root_rel == -1
        if has_neg and not has_pos:
            return root_rel == 1
        return False
    return False


def classify_cot_error(
    record: dict[str, Any], case: dict[str, Any] | None = None
) -> str:
    """Assign exactly one mutually exclusive audit bucket to an incorrect CoT record."""
    raw_output = record.get("raw_output") or ""
    lang = record["lang"]
    gt = record["ground_truth"]
    is_valid = bool(record["is_valid"])
    hops = int(record.get("hops", 0))

    relaxed = parse_diagnostic_relaxed(raw_output, lang)

    # 1. Strict INVALID, but narrow secondary diagnostic recovers the exact ground truth.
    if not is_valid and relaxed["is_valid"] and relaxed["pred_label"] == gt:
        return "format_or_typo_only_correct_label"

    # 2. Strict INVALID and incomplete/single-line trace.
    non_empty_lines = [line.strip() for line in raw_output.splitlines() if line.strip()]
    arrow_lines = [line for line in non_empty_lines if _ARROW_LINE_RE.search(line)]
    if not is_valid and (len(non_empty_lines) <= 1 or len(arrow_lines) < hops + 1):
        return "incomplete_or_single_line_trace"

    # 3. Root polarity error in the trace.
    if _detect_root_polarity_error(raw_output, lang, case):
        return "root_polarity_error"

    # 4. Complete/valid trace (or relaxed-valid wrong label) with wrong final sign.
    if is_valid or (relaxed["is_valid"] and relaxed["pred_label"] != gt):
        return "intermediate_sign_propagation_error"

    # 5. Any remaining incorrect CoT output.
    return "other_cot_error"


def build_cot_trace_audit(
    cot_records: Sequence[dict[str, Any]],
    dataset_cases: Sequence[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Classify every incorrect CoT record into 5 mutually exclusive audit buckets."""
    cases_by_id = {case["case_id"]: case for case in dataset_cases}
    examples_by_category: dict[str, list[dict[str, Any]]] = {
        cat: [] for cat in COT_AUDIT_CATEGORIES
    }
    rows: list[dict[str, Any]] = []

    for model_key in _ordered_models(cot_records):
        for condition in CONDITIONS:
            bucket = [
                r
                for r in cot_records
                if r["model_key"] == model_key and r["condition"] == condition
            ]
            if not bucket:
                continue
            counts: Counter[str] = Counter()
            incorrect_total = 0
            for r in bucket:
                if bool(r["is_correct"]):
                    continue
                incorrect_total += 1
                category = classify_cot_error(r, cases_by_id.get(r["case_id"]))
                counts[category] += 1
                examples_by_category[category].append(
                    {
                        "model_key": model_key,
                        "condition": condition,
                        "case_id": r["case_id"],
                        "ground_truth": r["ground_truth"],
                        "pred_label": r.get("pred_label"),
                        "is_valid": bool(r["is_valid"]),
                        "hops": r.get("hops"),
                        "negation_count": r.get("negation_count"),
                        "raw_output": r.get("raw_output", ""),
                    }
                )
            row: dict[str, Any] = {
                "model_key": model_key,
                "condition": condition,
            }
            for cat in COT_AUDIT_CATEGORIES:
                row[cat] = int(counts.get(cat, 0))
            row["total_incorrect"] = incorrect_total
            assert (
                sum(row[cat] for cat in COT_AUDIT_CATEGORIES) == incorrect_total
            ), "CoT audit buckets must sum to total_incorrect"
            rows.append(row)

    return (
        pd.DataFrame(rows, columns=list(COT_AUDIT_COLUMNS)),
        examples_by_category,
    )


def write_cot_trace_audit_markdown(
    audit_df: pd.DataFrame,
    examples_by_category: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> Path:
    """Write Markdown summary and unedited examples for the step-level CoT trace audit."""
    lines: list[str] = [
        "# Step-Level CoT Trace Audit (Secondary Diagnostic)",
        "",
        "Every incorrect CoT prediction (`is_correct == False` under strict `src/scorer.py`) "
        "is assigned to exactly one mutually exclusive diagnostic category. "
        "Category sums equal `total_incorrect` for every `model_key x condition`. "
        "Raw outputs are shown unedited.",
        "",
        "## Category Counts per Model x Condition",
        "",
        "| model_key | condition | format_or_typo_only_correct_label | incomplete_or_single_line_trace | root_polarity_error | intermediate_sign_propagation_error | other_cot_error | total_incorrect |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in audit_df.iterrows():
        lines.append(
            f"| {row['model_key']} | {row['condition']} | "
            f"{int(row['format_or_typo_only_correct_label'])} | "
            f"{int(row['incomplete_or_single_line_trace'])} | "
            f"{int(row['root_polarity_error'])} | "
            f"{int(row['intermediate_sign_propagation_error'])} | "
            f"{int(row['other_cot_error'])} | "
            f"{int(row['total_incorrect'])} |"
        )

    totals = {cat: int(audit_df[cat].sum()) for cat in COT_AUDIT_CATEGORIES}
    grand_total = int(audit_df["total_incorrect"].sum())
    lines.append(
        f"| **Total** | **All cells** | "
        f"**{totals['format_or_typo_only_correct_label']}** | "
        f"**{totals['incomplete_or_single_line_trace']}** | "
        f"**{totals['root_polarity_error']}** | "
        f"**{totals['intermediate_sign_propagation_error']}** | "
        f"**{totals['other_cot_error']}** | "
        f"**{grand_total}** |"
    )

    lines.extend(["", "## Representative Unedited CoT Examples per Category"])
    for cat in COT_AUDIT_CATEGORIES:
        exs = examples_by_category.get(cat, [])
        lines.extend(["", f"### `{cat}` (n={len(exs)})"])
        if not exs:
            lines.extend(["", "No examples in this category."])
            continue
        # Pick up to 2 examples, preferring distinct model_keys when available.
        chosen: list[dict[str, Any]] = []
        seen_models: set[str] = set()
        for ex in exs:
            if ex["model_key"] not in seen_models:
                chosen.append(ex)
                seen_models.add(ex["model_key"])
            if len(chosen) == 2:
                break
        if len(chosen) < 2:
            for ex in exs:
                if ex not in chosen:
                    chosen.append(ex)
                if len(chosen) == 2:
                    break
        for idx, ex in enumerate(chosen, start=1):
            lines.extend(
                [
                    "",
                    f"#### Example {idx}: `{ex['model_key']} | {ex['condition']} | {ex['case_id']}`",
                    f"- ground_truth: `{ex['ground_truth']}`; strict pred_label: `{ex['pred_label']}`; "
                    f"is_valid: `{ex['is_valid']}`; hops: `{ex['hops']}`; negation_count: `{ex['negation_count']}`",
                    "- `raw_output` (unedited):",
                    "",
                    "```text",
                    str(ex["raw_output"]),
                    "```",
                ]
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 5. Figure 6: Direct vs. CoT 95% Wilson CIs & Exact McNemar Significance
# ---------------------------------------------------------------------------


def plot_ci_and_significance(
    wilson_df: pd.DataFrame,
    tests_df: pd.DataFrame,
    out_path: Path,
    *,
    baseline_pct: float = 50.0,
) -> Path:
    """Render 300-DPI 2-panel horizontal dot-and-whisker + delta significance plot."""
    direct_df = wilson_df[wilson_df["mode"] == "direct"].copy()
    cot_df = wilson_df[wilson_df["mode"] == "cot"].copy()
    has_cot = not cot_df.empty

    direct_lookup = {
        (row["model_key"], row["condition"]): row
        for _, row in direct_df.iterrows()
    }
    cot_lookup = {
        (row["model_key"], row["condition"]): row
        for _, row in cot_df.iterrows()
    }
    shift_sub = tests_df[tests_df["comparison_group"] == "direct_to_cot_shift"]
    shift_lookup = {
        (row["model_key"], row["pair_label"].split(":")[0].strip()): row
        for _, row in shift_sub.iterrows()
    }

    row_keys: list[tuple[str, str]] = [
        (row["model_key"], row["condition"]) for _, row in direct_df.iterrows()
    ]
    labels = [
        f"{MODEL_DISPLAY_NAMES.get(m, m)}\n{c}" for m, c in row_keys
    ]
    y_pos = np.arange(len(row_keys))[::-1]

    num_rows = max(1, len(row_keys))
    scaled_height = max(6.8, 0.42 * num_rows + 2.2)
    if has_cot:
        fig, (ax_ci, ax_delta) = plt.subplots(
            1,
            2,
            figsize=(max(14.5, 13.0 + 0.15 * num_rows), scaled_height),
            gridspec_kw={"width_ratios": [1.35, 1.0]},
            sharey=True,
        )
    else:
        fig, ax_ci = plt.subplots(
            1, 1, figsize=(max(9.5, 8.5 + 0.12 * num_rows), scaled_height)
        )
        ax_delta = None

    direct_color = "#3B6FB6"
    cot_color = "#D97236"
    offset = 0.16 if has_cot else 0.0

    # Left panel: 95% Wilson CI dot-and-whisker
    d_accs, d_err_lo, d_err_hi = [], [], []
    c_accs, c_err_lo, c_err_hi = [], [], []
    for key in row_keys:
        dr = direct_lookup[key]
        d_acc = float(dr["accuracy_pct"])
        d_accs.append(d_acc)
        d_err_lo.append(max(0.0, d_acc - float(dr["ci_low_pct"])))
        d_err_hi.append(max(0.0, float(dr["ci_high_pct"]) - d_acc))
        if has_cot and key in cot_lookup:
            cr = cot_lookup[key]
            c_acc = float(cr["accuracy_pct"])
            c_accs.append(c_acc)
            c_err_lo.append(max(0.0, c_acc - float(cr["ci_low_pct"])))
            c_err_hi.append(max(0.0, float(cr["ci_high_pct"]) - c_acc))

    ax_ci.axvline(
        baseline_pct,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Majority baseline ({baseline_pct:.1f}%)",
        zorder=1,
    )
    ax_ci.errorbar(
        d_accs,
        y_pos + offset,
        xerr=[d_err_lo, d_err_hi],
        fmt="o",
        color=direct_color,
        ecolor=direct_color,
        elinewidth=1.8,
        capsize=3.5,
        markersize=6.5,
        label="Direct (95% Wilson CI)",
        zorder=3,
    )
    if has_cot and len(c_accs) == len(row_keys):
        ax_ci.errorbar(
            c_accs,
            y_pos - offset,
            xerr=[c_err_lo, c_err_hi],
            fmt="s",
            color=cot_color,
            ecolor=cot_color,
            elinewidth=1.8,
            capsize=3.5,
            markersize=6.2,
            label="CoT (95% Wilson CI)",
            zorder=4,
        )

    # Subtle group dividers between models
    for idx in range(1, len(row_keys)):
        if row_keys[idx][0] != row_keys[idx - 1][0]:
            sep_y = 0.5 * (y_pos[idx] + y_pos[idx - 1])
            ax_ci.axhline(sep_y, color="#CCCCCC", linestyle=":", linewidth=1.0)
            if ax_delta is not None:
                ax_delta.axhline(sep_y, color="#CCCCCC", linestyle=":", linewidth=1.0)

    ax_ci.set_yticks(y_pos)
    ax_ci.set_yticklabels(labels, fontsize=9)
    ax_ci.set_xlim(-2, 102)
    ax_ci.set_xlabel("Primary strict accuracy (%) with 95% Wilson CI", fontsize=10)
    ax_ci.set_title("Primary Accuracy & 95% Wilson Confidence Intervals", fontsize=11, fontweight="bold")
    ax_ci.grid(axis="x", linestyle="-", alpha=0.22)
    ax_ci.spines["top"].set_visible(False)
    ax_ci.spines["right"].set_visible(False)
    ax_ci.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )

    # Right panel: Paired CoT - Direct delta with Exact McNemar significance markers
    if ax_delta is not None:
        deltas = []
        markers = []
        colors = []
        for key in row_keys:
            sr = shift_lookup.get(key)
            delta = float(sr["delta_pp"]) if sr is not None else 0.0
            sig = str(sr["sig_marker"]) if sr is not None else "ns"
            deltas.append(delta)
            markers.append(sig)
            if delta > 0:
                colors.append("#2E7D32")
            elif delta < 0:
                colors.append("#C62828")
            else:
                colors.append("#757575")

        ax_delta.axvline(0.0, color="#333333", linewidth=1.1, zorder=2)
        ax_delta.barh(
            y_pos,
            deltas,
            height=0.52,
            color=colors,
            alpha=0.88,
            zorder=3,
        )
        for yp, delta, sig in zip(y_pos, deltas, markers):
            text = f"{delta:+.1f} pp ({sig})"
            if delta >= 0:
                ax_delta.text(
                    delta + 1.8,
                    yp,
                    text,
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    fontweight="bold" if sig != "ns" else "normal",
                    color="#1B1B1B",
                )
            else:
                ax_delta.text(
                    delta - 1.8,
                    yp,
                    text,
                    va="center",
                    ha="right",
                    fontsize=8.5,
                    fontweight="bold" if sig != "ns" else "normal",
                    color="#1B1B1B",
                )

        max_abs = max((abs(d) for d in deltas), default=50.0)
        limit = max(65.0, max_abs + 28.0)
        ax_delta.set_xlim(-limit, limit)
        ax_delta.set_xlabel("Accuracy change: CoT − Direct (percentage points)", fontsize=10)
        ax_delta.set_title("Paired Shift & Exact McNemar Significance", fontsize=11, fontweight="bold")
        ax_delta.grid(axis="x", linestyle="-", alpha=0.22)
        ax_delta.spines["top"].set_visible(False)
        ax_delta.spines["right"].set_visible(False)
        ax_delta.tick_params(axis="y", left=False)

    fig.suptitle(
        "Statistical Rigor: 95% Wilson CIs and Exact Two-Sided McNemar Tests (* p<0.05, ** p<0.01, *** p<0.001)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
