"""Build the self-contained JS data bundle for the static GitHub Pages explorer.

Reads the locked dataset (``data/test_60.json``) and unedited raw JSONL logs
(``results/raw/`` and ``results/raw_cot/``), scores every prediction strictly
with ``src/scorer.py``, computes 95% Wilson CIs via ``src/diagnostics.py``,
and writes ``docs/explorer_data.js`` assigning ``window.EXPLORER_DATA = ...;``.

Usage:
    python src/build_explorer.py \\
        --dataset data/test_60.json \\
        --raw-dir results/raw \\
        --cot-dir results/raw_cot \\
        --out docs/explorer_data.js
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

try:  # Package import (e.g. ``from src import build_explorer``)
    from . import diagnostics, scorer
except ImportError:  # Direct CLI execution: ``python src/build_explorer.py``
    import diagnostics  # type: ignore[no-redef]
    import scorer  # type: ignore[no-redef]

BASELINE_MODELS: tuple[str, ...] = ("qwen25_7b", "trendyol_7b", "qwen3_4b")
OPTIONAL_MODELS: tuple[str, ...] = ("cosmos_gemma_9b",)
CANONICAL_MODELS: tuple[str, ...] = (*BASELINE_MODELS, *OPTIONAL_MODELS)
EXPECTED_MODELS: tuple[str, ...] = CANONICAL_MODELS
MODEL_METADATA: dict[str, dict[str, str]] = {
    "qwen25_7b": {
        "key": "qwen25_7b",
        "label": "Qwen2.5-7B-Instruct",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "role": "Multilingual 7B Baseline",
        "architecture": "Qwen2.5 7B",
    },
    "trendyol_7b": {
        "key": "trendyol_7b",
        "label": "Trendyol-LLM-7B-v4.1",
        "model_id": "Trendyol/Trendyol-LLM-7B-chat-v4.1.0",
        "role": "Turkish-Adapted 7B",
        "architecture": "Qwen2.5 7B (Turkish-adapted)",
    },
    "qwen3_4b": {
        "key": "qwen3_4b",
        "label": "Qwen3-4B-Instruct-2507",
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "role": "Compact 4B Multilingual",
        "architecture": "Qwen3 4B",
    },
    "cosmos_gemma_9b": {
        "key": "cosmos_gemma_9b",
        "label": "Cosmos-Gemma-9B",
        "model_id": "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1",
        "role": "Turkish-Adapted 9B (Gemma-2)",
        "architecture": "Gemma-2 9B",
    },
}
MODEL_DISPLAY_NAMES: dict[str, str] = {
    key: metadata["label"] for key, metadata in MODEL_METADATA.items()
}


def resolve_explorer_models(
    raw_dir: Path | str | None,
    cot_dir: Path | str | None = None,
) -> tuple[str, ...]:
    """Return the baseline 3 models plus any optional model JSONL present."""
    models = list(BASELINE_MODELS)
    for optional_model in OPTIONAL_MODELS:
        filename = f"{optional_model}.jsonl"
        if any(
            directory is not None and (Path(directory) / filename).is_file()
            for directory in (raw_dir, cot_dir)
        ):
            models.append(optional_model)
    return tuple(models)
CONDITIONS: tuple[str, ...] = ("EN-Ordered", "TR-Ordered", "TR-Distractor")
CONDITION_LANG: dict[str, str] = {
    "EN-Ordered": "en",
    "TR-Ordered": "tr",
    "TR-Distractor": "tr",
}


def _load_jsonl_map(
    raw_dir: Path | None, model_key: str
) -> dict[tuple[str, str], dict[str, Any]]:
    """Read ``<raw_dir>/<model_key>.jsonl`` keyed by ``(case_id, condition)``."""
    if raw_dir is None:
        return {}
    path = raw_dir / f"{model_key}.jsonl"
    if not path.is_file():
        return {}
    mapping: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            mapping[(record["case_id"], record["condition"])] = record
    return mapping


def _score_one(
    raw_record: dict[str, Any] | None,
    *,
    condition: str,
    ground_truth: str,
    default_max_tokens: int,
) -> dict[str, Any]:
    lang = CONDITION_LANG[condition]
    if raw_record is None:
        return {
            "pred_label": None,
            "is_valid": False,
            "is_correct": False,
            "error_reason": scorer.ERROR_EMPTY_OUTPUT,
            "output_tokens": 0,
            "max_new_tokens": default_max_tokens,
            "truncated": False,
            "raw_output": "",
        }
    raw_output = raw_record.get("raw_output")
    raw_text = raw_output if isinstance(raw_output, str) else ""
    parsed = scorer.parse_prediction(raw_output, lang)
    is_valid = bool(parsed["is_valid"])
    pred_label = parsed["pred_label"]
    is_correct = is_valid and pred_label == ground_truth
    out_tokens = int(raw_record.get("output_tokens") or 0)
    max_tokens = int(raw_record.get("max_new_tokens") or default_max_tokens)
    return {
        "pred_label": pred_label,
        "is_valid": is_valid,
        "is_correct": is_correct,
        "error_reason": parsed["error_reason"],
        "output_tokens": out_tokens,
        "max_new_tokens": max_tokens,
        "truncated": out_tokens >= max_tokens and max_tokens > 0,
        "raw_output": raw_text,
    }


def build_explorer_payload(
    dataset_path: Path | str,
    raw_dir: Path | str,
    cot_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble the complete JSON-serializable payload for ``docs/index.html``."""
    ds_path = Path(dataset_path)
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    raw_cases: list[dict[str, Any]] = dataset["cases"]

    raw_path = Path(raw_dir)
    cot_path = Path(cot_dir) if cot_dir is not None else None
    models = resolve_explorer_models(raw_path, cot_path)

    direct_maps = {m: _load_jsonl_map(raw_path, m) for m in models}
    cot_maps = {m: _load_jsonl_map(cot_path, m) for m in models}
    has_cot = any(bool(m_map) for m_map in cot_maps.values())

    # Accumulators for summary stats per (mode, model_key, condition)
    summary_counts: dict[tuple[str, str, str], dict[str, int]] = {}
    modes = ("direct", "cot") if has_cot else ("direct",)
    for mode in modes:
        for m in models:
            for c in CONDITIONS:
                summary_counts[(mode, m, c)] = {
                    "correct": 0,
                    "invalid": 0,
                    "total": 0,
                }

    explorer_cases: list[dict[str, Any]] = []
    for case in raw_cases:
        cid = case["case_id"]
        hops = int(case.get("hop_depth", case.get("hops", len(case["chain"]) - 1)))
        gt_by_cond = {
            "EN-Ordered": case["ground_truth_en"],
            "TR-Ordered": case["ground_truth_tr"],
            "TR-Distractor": case["ground_truth_tr"],
        }

        predictions: dict[str, dict[str, dict[str, Any]]] = {"direct": {}, "cot": {}}
        has_distractor_degradation = False
        has_cot_fix = False
        has_cot_regression = False
        has_format_error = False

        for m in models:
            predictions["direct"][m] = {}
            predictions["cot"][m] = {}
            for c in CONDITIONS:
                gt = gt_by_cond[c]
                d_pred = _score_one(
                    direct_maps[m].get((cid, c)),
                    condition=c,
                    ground_truth=gt,
                    default_max_tokens=64,
                )
                predictions["direct"][m][c] = d_pred
                summary_counts[("direct", m, c)]["total"] += 1
                if d_pred["is_correct"]:
                    summary_counts[("direct", m, c)]["correct"] += 1
                if not d_pred["is_valid"]:
                    summary_counts[("direct", m, c)]["invalid"] += 1
                    has_format_error = True

                if has_cot:
                    c_pred = _score_one(
                        cot_maps[m].get((cid, c)),
                        condition=c,
                        ground_truth=gt,
                        default_max_tokens=512,
                    )
                    predictions["cot"][m][c] = c_pred
                    summary_counts[("cot", m, c)]["total"] += 1
                    if c_pred["is_correct"]:
                        summary_counts[("cot", m, c)]["correct"] += 1
                    if not c_pred["is_valid"]:
                        summary_counts[("cot", m, c)]["invalid"] += 1
                        has_format_error = True
                    if (not d_pred["is_correct"]) and c_pred["is_correct"]:
                        has_cot_fix = True
                    if d_pred["is_correct"] and (not c_pred["is_correct"]):
                        has_cot_regression = True

            if (
                predictions["direct"][m]["TR-Ordered"]["is_correct"]
                and not predictions["direct"][m]["TR-Distractor"]["is_correct"]
            ):
                has_distractor_degradation = True

        explorer_cases.append(
            {
                "case_id": cid,
                "hops": hops,
                "negation_count": int(case["negation_count"]),
                "topic_en": case["topic_en"],
                "topic_tr": case["topic_tr"],
                "query_user": case["query_user"],
                "ground_truth_en": case["ground_truth_en"],
                "ground_truth_tr": case["ground_truth_tr"],
                "ground_truth_sign": int(case["ground_truth_sign"]),
                "chain": [
                    {
                        "user": node["user"],
                        "target": node["target"],
                        "rel": int(node["rel"]),
                    }
                    for node in case["chain"]
                ],
                "distractors": [
                    {
                        "user": node["user"],
                        "target": node["target"],
                        "rel": int(node["rel"]),
                    }
                    for node in case.get("distractors", [])
                ],
                "texts": {
                    "EN-Ordered": case["en_ordered"],
                    "TR-Ordered": case["tr_ordered"],
                    "TR-Distractor": case["tr_distractor"],
                },
                "predictions": predictions,
                "has_distractor_degradation": has_distractor_degradation,
                "has_cot_fix": has_cot_fix,
                "has_cot_regression": has_cot_regression,
                "has_format_error": has_format_error,
            }
        )

    summary_stats: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in modes:
        summary_stats[mode] = {}
        for m in models:
            summary_stats[mode][m] = {}
            for c in CONDITIONS:
                counts = summary_counts[(mode, m, c)]
                total = counts["total"]
                correct = counts["correct"]
                acc = (100.0 * correct / total) if total else 0.0
                ci_lo, ci_hi = diagnostics.wilson_ci(correct, total)
                summary_stats[mode][m][c] = {
                    "correct": correct,
                    "total": total,
                    "invalid": counts["invalid"],
                    "accuracy_pct": round(acc, 1),
                    "ci_low_pct": round(ci_lo, 1),
                    "ci_high_pct": round(ci_hi, 1),
                }

    return {
        "meta": {
            "dataset_name": ds_path.name,
            "mode": dataset.get("mode", "final"),
            "seed": dataset.get("seed"),
            "count": len(explorer_cases),
            "has_cot": has_cot,
            "models": [MODEL_METADATA[m] for m in models],
            "conditions": list(CONDITIONS),
            "summary": summary_stats,
        },
        "cases": explorer_cases,
    }


def write_explorer_js(payload: dict[str, Any], out_path: Path | str) -> Path:
    """Serialize ``payload`` into a self-contained ``window.EXPLORER_DATA = ...;`` file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    serialized = serialized.replace("</", "<\\/")
    content = (
        "// Auto-generated by src/build_explorer.py from locked dataset & raw JSONL logs.\n"
        "// Do not edit manually.\n"
        f"window.EXPLORER_DATA = {serialized};\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build docs/explorer_data.js for the static GitHub Pages case explorer."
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
        help="Directory with locked direct raw JSONL logs (default: results/raw)",
    )
    parser.add_argument(
        "--cot-dir",
        type=Path,
        default=Path("results/raw_cot"),
        help="Directory with optional CoT raw JSONL logs (default: results/raw_cot)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/explorer_data.js"),
        help="Output JS data bundle path (default: docs/explorer_data.js)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cot_dir = args.cot_dir if args.cot_dir and args.cot_dir.exists() else None
    payload = build_explorer_payload(args.dataset, args.raw_dir, cot_dir=cot_dir)
    out_file = write_explorer_js(payload, args.out)
    print(
        f"Built {out_file} ({payload['meta']['count']} cases, "
        f"has_cot={payload['meta']['has_cot']}, size={out_file.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
