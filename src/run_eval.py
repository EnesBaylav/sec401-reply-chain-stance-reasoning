"""Crash-safe, resumable quantized inference runner for the SEC 401.2 benchmark.

Typical Colab T4 usage::

    python src/run_eval.py \\
        --dataset data/pilot_8.json \\
        --model-key qwen25_7b \\
        --quantization 8bit \\
        --prompt-mode direct \\
        --out-dir /content/drive/MyDrive/sec4012_outputs/pilot_v2

Use ``--dry-run`` to validate dataset loading, locked prompt construction,
resume state, and output paths without importing torch/transformers or
requiring a GPU. Dry runs never write JSONL records or ``env_info.json``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # Package import (e.g. ``from src import run_eval``)
    from . import prompts, scorer
except ImportError:  # Direct CLI execution: ``python src/run_eval.py``
    import prompts  # type: ignore[no-redef]
    import scorer  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_REGISTRY: dict[str, str] = {
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "trendyol_7b": "Trendyol/Trendyol-LLM-7B-chat-v4.1.0",
    "qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
    "cosmos_gemma_9b": "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1",
}

DEFAULT_CONDITIONS: tuple[str, ...] = (
    "EN-Ordered",
    "TR-Ordered",
    "TR-Distractor",
)

CONDITION_LANG: dict[str, str] = {
    "EN-Ordered": "en",
    "TR-Ordered": "tr",
    "TR-Distractor": "tr",
}

QUANTIZATION_CHOICES: tuple[str, ...] = ("4bit", "8bit", "fp16")
PROMPT_MODE_CHOICES: tuple[str, ...] = prompts.SUPPORTED_PROMPT_MODES
DEFAULT_QUANTIZATION = "8bit"
DEFAULT_PROMPT_MODE = "direct"

JSONL_RECORD_FIELDS: tuple[str, ...] = (
    "case_id",
    "model_key",
    "model_id",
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
    "latency_sec",
    "timestamp_utc",
    "max_new_tokens",
    "chat_template_system_fallback",
)

_REQUIRED_CASE_STR_FIELDS: tuple[str, ...] = (
    "case_id",
    "ground_truth_en",
    "ground_truth_tr",
    "topic_tr",
    "topic_en",
    "query_user",
    "en_ordered",
    "tr_ordered",
    "tr_distractor",
)


def utc_now() -> str:
    """Return current UTC time in ISO-8601 ``Z`` form."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Dataset, conditions, and message construction
# ---------------------------------------------------------------------------


def normalize_conditions(raw_conditions: Any) -> list[str]:
    """Validate condition names, accepting a string, list, or comma-separated args."""
    if isinstance(raw_conditions, str):
        entries: list[Any] = [raw_conditions]
    elif isinstance(raw_conditions, (list, tuple)):
        entries = list(raw_conditions)
    else:
        raise ValueError("--conditions must be one or more condition names")

    conditions: list[str] = []
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError(f"condition must be a string, got {entry!r}")
        for part in entry.split(","):
            condition = part.strip()
            if not condition:
                continue
            if condition not in prompts.SUPPORTED_CONDITIONS:
                raise ValueError(
                    f"unsupported condition {condition!r}; expected one of "
                    f"{prompts.SUPPORTED_CONDITIONS}"
                )
            if condition in conditions:
                raise ValueError(f"duplicate condition: {condition!r}")
            conditions.append(condition)

    if not conditions:
        raise ValueError("at least one condition is required")
    return conditions


def load_dataset_cases(dataset_path: Path | str) -> list[dict[str, Any]]:
    """Load and minimally validate the ``cases`` list from a dataset JSON file."""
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

    seen_case_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{index}] must be an object")
        for field in _REQUIRED_CASE_STR_FIELDS:
            value = case.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"cases[{index}].{field} must be a non-empty string, got {value!r}"
                )
        for field in ("hop_depth", "negation_count"):
            value = case.get(field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"cases[{index}].{field} must be an integer, got {value!r}"
                )
        if case["hop_depth"] < 1:
            raise ValueError(f"cases[{index}].hop_depth must be >= 1")
        if not 0 <= case["negation_count"] <= case["hop_depth"]:
            raise ValueError(
                f"cases[{index}].negation_count must be between 0 and hop_depth"
            )
        case_id = case["case_id"]
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate case_id in dataset: {case_id!r}")
        seen_case_ids.add(case_id)
        validated.append(case)
    return validated


def _condition_spec(case: dict[str, Any], condition: str) -> dict[str, str]:
    """Map a condition to its case text, topic, language, and label field."""
    if condition == "EN-Ordered":
        return {
            "text": case["en_ordered"],
            "topic": case["topic_en"],
            "lang": "en",
            "ground_truth": case["ground_truth_en"],
        }
    if condition == "TR-Ordered":
        return {
            "text": case["tr_ordered"],
            "topic": case["topic_tr"],
            "lang": "tr",
            "ground_truth": case["ground_truth_tr"],
        }
    if condition == "TR-Distractor":
        return {
            "text": case["tr_distractor"],
            "topic": case["topic_tr"],
            "lang": "tr",
            "ground_truth": case["ground_truth_tr"],
        }
    raise ValueError(f"unsupported condition: {condition!r}")


def build_eval_items(
    cases: list[dict[str, Any]],
    conditions: list[str] | tuple[str, ...],
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> list[dict[str, Any]]:
    """Build one locked, model-independent work item per (case, condition)."""
    if prompt_mode not in PROMPT_MODE_CHOICES:
        raise ValueError(
            f"prompt_mode must be one of {PROMPT_MODE_CHOICES}, "
            f"got {prompt_mode!r}"
        )
    normalized_conditions = normalize_conditions(list(conditions))
    items: list[dict[str, Any]] = []
    for case in cases:
        for condition in normalized_conditions:
            spec = _condition_spec(case, condition)
            messages = prompts.build_messages(
                condition,
                spec["text"],
                spec["topic"],
                case["query_user"],
                prompt_mode=prompt_mode,
            )
            if [message["role"] for message in messages] != ["system", "user"]:
                raise ValueError(
                    f"invalid chat message roles for {case['case_id']} {condition}"
                )
            items.append(
                {
                    "case_id": case["case_id"],
                    "condition": condition,
                    "lang": spec["lang"],
                    "hops": case["hop_depth"],
                    "negation_count": case["negation_count"],
                    "ground_truth": spec["ground_truth"],
                    "messages": messages,
                }
            )
    return items


def _is_system_role_template_error(exc: BaseException) -> bool:
    """Return True only for chat-template errors caused by an unsupported system role."""
    message = str(exc).lower()
    if "system" not in message:
        return False
    type_names = {cls.__name__ for cls in type(exc).__mro__}
    if not (type_names & {"TemplateError", "ValueError"}):
        return False
    return any(
        phrase in message
        for phrase in (
            "system role",
            "system message",
            "system prompt",
            "not supported",
            "unsupported",
            "not allowed",
            "does not support",
            "only supports",
        )
    )


def render_chat_prompt(
    tokenizer: Any, system_prompt: str, user_prompt: str
) -> tuple[str, bool]:
    """Render system+user messages, falling back for Gemma-2-style templates.

    Standard tokenizers keep the exact ``[system, user]`` message layout and
    return ``(rendered_text, False)``. If rendering raises a Jinja
    ``TemplateError`` / ``ValueError`` indicating that the system role is not
    supported, the system prompt is merged into a single user message and
    ``(rendered_text, True)`` is returned. Unrelated exceptions propagate.
    """
    standard_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            standard_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return str(rendered), False
    except Exception as exc:
        if not _is_system_role_template_error(exc):
            raise

    fallback_messages = [
        {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}
    ]
    rendered = tokenizer.apply_chat_template(
        fallback_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return str(rendered), True


# ---------------------------------------------------------------------------
# Crash-safe JSONL checkpointing and resume
# ---------------------------------------------------------------------------


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read valid JSON-object lines, warning and skipping malformed lines."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                print(
                    f"Warning: ignoring malformed JSONL line {line_number} "
                    f"in {path}",
                    file=sys.stderr,
                )
                continue
            if isinstance(record, dict):
                records.append(record)
            else:
                print(
                    f"Warning: ignoring non-object JSONL line {line_number} "
                    f"in {path}",
                    file=sys.stderr,
                )
    return records


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    """Return ``(case_id, condition)`` pairs already checkpointed to disk."""
    completed: set[tuple[str, str]] = set()
    for record in read_jsonl_records(jsonl_path):
        case_id = record.get("case_id")
        condition = record.get("condition")
        if isinstance(case_id, str) and isinstance(condition, str):
            completed.add((case_id, condition))
    return completed


def _ensure_trailing_newline(path: Path) -> None:
    """Add a separator newline after a crash-truncated final JSONL line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        last_byte = handle.read(1)
    if last_byte != b"\n":
        with path.open("ab") as handle:
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    """Append exactly one JSON record, then flush and fsync immediately."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_trailing_newline(path)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def build_record(
    item: dict[str, Any],
    *,
    model_key: str,
    model_id: str,
    raw_output: str,
    input_tokens: int,
    output_tokens: int,
    latency_sec: float,
    max_new_tokens: int,
    quantization: str = DEFAULT_QUANTIZATION,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    chat_template_system_fallback: bool = False,
) -> dict[str, Any]:
    """Build one raw-result record without modifying ``raw_output``."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"quantization must be one of {QUANTIZATION_CHOICES}, "
            f"got {quantization!r}"
        )
    if prompt_mode not in PROMPT_MODE_CHOICES:
        raise ValueError(
            f"prompt_mode must be one of {PROMPT_MODE_CHOICES}, "
            f"got {prompt_mode!r}"
        )
    return {
        "case_id": item["case_id"],
        "model_key": model_key,
        "model_id": model_id,
        "condition": item["condition"],
        "prompt_mode": prompt_mode,
        "quantization": quantization,
        "lang": item["lang"],
        "hops": item["hops"],
        "negation_count": item["negation_count"],
        "ground_truth": item["ground_truth"],
        "raw_output": raw_output,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "latency_sec": float(latency_sec),
        "timestamp_utc": utc_now(),
        "max_new_tokens": int(max_new_tokens),
        "chat_template_system_fallback": bool(chat_template_system_fallback),
    }


# ---------------------------------------------------------------------------
# Output directories and environment metadata
# ---------------------------------------------------------------------------


def prepare_output_dir(out_dir: Path) -> None:
    """Create the output directory and verify that it is writable."""
    out_dir = Path(out_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--out-dir exists but is not a directory: {out_dir}")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".write_probe_", dir=out_dir, delete=True
        ) as probe:
            probe.write(b"")
            probe.flush()
            os.fsync(probe.fileno())
    except OSError as exc:
        raise ValueError(f"output directory is not writable: {out_dir} ({exc})") from exc


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def collect_env_info(
    selected_model_keys: list[str],
    *,
    quantization: str = DEFAULT_QUANTIZATION,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> dict[str, Any]:
    """Collect runtime versions, CUDA device details, exact model IDs, and run config."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"quantization must be one of {QUANTIZATION_CHOICES}, "
            f"got {quantization!r}"
        )
    if prompt_mode not in PROMPT_MODE_CHOICES:
        raise ValueError(
            f"prompt_mode must be one of {PROMPT_MODE_CHOICES}, "
            f"got {prompt_mode!r}"
        )

    torch_version = _package_version("torch")
    cuda_version: str | None = None
    gpu_name: str | None = None
    try:
        import torch

        if torch_version is None:
            torch_version = getattr(torch, "__version__", None)
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        # ``--dry-run`` and local dry checks may not have torch or a GPU.
        pass

    return {
        "python_version": platform.python_version(),
        "torch_version": torch_version,
        "transformers_version": _package_version("transformers"),
        "bitsandbytes_version": _package_version("bitsandbytes"),
        "accelerate_version": _package_version("accelerate"),
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "quantization": quantization,
        "prompt_mode": prompt_mode,
        "model_ids": dict(MODEL_REGISTRY),
        "selected_model_keys": list(selected_model_keys),
        "selected_model_ids": {
            key: MODEL_REGISTRY[key] for key in selected_model_keys
        },
        "updated_utc": utc_now(),
    }


def update_env_info(
    out_dir: Path,
    model_keys: list[str],
    *,
    quantization: str = DEFAULT_QUANTIZATION,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> Path:
    """Write/update ``env_info.json`` atomically inside ``out_dir``."""
    out_dir = Path(out_dir)
    env_path = out_dir / "env_info.json"
    existing: dict[str, Any] = {}
    if env_path.exists():
        try:
            loaded = json.loads(env_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing.update(
        collect_env_info(
            model_keys,
            quantization=quantization,
            prompt_mode=prompt_mode,
        )
    )

    tmp_path = out_dir / ".env_info.json.tmp"
    content = json.dumps(existing, ensure_ascii=False, indent=2) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, env_path)
    return env_path


def update_model_env_info(
    out_dir: Path,
    model_key: str,
    *,
    quantization: str = DEFAULT_QUANTIZATION,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> Path:
    """Write per-model ``env_info_<model_key>.json`` beside ``env_info.json``.

    This preserves run metadata for each model when several models share an
    output directory, without overwriting the combined ``env_info.json``.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model key: {model_key!r}")
    out_dir = Path(out_dir)
    model_env_path = out_dir / f"env_info_{model_key}.json"
    info = collect_env_info(
        [model_key], quantization=quantization, prompt_mode=prompt_mode
    )
    tmp_path = out_dir / f".env_info_{model_key}.json.tmp"
    content = json.dumps(info, ensure_ascii=False, indent=2) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, model_env_path)
    return model_env_path


# ---------------------------------------------------------------------------
# In-memory strict scoring summary (raw JSONL is never modified)
# ---------------------------------------------------------------------------


def score_records_in_memory(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score records in memory and return per-condition summary rows."""
    present_conditions: list[str] = []
    for condition in DEFAULT_CONDITIONS:
        if any(record.get("condition") == condition for record in records):
            present_conditions.append(condition)
    extras = sorted(
        {
            record.get("condition")
            for record in records
            if isinstance(record.get("condition"), str)
            and record.get("condition") not in present_conditions
        }
    )
    present_conditions.extend(extras)

    rows: list[dict[str, Any]] = []
    for condition in present_conditions:
        bucket = [r for r in records if r.get("condition") == condition]
        valid = 0
        invalid = 0
        correct = 0
        for record in bucket:
            lang = record.get("lang")
            if lang not in ("tr", "en"):
                lang = CONDITION_LANG.get(condition, "tr")
            result = scorer.parse_prediction(record.get("raw_output"), lang)
            if result["is_valid"]:
                valid += 1
                if result["pred_label"] == record.get("ground_truth"):
                    correct += 1
            else:
                invalid += 1
        total = len(bucket)
        rows.append(
            {
                "condition": condition,
                "total": total,
                "valid": valid,
                "invalid": invalid,
                "correct": correct,
                "accuracy": (correct / total) if total else 0.0,
            }
        )
    return rows


def print_summary(jsonl_path: Path, model_key: str) -> list[dict[str, Any]]:
    """Print a quick scorer summary table without mutating the raw JSONL."""
    records = read_jsonl_records(Path(jsonl_path))
    rows = score_records_in_memory(records)
    print("")
    print(
        f"Scorer summary for {model_key}: {len(records)} record(s) "
        "(in-memory only; raw JSONL unchanged)"
    )
    if not rows:
        print("  (no records yet)")
        return rows

    print(
        f"{'Condition':<16} {'Total':>5} {'Valid':>5} {'Invalid':>7} "
        f"{'Correct':>7} {'Accuracy':>9}"
    )
    print("-" * 62)
    for row in rows:
        print(
            f"{row['condition']:<16} {row['total']:>5} {row['valid']:>5} "
            f"{row['invalid']:>7} {row['correct']:>7} "
            f"{row['accuracy'] * 100:>8.1f}%"
        )
    total = sum(row["total"] for row in rows)
    valid = sum(row["valid"] for row in rows)
    invalid = sum(row["invalid"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    accuracy = (correct / total * 100.0) if total else 0.0
    print("-" * 62)
    print(
        f"{'ALL':<16} {total:>5} {valid:>5} {invalid:>7} "
        f"{correct:>7} {accuracy:>8.1f}%"
    )
    return rows


# ---------------------------------------------------------------------------
# Model execution and dry-run
# ---------------------------------------------------------------------------


def _load_runtime() -> tuple[Any, Any, Any, Any]:
    """Import GPU inference dependencies lazily so dry runs need no torch."""
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Real inference requires torch, transformers, accelerate, and "
            "bitsandbytes. Install requirements.txt on the GPU runtime, or "
            "use --dry-run for a CPU-only validation."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _split_pending(
    items: list[dict[str, Any]], completed_keys: set[tuple[str, str]]
) -> tuple[list[dict[str, Any]], int]:
    pending: list[dict[str, Any]] = []
    skipped = 0
    for item in items:
        if (item["case_id"], item["condition"]) in completed_keys:
            skipped += 1
        else:
            pending.append(item)
    return pending, skipped


def run_model(
    model_key: str,
    items: list[dict[str, Any]],
    out_dir: Path,
    max_new_tokens: int = 64,
    *,
    quantization: str = DEFAULT_QUANTIZATION,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run or dry-run one model, appending checkpointed records as it goes."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model key: {model_key!r}")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise ValueError(f"max_new_tokens must be an integer, got {max_new_tokens!r}")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"quantization must be one of {QUANTIZATION_CHOICES}, "
            f"got {quantization!r}"
        )
    if prompt_mode not in PROMPT_MODE_CHOICES:
        raise ValueError(
            f"prompt_mode must be one of {PROMPT_MODE_CHOICES}, "
            f"got {prompt_mode!r}"
        )

    out_dir = Path(out_dir)
    model_id = MODEL_REGISTRY[model_key]
    jsonl_path = out_dir / f"{model_key}.jsonl"
    if jsonl_path.exists() and not jsonl_path.is_file():
        raise ValueError(f"output path exists but is not a file: {jsonl_path}")

    completed_keys = load_completed_keys(jsonl_path)
    pending, skipped = _split_pending(items, completed_keys)

    if dry_run:
        print(
            f"[dry-run] model_key={model_key} model_id={model_id} "
            f"quantization={quantization} prompt_mode={prompt_mode} "
            f"messages_validated={len(items)} completed_skipped={skipped} "
            f"pending={len(pending)} output={jsonl_path} "
            f"env_info={out_dir / 'env_info.json'}"
        )
        return {
            "model_key": model_key,
            "model_id": model_id,
            "quantization": quantization,
            "prompt_mode": prompt_mode,
            "validated": len(items),
            "skipped": skipped,
            "pending": len(pending),
            "output_path": str(jsonl_path),
            "dry_run": True,
        }

    if not pending:
        print(
            f"[{model_key}] all {len(items)} planned records are already "
            "completed; skipping model load."
        )
        print_summary(jsonl_path, model_key)
        return {
            "model_key": model_key,
            "model_id": model_id,
            "generated": 0,
            "skipped": skipped,
            "output_path": str(jsonl_path),
            "dry_run": False,
        }

    torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig = _load_runtime()
    model = None
    tokenizer = None
    generated_count = 0
    try:
        if quantization == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
            )
        elif quantization == "8bit":
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
            )
        elif quantization == "fp16":
            # Unquantized half-precision load; ``dtype`` replaces deprecated
            # ``torch_dtype`` in transformers>=4.56.
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float16,
                device_map="auto",
            )
        else:  # pragma: no cover - validated above
            raise ValueError(f"unsupported quantization: {quantization!r}")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise RuntimeError(f"tokenizer for {model_id} has no eos_token_id")
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Clone to avoid mutating shared configs; deterministic greedy decoding.
        generation_config = copy.deepcopy(model.generation_config)
        generation_config.do_sample = False
        generation_config.temperature = None
        generation_config.top_p = None
        generation_config.top_k = None
        generation_config.max_new_tokens = max_new_tokens
        generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config = generation_config
        if hasattr(model, "eval"):
            model.eval()

        print(
            f"[{model_key}] model_id={model_id} quantization={quantization} "
            f"prompt_mode={prompt_mode} pending={len(pending)} "
            f"skipped={skipped}"
        )
        fallback_noted = False
        for position, item in enumerate(pending, start=1):
            system_prompt = item["messages"][0]["content"]
            user_prompt = item["messages"][1]["content"]
            prompt_text, used_system_fallback = render_chat_prompt(
                tokenizer, system_prompt, user_prompt
            )
            if used_system_fallback and not fallback_noted:
                print(
                    f"[{model_key}] chat template rejected the system role; "
                    "merging system prompt into the user message."
                )
                fallback_noted = True
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=False,
            )
            inputs = {
                name: tensor.to(model.device) for name, tensor in inputs.items()
            }
            input_len = int(inputs["input_ids"].shape[1])

            start_time = time.perf_counter()
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    generation_config=generation_config,
                )
            latency_sec = time.perf_counter() - start_time

            # Decode ONLY newly generated tokens; never include the prompt.
            new_tokens = generated_ids[0][input_len:]
            raw_output = tokenizer.decode(
                new_tokens, skip_special_tokens=True
            )
            output_tokens = int(new_tokens.shape[-1])

            record = build_record(
                item,
                model_key=model_key,
                model_id=model_id,
                raw_output=raw_output,
                input_tokens=input_len,
                output_tokens=output_tokens,
                latency_sec=latency_sec,
                max_new_tokens=max_new_tokens,
                quantization=quantization,
                prompt_mode=prompt_mode,
                chat_template_system_fallback=used_system_fallback,
            )
            append_jsonl_record(jsonl_path, record)
            generated_count += 1
            print(
                f"[{model_key}] {position}/{len(pending)} "
                f"{item['case_id']} {item['condition']} "
                f"input_tokens={input_len} output_tokens={output_tokens} "
                f"latency_sec={latency_sec:.3f}",
                flush=True,
            )
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print_summary(jsonl_path, model_key)
    return {
        "model_key": model_key,
        "model_id": model_id,
        "generated": generated_count,
        "skipped": skipped,
        "output_path": str(jsonl_path),
        "dry_run": False,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run crash-safe quantized evaluation for the reply-chain benchmark."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Dataset JSON path (e.g. data/pilot_8.json or data/test_60.json)",
    )
    parser.add_argument(
        "--model-key",
        choices=[*MODEL_REGISTRY.keys(), "all"],
        required=True,
        help=(
            "Model registry key, or 'all' to run every registered model "
            "sequentially"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help=(
            "Directory for <model_key>.jsonl, env_info.json, and "
            "env_info_<model_key>.json"
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum newly generated tokens per prompt (default: 64)",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_CONDITIONS),
        metavar="CONDITION",
        help=(
            "Conditions to run (default: EN-Ordered TR-Ordered TR-Distractor)"
        ),
    )
    parser.add_argument(
        "--quantization",
        choices=list(QUANTIZATION_CHOICES),
        default=DEFAULT_QUANTIZATION,
        help=(
            "Model loading precision: 4bit (NF4), 8bit (bitsandbytes), or fp16 "
            f"(default: {DEFAULT_QUANTIZATION})"
        ),
    )
    parser.add_argument(
        "--prompt-mode",
        choices=list(PROMPT_MODE_CHOICES),
        default=DEFAULT_PROMPT_MODE,
        help=(
            "Prompting mode: direct (single final label, main experiment) or "
            f"cot (brief signed-chain trace, optional extension) "
            f"(default: {DEFAULT_PROMPT_MODE})"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate dataset, message building, resume state, and output "
            "paths without loading weights or requiring a GPU"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be a positive integer")

    model_keys = (
        list(MODEL_REGISTRY.keys())
        if args.model_key == "all"
        else [args.model_key]
    )

    try:
        conditions = normalize_conditions(args.conditions)
        cases = load_dataset_cases(args.dataset)
        items = build_eval_items(
            cases, conditions, prompt_mode=args.prompt_mode
        )
        prepare_output_dir(args.out_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    print(
        f"Dataset: {args.dataset} | cases={len(cases)} | "
        f"conditions={len(conditions)} | planned_prompts={len(items)}"
    )
    print(
        f"Run config: quantization={args.quantization} | "
        f"prompt_mode={args.prompt_mode} | "
        f"max_new_tokens={args.max_new_tokens}"
    )

    if args.dry_run:
        print(
            "[dry-run] Validated dataset loading and locked message building "
            "for every planned prompt."
        )
        for model_key in model_keys:
            try:
                run_model(
                    model_key,
                    items,
                    args.out_dir,
                    args.max_new_tokens,
                    quantization=args.quantization,
                    prompt_mode=args.prompt_mode,
                    dry_run=True,
                )
            except ValueError as exc:
                parser.error(str(exc))
        print(
            "[dry-run] Complete: no weights loaded, no GPU required, "
            "no JSONL records written, no env_info.json written."
        )
        return 0

    try:
        env_path = update_env_info(
            args.out_dir,
            model_keys,
            quantization=args.quantization,
            prompt_mode=args.prompt_mode,
        )
    except OSError as exc:
        parser.error(f"could not write env_info.json: {exc}")
    print(f"Environment info: {env_path}")

    if args.model_key != "all":
        try:
            model_env_path = update_model_env_info(
                args.out_dir,
                args.model_key,
                quantization=args.quantization,
                prompt_mode=args.prompt_mode,
            )
        except (OSError, ValueError) as exc:
            parser.error(f"could not write per-model env_info: {exc}")
        print(f"Model environment info: {model_env_path}")

    for model_key in model_keys:
        try:
            run_model(
                model_key,
                items,
                args.out_dir,
                args.max_new_tokens,
                quantization=args.quantization,
                prompt_mode=args.prompt_mode,
                dry_run=False,
            )
        except RuntimeError as exc:
            parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
