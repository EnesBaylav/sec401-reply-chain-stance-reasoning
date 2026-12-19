"""Strict automatic scorer for locked final-answer labels.

Accepted labels
---------------
- Turkish: ``CEVAP: DESTEK`` or ``CEVAP: KARŞI``
- English: ``ANSWER: FAVOR`` or ``ANSWER: AGAINST``

Matching is case-insensitive with explicit character classes:
- ASCII prefixes/labels accept their upper/lowercase forms.
- The Turkish dotless letter is matched as ``[Iı]`` only. Following Turkish
  casing, ``KARŞI`` and ``karşı`` are valid case variants, while spellings with
  dotted ``İ``/``i`` (for example ``KARŞİ`` or ``karşi``) are rejected.
- NFC normalization prevents decomposed ``I`` + combining dot from bypassing
  the dotless-i rule.
- Trailing word boundaries make labels substring-safe (``FAVORABLE`` and
  ``DESTEKLE`` do not match).

If no valid prefixed label is present, if two different labels are found
(including cross-language conflicts), or if the only label belongs to the other
language, the output is INVALID. Malformed output is never repaired.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

__all__ = [
    "parse_prediction",
    "TR_LABELS",
    "EN_LABELS",
    "ERROR_EMPTY_OUTPUT",
    "ERROR_INVALID_TYPE",
    "ERROR_MISSING_LABEL",
    "ERROR_CONFLICTING_LABELS",
    "ERROR_WRONG_LANGUAGE_LABEL",
]

TR_LABELS = frozenset({"DESTEK", "KARŞI"})
EN_LABELS = frozenset({"FAVOR", "AGAINST"})

ERROR_EMPTY_OUTPUT = "empty_output"
ERROR_INVALID_TYPE = "invalid_output_type"
ERROR_MISSING_LABEL = "missing_label"
ERROR_CONFLICTING_LABELS = "conflicting_labels"
ERROR_WRONG_LANGUAGE_LABEL = "wrong_language_label"

# Explicit per-letter classes avoid locale-unsafe naive lowercasing and avoid
# Python re.IGNORECASE equating dotless ı/I with dotted i/İ.
_TR_ANSWER_RE = re.compile(
    r"\b[Cc][Ee][Vv][Aa][Pp]\s*:\s*"
    r"(?P<label>[Dd][Ee][Ss][Tt][Ee][Kk]|[Kk][Aa][Rr][Şş][Iı])\b"
)
_EN_ANSWER_RE = re.compile(
    r"\b[Aa][Nn][Ss][Ww][Ee][Rr]\s*:\s*"
    r"(?P<label>[Ff][Aa][Vv][Oo][Rr]|[Aa][Gg][Aa][Ii][Nn][Ss][Tt])\b"
)


def _invalid(reason: str) -> dict[str, Any]:
    return {"pred_label": None, "is_valid": False, "error_reason": reason}


def _normalize_lang(lang: str) -> str:
    if not isinstance(lang, str):
        raise ValueError(f"lang must be 'tr' or 'en', got {lang!r}")
    key = lang.strip().lower()
    if key not in ("tr", "en"):
        raise ValueError(f"lang must be 'tr' or 'en', got {lang!r}")
    return key


def _canonical_tr_label(raw_label: str) -> str:
    # Correct Turkish uppercase mapping for the only label containing ı.
    return raw_label.replace("ı", "I").upper()


def parse_prediction(raw_text: str | None, lang: str) -> dict[str, Any]:
    """Parse a raw model output into a strict canonical label or INVALID.

    Args:
        raw_text: Unedited model output (may be empty or ``None``).
        lang: ``"tr"`` or ``"en"`` (case-insensitive).

    Returns:
        ``{"pred_label": str | None, "is_valid": bool, "error_reason": str | None}``
    """
    lang_key = _normalize_lang(lang)

    if raw_text is None:
        return _invalid(ERROR_EMPTY_OUTPUT)
    if not isinstance(raw_text, str):
        return _invalid(ERROR_INVALID_TYPE)
    if not raw_text.strip():
        return _invalid(ERROR_EMPTY_OUTPUT)

    normalized = unicodedata.normalize("NFC", raw_text)

    found: list[tuple[str, str]] = []
    for match in _TR_ANSWER_RE.finditer(normalized):
        found.append(("tr", _canonical_tr_label(match.group("label"))))
    for match in _EN_ANSWER_RE.finditer(normalized):
        found.append(("en", match.group("label").upper()))

    if not found:
        return _invalid(ERROR_MISSING_LABEL)

    distinct_labels = {label for _, label in found}
    if len(distinct_labels) > 1:
        return _invalid(ERROR_CONFLICTING_LABELS)

    label = next(iter(distinct_labels))
    expected_labels = TR_LABELS if lang_key == "tr" else EN_LABELS
    if label not in expected_labels:
        return _invalid(ERROR_WRONG_LANGUAGE_LABEL)

    return {"pred_label": label, "is_valid": True, "error_reason": None}
