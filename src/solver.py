"""Deterministic fixed-rule solver for signed reply chains.

Ground truth is computed ONLY from ``case["chain"]``:
- the root node targets ``"TOPIC"`` and its ``rel`` is the root stance ``s_1``;
- every later node replies to the immediately preceding user and its ``rel``
  (``+1`` agree, ``-1`` disagree) multiplies the running stance;
- distractors never contribute to the sign product.

Graph integrity is still checked for duplicate usernames across ``chain`` and
``distractors``; otherwise distractor content is ignored.
"""

from __future__ import annotations

from typing import Any

__all__ = ["solve_case"]


def _validate_rel(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
        raise ValueError(f"{context}: rel must be integer +1 or -1, got {value!r}")
    return value


def _validate_user(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: user must be a non-empty string, got {value!r}")
    return value


def _validate_distractors(case: dict[str, Any], seen_users: set[str]) -> None:
    distractors = case.get("distractors", [])
    if distractors is None:
        return
    if not isinstance(distractors, list):
        raise ValueError("distractors must be a list when present")

    for index, node in enumerate(distractors):
        context = f"distractors[{index}]"
        if not isinstance(node, dict):
            raise ValueError(f"{context}: must be an object containing 'user'")
        user = _validate_user(node.get("user"), context)
        if user in seen_users:
            raise ValueError(f"{context}: duplicate username {user!r}")
        seen_users.add(user)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    """Validate a base case and return its deterministic ground truth.

    Raises ``ValueError`` for any graph-integrity violation.
    """
    if not isinstance(case, dict):
        raise ValueError("case must be a dict")

    chain = case.get("chain")
    if not isinstance(chain, list) or not chain:
        raise ValueError("chain must be a non-empty list")

    seen_users: set[str] = set()
    validated_chain: list[dict[str, Any]] = []

    for index, node in enumerate(chain):
        context = f"chain[{index}]"
        if not isinstance(node, dict):
            raise ValueError(f"{context}: must be an object")

        user = _validate_user(node.get("user"), context)
        if user in seen_users:
            raise ValueError(f"{context}: duplicate username {user!r} in chain")
        seen_users.add(user)

        target = node.get("target")
        if not isinstance(target, str):
            raise ValueError(f"{context}: target must be a string, got {target!r}")

        rel = _validate_rel(node.get("rel"), context)

        if index == 0:
            if target != "TOPIC":
                raise ValueError(
                    f"chain[0]: root target must be 'TOPIC', got {target!r}"
                )
        else:
            previous_user = validated_chain[index - 1]["user"]
            if target != previous_user:
                raise ValueError(
                    f"{context}: target must be previous user {previous_user!r}, "
                    f"got {target!r}"
                )

        validated_chain.append({"user": user, "target": target, "rel": rel})

    query_user = case.get("query_user")
    if not isinstance(query_user, str) or not query_user.strip():
        raise ValueError(f"query_user must be a non-empty string, got {query_user!r}")
    last_user = validated_chain[-1]["user"]
    if query_user != last_user:
        raise ValueError(
            f"query_user must equal last chain user {last_user!r}, got {query_user!r}"
        )

    # Side branches must not reuse any main-chain or side-branch username,
    # but their edges and relations are ignored for ground-truth computation.
    _validate_distractors(case, seen_users)

    sign = 1
    for node in validated_chain:
        sign *= node["rel"]
    negation_count = sum(1 for node in validated_chain[1:] if node["rel"] == -1)

    if sign == 1:
        ground_truth_tr, ground_truth_en = "DESTEK", "FAVOR"
    else:
        ground_truth_tr, ground_truth_en = "KARŞI", "AGAINST"

    return {
        "ground_truth_sign": sign,
        "ground_truth_tr": ground_truth_tr,
        "ground_truth_en": ground_truth_en,
        "negation_count": negation_count,
    }
