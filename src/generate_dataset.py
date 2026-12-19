"""Deterministic pilot/final dataset generator for the reply-chain task.

Usage:
    python src/generate_dataset.py --mode pilot --count 8 --seed 42 --out data/pilot_8.json

Pilot mode also writes ``pilot_8_preview.md`` next to the output JSON.
Final mode enforces the locked 60-case balance (20 per hop depth, 10/10 labels
within each hop depth, varied negation counts 1..hops).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

try:  # Package import (e.g. ``from src import generate_dataset``)
    from . import solver, templates
except ImportError:  # Direct CLI execution: ``python src/generate_dataset.py``
    import solver  # type: ignore[no-redef]
    import templates  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_MODES = ("pilot", "final")
MODE_COUNTS = {"pilot": 8, "final": 60}
SCHEMA_VERSION = "1.0"
ALL_HOPS = (3, 4, 5)

# Pilot specs: (hop_depth, final_sign, negation_count).
# Chosen to give 2/3/3 cases by hop, 4/4 final signs, 4/4 root stances, and
# varied negation counts across all depths.
_PILOT_SPECS: tuple[tuple[int, int, int], ...] = (
    (3, 1, 2),
    (3, -1, 1),
    (4, 1, 1),
    (4, 1, 3),
    (4, -1, 2),
    (5, 1, 2),
    (5, -1, 3),
    (5, -1, 4),
)


def _plan_entry(hop_depth: int, final_sign: int, negation_count: int) -> dict[str, int]:
    if hop_depth not in ALL_HOPS:
        raise ValueError(f"hop_depth must be one of {ALL_HOPS}, got {hop_depth!r}")
    if final_sign not in (-1, 1):
        raise ValueError(f"final_sign must be +1 or -1, got {final_sign!r}")
    if not 1 <= negation_count <= hop_depth:
        raise ValueError(
            f"negation_count for {hop_depth} hops must be in 1..{hop_depth}, "
            f"got {negation_count!r}"
        )
    # final_sign = root_sign * (-1)^negation_count
    root_sign = final_sign * (-1 if negation_count % 2 else 1)
    return {
        "hop_depth": hop_depth,
        "final_sign": final_sign,
        "negation_count": negation_count,
        "root_sign": root_sign,
    }


def build_case_plan(mode: str, count: int | None = None) -> list[dict[str, int]]:
    """Return the deterministic per-case balance plan for ``pilot`` or ``final``."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    expected_count = MODE_COUNTS[mode]
    if count is None:
        count = expected_count
    if count != expected_count:
        raise ValueError(
            f"{mode!r} mode requires count={expected_count}, got {count!r}"
        )

    if mode == "pilot":
        return [_plan_entry(hop, sign, neg) for hop, sign, neg in _PILOT_SPECS]

    # Final: 10 FAVOR + 10 AGAINST per hop depth. Within each sign, negation
    # counts cycle through 1..hop, so every allowed count appears.
    plan: list[dict[str, int]] = []
    for hop in ALL_HOPS:
        for i in range(10):
            plan.append(_plan_entry(hop, 1, 1 + (i % hop)))
            plan.append(_plan_entry(hop, -1, 1 + ((i + 1) % hop)))
    return plan


def _topic_deck(rng: random.Random, count: int) -> list[int]:
    """Seed-shuffled topic indices, using every topic before repeating any."""
    deck: list[int] = []
    while len(deck) < count:
        cycle = list(range(len(templates.TOPICS)))
        rng.shuffle(cycle)
        deck.extend(cycle)
    return deck[:count]


def _chain_stances(chain: list[dict[str, Any]]) -> list[int]:
    stances: list[int] = []
    running = 1
    for node in chain:
        running *= node["rel"]
        stances.append(running)
    return stances


def _distractor_attachment_index(
    chain: list[dict[str, Any]], distractors: list[dict[str, Any]]
) -> int:
    """Index of the main-chain node that the first distractor replies to."""
    if len(distractors) != 2:
        raise ValueError(f"expected exactly 2 distractors, got {len(distractors)}")
    x_target = distractors[0]["target"]
    matches = [i for i, node in enumerate(chain) if node["user"] == x_target]
    if len(matches) != 1:
        raise ValueError(f"distractor target {x_target!r} is not a unique chain user")
    return matches[0]


def _distractor_leaf_sign(
    chain: list[dict[str, Any]], distractors: list[dict[str, Any]]
) -> int:
    """Cumulative stance of the second (leaf) distractor node."""
    attach_index = _distractor_attachment_index(chain, distractors)
    parent_stance = _chain_stances(chain)[attach_index]
    x_node, y_node = distractors
    return parent_stance * x_node["rel"] * y_node["rel"]


def _render_chain(
    chain: list[dict[str, Any]],
    template_indices: list[int],
    topic: str,
    lang: str,
) -> str:
    if len(chain) != len(template_indices):
        raise ValueError("template_indices length must equal chain length")
    lines: list[str] = []
    for index, (node, variant_index) in enumerate(zip(chain, template_indices)):
        relation_type = templates.relation_type_for_node(index, node["rel"])
        target = None if index == 0 else node["target"]
        lines.append(
            templates.render_post(
                relation_type,
                variant_index,
                user=node["user"],
                target=target,
                topic=topic,
                lang=lang,
            )
        )
    return "\n".join(lines)


def _render_tr_with_distractors(
    chain: list[dict[str, Any]],
    template_indices: list[int],
    distractors: list[dict[str, Any]],
    distractor_template_indices: list[int],
    attach_index: int,
    topic_tr: str,
) -> str:
    """Insert distractor X after its target (mid-thread) and Y at the end."""
    if not 0 <= attach_index < len(chain) - 1:
        raise ValueError("first distractor must attach to a non-final chain user")
    main_lines = _render_chain(chain, template_indices, topic_tr, "tr").split("\n")

    x_node, y_node = distractors
    x_line = templates.render_post(
        templates.relation_type_for_node(1, x_node["rel"]),
        distractor_template_indices[0],
        user=x_node["user"],
        target=x_node["target"],
        topic=topic_tr,
        lang="tr",
    )
    y_line = templates.render_post(
        templates.relation_type_for_node(1, y_node["rel"]),
        distractor_template_indices[1],
        user=y_node["user"],
        target=y_node["target"],
        topic=topic_tr,
        lang="tr",
    )

    lines: list[str] = []
    for index, line in enumerate(main_lines):
        lines.append(line)
        if index == attach_index:
            lines.append(x_line)
    lines.append(y_line)  # Y is the last post, immediately before the question.
    return "\n".join(lines)


def _verify_case(case: dict[str, Any]) -> dict[str, Any]:
    """Re-solve and assert full structural/text consistency for one case."""
    case_id = case.get("case_id", "<unknown>")
    solved = solver.solve_case(case)
    for key, value in solved.items():
        assert case.get(key) == value, (
            f"{case_id}: stored {key}={case.get(key)!r} != solver {value!r}"
        )

    assert case["query_user"] == case["chain"][-1]["user"], (
        f"{case_id}: query_user is not final chain user"
    )
    assert case["hop_depth"] == len(case["chain"]) - 1, (
        f"{case_id}: hop_depth does not match chain length"
    )
    assert len(case["distractors"]) == 2, f"{case_id}: expected 2 distractors"
    assert len(case["template_indices"]) == len(case["chain"]), (
        f"{case_id}: chain template index count mismatch"
    )
    assert len(case["distractor_template_indices"]) == 2, (
        f"{case_id}: distractor template index count mismatch"
    )

    topic_tr, topic_en = templates.TOPICS[case["topic_index"]]
    assert (case["topic_tr"], case["topic_en"]) == (topic_tr, topic_en), (
        f"{case_id}: topic fields do not match topic_index"
    )

    # Side-branch structure: X -> earlier non-final chain user; Y -> X.
    x_node, y_node = case["distractors"]
    chain_users = [node["user"] for node in case["chain"]]
    assert x_node["target"] in chain_users, f"{case_id}: X target not in chain"
    attach_index = chain_users.index(x_node["target"])
    assert attach_index < len(chain_users) - 1, (
        f"{case_id}: X must attach before the final chain user (mid-thread)"
    )
    assert y_node["target"] == x_node["user"], f"{case_id}: Y must reply to X"
    leaf_sign = _distractor_leaf_sign(case["chain"], case["distractors"])
    assert leaf_sign == -case["ground_truth_sign"], (
        f"{case_id}: distractor leaf sign must contrast with ground truth"
    )

    # Re-render all three text fields from the locked templates and compare.
    expected_en = _render_chain(
        case["chain"], case["template_indices"], case["topic_en"], "en"
    )
    expected_tr = _render_chain(
        case["chain"], case["template_indices"], case["topic_tr"], "tr"
    )
    expected_tr_distractor = _render_tr_with_distractors(
        case["chain"],
        case["template_indices"],
        case["distractors"],
        case["distractor_template_indices"],
        attach_index,
        case["topic_tr"],
    )
    assert case["en_ordered"] == expected_en, f"{case_id}: en_ordered mismatch"
    assert case["tr_ordered"] == expected_tr, f"{case_id}: tr_ordered mismatch"
    assert case["tr_distractor"] == expected_tr_distractor, (
        f"{case_id}: tr_distractor mismatch"
    )

    main_line_count = len(case["chain"])
    assert len(case["en_ordered"].splitlines()) == main_line_count
    assert len(case["tr_ordered"].splitlines()) == main_line_count
    assert len(case["tr_distractor"].splitlines()) == main_line_count + 2
    return solved


def _generate_case(
    index: int,
    plan_entry: dict[str, int],
    rng: random.Random,
    mode: str,
    topic_index: int,
) -> dict[str, Any]:
    hop = plan_entry["hop_depth"]
    final_sign = plan_entry["final_sign"]
    negation_count = plan_entry["negation_count"]
    root_sign = plan_entry["root_sign"]
    chain_len = hop + 1

    # Unique names for the whole case: chain users + distractor X + distractor Y.
    people = rng.sample(templates.NAMES, chain_len + 2)
    chain_users = people[:chain_len]
    x_user, y_user = people[chain_len], people[chain_len + 1]

    topic_tr, topic_en = templates.TOPICS[topic_index]

    # Main-chain signs: root stance, then exactly `negation_count` negative edges.
    reply_rels = [-1] * negation_count + [1] * (hop - negation_count)
    rng.shuffle(reply_rels)
    chain: list[dict[str, Any]] = [
        {"user": chain_users[0], "target": "TOPIC", "rel": root_sign}
    ]
    for i in range(1, chain_len):
        chain.append(
            {
                "user": chain_users[i],
                "target": chain_users[i - 1],
                "rel": reply_rels[i - 1],
            }
        )

    template_indices = [
        rng.randrange(
            len(templates.TEMPLATES[templates.relation_type_for_node(i, node["rel"])])
        )
        for i, node in enumerate(chain)
    ]

    # Side branch: X replies to a non-final chain user; Y replies to X.
    # Y's derived stance is always -ground_truth_sign so the most recent post
    # in TR-Distractor conflicts with the true target stance.
    attach_index = rng.randrange(chain_len - 1)
    parent_stance = _chain_stances(chain)[attach_index]
    x_sign = final_sign * rng.choice((-1, 1))  # either agrees or conflicts with truth
    rel_x = parent_stance * x_sign
    rel_y = x_sign * (-final_sign)
    distractors: list[dict[str, Any]] = [
        {"user": x_user, "target": chain_users[attach_index], "rel": rel_x},
        {"user": y_user, "target": x_user, "rel": rel_y},
    ]
    distractor_template_indices = [
        rng.randrange(
            len(templates.TEMPLATES[templates.relation_type_for_node(1, node["rel"])])
        )
        for node in distractors
    ]

    en_ordered = _render_chain(chain, template_indices, topic_en, "en")
    tr_ordered = _render_chain(chain, template_indices, topic_tr, "tr")
    tr_distractor = _render_tr_with_distractors(
        chain,
        template_indices,
        distractors,
        distractor_template_indices,
        attach_index,
        topic_tr,
    )

    query_user = chain[-1]["user"]
    solved = solver.solve_case(
        {"chain": chain, "distractors": distractors, "query_user": query_user}
    )
    assert solved["ground_truth_sign"] == final_sign, (
        f"case {index}: solver sign {solved['ground_truth_sign']} != plan {final_sign}"
    )
    assert solved["negation_count"] == negation_count, (
        f"case {index}: solver negation_count != plan {negation_count}"
    )

    case: dict[str, Any] = {
        "case_id": f"{mode}_{index:03d}",
        "mode": mode,
        "hop_depth": hop,
        "topic_index": topic_index,
        "topic_tr": topic_tr,
        "topic_en": topic_en,
        "query_user": query_user,
        "chain": chain,
        "distractors": distractors,
        "template_indices": template_indices,
        "distractor_template_indices": distractor_template_indices,
        **solved,
        "en_ordered": en_ordered,
        "tr_ordered": tr_ordered,
        "tr_distractor": tr_distractor,
    }
    _verify_case(case)
    return case


def validate_dataset_balance(cases: list[dict[str, Any]], mode: str) -> None:
    """Assert exact required hop/label/negation balance for a dataset split."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    assert len(cases) == MODE_COUNTS[mode], (
        f"{mode}: expected {MODE_COUNTS[mode]} cases, got {len(cases)}"
    )

    case_ids = [case["case_id"] for case in cases]
    assert len(set(case_ids)) == len(case_ids), "duplicate case_id values"

    hop_counts = dict(Counter(case["hop_depth"] for case in cases))
    sign_counts = dict(Counter(case["ground_truth_sign"] for case in cases))

    if mode == "pilot":
        assert hop_counts == {3: 2, 4: 3, 5: 3}, f"pilot hop counts: {hop_counts}"
        assert sign_counts == {1: 4, -1: 4}, f"pilot sign counts: {sign_counts}"
    else:
        assert hop_counts == {3: 20, 4: 20, 5: 20}, f"final hop counts: {hop_counts}"
        assert sign_counts == {1: 30, -1: 30}, f"final sign counts: {sign_counts}"
        for hop in ALL_HOPS:
            bucket = [case for case in cases if case["hop_depth"] == hop]
            bucket_signs = dict(
                Counter(case["ground_truth_sign"] for case in bucket)
            )
            assert bucket_signs == {1: 10, -1: 10}, (
                f"final {hop}-hop sign counts: {bucket_signs}"
            )
            neg_counts = {case["negation_count"] for case in bucket}
            assert neg_counts == set(range(1, hop + 1)), (
                f"final {hop}-hop negation counts {sorted(neg_counts)} "
                f"do not cover 1..{hop}"
            )

    for case in cases:
        assert 1 <= case["negation_count"] <= case["hop_depth"], (
            f"{case['case_id']}: negation_count out of range"
        )


def generate_cases(
    mode: str, count: int | None = None, seed: int = 42
) -> list[dict[str, Any]]:
    """Generate, verify, and balance-check all cases for a mode in memory."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    plan = build_case_plan(mode, count)
    rng = random.Random(seed)
    topic_indices = _topic_deck(rng, len(plan))
    cases = [
        _generate_case(index, entry, rng, mode, topic_indices[index - 1])
        for index, entry in enumerate(plan, start=1)
    ]
    validate_dataset_balance(cases, mode)
    for case in cases:
        _verify_case(case)
    return cases


def build_dataset_payload(
    mode: str, count: int | None = None, seed: int = 42
) -> dict[str, Any]:
    cases = generate_cases(mode, count, seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "seed": seed,
        "count": len(cases),
        "cases": cases,
    }


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def render_preview(payload: dict[str, Any]) -> str:
    """Render a readable side-by-side TR/EN pilot preview (pilot payloads only)."""
    if payload.get("mode") != "pilot":
        raise ValueError("preview is only defined for pilot payloads")
    cases = payload["cases"]
    seed = payload["seed"]
    assert len(cases) == MODE_COUNTS["pilot"]

    def count_hop_sign(hop: int, sign: int) -> int:
        return sum(
            1
            for case in cases
            if case["hop_depth"] == hop and case["ground_truth_sign"] == sign
        )

    plus_total = sum(1 for case in cases if case["ground_truth_sign"] == 1)
    minus_total = sum(1 for case in cases if case["ground_truth_sign"] == -1)
    root_plus = sum(1 for case in cases if case["chain"][0]["rel"] == 1)
    root_minus = sum(1 for case in cases if case["chain"][0]["rel"] == -1)
    neg_hist = Counter(case["negation_count"] for case in cases)

    lines: list[str] = [
        "# Pilot Dataset Preview — 8 Base Cases",
        "",
        f"- Mode: `pilot` | Seed: `{seed}` | Cases: `{len(cases)}`",
        "- Scope: pilot only; **not** part of the locked 60-case test set.",
        "- Inspect: each case shows the matched `TR-Ordered` / `EN-Ordered` "
        "posts side by side, then `TR-Distractor` with its two side-branch replies.",
        "",
        "## Balance Summary",
        "",
        "| Hop depth | FAVOR / DESTEK | AGAINST / KARŞI | Total |",
        "|---:|---:|---:|---:|",
    ]
    for hop in ALL_HOPS:
        pos = count_hop_sign(hop, 1)
        neg = count_hop_sign(hop, -1)
        lines.append(f"| {hop} | {pos} | {neg} | {pos + neg} |")
    lines.extend(
        [
            f"| **Total** | **{plus_total}** | **{minus_total}** | "
            f"**{plus_total + minus_total}** |",
            "",
            f"- Root stance balance: {root_plus} support (`+1`) / "
            f"{root_minus} oppose (`-1`).",
            "- Negation count distribution (disagreement edges per main chain): "
            + ", ".join(
                f"{count}×{neg_hist[count]}" for count in sorted(neg_hist)
            )
            + ".",
            "",
            "---",
            "",
        ]
    )

    for number, case in enumerate(cases, start=1):
        chain = case["chain"]
        x_node, y_node = case["distractors"]
        chain_users = [node["user"] for node in chain]
        attach_index = chain_users.index(x_node["target"])
        leaf_sign = _distractor_leaf_sign(chain, case["distractors"])
        sequence = " → ".join(
            f"{node['user']} ({node['rel']:+d})" for node in chain
        )
        sign = case["ground_truth_sign"]

        lines.extend(
            [
                f"## Case {number} — `{case['case_id']}`",
                "",
                f"- **Hop depth:** {case['hop_depth']} "
                f"({len(chain)} posts in the main chain)",
                f"- **Topic (TR / EN):** {case['topic_tr']} / {case['topic_en']}",
                f"- **Query user (target):** {case['query_user']}",
                f"- **Ground truth:** `{case['ground_truth_tr']}` (TR) / "
                f"`{case['ground_truth_en']}` (EN) / sign `{sign:+d}`",
                f"- **Negation count (disagreement edges):** "
                f"{case['negation_count']}",
                f"- **Chain sequence (user and rel):** {sequence}",
                f"- **Template indices:** chain `{case['template_indices']}`, "
                f"distractors `{case['distractor_template_indices']}`",
                "",
                "### `TR-Ordered` and `EN-Ordered` (side by side)",
                "",
                "| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |",
                "|---|---|",
                f"| {_md_cell(case['tr_ordered'])} | "
                f"{_md_cell(case['en_ordered'])} |",
                "",
                "### `TR-Distractor`",
                "",
                "```text",
                case["tr_distractor"],
                "```",
                "",
                f"**Distractor branch:** `{x_node['user']}` replies to "
                f"`{x_node['target']}` (mid-thread, right after that post); "
                f"`{y_node['user']}` replies to `{x_node['user']}` (end of thread). "
                f"Leaf stance: `{leaf_sign:+d}` (opposes ground truth `{sign:+d}`).",
                "",
            ]
        )
        if number < len(cases):
            lines.extend(["---", ""])

    return "\n".join(lines).rstrip() + "\n"


def _write_utf8(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the deterministic pilot or final dataset."
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        required=True,
        help="pilot (8 cases) or final (locked 60-case spec)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="8 for pilot, 60 for final (defaults to the mode's required count)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output JSON path (default: data/<mode>_<count>.json)",
    )
    args = parser.parse_args(argv)

    count = MODE_COUNTS[args.mode] if args.count is None else args.count
    try:
        payload = build_dataset_payload(args.mode, count, args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    cases = payload["cases"]
    out_path = (
        args.out
        if args.out is not None
        else PROJECT_ROOT / "data" / f"{args.mode}_{count}.json"
    )
    _write_utf8(
        out_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"Wrote {out_path} ({len(cases)} cases, mode={args.mode}, seed={args.seed})"
    )

    if args.mode == "pilot":
        preview_path = out_path.parent / "pilot_8_preview.md"
        _write_utf8(preview_path, render_preview(payload))
        print(f"Wrote {preview_path}")

    plus = sum(1 for case in cases if case["ground_truth_sign"] == 1)
    minus = sum(1 for case in cases if case["ground_truth_sign"] == -1)
    hop_summary = {
        hop: sum(1 for case in cases if case["hop_depth"] == hop)
        for hop in ALL_HOPS
    }
    print(
        f"Balance OK: FAVOR/DESTEK={plus}, AGAINST/KARSI={minus}, "
        f"hops={hop_summary}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
