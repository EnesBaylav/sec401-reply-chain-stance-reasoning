"""Unit tests for the deterministic core, matched templates, prompts, scorer, and pilot."""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import generate_dataset as gd  # noqa: E402
import prompts  # noqa: E402
import run_eval  # noqa: E402
import scorer  # noqa: E402
import solver  # noqa: E402
import templates  # noqa: E402

PILOT_PATH = ROOT / "data" / "pilot_8.json"
PREVIEW_PATH = ROOT / "data" / "pilot_8_preview.md"

EXPECTED_CASE_KEYS = {
    "case_id",
    "mode",
    "hop_depth",
    "topic_index",
    "topic_tr",
    "topic_en",
    "query_user",
    "chain",
    "distractors",
    "template_indices",
    "distractor_template_indices",
    "ground_truth_sign",
    "ground_truth_tr",
    "ground_truth_en",
    "negation_count",
    "en_ordered",
    "tr_ordered",
    "tr_distractor",
}

FORBIDDEN_HEDGES = (
    "maybe",
    "perhaps",
    "possibly",
    "probably",
    "might",
    "could",
    "partially",
    "somewhat",
    "belki",
    "kısmen",
    "sanırım",
    "galiba",
    "muhtemelen",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_chain(
    root_rel: int,
    reply_rels: list[int],
    *,
    distractors: list[dict[str, Any]] | None = None,
    query_user: str | None = None,
) -> dict[str, Any]:
    users = [f"U{i}" for i in range(len(reply_rels) + 1)]
    chain: list[dict[str, Any]] = [
        {"user": users[0], "target": "TOPIC", "rel": root_rel}
    ]
    for index, rel in enumerate(reply_rels, start=1):
        chain.append({"user": users[index], "target": users[index - 1], "rel": rel})
    case: dict[str, Any] = {
        "chain": chain,
        "query_user": users[-1] if query_user is None else query_user,
    }
    if distractors is not None:
        case["distractors"] = distractors
    return case


# ---------------------------------------------------------------------------
# Solver: sign math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "root_rel, reply_rels, expected_sign, expected_neg, expected_tr, expected_en",
    [
        # 3-hop chains (root + 3 replies)
        (1, [1, 1, 1], 1, 0, "DESTEK", "FAVOR"),
        (-1, [1, 1, 1], -1, 0, "KARŞI", "AGAINST"),
        (1, [-1, -1, -1], -1, 3, "KARŞI", "AGAINST"),
        (-1, [-1, -1, -1], 1, 3, "DESTEK", "FAVOR"),
        (1, [-1, 1, -1], 1, 2, "DESTEK", "FAVOR"),
        # 4-hop chains (root + 4 replies)
        (1, [1, 1, 1, 1], 1, 0, "DESTEK", "FAVOR"),
        (-1, [1, -1, -1, 1], -1, 2, "KARŞI", "AGAINST"),
        (1, [-1, -1, -1, -1], 1, 4, "DESTEK", "FAVOR"),
        (-1, [-1, -1, -1, -1], -1, 4, "KARŞI", "AGAINST"),
        # 5-hop chains (root + 5 replies)
        (-1, [1, 1, 1, 1, 1], -1, 0, "KARŞI", "AGAINST"),
        (1, [1, -1, 1, -1, 1], 1, 2, "DESTEK", "FAVOR"),
        (1, [-1, -1, -1, -1, -1], -1, 5, "KARŞI", "AGAINST"),
        (-1, [-1, -1, -1, -1, -1], 1, 5, "DESTEK", "FAVOR"),
    ],
)
def test_solver_sign_product(
    root_rel: int,
    reply_rels: list[int],
    expected_sign: int,
    expected_neg: int,
    expected_tr: str,
    expected_en: str,
) -> None:
    result = solver.solve_case(make_chain(root_rel, reply_rels))
    assert result == {
        "ground_truth_sign": expected_sign,
        "ground_truth_tr": expected_tr,
        "ground_truth_en": expected_en,
        "negation_count": expected_neg,
    }


def test_solver_negation_count_excludes_root_and_is_zero_without_disagreements() -> None:
    result = solver.solve_case(make_chain(-1, [1, 1, 1]))
    assert result["ground_truth_sign"] == -1
    assert result["negation_count"] == 0
    assert result["ground_truth_tr"] == "KARŞI"
    assert result["ground_truth_en"] == "AGAINST"


# ---------------------------------------------------------------------------
# Solver: graph integrity and distractor invariance
# ---------------------------------------------------------------------------


def _root_target_not_topic(case: dict[str, Any]) -> None:
    case["chain"][0]["target"] = case["chain"][1]["user"]


def _later_target_skips_parent(case: dict[str, Any]) -> None:
    case["chain"][2]["target"] = case["chain"][0]["user"]


def _rel_zero(case: dict[str, Any]) -> None:
    case["chain"][1]["rel"] = 0


def _rel_two(case: dict[str, Any]) -> None:
    case["chain"][1]["rel"] = 2


def _rel_float(case: dict[str, Any]) -> None:
    case["chain"][1]["rel"] = 1.0


def _rel_string(case: dict[str, Any]) -> None:
    case["chain"][1]["rel"] = "1"


def _rel_bool(case: dict[str, Any]) -> None:
    case["chain"][1]["rel"] = True


def _duplicate_chain_user(case: dict[str, Any]) -> None:
    case["chain"][2]["user"] = case["chain"][1]["user"]


def _distractor_chain_user_collision(case: dict[str, Any]) -> None:
    case["distractors"][0]["user"] = case["chain"][2]["user"]


def _duplicate_distractor_users(case: dict[str, Any]) -> None:
    case["distractors"][1]["user"] = case["distractors"][0]["user"]


def _query_user_not_last(case: dict[str, Any]) -> None:
    case["query_user"] = case["chain"][1]["user"]


def _query_user_missing(case: dict[str, Any]) -> None:
    del case["query_user"]


def _empty_chain(case: dict[str, Any]) -> None:
    case["chain"] = []


def _non_dict_chain_node(case: dict[str, Any]) -> None:
    case["chain"][1] = "U1"


def _blank_chain_user(case: dict[str, Any]) -> None:
    case["chain"][1]["user"] = "   "


def _distractors_not_list(case: dict[str, Any]) -> None:
    case["distractors"] = {"user": "X", "target": "U0", "rel": 1}


def _distractor_missing_user(case: dict[str, Any]) -> None:
    case["distractors"][0].pop("user")


@pytest.mark.parametrize(
    "mutator",
    [
        _root_target_not_topic,
        _later_target_skips_parent,
        _rel_zero,
        _rel_two,
        _rel_float,
        _rel_string,
        _rel_bool,
        _duplicate_chain_user,
        _distractor_chain_user_collision,
        _duplicate_distractor_users,
        _query_user_not_last,
        _query_user_missing,
        _empty_chain,
        _non_dict_chain_node,
        _blank_chain_user,
        _distractors_not_list,
        _distractor_missing_user,
    ],
)
def test_solver_rejects_invalid_graph(mutator: Any) -> None:
    case = make_chain(
        1,
        [1, -1, 1],
        distractors=[
            {"user": "X", "target": "U0", "rel": -1},
            {"user": "Y", "target": "X", "rel": -1},
        ],
    )
    mutator(case)
    with pytest.raises(ValueError):
        solver.solve_case(case)


def test_solver_distractor_invariance() -> None:
    baseline = solver.solve_case(make_chain(-1, [1, -1, 1]))
    variants = [
        make_chain(-1, [1, -1, 1], distractors=[]),
        make_chain(
            -1,
            [1, -1, 1],
            distractors=[
                {"user": "X", "target": "U0", "rel": -1},
                {"user": "Y", "target": "X", "rel": 1},
            ],
        ),
        make_chain(
            -1,
            [1, -1, 1],
            distractors=[
                {"user": "X", "target": "U1", "rel": 1},
                {"user": "Y", "target": "X", "rel": 1},
            ],
        ),
        make_chain(
            -1,
            [1, -1, 1],
            distractors=[
                {"user": "OtherA", "target": "U2", "rel": 1},
                {"user": "OtherB", "target": "OtherA", "rel": -1},
            ],
        ),
    ]
    for variant in variants:
        assert solver.solve_case(variant) == baseline


# ---------------------------------------------------------------------------
# Matched topics, names, templates
# ---------------------------------------------------------------------------


def test_topics_and_names_are_complete_and_matched() -> None:
    assert len(templates.TOPICS) == 20
    assert len({tr for tr, _ in templates.TOPICS}) == 20
    assert len({en for _, en in templates.TOPICS}) == 20
    for topic_tr, topic_en in templates.TOPICS:
        assert isinstance(topic_tr, str) and topic_tr.strip()
        assert isinstance(topic_en, str) and topic_en.strip()
        assert topic_tr != topic_en
        assert not topic_tr.endswith(".")
        assert not topic_en.endswith(".")

    assert templates.NAMES == (
        "Ali",
        "Burak",
        "Can",
        "Deniz",
        "Ece",
        "Furkan",
        "Selin",
        "Mert",
        "Zeynep",
        "Kerem",
    )
    assert len(set(templates.NAMES)) == 10

    # Topics with proper place names keep capitalization; common-noun starts
    # are lowercase so mid-sentence rendering is natural in both languages.
    assert templates.TOPICS[0] == ("Kuzey Park bisiklet yolu", "North Park bike lane")
    assert templates.TOPICS[1][0].startswith("kütüphane ")
    assert templates.TOPICS[1][1].startswith("library ")


def test_templates_have_five_matched_pairs_per_relation_type() -> None:
    assert templates.RELATION_TYPES == (
        "root_plus",
        "root_minus",
        "reply_plus",
        "reply_minus",
    )
    assert set(templates.TEMPLATES) == set(templates.RELATION_TYPES)

    for relation_type in templates.RELATION_TYPES:
        pairs = templates.TEMPLATES[relation_type]
        assert len(pairs) == 5
        for tr_template, en_template in pairs:
            assert isinstance(tr_template, str) and isinstance(en_template, str)
            assert "{user}" in tr_template and "{user}" in en_template
            assert "{topic}" in tr_template and "{topic}" in en_template
            assert tr_template.endswith(".") and en_template.endswith(".")
            if relation_type.startswith("reply_"):
                assert "{target}" in tr_template and "{target}" in en_template
            else:
                assert "{target}" not in tr_template
                assert "{target}" not in en_template
            for hedge in FORBIDDEN_HEDGES:
                assert hedge not in tr_template.casefold(), (relation_type, tr_template)
                assert hedge not in en_template.casefold(), (relation_type, en_template)


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_render_post_fills_placeholders_for_every_combination(lang: str) -> None:
    for relation_type in templates.RELATION_TYPES:
        for variant_index in range(5):
            for topic_tr, topic_en in templates.TOPICS:
                topic = topic_tr if lang == "tr" else topic_en
                for user, target in (("Ali", "Burak"), ("Zeynep", "Deniz")):
                    rendered = templates.render_post(
                        relation_type,
                        variant_index,
                        user=user,
                        target=None if relation_type.startswith("root_") else target,
                        topic=topic,
                        lang=lang,
                    )
                    assert "{" not in rendered and "}" not in rendered
                    assert rendered.startswith(f"{user}: ")
                    raw_template = templates.TEMPLATES[relation_type][variant_index][
                        0 if lang == "tr" else 1
                    ]
                    body_template = raw_template.split(": ", 1)[1]
                    expected_topic = (
                        templates.capitalize_tr(topic)
                        if lang == "tr" and body_template.startswith("{topic}")
                        else topic
                    )
                    assert expected_topic in rendered
                    if relation_type.startswith("reply_"):
                        assert target in rendered


def test_capitalize_tr_maps_all_turkish_initials() -> None:
    expected = {
        "i": "İ",
        "ı": "I",
        "ç": "Ç",
        "ğ": "Ğ",
        "ö": "Ö",
        "ş": "Ş",
        "ü": "Ü",
    }
    for lower, upper in expected.items():
        assert templates.capitalize_tr(f"{lower}deneme") == f"{upper}deneme"
        assert templates.capitalize_tr(f"{lower}deneme")[0].isupper()
    assert templates.capitalize_tr("işıklandırma") == "İşıklandırma"
    assert templates.capitalize_tr("ılık su") == "Ilık su"
    assert templates.capitalize_tr("zaten Büyük") == "Zaten Büyük"
    assert templates.capitalize_tr("") == ""
    with pytest.raises(ValueError):
        templates.capitalize_tr(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "topic, expected_initial",
    [
        ("işıklandırma projesi", "İ"),
        ("ılık su istasyonu", "I"),
        ("çalışma odası", "Ç"),
        ("ğürültü panosu", "Ğ"),
        ("öğrenci salonu", "Ö"),
        ("şeffaf bütçe panosu", "Ş"),
        ("ücretsiz servis", "Ü"),
        ("kütüphane kitap iade kutusu", "K"),
    ],
)
def test_turkish_post_body_uses_turkish_safe_initial_capital(
    topic: str, expected_initial: str
) -> None:
    line = templates.render_post(
        "root_plus", 0, user="Kerem", topic=topic, lang="tr"
    )
    prefix = "Kerem: "
    assert line.startswith(prefix)
    body = line[len(prefix) :]
    assert body[0] == expected_initial
    assert body[0].isupper()
    assert body == f"{expected_initial}{topic[1:]} fikrini destekliyorum."


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_every_rendered_post_body_starts_with_uppercase(lang: str) -> None:
    for relation_type in templates.RELATION_TYPES:
        for variant_index in range(5):
            for topic_tr, topic_en in templates.TOPICS:
                topic = topic_tr if lang == "tr" else topic_en
                for user, target in (("Ali", "Burak"), ("Zeynep", "Deniz")):
                    line = templates.render_post(
                        relation_type,
                        variant_index,
                        user=user,
                        target=None if relation_type.startswith("root_") else target,
                        topic=topic,
                        lang=lang,
                    )
                    prefix = f"{user}: "
                    assert line.startswith(prefix)
                    body = line[len(prefix) :]
                    assert body and body[0].isupper(), (
                        lang,
                        relation_type,
                        variant_index,
                        topic,
                        line,
                    )


def test_render_post_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        templates.render_post("unknown", 0, user="Ali", topic="x", lang="en")
    with pytest.raises(ValueError):
        templates.render_post("root_plus", 5, user="Ali", topic="x", lang="en")
    with pytest.raises(ValueError):
        templates.render_post("root_plus", 0, user="Ali", topic="x", lang="de")
    with pytest.raises(ValueError):
        templates.render_post("reply_plus", 0, user="Ali", topic="x", lang="en")
    with pytest.raises(ValueError):
        templates.render_post("root_plus", True, user="Ali", topic="x", lang="en")


# ---------------------------------------------------------------------------
# Locked prompts
# ---------------------------------------------------------------------------


def test_en_ordered_prompt_structure_and_labels() -> None:
    text = (
        "Ali: I support the North Park bike lane.\n"
        "Burak: I disagree with Ali about the North Park bike lane."
    )
    messages = prompts.build_messages(
        "EN-Ordered", text, "North Park bike lane", "Burak"
    )
    assert [message["role"] for message in messages] == ["system", "user"]
    system, user = messages[0]["content"], messages[1]["content"]
    combined = system + "\n" + user

    assert "Do not use outside knowledge." in system
    assert "Ignore replies that are not part of the chain leading to the query user." in system
    assert text in user
    assert 'Topic: North Park bike lane' in user
    assert 'what is Burak\'s final stance toward the topic "North Park bike lane"?' in user
    assert "Do NOT write explanations, reasoning steps, or extra sentences." in user
    assert (
        "Start immediately with a single line in this exact format: "
        "`ANSWER: FAVOR` or `ANSWER: AGAINST`."
    ) in user
    assert "ANSWER: FAVOR" in user
    assert "ANSWER: AGAINST" in user
    # Direct mode must not ask for a reasoning trace.
    assert "User -> Target" not in combined
    assert "Briefly trace" not in combined
    for turkish_marker in ("CEVAP:", "DESTEK", "KARŞI", "Yalnızca"):
        assert turkish_marker not in combined


@pytest.mark.parametrize("condition", ["TR-Ordered", "TR-Distractor"])
def test_turkish_prompt_structure_and_labels(condition: str) -> None:
    text = (
        "Ali: Kuzey Park bisiklet yolu fikrini destekliyorum.\n"
        "Burak: Ali ile Kuzey Park bisiklet yolu konusunda aynı fikirde değilim.\n"
        "Selin: Kuzey Park bisiklet yolu konusunda Burak ile aynı fikirdeyim.\n"
        "Mert: Selin ile Kuzey Park bisiklet yolu konusunda aynı fikirde değilim."
    )
    messages = prompts.build_messages(
        condition, text, "Kuzey Park bisiklet yolu", "Burak"
    )
    assert [message["role"] for message in messages] == ["system", "user"]
    system, user = messages[0]["content"], messages[1]["content"]
    combined = system + "\n" + user

    assert "Dış bilgi kullanma." in system
    assert "Sorgu kullanıcısına giden zincire ait olmayan yanıtları dikkate alma." in system
    assert text in user
    assert "Konu: Kuzey Park bisiklet yolu" in user
    assert 'Burak kullanıcısının "Kuzey Park bisiklet yolu" konusuna yönelik nihai tutumu nedir?' in user
    assert "Açıklama, adım veya ek cümle yazma." in user
    assert (
        "Yanıtın yalnızca tek bir satır olsun ve doğrudan şu biçimde başlasın: "
        "`CEVAP: DESTEK` veya `CEVAP: KARŞI`."
    ) in user
    assert "Yanıtında `CEVAP:` ön ekini mutlaka kullan." in user
    assert "CEVAP: DESTEK" in user
    assert "CEVAP: KARŞI" in user
    # Direct mode must not ask for a reasoning trace.
    assert "Kullanıcı -> Hedef" not in combined
    assert "kısaca izle" not in combined
    for english_marker in ("ANSWER:", "FAVOR", "AGAINST", "Output exactly"):
        assert english_marker not in combined


def test_turkish_conditions_share_identical_system_prompt() -> None:
    text = "Ali: Kuzey Park bisiklet yolu fikrini destekliyorum."
    ordered = prompts.build_messages("TR-Ordered", text, "Kuzey Park bisiklet yolu", "Ali")
    distractor = prompts.build_messages(
        "TR-Distractor", text, "Kuzey Park bisiklet yolu", "Ali"
    )
    assert ordered[0] == distractor[0]
    assert ordered[1] == distractor[1]


def test_build_messages_defaults_to_direct_for_backwards_compatibility() -> None:
    text = "Ali: Kuzey Park bisiklet yolu fikrini destekliyorum."
    for condition in prompts.SUPPORTED_CONDITIONS:
        four_arg = prompts.build_messages(
            condition, text, "Kuzey Park bisiklet yolu", "Ali"
        )
        explicit = prompts.build_messages(
            condition,
            text,
            "Kuzey Park bisiklet yolu",
            "Ali",
            prompt_mode="direct",
        )
        assert four_arg == explicit


def test_cot_prompt_keeps_system_prompt_and_adds_structured_trace() -> None:
    en_text = "Ali: I support the North Park bike lane."
    en_direct = prompts.build_messages(
        "EN-Ordered", en_text, "North Park bike lane", "Burak"
    )
    en_cot = prompts.build_messages(
        "EN-Ordered", en_text, "North Park bike lane", "Burak", prompt_mode="cot"
    )
    assert en_cot[0] == en_direct[0]
    assert en_cot[1]["content"] != en_direct[1]["content"]
    en_system, en_user = en_cot[0]["content"], en_cot[1]["content"]
    en_combined = en_system + "\n" + en_user
    assert "User -> Target -> (+1/-1) -> Stance" in en_user
    assert "Ignore side branches that do not lead to Burak." in en_user
    assert "Do NOT write `ANSWER:` anywhere earlier." in en_user
    assert (
        "Finish with a single final line: `ANSWER: FAVOR` or `ANSWER: AGAINST`."
    ) in en_user
    assert "Do NOT write explanations, reasoning steps, or extra sentences." not in en_user
    for turkish_marker in ("CEVAP:", "DESTEK", "KARŞI", "Kullanıcı -> Hedef"):
        assert turkish_marker not in en_combined

    tr_text = "Ali: Kuzey Park bisiklet yolu fikrini destekliyorum."
    for condition in ("TR-Ordered", "TR-Distractor"):
        tr_direct = prompts.build_messages(
            condition, tr_text, "Kuzey Park bisiklet yolu", "Burak"
        )
        tr_cot = prompts.build_messages(
            condition,
            tr_text,
            "Kuzey Park bisiklet yolu",
            "Burak",
            prompt_mode="cot",
        )
        assert tr_cot[0] == tr_direct[0]
        assert tr_cot[1]["content"] != tr_direct[1]["content"]
        tr_system, tr_user = tr_cot[0]["content"], tr_cot[1]["content"]
        tr_combined = tr_system + "\n" + tr_user
        assert "Kullanıcı -> Hedef -> (+1/-1) -> Tutum" in tr_user
        assert (
            "Burak kullanıcısına giden zincire ait olmayan yan dalları dikkate alma."
            in tr_user
        )
        assert "Son satırdan önce hiçbir yerde `CEVAP:` yazma." in tr_user
        assert (
            "Yanıtı tek bir son satırla bitir: `CEVAP: DESTEK` veya `CEVAP: KARŞI`."
            in tr_user
        )
        assert "Açıklama, adım veya ek cümle yazma." not in tr_user
        for english_marker in (
            "ANSWER:",
            "FAVOR",
            "AGAINST",
            "User -> Target",
        ):
            assert english_marker not in tr_combined


@pytest.mark.parametrize(
    "overrides",
    [
        {"condition": "en-ordered"},
        {"condition": "TR-ordered"},
        {"condition": "pilot"},
        {"text": ""},
        {"text": "   "},
        {"topic": ""},
        {"query_user": ""},
        {"query_user": None},
        {"prompt_mode": ""},
        {"prompt_mode": "chain"},
        {"prompt_mode": None},
    ],
)
def test_build_messages_rejects_invalid_inputs(overrides: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {
        "condition": "EN-Ordered",
        "text": "Ali: I support the topic.",
        "topic": "the topic",
        "query_user": "Ali",
    }
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        prompts.build_messages(**kwargs)


# ---------------------------------------------------------------------------
# Strict scorer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lang, raw_text, expected_label",
    [
        ("tr", "CEVAP: DESTEK", "DESTEK"),
        ("tr", "CEVAP: KARŞI", "KARŞI"),
        ("tr", "cevap: destek", "DESTEK"),
        ("tr", "Cevap: Karşı", "KARŞI"),
        ("tr", "CEVAP: karşı", "KARŞI"),
        ("tr", "CEVAP :  KARŞI", "KARŞI"),
        ("tr", "Kısa gerekçe.\nCEVAP: KARŞI.", "KARŞI"),
        ("tr", "cevap: karŞı", "KARŞI"),
        ("en", "ANSWER: FAVOR", "FAVOR"),
        ("en", "ANSWER: AGAINST", "AGAINST"),
        ("en", "answer: favor", "FAVOR"),
        ("en", "Answer: Against", "AGAINST"),
        ("en", "Reasoning first.\nANSWER: FAVOR.", "FAVOR"),
        ("en", "ANSWER:\nAGAINST", "AGAINST"),
        ("TR", "CEVAP: DESTEK", "DESTEK"),
        ("EN", "answer: against", "AGAINST"),
    ],
)
def test_scorer_accepts_only_valid_prefixed_labels(
    lang: str, raw_text: str, expected_label: str
) -> None:
    assert scorer.parse_prediction(raw_text, lang) == {
        "pred_label": expected_label,
        "is_valid": True,
        "error_reason": None,
    }


@pytest.mark.parametrize(
    "lang, raw_text, expected_reason",
    [
        # Missing prefix / malformed labels
        ("tr", "DESTEK", "missing_label"),
        ("tr", "KARŞI", "missing_label"),
        ("tr", "CEVAP DESTEK", "missing_label"),
        ("tr", "CEVAP: DESTEKLE", "missing_label"),
        ("tr", "CEVAP: KARŞIYIM", "missing_label"),
        ("tr", "XCEVAP: DESTEK", "missing_label"),
        ("tr", "CEVAP: DESTEK_1", "missing_label"),
        ("en", "FAVOR", "missing_label"),
        ("en", "ANSWER FAVOR", "missing_label"),
        ("en", "ANSWER: FAVORABLE", "missing_label"),
        ("en", "ANSWER: AGAINSTX", "missing_label"),
        ("en", "ANSWER: FAVOR_1", "missing_label"),
        ("en", "XANSWER: FAVOR", "missing_label"),
        # Conflicting labels
        ("tr", "CEVAP: DESTEK\nCEVAP: KARŞI", "conflicting_labels"),
        ("tr", "CEVAP: KARŞI\nANSWER: FAVOR", "conflicting_labels"),
        ("en", "ANSWER: FAVOR\nANSWER: AGAINST", "conflicting_labels"),
        ("en", "ANSWER: FAVOR\nCEVAP: KARŞI", "conflicting_labels"),
        # Wrong language label only
        ("tr", "ANSWER: FAVOR", "wrong_language_label"),
        ("en", "CEVAP: DESTEK", "wrong_language_label"),
        # Empty / missing
        ("tr", "", "empty_output"),
        ("tr", "   \n\t", "empty_output"),
        ("tr", None, "empty_output"),
        ("en", "", "empty_output"),
        ("en", "   ", "empty_output"),
        ("en", None, "empty_output"),
    ],
)
def test_scorer_rejects_invalid_outputs(
    lang: str, raw_text: str | None, expected_reason: str
) -> None:
    assert scorer.parse_prediction(raw_text, lang) == {
        "pred_label": None,
        "is_valid": False,
        "error_reason": expected_reason,
    }


@pytest.mark.parametrize(
    "raw_text",
    [
        "CEVAP: KARŞİ",  # dotted capital İ (wrong letter)
        "CEVAP: karşi",  # dotted lowercase i (wrong letter)
        "CEVAP: KARŞİ.",
        "CEVAP: karşi",
    ],
)
def test_scorer_turkish_dotless_i_is_not_confused_with_dotted_i(raw_text: str) -> None:
    assert scorer.parse_prediction(raw_text, "tr")["is_valid"] is False


def test_scorer_normalizes_decomposed_dotted_i_and_rejects_it() -> None:
    composed_invalid = "CEVAP: KARŞİ"
    decomposed_invalid = unicodedata.normalize("NFD", composed_invalid)
    assert decomposed_invalid != composed_invalid
    assert scorer.parse_prediction(composed_invalid, "tr")["is_valid"] is False
    assert scorer.parse_prediction(decomposed_invalid, "tr") == {
        "pred_label": None,
        "is_valid": False,
        "error_reason": "missing_label",
    }


def test_scorer_non_string_type_is_invalid() -> None:
    assert scorer.parse_prediction(123, "tr") == {  # type: ignore[arg-type]
        "pred_label": None,
        "is_valid": False,
        "error_reason": "invalid_output_type",
    }


def test_scorer_rejects_unsupported_language() -> None:
    with pytest.raises(ValueError):
        scorer.parse_prediction("CEVAP: DESTEK", "de")
    with pytest.raises(ValueError):
        scorer.parse_prediction("ANSWER: FAVOR", "")


@pytest.mark.parametrize(
    "lang, raw_text, expected_label",
    [
        (
            "en",
            "Ali -> - -> (+1) -> FAVOR\n"
            "Burak -> Ali -> (-1) -> AGAINST\n"
            "Selin -> Burak -> (+1) -> AGAINST\n"
            "ANSWER: AGAINST",
            "AGAINST",
        ),
        (
            "tr",
            "Ali -> - -> (+1) -> DESTEK\n"
            "Burak -> Ali -> (-1) -> KARŞI\n"
            "Selin -> Burak -> (+1) -> KARŞI\n"
            "CEVAP: KARŞI",
            "KARŞI",
        ),
        (
            "en",
            "User -> Target -> (+1/-1) -> Stance\n"
            "Ali -> - -> (+1) -> FAVOR\n"
            "Burak -> Ali -> (-1) -> AGAINST\n"
            "The trace mentions both FAVOR and AGAINST as intermediate stances.\n"
            "Final:\nANSWER: FAVOR",
            "FAVOR",
        ),
        (
            "tr",
            "Kullanıcı -> Hedef -> (+1/-1) -> Tutum\n"
            "Ali -> - -> (+1) -> DESTEK\n"
            "Burak -> Ali -> (-1) -> KARŞI\n"
            "CEVAP: DESTEK",
            "DESTEK",
        ),
    ],
)
def test_scorer_parses_multiline_cot_with_intermediate_label_words(
    lang: str, raw_text: str, expected_label: str
) -> None:
    assert scorer.parse_prediction(raw_text, lang) == {
        "pred_label": expected_label,
        "is_valid": True,
        "error_reason": None,
    }


@pytest.mark.parametrize(
    "lang, raw_text",
    [
        (
            "en",
            "Ali -> - -> (+1) -> FAVOR\n"
            "Burak -> Ali -> (-1) -> AGAINST\n"
            "ANSWER: FAVOR\n"
            "ANSWER: AGAINST",
        ),
        (
            "tr",
            "Ali -> - -> (+1) -> DESTEK\n"
            "Burak -> Ali -> (-1) -> KARŞI\n"
            "CEVAP: DESTEK\n"
            "CEVAP: KARŞI",
        ),
        (
            "en",
            "Ali -> - -> (+1) -> FAVOR\n"
            "ANSWER: FAVOR\n"
            "CEVAP: KARŞI",
        ),
    ],
)
def test_scorer_still_rejects_double_final_label_conflicts_in_cot(
    lang: str, raw_text: str
) -> None:
    assert scorer.parse_prediction(raw_text, lang) == {
        "pred_label": None,
        "is_valid": False,
        "error_reason": "conflicting_labels",
    }


def test_scorer_does_not_accept_bare_cot_words_without_final_prefix() -> None:
    raw_tr = "Ali -> - -> (+1) -> DESTEK\nBurak -> Ali -> (-1) -> KARŞI\n"
    assert scorer.parse_prediction(raw_tr, "tr") == {
        "pred_label": None,
        "is_valid": False,
        "error_reason": "missing_label",
    }
    raw_en = "Ali -> - -> (+1) -> FAVOR\nBurak -> Ali -> (-1) -> AGAINST\n"
    assert scorer.parse_prediction(raw_en, "en") == {
        "pred_label": None,
        "is_valid": False,
        "error_reason": "missing_label",
    }


# ---------------------------------------------------------------------------
# Generator plans, balance, and pilot dataset
# ---------------------------------------------------------------------------


def test_pilot_plan_matches_required_balance() -> None:
    plan = gd.build_case_plan("pilot", 8)
    assert len(plan) == 8
    assert dict(Counter(entry["hop_depth"] for entry in plan)) == {3: 2, 4: 3, 5: 3}
    assert dict(Counter(entry["final_sign"] for entry in plan)) == {1: 4, -1: 4}
    assert dict(Counter(entry["root_sign"] for entry in plan)) == {1: 4, -1: 4}
    for entry in plan:
        hop = entry["hop_depth"]
        neg = entry["negation_count"]
        assert 1 <= neg <= hop
        assert entry["root_sign"] * (-1 if neg % 2 else 1) == entry["final_sign"]


def test_final_plan_matches_required_balance() -> None:
    plan = gd.build_case_plan("final", 60)
    assert len(plan) == 60
    assert dict(Counter(entry["hop_depth"] for entry in plan)) == {
        3: 20,
        4: 20,
        5: 20,
    }
    assert dict(Counter(entry["final_sign"] for entry in plan)) == {1: 30, -1: 30}
    for hop in (3, 4, 5):
        bucket = [entry for entry in plan if entry["hop_depth"] == hop]
        assert len(bucket) == 20
        assert dict(Counter(entry["final_sign"] for entry in bucket)) == {1: 10, -1: 10}
        assert {entry["negation_count"] for entry in bucket} == set(range(1, hop + 1))
        for entry in bucket:
            neg = entry["negation_count"]
            assert 1 <= neg <= hop
            assert entry["root_sign"] * (-1 if neg % 2 else 1) == entry["final_sign"]


def test_plan_rejects_wrong_mode_or_count() -> None:
    with pytest.raises(ValueError):
        gd.build_case_plan("pilot", 7)
    with pytest.raises(ValueError):
        gd.build_case_plan("final", 8)
    with pytest.raises(ValueError):
        gd.build_case_plan("dev", 8)


@pytest.fixture(scope="module")
def pilot_payload() -> dict[str, Any]:
    assert PILOT_PATH.is_file(), (
        "data/pilot_8.json missing; run python src/generate_dataset.py "
        "--mode pilot --count 8 --seed 42 --out data/pilot_8.json first"
    )
    return json.loads(PILOT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pilot_cases(pilot_payload: dict[str, Any]) -> list[dict[str, Any]]:
    return pilot_payload["cases"]


def test_pilot_payload_balance_and_plan_match(
    pilot_payload: dict[str, Any], pilot_cases: list[dict[str, Any]]
) -> None:
    assert pilot_payload["schema_version"] == gd.SCHEMA_VERSION
    assert pilot_payload["mode"] == "pilot"
    assert pilot_payload["seed"] == 42
    assert pilot_payload["count"] == 8
    assert len(pilot_cases) == 8
    assert [case["case_id"] for case in pilot_cases] == [
        f"pilot_{index:03d}" for index in range(1, 9)
    ]

    gd.validate_dataset_balance(pilot_cases, "pilot")
    assert dict(Counter(case["hop_depth"] for case in pilot_cases)) == {
        3: 2,
        4: 3,
        5: 3,
    }
    assert dict(Counter(case["ground_truth_sign"] for case in pilot_cases)) == {
        1: 4,
        -1: 4,
    }
    expected_triples = [
        (entry["hop_depth"], entry["final_sign"], entry["negation_count"])
        for entry in gd.build_case_plan("pilot", 8)
    ]
    actual_triples = [
        (case["hop_depth"], case["ground_truth_sign"], case["negation_count"])
        for case in pilot_cases
    ]
    assert actual_triples == expected_triples


def test_pilot_dataset_schema_and_solver_consistency(
    pilot_cases: list[dict[str, Any]],
) -> None:
    for case in pilot_cases:
        case_id = case["case_id"]
        assert set(case) == EXPECTED_CASE_KEYS, f"{case_id}: schema keys mismatch"
        assert case["mode"] == "pilot"
        hop = case["hop_depth"]
        assert hop in (3, 4, 5)
        assert len(case["chain"]) == hop + 1
        assert len(case["distractors"]) == 2
        assert len(case["template_indices"]) == len(case["chain"])
        assert len(case["distractor_template_indices"]) == 2

        topic_tr, topic_en = templates.TOPICS[case["topic_index"]]
        assert case["topic_tr"] == topic_tr
        assert case["topic_en"] == topic_en
        assert case["query_user"] == case["chain"][-1]["user"]

        # Exact structured node schema.
        for node in case["chain"] + case["distractors"]:
            assert set(node) == {"user", "target", "rel"}, case_id
            assert isinstance(node["user"], str) and node["user"]
            assert isinstance(node["target"], str) and node["target"]
            assert node["rel"] in (-1, 1) and not isinstance(node["rel"], bool)

        chain = case["chain"]
        assert chain[0]["target"] == "TOPIC"
        for index in range(1, len(chain)):
            assert chain[index]["target"] == chain[index - 1]["user"]

        all_users = [node["user"] for node in chain + case["distractors"]]
        assert len(all_users) == len(set(all_users)), f"{case_id}: duplicate users"
        assert set(all_users) <= set(templates.NAMES)

        for variant_index in case["template_indices"]:
            assert isinstance(variant_index, int) and 0 <= variant_index < 5
        for variant_index in case["distractor_template_indices"]:
            assert isinstance(variant_index, int) and 0 <= variant_index < 5

        solved = solver.solve_case(case)
        for key in (
            "ground_truth_sign",
            "ground_truth_tr",
            "ground_truth_en",
            "negation_count",
        ):
            assert case[key] == solved[key], f"{case_id}: {key} mismatch"
        assert case["ground_truth_sign"] in (-1, 1)
        if case["ground_truth_sign"] == 1:
            assert (case["ground_truth_tr"], case["ground_truth_en"]) == (
                "DESTEK",
                "FAVOR",
            )
        else:
            assert (case["ground_truth_tr"], case["ground_truth_en"]) == (
                "KARŞI",
                "AGAINST",
            )
        assert case["negation_count"] == sum(
            1 for node in chain[1:] if node["rel"] == -1
        )
        assert 1 <= case["negation_count"] <= hop

        # Distractor topology and polarity requirement.
        x_node, y_node = case["distractors"]
        chain_users = [node["user"] for node in chain]
        assert x_node["target"] in chain_users[:-1]
        assert y_node["target"] == x_node["user"]
        attach_index = chain_users.index(x_node["target"])
        stance = 1
        for node in chain[: attach_index + 1]:
            stance *= node["rel"]
        x_stance = stance * x_node["rel"]
        leaf_stance = x_stance * y_node["rel"]
        assert leaf_stance == -case["ground_truth_sign"]

        # Text field shapes and insertion positions.
        en_lines = case["en_ordered"].splitlines()
        tr_lines = case["tr_ordered"].splitlines()
        distractor_lines = case["tr_distractor"].splitlines()
        assert len(en_lines) == len(chain)
        assert len(tr_lines) == len(chain)
        assert len(distractor_lines) == len(chain) + 2
        assert [line.split(":", 1)[0] for line in en_lines] == chain_users
        assert [line.split(":", 1)[0] for line in tr_lines] == chain_users
        assert distractor_lines[-1].startswith(f"{y_node['user']}: ")
        for field in ("en_ordered", "tr_ordered", "tr_distractor"):
            for line in case[field].splitlines():
                speaker, body = line.split(": ", 1)
                assert speaker in chain_users + [x_node["user"], y_node["user"]]
                assert body and body[0].isupper(), f"{case_id}: {field}: {line}"
        x_line_indices = [
            idx
            for idx, line in enumerate(distractor_lines)
            if line.startswith(f"{x_node['user']}: ")
        ]
        assert x_line_indices == [attach_index + 1]
        main_line_set = set(tr_lines)
        assert [line for line in distractor_lines if line in main_line_set] == tr_lines


def test_pilot_texts_reproduce_from_locked_templates(
    pilot_cases: list[dict[str, Any]],
) -> None:
    for case in pilot_cases:
        chain = case["chain"]
        chain_users = [node["user"] for node in chain]
        en_lines: list[str] = []
        tr_lines: list[str] = []
        for index, (node, variant_index) in enumerate(
            zip(chain, case["template_indices"])
        ):
            relation_type = templates.relation_type_for_node(index, node["rel"])
            target = None if index == 0 else node["target"]
            en_lines.append(
                templates.render_post(
                    relation_type,
                    variant_index,
                    user=node["user"],
                    target=target,
                    topic=case["topic_en"],
                    lang="en",
                )
            )
            tr_lines.append(
                templates.render_post(
                    relation_type,
                    variant_index,
                    user=node["user"],
                    target=target,
                    topic=case["topic_tr"],
                    lang="tr",
                )
            )

        assert case["en_ordered"] == "\n".join(en_lines)
        assert case["tr_ordered"] == "\n".join(tr_lines)
        assert [line.split(":", 1)[0] for line in en_lines] == chain_users
        assert [line.split(":", 1)[0] for line in tr_lines] == chain_users

        x_node, y_node = case["distractors"]
        attach_index = chain_users.index(x_node["target"])
        x_line = templates.render_post(
            templates.relation_type_for_node(1, x_node["rel"]),
            case["distractor_template_indices"][0],
            user=x_node["user"],
            target=x_node["target"],
            topic=case["topic_tr"],
            lang="tr",
        )
        y_line = templates.render_post(
            templates.relation_type_for_node(1, y_node["rel"]),
            case["distractor_template_indices"][1],
            user=y_node["user"],
            target=y_node["target"],
            topic=case["topic_tr"],
            lang="tr",
        )
        expected_distractor_lines: list[str] = []
        for index, line in enumerate(tr_lines):
            expected_distractor_lines.append(line)
            if index == attach_index:
                expected_distractor_lines.append(x_line)
        expected_distractor_lines.append(y_line)
        assert case["tr_distractor"] == "\n".join(expected_distractor_lines)


def test_pilot_generation_is_deterministic(pilot_cases: list[dict[str, Any]]) -> None:
    regenerated = gd.generate_cases("pilot", 8, seed=42)
    assert regenerated == pilot_cases
    different_seed = gd.generate_cases("pilot", 8, seed=43)
    assert len(different_seed) == 8
    assert different_seed != pilot_cases
    gd.validate_dataset_balance(different_seed, "pilot")


def test_pilot_preview_is_side_by_side_and_covers_all_cases(
    pilot_cases: list[dict[str, Any]],
) -> None:
    assert PREVIEW_PATH.is_file()
    preview = PREVIEW_PATH.read_text(encoding="utf-8")
    assert preview.startswith("# Pilot Dataset Preview")
    assert "not** part of the locked 60-case test set" in preview
    assert "| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |" in preview
    assert preview.count("### `TR-Ordered` and `EN-Ordered` (side by side)") == 8
    assert preview.count("### `TR-Distractor`") == 8

    for case in pilot_cases:
        assert case["case_id"] in preview
        # First rendered line from each language must appear in the side-by-side table.
        assert case["tr_ordered"].splitlines()[0] in preview
        assert case["en_ordered"].splitlines()[0] in preview
        # Every main-chain post and final distractor post must appear somewhere.
        for line in case["tr_ordered"].splitlines():
            assert line in preview
        for line in case["en_ordered"].splitlines():
            assert line in preview
        assert case["tr_distractor"].splitlines()[-1] in preview


# ---------------------------------------------------------------------------
# Reusable evaluation runner and Colab notebook
# ---------------------------------------------------------------------------


def test_run_eval_model_registry_and_defaults() -> None:
    assert run_eval.MODEL_REGISTRY == {
        "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
        "trendyol_7b": "Trendyol/Trendyol-LLM-7B-chat-v4.1.0",
        "qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
        "cosmos_gemma_9b": "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1",
    }
    assert run_eval.DEFAULT_CONDITIONS == (
        "EN-Ordered",
        "TR-Ordered",
        "TR-Distractor",
    )
    assert run_eval.JSONL_RECORD_FIELDS == (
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
    assert run_eval.QUANTIZATION_CHOICES == ("4bit", "8bit", "fp16")
    assert run_eval.PROMPT_MODE_CHOICES == ("direct", "cot")
    assert run_eval.DEFAULT_QUANTIZATION == "8bit"
    assert run_eval.DEFAULT_PROMPT_MODE == "direct"


def test_render_chat_prompt_prefers_standard_system_message() -> None:
    calls: list[list[dict[str, str]]] = []

    class StandardTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            calls.append([dict(message) for message in messages])
            return "<system>sys</system><user>usr</user>"

    tokenizer = StandardTokenizer()
    text, used_system_fallback = run_eval.render_chat_prompt(
        tokenizer, "sys", "usr"
    )
    assert (text, used_system_fallback) == (
        "<system>sys</system><user>usr</user>",
        False,
    )
    assert calls == [
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ]
    ]


def test_render_chat_prompt_falls_back_when_system_role_is_unsupported() -> None:
    from jinja2.exceptions import TemplateError

    calls: list[list[dict[str, str]]] = []

    class GemmaStyleTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            calls.append([dict(message) for message in messages])
            if any(message["role"] == "system" for message in messages):
                raise TemplateError("System role not supported")
            return f"<start_of_turn>user\n{messages[0]['content']}<end_of_turn>\n<start_of_turn>model\n"

    tokenizer = GemmaStyleTokenizer()
    text, used_system_fallback = run_eval.render_chat_prompt(
        tokenizer, "SYS", "USR"
    )
    assert used_system_fallback is True
    assert "SYS\n\nUSR" in text
    assert calls[-1] == [{"role": "user", "content": "SYS\n\nUSR"}]


def test_run_eval_single_model_writes_shared_and_per_model_env_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "single_env"
    recorded_calls: list[tuple[Any, ...]] = []

    def fake_run_model(*args: Any, **kwargs: Any) -> dict[str, Any]:
        recorded_calls.append((args, kwargs))
        return {"model_key": "cosmos_gemma_9b", "generated": 0}

    monkeypatch.setattr(run_eval, "run_model", fake_run_model)
    rc = run_eval.main(
        [
            "--dataset",
            str(PILOT_PATH),
            "--model-key",
            "cosmos_gemma_9b",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert len(recorded_calls) == 1
    shared = json.loads((out_dir / "env_info.json").read_text(encoding="utf-8"))
    per_model_path = out_dir / "env_info_cosmos_gemma_9b.json"
    per_model = json.loads(per_model_path.read_text(encoding="utf-8"))
    assert shared["selected_model_keys"] == ["cosmos_gemma_9b"]
    assert per_model["selected_model_keys"] == ["cosmos_gemma_9b"]
    assert per_model["selected_model_ids"] == {
        "cosmos_gemma_9b": "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1"
    }
    assert per_model["model_ids"]["cosmos_gemma_9b"] == (
        "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1"
    )
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "env_info.json",
        "env_info_cosmos_gemma_9b.json",
    ]


def test_run_eval_build_items_maps_locked_messages_and_metadata(
    pilot_cases: list[dict[str, Any]],
) -> None:
    items = run_eval.build_eval_items(
        pilot_cases, list(run_eval.DEFAULT_CONDITIONS)
    )
    assert len(items) == len(pilot_cases) * 3
    by_key = {(item["case_id"], item["condition"]): item for item in items}
    case = pilot_cases[0]
    case_id = case["case_id"]

    en_item = by_key[(case_id, "EN-Ordered")]
    assert en_item["lang"] == "en"
    assert en_item["hops"] == case["hop_depth"]
    assert en_item["negation_count"] == case["negation_count"]
    assert en_item["ground_truth"] == case["ground_truth_en"]
    assert [m["role"] for m in en_item["messages"]] == ["system", "user"]
    assert case["en_ordered"] in en_item["messages"][1]["content"]
    assert case["topic_en"] in en_item["messages"][1]["content"]

    tr_item = by_key[(case_id, "TR-Ordered")]
    assert tr_item["lang"] == "tr"
    assert tr_item["ground_truth"] == case["ground_truth_tr"]
    assert case["tr_ordered"] in tr_item["messages"][1]["content"]
    assert "CEVAP: DESTEK" in tr_item["messages"][1]["content"]

    distractor_item = by_key[(case_id, "TR-Distractor")]
    assert distractor_item["lang"] == "tr"
    assert distractor_item["ground_truth"] == case["ground_truth_tr"]
    assert case["tr_distractor"] in distractor_item["messages"][1]["content"]
    assert case["tr_distractor"] != case["tr_ordered"]


def test_run_eval_build_items_applies_direct_and_cot_prompt_modes(
    pilot_cases: list[dict[str, Any]],
) -> None:
    direct_items = run_eval.build_eval_items(
        pilot_cases[:1], ["EN-Ordered", "TR-Ordered"], prompt_mode="direct"
    )
    cot_items = run_eval.build_eval_items(
        pilot_cases[:1], ["EN-Ordered", "TR-Ordered"], prompt_mode="cot"
    )
    assert len(direct_items) == len(cot_items) == 2
    for direct_item, cot_item in zip(direct_items, cot_items):
        assert direct_item["case_id"] == cot_item["case_id"]
        assert direct_item["condition"] == cot_item["condition"]
        assert direct_item["ground_truth"] == cot_item["ground_truth"]
        direct_user = direct_item["messages"][1]["content"]
        cot_user = cot_item["messages"][1]["content"]
        assert direct_item["messages"][0] == cot_item["messages"][0]
        assert direct_user != cot_user
        if direct_item["condition"] == "EN-Ordered":
            assert "User -> Target -> (+1/-1) -> Stance" in cot_user
            assert "User -> Target" not in direct_user
            assert "Do NOT write explanations, reasoning steps" in direct_user
        else:
            assert "Kullanıcı -> Hedef -> (+1/-1) -> Tutum" in cot_user
            assert "Kullanıcı -> Hedef" not in direct_user
            assert "Açıklama, adım veya ek cümle yazma." in direct_user


def test_run_eval_build_items_rejects_invalid_prompt_mode(
    pilot_cases: list[dict[str, Any]],
) -> None:
    with pytest.raises(ValueError):
        run_eval.build_eval_items(
            pilot_cases[:1], ["EN-Ordered"], prompt_mode="unknown"
        )


def test_run_eval_dry_run_all_models_needs_no_gpu_and_writes_no_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "dry_all"
    rc = run_eval.main(
        [
            "--dataset",
            str(PILOT_PATH),
            "--model-key",
            "all",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    output = capsys.readouterr().out
    assert "cases=8 | conditions=3 | planned_prompts=24" in output
    for model_key, model_id in run_eval.MODEL_REGISTRY.items():
        assert f"model_key={model_key} model_id={model_id}" in output
    assert (
        output.count("messages_validated=24 completed_skipped=0 pending=24")
        == len(run_eval.MODEL_REGISTRY)
    )
    assert "model_key=cosmos_gemma_9b model_id=ytu-ce-cosmos/Turkish-Gemma-9b-v0.1" in output
    assert "no JSONL records written, no env_info.json written" in output

    assert out_dir.is_dir()
    assert list(out_dir.iterdir()) == []
    assert not list(tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize(
    "quantization, prompt_mode, max_new_tokens",
    [
        ("8bit", "direct", 64),
        ("8bit", "cot", 512),
        ("4bit", "direct", 64),
        ("fp16", "cot", 512),
    ],
)
def test_run_eval_dry_run_accepts_quantization_and_prompt_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    quantization: str,
    prompt_mode: str,
    max_new_tokens: int,
) -> None:
    out_dir = tmp_path / f"dry_{quantization}_{prompt_mode}"
    rc = run_eval.main(
        [
            "--dataset",
            str(PILOT_PATH),
            "--model-key",
            "qwen25_7b",
            "--out-dir",
            str(out_dir),
            "--quantization",
            quantization,
            "--prompt-mode",
            prompt_mode,
            "--max-new-tokens",
            str(max_new_tokens),
            "--dry-run",
        ]
    )
    assert rc == 0
    output = capsys.readouterr().out
    assert (
        f"Run config: quantization={quantization} | prompt_mode={prompt_mode} "
        f"| max_new_tokens={max_new_tokens}"
    ) in output
    assert (
        f"quantization={quantization} prompt_mode={prompt_mode} "
        "messages_validated=24 completed_skipped=0 pending=24"
    ) in output
    assert "no JSONL records written, no env_info.json written" in output
    assert out_dir.is_dir()
    assert list(out_dir.iterdir()) == []


def test_run_eval_build_record_saves_run_config_and_rejects_invalid() -> None:
    item = {
        "case_id": "pilot_001",
        "condition": "TR-Distractor",
        "lang": "tr",
        "hops": 3,
        "negation_count": 1,
        "ground_truth": "KARŞI",
    }
    record = run_eval.build_record(
        item,
        model_key="trendyol_7b",
        model_id=run_eval.MODEL_REGISTRY["trendyol_7b"],
        raw_output="CEVAP: KARŞI",
        input_tokens=120,
        output_tokens=3,
        latency_sec=0.5,
        max_new_tokens=512,
        quantization="fp16",
        prompt_mode="cot",
    )
    assert set(record) == set(run_eval.JSONL_RECORD_FIELDS)
    assert record["quantization"] == "fp16"
    assert record["prompt_mode"] == "cot"
    assert record["raw_output"] == "CEVAP: KARŞI"
    with pytest.raises(ValueError):
        run_eval.build_record(
            item,
            model_key="qwen25_7b",
            model_id=run_eval.MODEL_REGISTRY["qwen25_7b"],
            raw_output="ANSWER: FAVOR",
            input_tokens=100,
            output_tokens=2,
            latency_sec=0.1,
            max_new_tokens=64,
            quantization="int2",
        )
    with pytest.raises(ValueError):
        run_eval.build_record(
            item,
            model_key="qwen25_7b",
            model_id=run_eval.MODEL_REGISTRY["qwen25_7b"],
            raw_output="ANSWER: FAVOR",
            input_tokens=100,
            output_tokens=2,
            latency_sec=0.1,
            max_new_tokens=64,
            prompt_mode="reasoning",
        )


def test_run_eval_env_info_saves_quantization_and_prompt_mode(
    tmp_path: Path,
) -> None:
    env_path = run_eval.update_env_info(
        tmp_path,
        ["qwen25_7b", "qwen3_4b"],
        quantization="8bit",
        prompt_mode="cot",
    )
    assert env_path == tmp_path / "env_info.json"
    info = json.loads(env_path.read_text(encoding="utf-8"))
    assert info["quantization"] == "8bit"
    assert info["prompt_mode"] == "cot"
    assert info["selected_model_keys"] == ["qwen25_7b", "qwen3_4b"]
    assert info["selected_model_ids"] == {
        "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
        "qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
    }
    assert info["model_ids"] == run_eval.MODEL_REGISTRY
    assert "python_version" in info
    assert "updated_utc" in info


def test_run_eval_dry_run_resume_skips_completed_pairs_without_mutation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "resume"
    out_dir.mkdir()
    jsonl_path = out_dir / "qwen25_7b.jsonl"
    existing_records = [
        {
            "case_id": "pilot_001",
            "model_key": "qwen25_7b",
            "model_id": run_eval.MODEL_REGISTRY["qwen25_7b"],
            "condition": "EN-Ordered",
            "lang": "en",
            "hops": 3,
            "negation_count": 2,
            "ground_truth": "FAVOR",
            "raw_output": "ANSWER: FAVOR",
            "input_tokens": 123,
            "output_tokens": 2,
            "latency_sec": 0.25,
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "max_new_tokens": 64,
        },
        {
            "case_id": "pilot_002",
            "model_key": "qwen25_7b",
            "model_id": run_eval.MODEL_REGISTRY["qwen25_7b"],
            "condition": "TR-Distractor",
            "lang": "tr",
            "hops": 3,
            "negation_count": 1,
            "ground_truth": "KARŞI",
            "raw_output": "CEVAP: KARŞI",
            "input_tokens": 130,
            "output_tokens": 2,
            "latency_sec": 0.25,
            "timestamp_utc": "2026-01-01T00:00:01Z",
            "max_new_tokens": 64,
        },
    ]
    original = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in existing_records
    )
    jsonl_path.write_text(original, encoding="utf-8", newline="\n")

    # The two fake completed pairs above are skipped, leaving 22 of 24 pending.
    assert run_eval.load_completed_keys(jsonl_path) == {
        ("pilot_001", "EN-Ordered"),
        ("pilot_002", "TR-Distractor"),
    }

    rc = run_eval.main(
        [
            "--dataset",
            str(PILOT_PATH),
            "--model-key",
            "qwen25_7b",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    output = capsys.readouterr().out
    assert "messages_validated=24 completed_skipped=2 pending=22" in output
    assert f"output={jsonl_path}" in output
    # Dry-run must validate resume state without touching existing raw records.
    assert jsonl_path.read_text(encoding="utf-8") == original
    assert sorted(path.name for path in out_dir.iterdir()) == ["qwen25_7b.jsonl"]


def test_run_eval_dry_run_resume_handles_truncated_last_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "truncated"
    out_dir.mkdir()
    jsonl_path = out_dir / "qwen3_4b.jsonl"
    jsonl_path.write_text(
        '{"case_id": "pilot_001", "condition": "EN-Ordered"}\n{"case_id": "pilot_002"',
        encoding="utf-8",
    )
    rc = run_eval.main(
        [
            "--dataset",
            str(PILOT_PATH),
            "--model-key",
            "qwen3_4b",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "completed_skipped=1 pending=23" in captured.out
    assert "ignoring malformed JSONL line 2" in captured.err


def test_run_eval_append_is_checkpointed_and_preserves_raw_output(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "qwen25_7b.jsonl"
    # Simulate a crash-truncated trailing line without a newline separator.
    jsonl_path.write_text('{"case_id": "partial"', encoding="utf-8")
    item = {
        "case_id": "pilot_001",
        "condition": "TR-Ordered",
        "lang": "tr",
        "hops": 3,
        "negation_count": 2,
        "ground_truth": "DESTEK",
    }
    record = run_eval.build_record(
        item,
        model_key="qwen25_7b",
        model_id=run_eval.MODEL_REGISTRY["qwen25_7b"],
        raw_output="  CEVAP: DESTEK\n",
        input_tokens=100,
        output_tokens=4,
        latency_sec=0.123456,
        max_new_tokens=64,
    )
    assert set(record) == set(run_eval.JSONL_RECORD_FIELDS)
    assert record["raw_output"] == "  CEVAP: DESTEK\n"  # never stripped/repaired
    assert record["ground_truth"] == "DESTEK"
    assert record["lang"] == "tr"
    assert record["hops"] == 3
    assert record["quantization"] == "8bit"
    assert record["prompt_mode"] == "direct"
    run_eval.append_jsonl_record(jsonl_path, record)

    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"case_id": "partial"'
    assert json.loads(lines[1]) == record
    assert run_eval.load_completed_keys(jsonl_path) == {
        ("pilot_001", "TR-Ordered")
    }


def test_run_eval_summary_scores_in_memory_without_mutating_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jsonl_path = tmp_path / "qwen25_7b.jsonl"
    records = [
        {
            "case_id": "pilot_001",
            "condition": "EN-Ordered",
            "lang": "en",
            "ground_truth": "FAVOR",
            "raw_output": "ANSWER: FAVOR",
        },
        {
            "case_id": "pilot_002",
            "condition": "EN-Ordered",
            "lang": "en",
            "ground_truth": "FAVOR",  # raw model output below is wrong (AGAINST)
            "raw_output": "ANSWER: AGAINST",
        },
        {
            "case_id": "pilot_003",
            "condition": "EN-Ordered",
            "lang": "en",
            "ground_truth": "FAVOR",
            "raw_output": "FAVORABLE",  # invalid substring, never repaired
        },
    ]
    original = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )
    jsonl_path.write_text(original, encoding="utf-8", newline="\n")

    rows = run_eval.print_summary(jsonl_path, "qwen25_7b")
    output = capsys.readouterr().out
    assert rows == [
        {
            "condition": "EN-Ordered",
            "total": 3,
            "valid": 2,
            "invalid": 1,
            "correct": 1,
            "accuracy": 1 / 3,
        }
    ]
    assert "raw JSONL unchanged" in output
    assert "EN-Ordered" in output
    assert "33.3%" in output
    assert jsonl_path.read_text(encoding="utf-8") == original


def test_colab_notebook_is_valid_json_and_has_required_sections() -> None:
    notebook_path = ROOT / "notebooks" / "run_colab_eval.ipynb"
    assert notebook_path.is_file()
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    cells = notebook["cells"]
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert len(code_cells) >= 5
    code = "\n".join("".join(cell["source"]) for cell in code_cells)
    markdown = "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"
    )
    combined = markdown + "\n" + code

    for needle in (
        "nvidia-smi",
        "transformers>=4.51.0",
        "accelerate",
        "bitsandbytes",
        "drive.mount",
        "REPO_DIR",
        "DRIVE_OUT_DIR",
        'RUN_MODE = "pilot_v2"',
        'PROMPT_MODE = "direct"',
        'QUANTIZATION = "8bit"',
        'MODELS = ["qwen25_7b", "trendyol_7b", "qwen3_4b"]',
        "MAX_NEW_TOKENS = 64",
        "MAX_NEW_TOKENS = 512",
        '"final"',
        '"final_cot"',
        "--quantization",
        "--prompt-mode",
        "src",
        "run_eval.py",
        "scorer.parse_prediction",
        "INVALID",
        "latency",
        "accuracy",
        "pred_distribution",
        "mean_output_tokens",
        '"truncated"',
        "MAX_NEW_TOKENS",
    ):
        assert needle in combined, f"missing notebook content: {needle!r}"

    assert 'MODELS = ["cosmos_gemma_9b"]' in combined
    assert "cosmos_gemma_9b" in combined
    assert "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1" in combined

    # Cell 5 must not wrap display() in print(), which printed ``None``; the
    # repository src path must be converted to str before sys.path insertion.
    assert "print(display(" not in code
    assert 'SRC_DIR = str(REPO_DIR / "src")' in code
    assert "if SRC_DIR not in sys.path:" in code
    assert "sys.path.insert(0, SRC_DIR)" in code
    assert "output_tokens_value >= MAX_NEW_TOKENS" in code

    # Validate pure-Python syntax of cells without shell / IPython magics.
    import ast

    for index, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        lines = source.splitlines()
        if lines and lines[0].lstrip().startswith("# Cell 1"):
            filtered = [
                line
                for line in lines
                if not line.lstrip().startswith(("!", "%"))
            ]
            source = "\n".join(filtered)
        ast.parse(source, filename=f"notebook_code_cell_{index}.py")
