"""Locked chat prompts for the three core conditions and two prompt modes.

- ``direct`` is the main experiment: a single immediate final label, with no
  explanation or reasoning steps.
- ``cot`` is the optional Further Investigation: a brief signed-chain trace
  followed by exactly one final label line.

English labels are ``ANSWER: FAVOR`` / ``ANSWER: AGAINST``; Turkish labels are
``CEVAP: DESTEK`` / ``CEVAP: KARŞI``. Do not edit prompt wording after the
pre-lock pilot is frozen.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "build_messages",
    "SUPPORTED_CONDITIONS",
    "SUPPORTED_PROMPT_MODES",
    "EN_SYSTEM_PROMPT",
    "TR_SYSTEM_PROMPT",
]

SUPPORTED_CONDITIONS = ("EN-Ordered", "TR-Ordered", "TR-Distractor")
SUPPORTED_PROMPT_MODES = ("direct", "cot")

EN_SYSTEM_PROMPT = """You are a careful reasoning assistant. Determine a user's final stance in a reply chain using only the replies and reply targets given in the discussion. Do not use outside knowledge.

Rules:
1. The first post is the root and states the root author's stance toward the topic.
2. Each reply either agrees with the user it replies to or disagrees with that user.
3. If a user agrees with someone, the user takes the same stance on the topic; if a user disagrees, the user takes the opposite stance.
4. A reply determines only the stance of the user who wrote it; it does not change any other user's stance. Determine the stance of the query user named below.
5. Ignore replies that are not part of the chain leading to the query user."""

TR_SYSTEM_PROMPT = """Sen dikkatli bir akıl yürütme asistanısın. Bir kullanıcının bir yanıt zincirindeki nihai tutumunu yalnızca tartışmada verilen yanıtları ve kimin kime yanıt verdiğini kullanarak belirle. Dış bilgi kullanma.

Kurallar:
1. İlk gönderi kök gönderidir ve kök yazarının konuya yönelik tutumunu belirtir.
2. Her yanıt, yanıtladığı kullanıcıyla aynı fikirde olduğunu ya da onunla aynı fikirde olmadığını belirtir.
3. Bir kullanıcı, yanıtladığı kişiyle aynı fikirdaysa o kişinin konuya yönelik tutumunu benimser; aynı fikirde değilse o kişinin tutumunun tersini benimser.
4. Bir yanıt yalnızca onu yazan kullanıcının tutumunu belirler; başka bir kullanıcının tutumunu değiştirmez. Aşağıda adı verilen sorgu kullanıcısının tutumunu belirle.
5. Sorgu kullanıcısına giden zincire ait olmayan yanıtları dikkate alma."""

_EN_DIRECT_USER_TEMPLATE = """Topic: {topic}

Discussion:
{text}

Question: Based only on the discussion above, what is {query_user}'s final stance toward the topic "{topic}"?

Do NOT write explanations, reasoning steps, or extra sentences. Start immediately with a single line in this exact format: `ANSWER: FAVOR` or `ANSWER: AGAINST`."""

_TR_DIRECT_USER_TEMPLATE = """Konu: {topic}

Tartışma:
{text}

Soru: Yalnızca yukarıdaki tartışmaya dayanarak, {query_user} kullanıcısının "{topic}" konusuna yönelik nihai tutumu nedir?

Açıklama, adım veya ek cümle yazma. Yanıtın yalnızca tek bir satır olsun ve doğrudan şu biçimde başlasın: `CEVAP: DESTEK` veya `CEVAP: KARŞI`. Yanıtında `CEVAP:` ön ekini mutlaka kullan."""

_EN_COT_USER_TEMPLATE = """Topic: {topic}

Discussion:
{text}

Question: Based only on the discussion above, what is {query_user}'s final stance toward the topic "{topic}"?

Briefly trace each relevant post in order using this format:
User -> Target -> (+1/-1) -> Stance

Ignore side branches that do not lead to {query_user}. Do NOT write `ANSWER:` anywhere earlier. Finish with a single final line: `ANSWER: FAVOR` or `ANSWER: AGAINST`."""

_TR_COT_USER_TEMPLATE = """Konu: {topic}

Tartışma:
{text}

Soru: Yalnızca yukarıdaki tartışmaya dayanarak, {query_user} kullanıcısının "{topic}" konusuna yönelik nihai tutumu nedir?

İlgili her gönderiyi sırayla şu biçimde kısaca izle:
Kullanıcı -> Hedef -> (+1/-1) -> Tutum

{query_user} kullanıcısına giden zincire ait olmayan yan dalları dikkate alma. Son satırdan önce hiçbir yerde `CEVAP:` yazma. Yanıtı tek bir son satırla bitir: `CEVAP: DESTEK` veya `CEVAP: KARŞI`."""


def _require_non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def build_messages(
    condition: str,
    text: str,
    topic: str,
    query_user: str,
    prompt_mode: str = "direct",
) -> list[dict[str, str]]:
    """Build the locked ``system`` + ``user`` chat messages for a condition.

    Args:
        condition: ``EN-Ordered``, ``TR-Ordered``, or ``TR-Distractor``.
        text: Rendered thread text (main chain, or Turkish chain + distractors).
        topic: Topic phrase in the condition's language.
        query_user: Target user whose final stance must be determined.
        prompt_mode: ``direct`` (default, main experiment) or ``cot``
            (optional structured signed-chain extension).

    Returns:
        A new list of standard chat-message dicts.

    Four-argument calls remain valid and use ``prompt_mode="direct"``.
    """
    if condition not in SUPPORTED_CONDITIONS:
        raise ValueError(
            f"condition must be one of {SUPPORTED_CONDITIONS}, got {condition!r}"
        )
    if prompt_mode not in SUPPORTED_PROMPT_MODES:
        raise ValueError(
            f"prompt_mode must be one of {SUPPORTED_PROMPT_MODES}, "
            f"got {prompt_mode!r}"
        )
    text = _require_non_empty(text, "text")
    topic = _require_non_empty(topic, "topic")
    query_user = _require_non_empty(query_user, "query_user")

    if condition == "EN-Ordered":
        system_prompt = EN_SYSTEM_PROMPT
        user_template = (
            _EN_DIRECT_USER_TEMPLATE
            if prompt_mode == "direct"
            else _EN_COT_USER_TEMPLATE
        )
    else:
        system_prompt = TR_SYSTEM_PROMPT
        user_template = (
            _TR_DIRECT_USER_TEMPLATE
            if prompt_mode == "direct"
            else _TR_COT_USER_TEMPLATE
        )

    user_prompt = user_template.format(
        topic=topic, text=text, query_user=query_user
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
