"""Locked chat prompts for the three core conditions.

- ``EN-Ordered``: English prompt and ``ANSWER: FAVOR`` / ``ANSWER: AGAINST``.
- ``TR-Ordered`` and ``TR-Distractor``: matched Turkish prompt and
  ``CEVAP: DESTEK`` / ``CEVAP: KARŞI``.

Do not edit prompt wording after the pilot is locked.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "build_messages",
    "SUPPORTED_CONDITIONS",
    "EN_SYSTEM_PROMPT",
    "TR_SYSTEM_PROMPT",
]

SUPPORTED_CONDITIONS = ("EN-Ordered", "TR-Ordered", "TR-Distractor")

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

_EN_USER_TEMPLATE = """Topic: {topic}

Discussion:
{text}

Question: Based only on the discussion above, what is {query_user}'s final stance toward the topic "{topic}"?

Output exactly one of the following lines and nothing else:
ANSWER: FAVOR
ANSWER: AGAINST"""

_TR_USER_TEMPLATE = """Konu: {topic}

Tartışma:
{text}

Soru: Yalnızca yukarıdaki tartışmaya dayanarak, {query_user} kullanıcısının "{topic}" konusuna yönelik nihai tutumu nedir?

Yalnızca aşağıdaki satırlardan birini ve başka hiçbir şey yazma:
CEVAP: DESTEK
CEVAP: KARŞI"""


def _require_non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def build_messages(
    condition: str,
    text: str,
    topic: str,
    query_user: str,
) -> list[dict[str, str]]:
    """Build the locked ``system`` + ``user`` chat messages for a condition.

    Args:
        condition: ``EN-Ordered``, ``TR-Ordered``, or ``TR-Distractor``.
        text: Rendered thread text (main chain, or Turkish chain + distractors).
        topic: Topic phrase in the condition's language.
        query_user: Target user whose final stance must be determined.

    Returns:
        A new list of standard chat-message dicts.
    """
    if condition not in SUPPORTED_CONDITIONS:
        raise ValueError(
            f"condition must be one of {SUPPORTED_CONDITIONS}, got {condition!r}"
        )
    text = _require_non_empty(text, "text")
    topic = _require_non_empty(topic, "topic")
    query_user = _require_non_empty(query_user, "query_user")

    if condition == "EN-Ordered":
        system_prompt = EN_SYSTEM_PROMPT
        user_prompt = _EN_USER_TEMPLATE.format(
            topic=topic, text=text, query_user=query_user
        )
    else:
        system_prompt = TR_SYSTEM_PROMPT
        user_prompt = _TR_USER_TEMPLATE.format(
            topic=topic, text=text, query_user=query_user
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
