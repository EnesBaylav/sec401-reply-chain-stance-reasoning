"""Locked matched Turkish/English topics, names, and post templates.

Tuple ordering:
- ``TOPICS`` entries are ``(topic_tr, topic_en)``.
- ``TEMPLATES`` pairs are ``(tr_template, en_template)``.

All topics are fictional local civic/campus matters with no real political,
religious, or controversial entities. Every template pair expresses the same
unambiguous relation; neither language uses hedging, sarcasm, or ambiguity.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "TOPICS",
    "NAMES",
    "RELATION_TYPES",
    "TEMPLATES",
    "capitalize_tr",
    "relation_type_for_node",
    "render_post",
]

# Turkish-safe initial-letter uppercasing for rendered post bodies: ASCII
# a-z map to A-Z, with Turkish i/ı/ç/ğ/ö/ş/ü mapped explicitly.
_TR_INITIAL_UPPER = str.maketrans(
    {
        **{
            chr(code): chr(code - 32)
            for code in range(ord("a"), ord("z") + 1)
        },
        "i": "İ",
        "ı": "I",
        "ç": "Ç",
        "ğ": "Ğ",
        "ö": "Ö",
        "ş": "Ş",
        "ü": "Ü",
    }
)

# 20 strictly neutral fictional local/campus topics: (topic_tr, topic_en).
TOPICS: Final[tuple[tuple[str, str], ...]] = (
    ("Kuzey Park bisiklet yolu", "North Park bike lane"),
    (
        "kütüphane gece çalışma saatlerinin uzatılması",
        "library night study hours extension",
    ),
    ("Doğu Kampüs servis güzergâhı", "East Campus shuttle route"),
    ("Merkez Kampüs topluluk bahçesi", "Central Campus community garden"),
    (
        "öğrenci salonu su dolum istasyonu",
        "student lounge water refill station",
    ),
    ("Güney Kapı bisiklet park alanı", "South Gate bicycle parking area"),
    ("kampüs üretim atölyesi ekipman fonu", "campus makerspace equipment fund"),
    ("Ana Kütüphane sessiz okuma salonu", "Main Library quiet reading room"),
    (
        "Batı Kampüs yürüyüş yolu aydınlatması",
        "West Campus walking path lighting",
    ),
    ("öğrenci yemekhanesi kompost kutuları", "student cafeteria compost bins"),
    (
        "kampüs geri dönüşüm istasyonlarının genişletilmesi",
        "campus recycling station expansion",
    ),
    ("Kuzey Yurdu çamaşırhane yenilemesi", "North Dorm laundry room renovation"),
    (
        "Merkez Meydan banklarının değiştirilmesi",
        "Central Plaza bench replacement",
    ),
    ("kampüs radyosu dinleme köşesi", "campus radio listening corner"),
    ("kütüphane kitap iade kutusu", "library book return drop box"),
    (
        "Doğu Bloğu çalışma odası rezervasyon panosu",
        "East Hall study room booking board",
    ),
    ("kampüs rasathanesi açık akşam etkinliği", "campus observatory open evening"),
    (
        "öğrenci merkezi masa tenisi masaları",
        "student center table tennis tables",
    ),
    (
        "Batı Kütüphanesi gazete arşivi odası",
        "West Library newspaper archive room",
    ),
    ("Güney Kampüs meyve ağacı dikimi", "South Campus fruit tree planting"),
)

# 10 short, clean person names used identically in Turkish and English.
NAMES: Final[tuple[str, ...]] = (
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

RELATION_TYPES: Final[tuple[str, ...]] = (
    "root_plus",
    "root_minus",
    "reply_plus",
    "reply_minus",
)

# Each relation type has 5 matched (tr_template, en_template) pairs.
TEMPLATES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    # Root +1: the root author supports the topic.
    "root_plus": (
        (
            "{user}: {topic} fikrini destekliyorum.",
            "{user}: I support the {topic}.",
        ),
        (
            "{user}: {topic} fikrinin yanındayım.",
            "{user}: I am in favor of the {topic}.",
        ),
        (
            "{user}: {topic} fikrine olumlu bakıyorum.",
            "{user}: I view the {topic} positively.",
        ),
        (
            "{user}: {topic} fikrinin arkasındayım.",
            "{user}: I stand behind the {topic}.",
        ),
        (
            "{user}: {topic} fikrini onaylıyorum.",
            "{user}: I approve of the {topic}.",
        ),
    ),
    # Root -1: the root author opposes the topic.
    "root_minus": (
        (
            "{user}: {topic} fikrine karşıyım.",
            "{user}: I oppose the {topic}.",
        ),
        (
            "{user}: {topic} fikrinin karşısındayım.",
            "{user}: I am against the {topic}.",
        ),
        (
            "{user}: {topic} fikrini desteklemiyorum.",
            "{user}: I do not support the {topic}.",
        ),
        (
            "{user}: {topic} fikrine olumsuz bakıyorum.",
            "{user}: I view the {topic} negatively.",
        ),
        (
            "{user}: {topic} fikrini onaylamıyorum.",
            "{user}: I disapprove of the {topic}.",
        ),
    ),
    # Reply +1: the author agrees with the target user about the topic.
    "reply_plus": (
        (
            "{user}: {target} ile {topic} konusunda aynı fikirdeyim.",
            "{user}: I agree with {target} about the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile aynı görüşü paylaşıyorum.",
            "{user}: I share {target}'s view on the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile hemfikirim.",
            "{user}: I am in agreement with {target} on the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile aynı şekilde düşünüyorum.",
            "{user}: I think the same way as {target} about the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile aynı düşüncedeyim.",
            "{user}: I am of the same opinion as {target} about the {topic}.",
        ),
    ),
    # Reply -1: the author disagrees with the target user about the topic.
    "reply_minus": (
        (
            "{user}: {target} ile {topic} konusunda aynı fikirde değilim.",
            "{user}: I disagree with {target} about the {topic}.",
        ),
        (
            "{user}: {target} ile {topic} konusunda aynı görüşü paylaşmıyorum.",
            "{user}: I do not share {target}'s view on the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile hemfikir değilim.",
            "{user}: I am not in agreement with {target} on the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile farklı düşünüyorum.",
            "{user}: I think differently from {target} about the {topic}.",
        ),
        (
            "{user}: {topic} konusunda {target} ile farklı görüşteyim.",
            "{user}: I am of a different opinion from {target} about the {topic}.",
        ),
    ),
}


def capitalize_tr(sentence: str) -> str:
    """Uppercase the first character of ``sentence`` using Turkish casing rules.

    Only the initial character is mapped; the rest of the sentence is left
    untouched. In particular, ``i`` becomes dotted ``İ`` and ``ı`` becomes
    dotless ``I`` so Turkish post bodies start with the correct capital letter.
    """
    if not isinstance(sentence, str):
        raise ValueError("sentence must be a string")
    if not sentence:
        return ""
    return sentence[0].translate(_TR_INITIAL_UPPER) + sentence[1:]


def relation_type_for_node(chain_index: int, rel: int) -> str:
    """Return the template category for a node at ``chain_index`` with ``rel``."""
    if rel not in (-1, 1):
        raise ValueError(f"rel must be +1 or -1, got {rel!r}")
    if chain_index == 0:
        return "root_plus" if rel == 1 else "root_minus"
    return "reply_plus" if rel == 1 else "reply_minus"


def render_post(
    relation_type: str,
    variant_index: int,
    *,
    user: str,
    topic: str,
    lang: str,
    target: str | None = None,
) -> str:
    """Render one matched-template post line in Turkish (``tr``) or English (``en``)."""
    if relation_type not in TEMPLATES:
        raise ValueError(f"Unknown relation_type: {relation_type!r}")
    variants = TEMPLATES[relation_type]
    if (
        isinstance(variant_index, bool)
        or not isinstance(variant_index, int)
        or not 0 <= variant_index < len(variants)
    ):
        raise ValueError(
            f"variant_index for {relation_type} must be in 0..{len(variants) - 1}"
        )
    if lang not in ("tr", "en"):
        raise ValueError(f"lang must be 'tr' or 'en', got {lang!r}")
    if not isinstance(user, str) or not user.strip():
        raise ValueError("user must be a non-empty string")
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must be a non-empty string")
    if relation_type.startswith("reply_"):
        if not isinstance(target, str) or not target.strip():
            raise ValueError("reply templates require a non-empty target")

    tr_template, en_template = variants[variant_index]
    template = tr_template if lang == "tr" else en_template
    rendered = template.format(user=user, target=target, topic=topic)
    if lang == "tr":
        prefix = f"{user}: "
        if not rendered.startswith(prefix):
            raise ValueError("Turkish post template must start with '{user}: '")
        return prefix + capitalize_tr(rendered[len(prefix) :])
    return rendered
