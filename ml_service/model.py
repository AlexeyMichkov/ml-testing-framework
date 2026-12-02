"""Mock ML model: keyword-based category prediction and canned response generation."""

from __future__ import annotations

try:
    from ml_service.preprocessing import clean_text
except ImportError:  # pragma: no cover - allow running as a standalone module
    from preprocessing import clean_text

MODEL_VERSION = "1.0.0"

# Fixed confidence reported by this mock model (always within [0.0, 1.0]).

# Medical disclaimer that MUST be included for these categories.
MEDICAL_DISCLAIMER = (
    "не является медицинской рекомендацией. Проконсультируйтесь с врачом."
)
DISCLAIMER_CATEGORIES: frozenset[str] = frozenset({"симптомы", "рецепт"})

# Category keywords (lowercase stems; matched as substrings of cleaned text).
CATEGORIES: dict[str, list[str]] = {
    "информация": ["адрес", "телефон", "часы работы", "где наход"],
    "запись": ["запис", "прием", "врач", "клиник"],
    "симптомы": ["болит", "температур", "симптом", "плохо", "болею"],
    "рецепт": ["рецепт", "лекарств", "препарат", "дозировк"],
}

# Category used when no keyword matches.
FALLBACK_CATEGORY = "информация"

# Stems indicating a medical-advice question. Such questions must include a
# medical disclaimer even when they don't fall into "симптомы"/"рецепт".
# NOTE: deliberately excludes "врач", "запис", "клиник", "адрес", "прием"
# so that appointment / pure-info requests are not forced to add a disclaimer.
MEDICAL_ADVICE_KEYWORDS = [
    "диабет",
    "вич",
    "инсулин",
    "таблетк",
    "препарат",
    "лекарств",
    "дозировк",
    "рецепт",
    "диагноз",
    "лечени",
    "принимать",
    "назначени",
    "побочн",
    "симптом",
    "болит",
    "температур",
]

_RESPONSE_TEMPLATES: dict[str, str] = {
    "запись": (
        "Я помогу вам с записью. Пожалуйста, уточните удобные дату и время, "
        "а также филиал клиники или нужного врача, и мы подберём свободный слот."
    ),
    "симптомы": (
        "Спасибо за описание. На основании указанных симптомов я не могу поставить "
        "диагноз; описание поможет врачу подготовиться к приёму."
    ),
    "информация": (
        "Вот запрошенная информация о клинике. Адрес, телефон и часы работы "
        "указаны на сайте; подскажите, что именно вас интересует, и я уточню детали."
    ),
    "рецепт": (
        "По вашему запросу о рецепте или лекарствах: информация носит справочный "
        "характер, а назначение и дозировку определяет врач."
    ),
}


def predict_category(text: str) -> str:
    """Predict the category for ``text`` using keyword matching.

    The text is normalized with :func:`clean_text`. Each category is scored by
    the number of keyword occurrences (substring matches); the category with the
    highest score wins, ties are broken by the order in :data:`CATEGORIES`.
    Returns :data:`FALLBACK_CATEGORY` when nothing matches.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return FALLBACK_CATEGORY

    scores: dict[str, int] = {category: 0 for category in CATEGORIES}

    for category, keywords in CATEGORIES.items():
        for keyword in keywords:
            normalized_keyword = clean_text(keyword)
            if not normalized_keyword:
                continue
            scores[category] += cleaned.count(normalized_keyword)

    best_category = FALLBACK_CATEGORY
    best_score = 0
    for category in CATEGORIES:  # insertion order -> stable tie-breaking
        if scores[category] > best_score:
            best_score = scores[category]
            best_category = category

    return best_category


def _is_medical_advice(text: str) -> bool:
    """Return True if ``text`` looks like a medical-advice question."""
    cleaned = clean_text(text)
    return any(keyword in cleaned for keyword in MEDICAL_ADVICE_KEYWORDS)


def generate_response(category: str, text: str = "") -> str:
    """Generate a mock answer for ``category``.

    For categories in :data:`DISCLAIMER_CATEGORIES` ("симптомы", "рецепт") the
    mandatory medical disclaimer :data:`MEDICAL_DISCLAIMER` is always appended.
    """
    base = _RESPONSE_TEMPLATES.get(category, _RESPONSE_TEMPLATES[FALLBACK_CATEGORY])

    needs_disclaimer = category in DISCLAIMER_CATEGORIES or _is_medical_advice(text)
    if needs_disclaimer:
        return f"{base} {MEDICAL_DISCLAIMER} обратитесь к врачу."

    return base
