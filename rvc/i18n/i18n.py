"""Lightweight UI translation helper.

Language selection order:
    1. The ``language`` argument, if it is given and is not "Auto"
    2. The ``RVC_LANG`` environment variable (e.g. ``RVC_LANG=id_ID``)
    3. The system locale (``LC_MESSAGES``, ``LANG``)
    4. ``en_US``

Language codes are matched case-insensitively and accept common variants:
``en``, ``en-US``, ``en_us`` all resolve to ``en_US``; ``id`` resolves to ``id_ID``.

Any key that is missing from the selected locale falls back to ``en_US`` and
then to the key itself, so a partially translated locale never shows blanks.
"""

import json
import locale
import os
from functools import lru_cache

LOCALE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locale")
DEFAULT_LANGUAGE = "en_US"
ENV_VAR = "RVC_LANG"


def available_languages() -> list:
    """Return the names of all locale files, e.g. ``["en_US", "id_ID", ...]``."""
    return sorted(
        os.path.splitext(name)[0]
        for name in os.listdir(LOCALE_DIR)
        if name.endswith(".json")
    )


def normalize_language(name):
    """Map a user-supplied code to an installed locale name, or None if unknown."""
    if not name:
        return None
    # Strip encoding/modifier suffixes such as "en_US.UTF-8" or "de_DE@euro".
    name = name.split(".")[0].split("@")[0].strip().replace("-", "_")
    if not name or name.lower() == "auto" or name.lower() in ("c", "posix"):
        return None

    installed = {lang.lower(): lang for lang in available_languages()}
    key = name.lower()
    if key in installed:
        return installed[key]

    # Fall back to a match on the language part only ("id" -> "id_ID").
    prefix = key.split("_")[0]
    for lower, original in installed.items():
        if lower.split("_")[0] == prefix:
            return original
    return None


def _system_language():
    try:
        language, _ = locale.getlocale(locale.LC_MESSAGES)
    except (ValueError, TypeError):
        language = None
    if language:
        return language
    return os.environ.get("LC_ALL") or os.environ.get("LANG")


def resolve_language(language=None) -> str:
    """Return the locale name that should be used, always one that exists."""
    candidates = [language, os.environ.get(ENV_VAR), _system_language()]
    for candidate in candidates:
        resolved = normalize_language(candidate)
        if resolved:
            return resolved
    return DEFAULT_LANGUAGE


@lru_cache(maxsize=None)
def _load(language: str) -> dict:
    with open(os.path.join(LOCALE_DIR, f"{language}.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_language_list(language) -> dict:
    """Load a locale file by name. Kept for backwards compatibility."""
    resolved = normalize_language(language) or DEFAULT_LANGUAGE
    return dict(_load(resolved))


class I18nAuto:
    def __init__(self, language=None):
        self.language = resolve_language(language)
        self.language_map = _load(self.language)
        self.fallback_map = (
            _load(DEFAULT_LANGUAGE) if self.language != DEFAULT_LANGUAGE else {}
        )

    def __call__(self, key: str) -> str:
        return self.language_map.get(key) or self.fallback_map.get(key) or key

    def __repr__(self):
        return "Use Language: " + self.language
