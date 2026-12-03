import locale
import os

from i18n.translations_zh import ZH


def _system_is_chinese():
    # POSIX precedence order first, then the process locale (covers Windows)
    candidates = [os.environ.get(var) for var in (
        "LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG")]
    candidates.append(locale.getlocale()[0])
    lang = next((c for c in candidates if c), "").lower()
    return lang.startswith("zh") or "chinese" in lang


_TRANSLATIONS = ZH if _system_is_chinese() else {}


def _(text):
    return _TRANSLATIONS.get(text, text)
