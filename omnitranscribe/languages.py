"""Unified language registry and cross-backend code normalization.

Provides:
- All 100 OpenAI Whisper languages (with Chinese + English display names)
- Simplified / Traditional Chinese and "none" target language support
- Normalization across Whisper, Google Translate (deep-translator), and LLM prompts

Pure standard library so lightweight unit tests and CLI/GUI can import it
without loading PyTorch, Whisper, or deep-translator.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# Top-pinned high-frequency languages (code, Chinese name, English name)
_COMMON_WHISPER_LANGUAGES: List[Tuple[str, str, str]] = [
    ("zh", "中文", "Chinese"),
    ("en", "英语", "English"),
    ("ja", "日语", "Japanese"),
    ("ko", "韩语", "Korean"),
    ("es", "西班牙语", "Spanish"),
    ("fr", "法语", "French"),
    ("de", "德语", "German"),
    ("ru", "俄语", "Russian"),
    ("ar", "阿拉伯语", "Arabic"),
    ("hi", "印地语", "Hindi"),
    ("pt", "葡萄牙语", "Portuguese"),
    ("it", "意大利语", "Italian"),
    ("nl", "荷兰语", "Dutch"),
    ("pl", "波兰语", "Polish"),
    ("tr", "土耳其语", "Turkish"),
    ("vi", "越南语", "Vietnamese"),
    ("th", "泰语", "Thai"),
    ("sv", "瑞典语", "Swedish"),
]

# Remaining 82 official OpenAI Whisper languages (total 100 with common above)
_OTHER_WHISPER_LANGUAGES: List[Tuple[str, str, str]] = [
    ("af", "南非荷兰语", "Afrikaans"),
    ("sq", "阿尔巴尼亚语", "Albanian"),
    ("am", "阿姆哈拉语", "Amharic"),
    ("hy", "亚美尼亚语", "Armenian"),
    ("as", "阿萨姆语", "Assamese"),
    ("az", "阿塞拜疆语", "Azerbaijani"),
    ("ba", "巴什基尔语", "Bashkir"),
    ("eu", "巴斯克语", "Basque"),
    ("be", "白俄罗斯语", "Belarusian"),
    ("bn", "孟加拉语", "Bengali"),
    ("bs", "波斯尼亚语", "Bosnian"),
    ("br", "布列塔尼语", "Breton"),
    ("bg", "保加利亚语", "Bulgarian"),
    ("yue", "粤语", "Cantonese"),
    ("ca", "加泰罗尼亚语", "Catalan"),
    ("hr", "克罗地亚语", "Croatian"),
    ("cs", "捷克语", "Czech"),
    ("da", "丹麦语", "Danish"),
    ("et", "爱沙尼亚语", "Estonian"),
    ("fo", "法罗语", "Faroese"),
    ("fi", "芬兰语", "Finnish"),
    ("gl", "加利西亚语", "Galician"),
    ("ka", "格鲁吉亚语", "Georgian"),
    ("el", "希腊语", "Greek"),
    ("gu", "古吉拉特语", "Gujarati"),
    ("ht", "海地克里奥尔语", "Haitian Creole"),
    ("ha", "豪萨语", "Hausa"),
    ("haw", "夏威夷语", "Hawaiian"),
    ("he", "希伯来语", "Hebrew"),
    ("hu", "匈牙利语", "Hungarian"),
    ("is", "冰岛语", "Icelandic"),
    ("id", "印度尼西亚语", "Indonesian"),
    ("jw", "爪哇语", "Javanese"),
    ("kn", "卡纳达语", "Kannada"),
    ("kk", "哈萨克语", "Kazakh"),
    ("km", "高棉语", "Khmer"),
    ("lo", "老挝语", "Lao"),
    ("la", "拉丁语", "Latin"),
    ("lv", "拉脱维亚语", "Latvian"),
    ("ln", "林加拉语", "Lingala"),
    ("lt", "立陶宛语", "Lithuanian"),
    ("lb", "卢森堡语", "Luxembourgish"),
    ("mk", "马其顿语", "Macedonian"),
    ("mg", "马尔加什语", "Malagasy"),
    ("ms", "马来语", "Malay"),
    ("ml", "马拉雅拉姆语", "Malayalam"),
    ("mt", "马耳他语", "Maltese"),
    ("mi", "毛利语", "Maori"),
    ("mr", "马拉地语", "Marathi"),
    ("mn", "蒙古语", "Mongolian"),
    ("my", "缅甸语", "Myanmar"),
    ("ne", "尼泊尔语", "Nepali"),
    ("no", "挪威语", "Norwegian"),
    ("nn", "新挪威语", "Nynorsk"),
    ("oc", "奥克语", "Occitan"),
    ("ps", "普什图语", "Pashto"),
    ("fa", "波斯语", "Persian"),
    ("pa", "旁遮普语", "Punjabi"),
    ("ro", "罗马尼亚语", "Romanian"),
    ("sa", "梵语", "Sanskrit"),
    ("sr", "塞尔维亚语", "Serbian"),
    ("sn", "修纳语", "Shona"),
    ("sd", "信德语", "Sindhi"),
    ("si", "僧伽罗语", "Sinhala"),
    ("sk", "斯洛伐克语", "Slovak"),
    ("sl", "斯洛文尼亚语", "Slovenian"),
    ("so", "索马里语", "Somali"),
    ("su", "巽他语", "Sundanese"),
    ("sw", "斯瓦希里语", "Swahili"),
    ("tl", "他加禄语", "Tagalog"),
    ("tg", "塔吉克语", "Tajik"),
    ("ta", "泰米尔语", "Tamil"),
    ("tt", "鞑靼语", "Tatar"),
    ("te", "泰卢固语", "Telugu"),
    ("bo", "藏语", "Tibetan"),
    ("tk", "土库曼语", "Turkmen"),
    ("uk", "乌克兰语", "Ukrainian"),
    ("ur", "乌尔都语", "Urdu"),
    ("uz", "乌兹别克语", "Uzbek"),
    ("cy", "威尔士语", "Welsh"),
    ("yi", "意第绪语", "Yiddish"),
    ("yo", "约鲁巴语", "Yoruba"),
]

WHISPER_LANGUAGES: List[Tuple[str, str, str]] = (
    _COMMON_WHISPER_LANGUAGES + _OTHER_WHISPER_LANGUAGES
)

_AUTO_ENTRY: Tuple[str, str, str] = ("auto", "自动检测", "Auto")
_NONE_ENTRY: Tuple[str, str, str] = ("none", "不翻译", "None")
_TARGET_CHINESE_ENTRIES: List[Tuple[str, str, str]] = [
    ("zh-CN", "简体中文", "Simplified Chinese"),
    ("zh-TW", "繁体中文", "Traditional Chinese"),
]

SOURCE_LANGUAGE_ENTRIES: List[Tuple[str, str, str]] = [_AUTO_ENTRY] + WHISPER_LANGUAGES
TARGET_LANGUAGE_ENTRIES: List[Tuple[str, str, str]] = (
    [_NONE_ENTRY]
    + _TARGET_CHINESE_ENTRIES
    + [entry for entry in WHISPER_LANGUAGES if entry[0] != "zh"]
)


def format_language_label(code: str, zh_name: str, en_name: str) -> str:
    """Format a searchable bilingual dropdown label, e.g. '乌克兰语 · Ukrainian (uk)'."""
    return f"{zh_name} · {en_name} ({code})"


# Canonical code -> Chinese name (for LLM prompts and UI lookup)
LANGUAGE_NAMES: Dict[str, str] = {
    code: zh_name
    for code, zh_name, _ in (
        [_AUTO_ENTRY, _NONE_ENTRY] + _TARGET_CHINESE_ENTRIES + WHISPER_LANGUAGES
    )
}

# Canonical case mapping for region-tagged codes
_CANONICAL_CODES: Dict[str, str] = {
    "zh-cn": "zh-CN",
    "zh_cn": "zh-CN",
    "zh-hans": "zh-CN",
    "zh-tw": "zh-TW",
    "zh_tw": "zh-TW",
    "zh-hk": "zh-TW",
    "zh-hant": "zh-TW",
}

# Build lookup tables from labels / Chinese names / English names / codes -> canonical code
_NAME_TO_CODE: Dict[str, str] = {}
for _code, _zh, _en in (
    [_AUTO_ENTRY, _NONE_ENTRY] + _TARGET_CHINESE_ENTRIES + WHISPER_LANGUAGES
):
    _NAME_TO_CODE[_code.lower()] = _code
    _NAME_TO_CODE[_zh.lower()] = _code
    _NAME_TO_CODE[_en.lower()] = _code
    _NAME_TO_CODE[format_language_label(_code, _zh, _en).lower()] = _code

# Extra common aliases (legacy Chinese labels and ISO-639 variants)
_NAME_TO_CODE.update(
    {
        "英文": "en",
        "日文": "ja",
        "韩文": "ko",
        "中文（简体）": "zh-CN",
        "中文（繁体）": "zh-TW",
        "繁体": "zh-TW",
        "简体": "zh-CN",
        "chinese (simplified)": "zh-CN",
        "chinese (traditional)": "zh-TW",
        "filipino": "tl",
        "burmese": "my",
        "javanese": "jw",
        "jv": "jw",
        "fil": "tl",
        "iw": "he",
        "nb": "no",
    }
)

_SOURCE_CODE_TO_LABEL: Dict[str, str] = {
    code: format_language_label(code, zh, en)
    for code, zh, en in SOURCE_LANGUAGE_ENTRIES
}
_TARGET_CODE_TO_LABEL: Dict[str, str] = {
    code: format_language_label(code, zh, en)
    for code, zh, en in TARGET_LANGUAGE_ENTRIES
}
# Legacy projects saved with target_language="zh" display as Simplified Chinese
_TARGET_CODE_TO_LABEL["zh"] = _TARGET_CODE_TO_LABEL["zh-CN"]

_LABEL_CODE_RE = re.compile(r"\(([A-Za-z][A-Za-z0-9_-]*)\)\s*$")


def source_language_choices() -> List[str]:
    """Dropdown choices for transcription source language (Auto + 100 Whisper languages)."""
    return [format_language_label(c, z, e) for c, z, e in SOURCE_LANGUAGE_ENTRIES]


def target_language_choices() -> List[str]:
    """Dropdown choices for translation target language (None + zh-CN/zh-TW + 99 languages)."""
    return [format_language_label(c, z, e) for c, z, e in TARGET_LANGUAGE_ENTRIES]


def code_to_source_label(code: Optional[str]) -> str:
    """Convert a stored source language code back to its dropdown label (or raw custom text)."""
    parsed = parse_language_input(code, default="auto")
    return _SOURCE_CODE_TO_LABEL.get(parsed, parsed)


def code_to_target_label(code: Optional[str]) -> str:
    """Convert a stored target language code back to its dropdown label (or raw custom text)."""
    parsed = parse_language_input(code, default="zh-CN")
    return _TARGET_CODE_TO_LABEL.get(parsed, parsed)


def parse_language_input(value: Optional[str], *, default: str = "auto") -> str:
    """Parse a dropdown label, language name, or code into a canonical code.

    Unrecognized non-empty inputs are returned stripped so power users can still
    pass custom language codes or names to LLM translators.
    """
    raw = (value or "").strip()
    if not raw:
        return default

    low = raw.lower()
    if low in _CANONICAL_CODES:
        return _CANONICAL_CODES[low]
    if low in _NAME_TO_CODE:
        return _NAME_TO_CODE[low]

    match = _LABEL_CODE_RE.search(raw)
    if match:
        extracted = match.group(1)
        ext_low = extracted.lower()
        return _CANONICAL_CODES.get(ext_low, _NAME_TO_CODE.get(ext_low, extracted))

    return raw


# Whisper expects ISO codes without regional tags and uses a few specific codes
_WHISPER_CODE_MAP: Dict[str, str] = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hk": "zh",
    "zh-hans": "zh",
    "zh-hant": "zh",
    "jv": "jw",
    "fil": "tl",
    "iw": "he",
    "nb": "no",
}


def normalize_whisper_language(value: Optional[str]) -> Optional[str]:
    """Normalize a source language input to what OpenAI Whisper expects (None for auto)."""
    parsed = parse_language_input(value, default="auto")
    low = parsed.lower()
    if low in ("", "auto", "none"):
        return None
    return _WHISPER_CODE_MAP.get(low, low)


# Google Translate (deep-translator) requires specific codes for several languages
_GOOGLE_TARGET_MAP: Dict[str, str] = {
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh_cn": "zh-CN",
    "zh-hans": "zh-CN",
    "zh-tw": "zh-TW",
    "zh_tw": "zh-TW",
    "zh-hk": "zh-TW",
    "zh-hant": "zh-TW",
    "yue": "zh-TW",
    "he": "iw",
    "jv": "jw",
    "fil": "tl",
    "nb": "no",
    "nn": "no",
    "mni-mtei": "mni-Mtei",
}


def normalize_google_target(value: str) -> str:
    """Normalize a target language input to the code expected by deep-translator."""
    parsed = parse_language_input(value, default="zh-CN")
    low = parsed.lower()
    return _GOOGLE_TARGET_MAP.get(low, low)


def language_prompt_name(value: str) -> str:
    """Return a clear natural-language name for LLM translation prompts."""
    parsed = parse_language_input(value, default="zh-CN")
    if parsed in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[parsed]
    low = parsed.lower()
    if low in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[low]
    return parsed
