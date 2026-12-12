"""Unit tests for the unified language registry and cross-backend code normalization."""
import unittest

from omnitranscribe.languages import (
    WHISPER_LANGUAGES,
    code_to_source_label,
    code_to_target_label,
    language_prompt_name,
    normalize_google_target,
    normalize_whisper_language,
    parse_language_input,
    source_language_choices,
    target_language_choices,
)


class LanguageRegistryTests(unittest.TestCase):
    def test_whisper_registry_contains_100_unique_languages(self):
        codes = [code for code, _, _ in WHISPER_LANGUAGES]
        self.assertEqual(len(codes), 100)
        self.assertEqual(len(set(codes)), 100)
        for expected in ("zh", "en", "ja", "ko", "uk", "yue", "jw", "bo", "haw"):
            self.assertIn(expected, codes)

    def test_dropdown_choices_include_special_entries(self):
        src = source_language_choices()
        tgt = target_language_choices()
        self.assertEqual(len(src), 101)  # auto + 100 whisper languages
        self.assertTrue(src[0].endswith("(auto)"))
        self.assertTrue(tgt[0].endswith("(none)"))
        self.assertIn("简体中文 · Simplified Chinese (zh-CN)", tgt)
        self.assertIn("繁体中文 · Traditional Chinese (zh-TW)", tgt)

    def test_parse_language_input_variants(self):
        self.assertEqual(parse_language_input("自动检测 · Auto (auto)"), "auto")
        self.assertEqual(parse_language_input("乌克兰语 · Ukrainian (uk)"), "uk")
        self.assertEqual(parse_language_input("简体中文 · Simplified Chinese (zh-CN)"), "zh-CN")
        self.assertEqual(parse_language_input("不翻译 · None (none)"), "none")
        self.assertEqual(parse_language_input("中文"), "zh")
        self.assertEqual(parse_language_input("Ukrainian"), "uk")
        self.assertEqual(parse_language_input("ZH_TW"), "zh-TW")
        self.assertEqual(parse_language_input("custom-lang"), "custom-lang")
        self.assertEqual(parse_language_input("", default="zh-CN"), "zh-CN")

    def test_normalize_whisper_language(self):
        self.assertIsNone(normalize_whisper_language("auto"))
        self.assertIsNone(normalize_whisper_language("自动检测"))
        self.assertIsNone(normalize_whisper_language(""))
        self.assertEqual(normalize_whisper_language("zh-CN"), "zh")
        self.assertEqual(normalize_whisper_language("zh-TW"), "zh")
        self.assertEqual(normalize_whisper_language("Ukrainian"), "uk")
        self.assertEqual(normalize_whisper_language("jv"), "jw")
        self.assertEqual(normalize_whisper_language("fil"), "tl")

    def test_normalize_google_target_fixes_zh_and_legacy_codes(self):
        self.assertEqual(normalize_google_target("zh"), "zh-CN")
        self.assertEqual(normalize_google_target("中文"), "zh-CN")
        self.assertEqual(normalize_google_target("zh-CN"), "zh-CN")
        self.assertEqual(normalize_google_target("zh-TW"), "zh-TW")
        self.assertEqual(normalize_google_target("yue"), "zh-TW")
        self.assertEqual(normalize_google_target("he"), "iw")
        self.assertEqual(normalize_google_target("jv"), "jw")
        self.assertEqual(normalize_google_target("fil"), "tl")
        self.assertEqual(normalize_google_target("uk"), "uk")

    def test_prompt_names_and_roundtrip_labels(self):
        self.assertEqual(language_prompt_name("zh-CN"), "简体中文")
        self.assertEqual(language_prompt_name("zh-TW"), "繁体中文")
        self.assertEqual(language_prompt_name("uk"), "乌克兰语")
        self.assertEqual(language_prompt_name("yue"), "粤语")
        self.assertEqual(language_prompt_name("klingon"), "klingon")

        self.assertTrue(code_to_source_label("uk").endswith("(uk)"))
        self.assertTrue(code_to_target_label("zh").endswith("(zh-CN)"))
        self.assertTrue(code_to_target_label("none").endswith("(none)"))
        self.assertEqual(code_to_target_label("klingon"), "klingon")


if __name__ == "__main__":
    unittest.main()
