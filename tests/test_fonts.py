"""Unit tests for subtitle font resolution, ZIP extraction, and SHA-256 verification."""
import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import omnitranscribe.fonts as fonts


class FontResolutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patcher_print = mock.patch("builtins.print")
        self.patcher_print.start()

    def tearDown(self):
        self.patcher_print.stop()
        self.tmp.cleanup()

    def test_extract_font_from_zip_ignores_macos_resource_forks(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("__MACOSX/ChillDuanSans v1.3/._ChillDuanSansVF.ttf", b"junk")
            zf.writestr("ChillDuanSans v1.3/ChillDuanSansVF.ttf", b"real-font-bytes")
        extracted = fonts.extract_font_from_zip_bytes(buf.getvalue())
        self.assertEqual(extracted, b"real-font-bytes")

    def test_resolve_priority_custom_env_cache_then_system(self):
        custom = self.root / "custom.ttf"
        custom.write_bytes(b"custom")
        env_font = self.root / "env.ttf"
        env_font.write_bytes(b"env")
        cache_dir = self.root / "cache"
        cache_dir.mkdir()
        cached = cache_dir / fonts.FONT_FILENAME
        cached.write_bytes(b"cached")

        with mock.patch.dict(os.environ, {"OMNITRANSCRIBE_FONT_PATH": str(env_font)}):
            self.assertEqual(
                fonts.resolve_subtitle_font(str(custom), allow_download=False, cache_dir=cache_dir),
                str(custom),
            )
            self.assertEqual(
                fonts.resolve_subtitle_font(None, allow_download=False, cache_dir=cache_dir),
                str(env_font),
            )

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OMNITRANSCRIBE_FONT_PATH", None)
            with mock.patch.object(fonts, "bundled_font_path", return_value=self.root / "missing.ttf"):
                self.assertEqual(
                    fonts.resolve_subtitle_font(None, allow_download=False, cache_dir=cache_dir),
                    str(cached),
                )

    def test_offline_fallback_uses_system_font_without_raising(self):
        empty_cache = self.root / "empty_cache"
        with mock.patch.dict(os.environ, {"OMNITRANSCRIBE_NO_FONT_DOWNLOAD": "1"}):
            os.environ.pop("OMNITRANSCRIBE_FONT_PATH", None)
            with mock.patch.object(
                fonts, "bundled_font_path", return_value=self.root / "missing.ttf"
            ), mock.patch.object(fonts, "system_cjk_font", return_value="/sys/CJK.ttc"):
                resolved = fonts.resolve_subtitle_font(None, allow_download=True, cache_dir=empty_cache)
                self.assertEqual(resolved, "/sys/CJK.ttc")

    def test_download_default_font_verifies_sha256(self):
        payload = b"verified-font-data"
        good_sha = fonts.sha256_bytes(payload)
        dest = self.root / "out" / fonts.FONT_FILENAME

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return payload

        with mock.patch.object(fonts.urllib.request, "urlopen", return_value=FakeResp()):
            result = fonts.download_default_font(
                dest, url="https://example.test/ChillDuanSansVF.ttf", expected_sha256=good_sha
            )
            self.assertEqual(result, dest)
            self.assertEqual(dest.read_bytes(), payload)

        bad_dest = self.root / "out" / "bad.ttf"
        with mock.patch.object(fonts.urllib.request, "urlopen", return_value=FakeResp()):
            with self.assertRaises(ValueError):
                fonts.download_default_font(
                    bad_dest,
                    url="https://example.test/ChillDuanSansVF.ttf",
                    expected_sha256="0" * 64,
                )
        self.assertFalse(bad_dest.exists())


if __name__ == "__main__":
    unittest.main()
