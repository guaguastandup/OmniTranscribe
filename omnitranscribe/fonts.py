"""Subtitle font resolution and on-demand downloading for ChillDuanSansVF.

Font lookup order:
1. Explicit ``custom_font_path`` argument
2. ``OMNITRANSCRIBE_FONT_PATH`` environment variable
3. Bundled font next to the app / repo root (desktop builds or local checkout)
4. Cached font in the user's data directory (``<user_data_dir>/fonts/``)
5. On-demand download of ``ChillDuanSansVF.ttf`` from the official upstream
   GitHub release (verified by SHA-256), unless disabled via
   ``allow_download=False`` or ``OMNITRANSCRIBE_NO_FONT_DOWNLOAD=1``
6. Platform system CJK font fallback (PingFang / YaHei / Noto / WenQuanYi)
"""
from __future__ import annotations

import hashlib
import io
import os
import platform
import shutil
import struct
import sys
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Optional

try:
    from platformdirs import user_data_dir
except ImportError:  # pragma: no cover
    user_data_dir = None


FONT_FILENAME = "ChillDuanSansVF.ttf"
FONT_ZIP_MEMBER = "ChillDuanSans v1.3/ChillDuanSansVF.ttf"
FONT_DOWNLOAD_URL = (
    "https://github.com/Warren2060/ChillDuanSans/releases/download/v1.30/ChillDuanSans.v1.30.zip"
)
FONT_SHA256 = "966286fc44907d4123528e1efb98c08e51fff013cd083140fdad1bf6b593555c"
DEFAULT_TIMEOUT = 45
USER_AGENT = "OmniTranscribe/2.2.0"


def _project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def default_fonts_dir() -> Path:
    """Directory where on-demand downloaded fonts are cached."""
    if user_data_dir:
        return Path(user_data_dir("OmniTranscribe", "OmniTranscribe")) / "fonts"
    return Path.home() / ".omnitranscribe" / "fonts"


def cached_font_path(cache_dir: Optional[Path] = None) -> Path:
    return (cache_dir or default_fonts_dir()) / FONT_FILENAME


def bundled_font_path() -> Path:
    return _project_root() / FONT_FILENAME


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_font_from_zip_bytes(zip_bytes: bytes, target_filename: str = FONT_FILENAME) -> bytes:
    """Extract the target font file from an in-memory ZIP archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for info in archive.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or "/._" in name:
                continue
            if Path(name).name == target_filename:
                return archive.read(info)
    raise FileNotFoundError(f"{target_filename} not found inside downloaded archive")


def _extract_member_via_range(
    url: str,
    target_filename: str = FONT_FILENAME,
    timeout: int = DEFAULT_TIMEOUT,
) -> Optional[bytes]:
    """Fetch only the target font member from a remote ZIP using HTTP Range.

    The upstream ChillDuanSans v1.30 release archive is ~135 MB because it also
    contains dozens of static OTF weights, while ChillDuanSansVF.ttf itself is
    only ~10.6 MB compressed. Reading the ZIP central directory and fetching
    just that byte range avoids downloading ~125 MB of unused fonts.

    Returns ``None`` if the server does not support HTTP Range requests.
    """
    head_req = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(head_req, timeout=timeout) as resp:
        final_url = resp.geturl()
        content_length = resp.headers.get("Content-Length")
        accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
        if not content_length or "bytes" not in accept_ranges:
            return None
        total_size = int(content_length)

    tail_len = min(total_size, 65536)
    tail_start = total_size - tail_len
    tail_req = urllib.request.Request(
        final_url,
        headers={
            "Range": f"bytes={tail_start}-{total_size - 1}",
            "User-Agent": USER_AGENT,
        },
    )
    with urllib.request.urlopen(tail_req, timeout=timeout) as resp:
        tail = resp.read()

    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        return None
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
    if cd_offset < tail_start:
        cd_req = urllib.request.Request(
            final_url,
            headers={
                "Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}",
                "User-Agent": USER_AGENT,
            },
        )
        with urllib.request.urlopen(cd_req, timeout=timeout) as resp:
            cd = resp.read()
    else:
        rel = cd_offset - tail_start
        cd = tail[rel : rel + cd_size]

    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            comp_method,
            _,
            _,
            _,
            comp_size,
            _,
            name_len,
            extra_len,
            comment_len,
            _,
            _,
            _,
            lfh_offset,
        ) = struct.unpack_from("<HHHIIIHHHHHII", cd, pos + 10)
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", errors="replace")
        pos += 46 + name_len + extra_len + comment_len
        if name.startswith("__MACOSX/") or "/._" in name:
            continue
        if Path(name).name != target_filename:
            continue

        # Local file header is 30 bytes + variable filename/extra fields; fetch
        # the header plus compressed payload in a single Range request.
        span_end = min(total_size - 1, lfh_offset + 30 + name_len + extra_len + comp_size + 1024)
        member_req = urllib.request.Request(
            final_url,
            headers={
                "Range": f"bytes={lfh_offset}-{span_end}",
                "User-Agent": USER_AGENT,
            },
        )
        with urllib.request.urlopen(member_req, timeout=timeout) as resp:
            blob = resp.read()
        if blob[:4] != b"PK\x03\x04":
            return None
        lfh_name_len, lfh_extra_len = struct.unpack_from("<HH", blob, 26)
        data_start = 30 + lfh_name_len + lfh_extra_len
        compressed = blob[data_start : data_start + comp_size]
        if comp_method == 0:
            return compressed
        if comp_method == 8:
            return zlib.decompress(compressed, -zlib.MAX_WBITS)
        return None
    return None


def download_default_font(
    dest_path: Optional[Path] = None,
    *,
    url: Optional[str] = None,
    expected_sha256: Optional[str] = FONT_SHA256,
    timeout: int = DEFAULT_TIMEOUT,
) -> Path:
    """Download and verify ChillDuanSansVF.ttf, writing it atomically to dest_path."""
    target = Path(dest_path) if dest_path else cached_font_path()
    if target.exists():
        if not expected_sha256 or sha256_file(target) == expected_sha256:
            return target

    source_url = url or os.getenv("OMNITRANSCRIBE_FONT_URL") or FONT_DOWNLOAD_URL
    target.parent.mkdir(parents=True, exist_ok=True)

    font_bytes: Optional[bytes] = None
    if source_url.lower().endswith(".zip"):
        for _ in range(2):
            try:
                font_bytes = _extract_member_via_range(source_url, FONT_FILENAME, timeout=timeout)
                if font_bytes is not None:
                    break
            except Exception:
                font_bytes = None
        if font_bytes is None:
            req = urllib.request.Request(source_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                font_bytes = extract_font_from_zip_bytes(resp.read(), FONT_FILENAME)
    else:
        req = urllib.request.Request(source_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            font_bytes = resp.read()

    if expected_sha256:
        actual = sha256_bytes(font_bytes)
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {FONT_FILENAME}: expected {expected_sha256}, got {actual}"
            )

    fd, tmp_name = tempfile.mkstemp(prefix=".font_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(font_bytes)
        shutil.move(tmp_name, str(target))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return target


def system_cjk_font() -> str:
    """Locate a platform system CJK font file (or font family name fallback)."""
    system = platform.system()

    if system == "Darwin":
        candidates = [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Supplemental/PingFang.ttc",
            "/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/hiroshge.ttc",
            "/System/Library/Fonts/Supplemental/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/STHeitiSC-Light.ttc",
            "/System/Library/Fonts/STHeitiSC-Medium.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return "PingFang SC"

    if system == "Linux":
        candidates = [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return "WenQuanYi Zen Hei"

    if system == "Windows":
        fonts_dir = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "Fonts")
        candidates = [
            os.path.join(fonts_dir, "msyh.ttc"),
            os.path.join(fonts_dir, "msyhbd.ttc"),
            os.path.join(fonts_dir, "simsun.ttc"),
            os.path.join(fonts_dir, "simhei.ttf"),
            os.path.join(fonts_dir, "dengxian.ttf"),
            os.path.join(fonts_dir, "simkai.ttf"),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return "Microsoft YaHei"

    return ""


def _download_disabled() -> bool:
    return os.getenv("OMNITRANSCRIBE_NO_FONT_DOWNLOAD", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def resolve_subtitle_font(
    custom_font_path: Optional[str] = None,
    *,
    allow_download: bool = True,
    cache_dir: Optional[Path] = None,
) -> str:
    """Resolve the best available subtitle font path for FFmpeg/libass."""
    if custom_font_path:
        if os.path.exists(custom_font_path):
            print(f"Using custom font: {custom_font_path}")
            return custom_font_path
        print(f"Warning: Custom font not found at {custom_font_path}, falling back to default font")

    env_font = os.environ.get("OMNITRANSCRIBE_FONT_PATH")
    if env_font and os.path.exists(env_font):
        print(f"Using font from environment variable: {env_font}")
        return env_font

    bundled = bundled_font_path()
    if bundled.exists():
        print(f"Using bundled font: {bundled}")
        return str(bundled)

    cached = cached_font_path(cache_dir)
    if cached.exists():
        print(f"Using cached font: {cached}")
        return str(cached)

    if allow_download and not _download_disabled():
        try:
            print(f"Downloading default subtitle font ({FONT_FILENAME}) to {cached} ...")
            downloaded = download_default_font(cached)
            print(f"Downloaded and cached subtitle font: {downloaded}")
            return str(downloaded)
        except Exception as exc:
            print(
                f"Notice: Could not download {FONT_FILENAME} ({exc}); "
                "falling back to system CJK font."
            )

    fallback = system_cjk_font()
    if fallback:
        print(f"Using system font: {fallback}")
    else:
        print("Warning: Unknown platform, using default font (may not display Chinese correctly)")
    return fallback
