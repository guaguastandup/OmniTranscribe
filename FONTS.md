# Subtitle Fonts

OmniTranscribe uses **ChillDuanSansVF** (寒蝉端黑体, by Warren2060) as the default
subtitle font for generated MP4 videos. The font is licensed under the
[SIL Open Font License 1.1](./OFL-1.1.txt), which permits free use, embedding,
and redistribution (including commercially) as long as the license text travels
along and the font stays under OFL.

| File | Font | Upstream project | Copyright / Reserved Font Name |
|---|---|---|---|
| `ChillDuanSansVF.ttf` | 寒蝉端黑体 ChillDuanSans (v1.30) | https://github.com/Warren2060/ChillDuanSans | © 2023 ChillType, RFN "Duan" (derived from Source Han Sans / 思源黑体 and Figtree) |

## Delivery & Caching

To keep the Git repository lightweight, the font binary is no longer checked into
source control:

- **Source / `pip` installs**: The first time MP4 video subtitle rendering runs,
  `omnitranscribe/fonts.py` fetches only `ChillDuanSansVF.ttf` (~10.6 MB via HTTP
  Range from the upstream v1.30 release archive), verifies its SHA-256 digest
  (`966286fc44907d4123528e1efb98c08e51fff013cd083140fdad1bf6b593555c`), and caches
  it in the user data directory (`<user_data_dir>/fonts/ChillDuanSansVF.ttf`).
- **Offline fallback**: If you are offline or set `OMNITRANSCRIBE_NO_FONT_DOWNLOAD=1`,
  subtitle rendering automatically falls back to platform system CJK fonts
  (macOS PingFang, Windows Microsoft YaHei, Linux Noto CJK / WenQuanYi) without
  failing.
- **Desktop builds**: `.github/workflows/desktop-release.yml` runs
  `python scripts/fetch_bundled_font.py` during CI packaging so the macOS DMG and
  Windows installer ship `ChillDuanSansVF.ttf` and `OFL-1.1.txt` pre-bundled for
  offline use.
- **Custom fonts**: Pass `--font-path /path/to/font.ttf` or set
  `OMNITRANSCRIBE_FONT_PATH`.

## Notes

- If you modify the font, the derivative must stay under OFL 1.1 and must not use
  the Reserved Font Name `"Duan"` (see `OFL-1.1.txt`, conditions 3 & 5).
- Optional Git history cleanup: the two legacy font binaries were removed via a
  normal `git rm` to preserve existing commit SHAs. If you later wish to purge
  them from historical Git objects before cutting a release tag, run
  `git filter-repo --invert-paths --path ChillDuanSansVF.ttf --path ChillHuoFangSong_Regular.otf`
  and force-push `main`.
