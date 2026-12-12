# TODO / 进度

## 已完成

- ✅ 产品化断点续传管线（SQLite 项目库 + 分块转录/翻译检查点，`omnitranscribe/resumable_pipeline.py`）
- ✅ 新版项目式 GUI（导入 → 转录 → 校对 → 翻译 → 导出，`run.py --gui` / `--desktop`）
- ✅ 桌面打包（PyInstaller + Inno Setup / DMG，`.github/workflows/desktop-release.yml`）
- ✅ 2026-11 修复轮：`--language auto` 崩溃、批量模式强制日语、Claude/Gemini 兼容端点、
  `--fast/--quality/--gpu` 预设失效、`--subtitle-fontsize/-position` 无效、
  `.env` 的 WHISPER_*/TRANSLATION_MODEL 变量不生效等
- ✅ 健壮性/性能：Whisper 模型进程内缓存、翻译请求超时、eval()/mktemp()/裸 except 清理、
  缓存哈希单次计算
- ✅ GUI 视觉重做（渐变 Hero、语义化阶段胶囊、进度条卡片）
- ✅ ruff lint 接入并清零（`ruff.toml`）
- ✅ 单元测试扩充至 53 个（converter / cache / config / translator 纯函数 / project_store / subtitle_utils / languages / fonts / video_single_pass）
- ✅ CI：lint + 全量单测 + 全模块编译（`.github/workflows/product-tests.yml`）
- ✅ 字体合规：OFL 1.1 许可文本与来源说明（`FONTS.md`、`OFL-1.1.txt`）
- ✅ README 横幅压缩（5.5MB → 67KB）

## 待办

- [x] **双管线收敛与底层能力对齐（2026-12-13，v2.2.0）**：正式确立双模分工（CLI `BatchProcessor` 无状态直出 + GUI `ResumablePipeline` 断点续传项目库），并完成底层能力对齐：GUI 补齐设备选择、`initial_prompt` 与 Custom OpenAI 兼容端点；CLI 打通系统钥匙串密钥、新增 `--bilingual` 及原视频画面烧录 / 默认背景图回退；统一两处 FFmpeg 字幕烧录的字体与 `libass` 检测逻辑
- [x] **打包正规化**：`src/` → `omnitranscribe/` 包 + `pyproject.toml` + `omnitranscribe`/`omnitranscribe-gui` 命令，`pip install .` 可用
- [x] **仓库瘦身（2026-12-13，v2.2.0）**：常规 `git rm` 移除两个字体共 35MB 二进制；新增 `omnitranscribe/fonts.py` 通过 HTTP Range 仅按需拉取 10.6MB `ChillDuanSansVF.ttf` 并校验 SHA-256 缓存（离线自动降级系统 CJK 字体）；桌面打包 CI 通过 `scripts/fetch_bundled_font.py` 自动预置（不改写历史，可选 `git filter-repo` 指引已写入 `FONTS.md`）
- [x] **真实端到端验证（CLI）**（2026-11-14，macOS）：真实语音（say 合成）跑通 CLI 转录
  （auto 语言检测 + MPS + 缓存）、Google 翻译、`--target-language none`、
  LRC 转换、MP4 生成（真实字幕烧录，抽帧确认）；顺带修复 MPS 崩溃、
  `--target-language none` 误要 API key、ffmpeg 8 字幕滤镜语法三处问题
- [x] **GUI 路径的端到端验证（2026-12-13，macOS，Gradio 6.33）**：在隔离临时目录跑通 `ChillDuanSansVF.ttf` HTTP Range 下载与 SHA-256 校验、Gradio 6 UI 构建、真实 `say` 合成语音/视频的「导入 → Whisper 转录 → 字幕校对标脏 → 规范化 `zh-CN` 重译 → 导出双语 SRT/VTT/带歌词 MP3 → 删除项目」全流程及共享 `libass` 校验与 CLI `--bilingual`；顺带修复 Google Translate 默认 `zh` 未映射 `zh-CN` 导致静默不翻译及 `simple_mp3_embedder.py` 歌词正则笔误两处问题
- [x] **GUI 100+ 语言支持（2026-12-13，v2.2.0）**：新增 `omnitranscribe/languages.py` 收录 Whisper 全部 100 种语言（中英可搜索标签 + 简/繁中文 +「不翻译」自动联动导出页“原文” + 自由输入兜底），并统一 Whisper / Google Translate / LLM 语言码映射
- [x] 视频生成单遍编码（2026-11-15，`-vf` 链式滤镜；命令结构有回归单测，真机抽帧验证）
- [x] CLI 转录进度条（whisper 帧进度，长音频不再静默等待）
