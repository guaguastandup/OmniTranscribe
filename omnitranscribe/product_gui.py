from __future__ import annotations

import html
import inspect
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import gradio as gr

from .app_settings import AppSettings
from .languages import (
    code_to_source_label,
    code_to_target_label,
    parse_language_input,
    source_language_choices,
    target_language_choices,
)
from .project_store import ProjectStore
from .resumable_pipeline import ResumablePipeline, bootstrap_runtime


TRANSLATION_MODELS = [
    ("Google Translate · 免费免配置", "google"),
    ("DeepSeek", "deepseek"),
    ("Gemini", "gemini"),
    ("Qwen", "qwen"),
    ("Claude", "claude"),
    ("OpenAI", "gpt"),
    ("Custom · OpenAI 兼容接口", "custom"),
]
DEVICE_CHOICES = ["auto", "cpu", "cuda", "mps"]
STAGE_LABELS = {
    "imported": "已导入",
    "transcribing": "正在转录",
    "transcription_paused": "转录已暂停",
    "transcribed": "待校对",
    "editing": "校对中",
    "translating": "正在翻译",
    "translation_paused": "翻译已暂停",
    "translated": "译文待校对",
    "ready_to_export": "可导出",
    "exported": "已导出",
}
# Semantic color tone per stage (drives the summary card's stage pill)
STAGE_TONES = {
    "imported": "tone-idle",
    "transcribing": "tone-run",
    "transcription_paused": "tone-pause",
    "transcribed": "tone-ok",
    "editing": "tone-ok",
    "translating": "tone-run",
    "translation_paused": "tone-pause",
    "translated": "tone-ok",
    "ready_to_export": "tone-ok",
    "exported": "tone-done",
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".wmv", ".flv", ".webm", ".m4v"}


class ProductGUI:
    def __init__(self):
        bootstrap_runtime()
        self.settings = AppSettings()
        self.settings.apply_to_environment()
        self.store = ProjectStore()
        self.pipeline = ResumablePipeline(self.store)
        self.stop_flags: Dict[Tuple[str, str], threading.Event] = {}
        self.theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="lg")

    def _flag(self, project_id: str, task: str) -> threading.Event:
        key = (project_id, task)
        if key not in self.stop_flags:
            self.stop_flags[key] = threading.Event()
        return self.stop_flags[key]

    def _project_choices(self):
        return [
            (
                f"{project.name} · {STAGE_LABELS.get(project.stage, project.stage)} · {project.id[:8]}",
                project.id,
            )
            for project in self.store.list_projects()
        ]

    def _summary(self, project_id: Optional[str]) -> str:
        if not project_id:
            return "<div class='empty-state'>👋 创建或打开一个项目后，这里会显示处理进度。</div>"
        project = self.store.get_project(project_id)
        transcribe = self.store.get_checkpoint(project_id, "transcription")
        translate = self.store.get_checkpoint(project_id, "translation")

        def progress_text(checkpoint):
            total = int(checkpoint.get("total_units", 0) or 0)
            done = int(checkpoint.get("completed_units", 0) or 0)
            return "尚未开始" if not total else f"{done}/{total}"

        def progress_bar(checkpoint):
            total = int(checkpoint.get("total_units", 0) or 0)
            done = int(checkpoint.get("completed_units", 0) or 0)
            ratio = 0 if not total else min(1.0, done / total)
            return f"<div class='bar'><i style='width:{int(ratio * 100)}%'></i></div>"

        tone = STAGE_TONES.get(project.stage, "tone-idle")
        stage = html.escape(STAGE_LABELS.get(project.stage, project.stage))
        name = html.escape(project.name)
        source = html.escape(Path(project.source_path).name)
        return f"""
        <div class="project-card">
          <div class="project-card-top">
            <div><div class="eyebrow">当前项目</div><h2>{name}</h2></div>
            <span class="stage-pill {tone}">{stage}</span>
          </div>
          <div class="meta-grid">
            <div><span>🎬 源文件</span><strong title="{source}">{source}</strong></div>
            <div><span>🎧 转录</span><strong>{progress_text(transcribe)}</strong>{progress_bar(transcribe)}</div>
            <div><span>🌐 翻译</span><strong>{progress_text(translate)}</strong>{progress_bar(translate)}</div>
            <div><span>💬 字幕</span><strong>{len(self.store.list_segments(project_id))} 条</strong></div>
          </div>
        </div>
        """

    def _editor_rows(self, project_id: Optional[str]):
        return [] if not project_id else self.pipeline.editor_rows(project_id)

    def _preview_updates(self, project_id: Optional[str]):
        if not project_id:
            return gr.update(visible=False, value=None), gr.update(visible=False, value=None)
        project = self.store.get_project(project_id)
        if Path(project.source_path).suffix.lower() in VIDEO_EXTENSIONS:
            return gr.update(visible=True, value=project.source_path), gr.update(visible=False, value=None)
        return gr.update(visible=False, value=None), gr.update(visible=True, value=project.source_path)

    def create_project(
        self,
        media_file: Optional[str],
        name: str,
        source_language: str,
        target_language: str,
        whisper_model: str,
        translation_model: str,
        device: str = "auto",
        initial_prompt: str = "",
    ):
        if not media_file:
            raise gr.Error("请先选择音频或视频文件")
        src_code = parse_language_input(source_language, default="auto")
        tgt_code = parse_language_input(target_language, default="zh-CN")
        project = self.pipeline.create_project(
            media_file,
            name=name or None,
            source_language=src_code,
            target_language=tgt_code,
            whisper_model=whisper_model,
            translation_model=translation_model,
            device=device or "auto",
            initial_prompt=(initial_prompt or "").strip() or None,
        )
        default_subtitle_mode = "原文" if tgt_code == "none" else "双语"
        return (
            project.id,
            gr.update(choices=self._project_choices(), value=project.id),
            self._summary(project.id),
            self._editor_rows(project.id),
            f"已创建项目「{project.name}」。下一步可以开始转录。",
            *self._preview_updates(project.id),
            default_subtitle_mode,
        )

    def load_project(self, project_id: Optional[str]):
        if not project_id:
            return (
                None,
                self._summary(None),
                [],
                "请选择一个项目",
                gr.update(),
                gr.update(),
                code_to_source_label("auto"),
                code_to_target_label("zh-CN"),
                "base",
                "google",
                "auto",
                "",
                "双语",
            )
        project = self.store.get_project(project_id)
        tgt_code = parse_language_input(project.target_language, default="zh-CN")
        default_subtitle_mode = "原文" if tgt_code == "none" else "双语"
        return (
            project_id,
            self._summary(project_id),
            self._editor_rows(project_id),
            f"已打开「{project.name}」",
            *self._preview_updates(project_id),
            code_to_source_label(project.source_language),
            code_to_target_label(project.target_language),
            project.whisper_model,
            project.translation_model,
            project.device or "auto",
            project.initial_prompt or "",
            default_subtitle_mode,
        )

    def run_transcription(
        self,
        project_id: Optional[str],
        source_language: str,
        whisper_model: str,
        device: str,
        initial_prompt: str,
        chunk_minutes: int,
        progress=gr.Progress(),
    ):
        if not project_id:
            raise gr.Error("请先创建或打开项目")
        self.store.update_project(
            project_id,
            source_language=parse_language_input(source_language, default="auto"),
            whisper_model=whisper_model,
            device=device or "auto",
            initial_prompt=(initial_prompt or "").strip() or None,
        )
        flag = self._flag(project_id, "transcription")
        flag.clear()

        def update(current: int, total: int, message: str):
            progress(0 if not total else min(1, current / total), desc=message)

        self.pipeline.transcribe(
            project_id,
            chunk_seconds=max(1, int(chunk_minutes)) * 60,
            progress=update,
            should_stop=flag.is_set,
        )
        return self._summary(project_id), self._editor_rows(project_id), "转录任务已结束。若刚才暂停，可再次点击继续。"

    def pause_task(self, project_id: Optional[str], task: str):
        if not project_id:
            return "当前没有项目"
        self._flag(project_id, task).set()
        label = "转录" if task == "transcription" else "翻译"
        return f"已请求暂停{label}。当前处理块完成后会安全停下。"

    def save_subtitles(self, project_id: Optional[str], table_rows):
        if not project_id:
            raise gr.Error("请先创建或打开项目")
        rows = table_rows.values.tolist() if hasattr(table_rows, "values") else table_rows
        self.pipeline.save_editor_rows(project_id, rows or [])
        return self._summary(project_id), self._editor_rows(project_id), "字幕修改已保存"

    def run_translation(
        self,
        project_id: Optional[str],
        target_language: str,
        translation_model: str,
        progress=gr.Progress(),
    ):
        if not project_id:
            raise gr.Error("请先创建或打开项目")
        if not self.store.list_segments(project_id):
            raise gr.Error("还没有字幕，请先完成转录")
        tgt_code = parse_language_input(target_language, default="zh-CN")
        if tgt_code == "none":
            return (
                self._summary(project_id),
                self._editor_rows(project_id),
                "当前目标语言设为「不翻译」，可直接前往「⑤ 导出」页导出原文字幕；若需翻译请先在「① 导入」更改目标语言。",
            )
        self.store.update_project(
            project_id,
            target_language=tgt_code,
            translation_model=translation_model,
        )
        flag = self._flag(project_id, "translation")
        flag.clear()

        def update(current: int, total: int, message: str):
            progress(0 if not total else min(1, current / total), desc=message)

        self.pipeline.translate(project_id, batch_size=20, progress=update, should_stop=flag.is_set)
        return self._summary(project_id), self._editor_rows(project_id), "翻译任务已结束"

    def export(
        self,
        project_id: Optional[str],
        subtitle_mode: str,
        output_kind: str,
        background_image: Optional[str],
        title: str,
        artist: str,
        album: str,
        font_size: int,
    ):
        if not project_id:
            raise gr.Error("请先创建或打开项目")
        result = self.pipeline.export_media(
            project_id,
            subtitle_mode={"双语": "bilingual", "原文": "source", "译文": "translation"}[subtitle_mode],
            output_kind={"SRT 字幕": "srt", "VTT 字幕": "vtt", "MP4 视频": "mp4", "MP3 音频": "mp3"}[output_kind],
            background_image=background_image,
            title=title or None,
            artist=artist or None,
            album=album or None,
            font_size=int(font_size),
        )
        return str(result), self._summary(project_id), f"导出完成：{result.name}"

    def save_api_keys(
        self,
        deepseek_key: str,
        gemini_key: str,
        qwen_key: str,
        claude_key: str,
        openai_key: str,
        custom_url: str = "",
        custom_model: str = "",
        custom_key: str = "",
    ):
        values = {
            "deepseek": deepseek_key,
            "gemini": gemini_key,
            "qwen": qwen_key,
            "claude": claude_key,
            "gpt": openai_key,
            "custom": custom_key,
        }
        for provider, value in values.items():
            if (value or "").strip():
                self.settings.set_secret(provider, value)
        if (custom_url or "").strip():
            self.settings.set_setting("custom_translation_url", custom_url)
        if (custom_model or "").strip():
            self.settings.set_setting("custom_translation_model", custom_model)
        configured = [name for name, ok in self.settings.configured_providers().items() if ok]
        return "API 设置已保存。已配置：" + (", ".join(configured) if configured else "无（仍可使用 Google Translate）")

    def _storage_summary(self) -> str:
        """Storage overview: project workspace, database, and CLI transcription cache."""
        def dir_size(path: Path) -> int:
            total = 0
            for item in path.rglob("*"):
                try:
                    if item.is_file():
                        total += item.stat().st_size
                except OSError:
                    pass
            return total

        def human(size: int) -> str:
            for unit in ("B", "KB", "MB", "GB"):
                if size < 1024 or unit == "GB":
                    return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
                size /= 1024
            return f"{size:.1f} GB"

        projects = self.store.list_projects()
        projects_size = dir_size(self.store.projects_dir) if self.store.projects_dir.exists() else 0
        db_size = self.store.db_path.stat().st_size if self.store.db_path.exists() else 0

        from .cache import get_cache

        cache = get_cache()
        cache_stats = cache.get_cache_stats()

        return (
            f"📦 项目数据：{len(projects)} 个项目，{human(projects_size)}"
            f"（数据库 {human(db_size)}）<br>"
            f"⚡ CLI 转录缓存：{cache_stats['total_entries']} 条，{cache_stats['total_size_mb']} MB"
        )

    def clear_transcription_cache(self) -> str:
        from .cache import get_cache

        get_cache().clear()
        return "CLI 转录缓存已清空。<br>" + self._storage_summary()

    def delete_project(self, project_id: Optional[str], confirmed: bool):
        if not project_id:
            raise gr.Error("请先在「最近项目」中选择要删除的项目")
        if not confirmed:
            raise gr.Error("为防误删，请先勾选「确认删除」复选框")
        project = self.store.get_project(project_id)
        name = project.name
        self.store.delete_project(project_id)
        for task in ("transcription", "translation"):
            self.stop_flags.pop((project_id, task), None)
        return (
            None,
            gr.update(choices=self._project_choices(), value=None),
            self._summary(None),
            [],
            f"项目「{name}」已删除，媒体副本与数据一并清理。",
            gr.update(visible=False, value=None),
            gr.update(visible=False, value=None),
        )

    def _css(self) -> str:
        return """
        /* ---------- Layout & typography ---------- */
        .gradio-container {
            max-width: 1400px !important; margin: 0 auto !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
                "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif !important;
        }

        /* ---------- Hero banner ---------- */
        .ot-hero {
            position: relative; overflow: hidden; border-radius: 22px;
            padding: 26px 30px 24px; margin: 4px 0 18px; color: #fff;
            background: linear-gradient(120deg, #312e81 0%, #4f46e5 48%, #7c3aed 100%);
            box-shadow: 0 10px 30px -12px rgba(79, 70, 229, .45);
        }
        .ot-hero::after {
            content: ""; position: absolute; right: -70px; top: -90px;
            width: 250px; height: 250px; border-radius: 999px; background: rgba(255,255,255,.09);
        }
        .ot-hero::before {
            content: ""; position: absolute; right: 90px; bottom: -130px;
            width: 200px; height: 200px; border-radius: 999px; background: rgba(255,255,255,.06);
        }
        .ot-hero h1 { font-size: 30px; font-weight: 800; margin: 0 0 6px; letter-spacing: -.02em; color: #fff; }
        .ot-hero p { margin: 0; font-size: 15px; opacity: .88; }
        .ot-steps {
            display: inline-block; margin-top: 14px; padding: 6px 14px;
            border-radius: 999px; background: rgba(255,255,255,.15);
            font-size: 12.5px; letter-spacing: .02em;
        }

        /* ---------- Project summary card ---------- */
        .project-card {
            border: 1px solid rgba(120,120,120,.18); border-radius: 20px;
            padding: 20px 22px; margin: 6px 0 14px; background: rgba(127,127,127,.045);
        }
        .project-card-top { display: flex; justify-content: space-between; gap: 16px; align-items: flex-start; }
        .project-card h2 { margin: 3px 0 0; font-size: 22px; }
        .eyebrow { font-size: 12px; opacity: .55; text-transform: uppercase; letter-spacing: .08em; }

        .stage-pill {
            border-radius: 999px; padding: 7px 13px; font-size: 13px;
            font-weight: 600; white-space: nowrap;
        }
        .tone-idle  { background: rgba(127,127,127,.16); }
        .tone-run   { background: rgba(59,130,246,.16);  color: #3b82f6; animation: ot-pulse 1.6s ease-in-out infinite; }
        .tone-pause { background: rgba(245,158,11,.18);  color: #d97706; }
        .tone-ok    { background: rgba(16,185,129,.15);  color: #059669; }
        .tone-done  { background: rgba(16,185,129,.24);  color: #047857; }
        @keyframes ot-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .55; } }

        .meta-grid {
            display: grid; grid-template-columns: repeat(4, minmax(0,1fr));
            gap: 10px; margin-top: 16px;
        }
        .meta-grid div {
            padding: 12px 14px; border-radius: 14px; min-width: 0;
            background: rgba(127,127,127,.06);
            border-left: 3px solid rgba(99,102,241,.55);
        }
        .meta-grid span { display: block; font-size: 12px; opacity: .55; margin-bottom: 4px; }
        .meta-grid strong {
            display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        .bar {
            margin-top: 8px; height: 5px; border-radius: 999px;
            background: rgba(127,127,127,.18); overflow: hidden;
        }
        .bar i { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #22c55e); }

        .empty-state {
            padding: 22px; border: 1.5px dashed rgba(120,120,120,.35);
            border-radius: 18px; opacity: .78; text-align: center;
        }

        /* ---------- Tabs & buttons ---------- */
        .tab-nav { border-bottom: none !important; gap: 4px; }
        .tab-nav button { border-radius: 12px !important; padding: 8px 14px !important; font-weight: 550; white-space: nowrap; }
        .tab-nav button.selected { box-shadow: inset 0 -2px 0 0 #6366f1; }

        .primary-action, .primary-action button {
            min-height: 48px !important; font-weight: 700 !important; border-radius: 14px !important;
        }

        /* ---------- Status & editor ---------- */
        .ot-status { border-radius: 14px !important; }
        .ot-status textarea { font-variant-numeric: tabular-nums; }
        .ot-editor { font-size: 13px !important; }

        footer { display: none !important; }

        @media (max-width: 760px) {
            .meta-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
            .ot-hero h1 { font-size: 26px; }
        }
        """

    def _gradio_major(self) -> int:
        try:
            return int(str(gr.__version__).split(".", 1)[0])
        except Exception:
            return 6

    def build(self):
        block_kwargs = {"title": "OmniTranscribe"}
        if self._gradio_major() < 6:
            block_kwargs.update(theme=self.theme, css=self._css())
        with gr.Blocks(**block_kwargs) as app:
            project_state = gr.State(None)
            gr.HTML("""
            <div class='ot-hero'>
              <h1>OmniTranscribe</h1>
              <p>转录 · 校对 · 翻译 · 导出 —— 每一步自动保存，随时可续。</p>
              <div class='ot-steps'>① 导入 → ② 转录 → ③ 校对 → ④ 翻译 → ⑤ 导出</div>
            </div>
            """)

            with gr.Row(equal_height=True):
                with gr.Column(scale=3):
                    recent_projects = gr.Dropdown(choices=self._project_choices(), label="最近项目", info="中断过的项目可以直接从这里继续")
                with gr.Column(scale=1, min_width=150):
                    open_btn = gr.Button("打开项目", size="lg")
                with gr.Column(scale=1, min_width=150):
                    confirm_delete = gr.Checkbox(label="确认删除", scale=0)
                    delete_project_btn = gr.Button("删除所选项目", variant="stop", size="sm")

            project_summary = gr.HTML(self._summary(None))
            status = gr.Textbox(label="状态", interactive=False, lines=2, elem_classes=["ot-status"])

            with gr.Tabs():
                with gr.Tab("① 导入"):
                    with gr.Row():
                        media_file = gr.File(
                            label="拖入音频或视频",
                            file_types=[".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".mov", ".mkv", ".avi", ".wmv", ".flv", ".webm"],
                            type="filepath",
                            scale=2,
                        )
                        with gr.Column(scale=1):
                            project_name = gr.Textbox(label="项目名称（可选）")
                            source_language = gr.Dropdown(
                                choices=source_language_choices(),
                                value=code_to_source_label("auto"),
                                label="源语言",
                                allow_custom_value=True,
                                info="内置 Whisper 全部 100 种语言（支持搜索筛选），也可直接输入语言代码",
                            )
                            target_language = gr.Dropdown(
                                choices=target_language_choices(),
                                value=code_to_target_label("zh-CN"),
                                label="目标语言",
                                allow_custom_value=True,
                                info="支持简/繁中文、100+ 语言及「不翻译」，也可直接输入语言代码",
                            )
                    with gr.Accordion("高级设置", open=False):
                        with gr.Row():
                            whisper_model = gr.Dropdown(choices=["tiny", "base", "small", "medium", "large"], value="base", label="Whisper 模型")
                            device = gr.Dropdown(choices=DEVICE_CHOICES, value="auto", label="推理设备")
                            translation_model = gr.Dropdown(choices=TRANSLATION_MODELS, value="google", label="翻译服务")
                        initial_prompt = gr.Textbox(
                            label="术语提示 / Initial Prompt（可选）",
                            placeholder="如：OmniTranscribe, Whisper, GPT-4o（提升专有名词与行话识别准确率）",
                        )
                    create_btn = gr.Button("创建项目", variant="primary", elem_classes=["primary-action"])

                with gr.Tab("② 转录"):
                    gr.Markdown("转录按时间块自动保存。关闭软件或暂停后，再次点击即可从未完成的块继续。")
                    chunk_minutes = gr.Slider(1, 15, value=5, step=1, label="Checkpoint 间隔（分钟）")
                    with gr.Row():
                        transcribe_btn = gr.Button("开始 / 继续转录", variant="primary", elem_classes=["primary-action"])
                        pause_transcribe_btn = gr.Button("安全暂停")

                with gr.Tab("③ 字幕校对"):
                    gr.Markdown("可直接修改时间、原文和译文。修改原文后，已有 AI 译文会自动标记为需要重译；人工修改的译文不会被自动覆盖。")
                    with gr.Row():
                        video_preview = gr.Video(label="视频预览", visible=False)
                        audio_preview = gr.Audio(label="音频预览", visible=False)
                    dataframe_kwargs = {
                        "headers": ["#", "开始", "结束", "原文", "译文", "状态"],
                        "datatype": ["number", "str", "str", "str", "str", "str"],
                        "interactive": True,
                        "wrap": True,
                        "row_count": 8,
                        "label": "字幕工作台",
                        "elem_classes": ["ot-editor"],
                    }
                    parameters = inspect.signature(gr.Dataframe).parameters
                    if "column_count" in parameters:
                        dataframe_kwargs["column_count"] = 6
                    else:
                        dataframe_kwargs["col_count"] = (6, "fixed")
                    editor = gr.Dataframe(**dataframe_kwargs)
                    save_editor_btn = gr.Button("保存字幕修改", variant="primary", elem_classes=["primary-action"])

                with gr.Tab("④ 翻译"):
                    gr.Markdown("只翻译尚未翻译或因原文校对而失效的字幕；已经人工校对的译文默认跳过。")
                    with gr.Row():
                        translate_btn = gr.Button("开始 / 继续翻译", variant="primary", elem_classes=["primary-action"])
                        pause_translate_btn = gr.Button("安全暂停")

                with gr.Tab("⑤ 导出"):
                    with gr.Row():
                        subtitle_mode = gr.Radio(["双语", "原文", "译文"], value="双语", label="字幕内容")
                        output_kind = gr.Radio(["SRT 字幕", "VTT 字幕", "MP4 视频", "MP3 音频"], value="SRT 字幕", label="输出")
                    with gr.Accordion("视频 / 音频外观与元数据", open=False):
                        background_image = gr.Image(label="背景图 / MP3 封面（音频转 MP4 时需要）", type="filepath")
                        font_size = gr.Slider(16, 64, value=24, step=1, label="视频字幕字号")
                        with gr.Row():
                            title = gr.Textbox(label="标题")
                            artist = gr.Textbox(label="艺术家")
                            album = gr.Textbox(label="专辑")
                    export_btn = gr.Button("导出", variant="primary", elem_classes=["primary-action"])
                    exported_file = gr.File(label="导出文件")

                with gr.Tab("⚙ 设置"):
                    storage_md = gr.HTML(self._storage_summary())
                    with gr.Row():
                        storage_refresh_btn = gr.Button("刷新存储信息", size="sm")
                        clear_cache_btn = gr.Button("清空 CLI 转录缓存", size="sm")
                    gr.Markdown("Google Translate 无需配置。只有选择其他翻译服务时才需要 API Key；密钥优先保存在系统凭据存储中。留空表示保留现有设置。")
                    with gr.Row():
                        deepseek_key = gr.Textbox(label="DeepSeek API Key", type="password")
                        gemini_key = gr.Textbox(label="Gemini API Key", type="password")
                    with gr.Row():
                        qwen_key = gr.Textbox(label="Qwen API Key", type="password")
                        claude_key = gr.Textbox(label="Claude API Key", type="password")
                    openai_key = gr.Textbox(label="OpenAI API Key", type="password")
                    gr.Markdown("#### 自定义 OpenAI 兼容接口（选择 Custom 翻译服务时使用）")
                    with gr.Row():
                        custom_url = gr.Textbox(
                            label="Custom Base URL",
                            value=self.settings.get_setting("custom_translation_url"),
                            placeholder="https://your-api.com/v1",
                        )
                        custom_model = gr.Textbox(
                            label="Custom Model Name",
                            value=self.settings.get_setting("custom_translation_model"),
                            placeholder="如：gpt-4o-mini / qwen2.5-72b",
                        )
                        custom_key = gr.Textbox(label="Custom API Key", type="password")
                    save_api_btn = gr.Button("保存 API 设置", variant="primary", elem_classes=["primary-action"])

            create_btn.click(
                self.create_project,
                [media_file, project_name, source_language, target_language, whisper_model, translation_model, device, initial_prompt],
                [project_state, recent_projects, project_summary, editor, status, video_preview, audio_preview, subtitle_mode],
            )
            open_btn.click(
                self.load_project,
                [recent_projects],
                [
                    project_state, project_summary, editor, status, video_preview, audio_preview,
                    source_language, target_language, whisper_model, translation_model,
                    device, initial_prompt, subtitle_mode,
                ],
            )
            transcribe_btn.click(
                self.run_transcription,
                [project_state, source_language, whisper_model, device, initial_prompt, chunk_minutes],
                [project_summary, editor, status],
            )
            pause_transcribe_btn.click(lambda project_id: self.pause_task(project_id, "transcription"), [project_state], [status])
            save_editor_btn.click(self.save_subtitles, [project_state, editor], [project_summary, editor, status])
            translate_btn.click(
                self.run_translation,
                [project_state, target_language, translation_model],
                [project_summary, editor, status],
            )
            pause_translate_btn.click(lambda project_id: self.pause_task(project_id, "translation"), [project_state], [status])
            export_btn.click(
                self.export,
                [project_state, subtitle_mode, output_kind, background_image, title, artist, album, font_size],
                [exported_file, project_summary, status],
            )
            save_api_btn.click(
                self.save_api_keys,
                [deepseek_key, gemini_key, qwen_key, claude_key, openai_key, custom_url, custom_model, custom_key],
                [status],
            )
            delete_project_btn.click(
                self.delete_project,
                [recent_projects, confirm_delete],
                [project_state, recent_projects, project_summary, editor, status, video_preview, audio_preview],
            )
            storage_refresh_btn.click(lambda: self._storage_summary(), None, [storage_md])
            clear_cache_btn.click(self.clear_transcription_cache, None, [storage_md])
        return app

    def _launch_options(self):
        options = {"show_error": True}
        if self._gradio_major() >= 6:
            options.update(theme=self.theme, css=self._css())
        return options

    def launch(self, share: bool = False):
        app = self.build()
        app.queue(default_concurrency_limit=2).launch(share=share, inbrowser=True, **self._launch_options())

    def launch_desktop(self):
        try:
            import webview
        except ImportError:
            return self.launch(share=False)

        app = self.build()
        _, local_url, _ = app.queue(default_concurrency_limit=2).launch(
            share=False,
            inbrowser=False,
            prevent_thread_lock=True,
            server_name="127.0.0.1",
            **self._launch_options(),
        )
        webview.create_window("OmniTranscribe", local_url, width=1320, height=860, min_size=(900, 620))
        try:
            webview.start()
        finally:
            app.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="OmniTranscribe product GUI")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    ProductGUI().launch(share=args.share)


if __name__ == "__main__":
    main()
