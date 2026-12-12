#!/usr/bin/env python3
"""
Final Video Generator with Subtitles

This module creates MP4 videos with synchronized subtitles from:
- Audio file + background image + SRT/LRC subtitle file (single-pass encode)
- Or an existing video file + SRT subtitle file (direct subtitle burn-in)

Uses direct FFmpeg commands with shared libass subtitle filter construction.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
from .converter import SubtitleConverter
from .fonts import resolve_subtitle_font


def escape_subtitles_filter_path(srt_path: str | Path) -> str:
    """Escape a subtitle file path for FFmpeg's libass subtitles filter."""
    return (
        os.path.abspath(str(srt_path))
        .replace("\\", "/")
        .replace(":", r"\:")
        .replace("'", r"\'")
    )


def build_subtitles_filter(
    srt_path: str | Path,
    font_path: Optional[str] = None,
    *,
    font_size: int = 28,
    subtitle_position: str = "bottom",
    outline: int = 2,
    margin_v: Optional[int] = None,
) -> Tuple[str, Dict[str, str]]:
    """Build an FFmpeg ``subtitles=...`` filter expression and matching env."""
    # libass numpad alignment: 8=top-center, 5=middle-center, 2=bottom-center
    alignment = {"top": 8, "center": 5, "bottom": 2}.get(subtitle_position, 2)
    env = os.environ.copy()
    filter_path = escape_subtitles_filter_path(srt_path)

    style_parts = [f"Fontsize={max(12, int(font_size))}"]
    if font_path and os.path.exists(font_path):
        font_dir = os.path.dirname(font_path)
        font_file = os.path.basename(font_path)
        font_name = os.path.splitext(font_file)[0]
        print(f"Font name for FFmpeg: {font_name}")
        print(f"Font directory: {font_dir}")
        env["ASS_FONTPATH"] = font_dir
        style_parts.insert(0, f"FontName={font_name}")
        style_parts.extend(
            [
                "PrimaryColour=&Hffffff",
                "OutlineColour=&H000000",
                f"Outline={outline}",
            ]
        )
    else:
        style_parts.extend([f"Outline={outline}", "Shadow=0"])

    style_parts.append(f"Alignment={alignment}")
    if margin_v is not None:
        style_parts.append(f"MarginV={int(margin_v)}")

    subtitle_style = ",".join(style_parts)
    # Explicit "filename=" key keeps the filter chain parseable on ffmpeg 8+
    # (a quoted positional followed by :key=value no longer parses there).
    return f"subtitles=filename='{filter_path}':force_style='{subtitle_style}'", env


class FinalVideoGenerator:
    """Generate MP4 videos with synchronized subtitles using FFmpeg."""

    def __init__(self, custom_font_path: Optional[str] = None, *, allow_download: bool = True):
        """
        Initialize the video generator.

        Args:
            custom_font_path: Optional path to a custom font file (TTF, OTF, TTC)
            allow_download: Whether to download the default font on demand
        """
        self.font_path = self._get_chinese_font(custom_font_path, allow_download=allow_download)

    def _get_chinese_font(
        self, custom_font_path: Optional[str] = None, *, allow_download: bool = True
    ) -> str:
        """Resolve the font path for subtitle rendering (delegates to omnitranscribe.fonts)."""
        return resolve_subtitle_font(custom_font_path, allow_download=allow_download)

    @staticmethod
    def _subtitles_filter_available(ffmpeg_bin: str = "ffmpeg") -> bool:
        """Check whether this ffmpeg build ships the libass subtitles filter."""
        try:
            probe = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-h", "filter=subtitles"],
                capture_output=True,
                text=True,
            )
            combined = probe.stdout + probe.stderr
            # ffmpeg exits 0 even for unknown filters; the verdict is in the text
            return "Unknown filter" not in combined and "subtitles" in combined.lower()
        except (OSError, subprocess.SubprocessError):
            return False

    def burn_subtitles_onto_video(
        self,
        video_path: str,
        srt_path: str,
        output_path: str,
        *,
        font_size: int = 24,
        subtitle_position: str = "bottom",
        ffmpeg_bin: str = "ffmpeg",
    ) -> str:
        """Burn subtitles directly onto an existing video file in a single pass."""
        for file_path, file_type in [(video_path, "Video"), (srt_path, "Subtitle")]:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"{file_type} file not found: {file_path}")

        if not self._subtitles_filter_available(ffmpeg_bin):
            raise RuntimeError(
                "当前 FFmpeg 没有 subtitles 字幕滤镜（需要 libass 支持）。"
                "请安装完整版 FFmpeg（如 macOS: brew install ffmpeg）后重试。"
            )

        subtitles_filter, env = build_subtitles_filter(
            srt_path,
            self.font_path,
            font_size=font_size,
            subtitle_position=subtitle_position,
            outline=1,
            margin_v=24,
        )
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(video_path),
                "-vf", subtitles_filter,
                "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k", str(output_path),
            ],
            check=True,
            env=env,
        )
        return str(output_path)

    def create_video_with_subtitles(
        self,
        audio_path: str,
        srt_path: str,
        image_path: str,
        output_path: str,
        max_duration: Optional[float] = None,
        font_size: int = 28,
        subtitle_position: str = "bottom",
    ) -> str:
        """
        Create MP4 video with synchronized subtitles from audio and a background image.

        Args:
            audio_path: Path to MP3/audio file
            srt_path: Path to SRT subtitle file
            image_path: Path to background image file
            output_path: Path for output MP4 file
            max_duration: Maximum duration (None for full audio)
            font_size: Subtitle font size (libass FontSize)
            subtitle_position: Subtitle position (top, bottom, center)

        Returns:
            Path to generated MP4 file
        """
        for file_path, file_type in [(audio_path, "Audio"), (srt_path, "Subtitle"), (image_path, "Image")]:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"{file_type} file not found: {file_path}")

        print("Processing files for video generation...")

        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "csv=p=0", audio_path,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            full_duration = float(result.stdout.strip())
            video_duration = full_duration if max_duration is None else min(full_duration, max_duration)
            print(f"Audio duration: {full_duration:.2f} seconds (using {video_duration:.2f}s)")
        except Exception as e:
            raise RuntimeError(f"Failed to get audio duration: {str(e)}")

        temp_audio_path = None
        if max_duration is not None and video_duration < full_duration:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_audio:
                temp_audio_path = tmp_audio.name
            print(f"Creating {video_duration}s audio clip...")
            cmd = [
                "ffmpeg", "-y", "-i", audio_path,
                "-t", str(video_duration),
                "-acodec", "copy",
                temp_audio_path,
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            audio_to_use = temp_audio_path
        else:
            audio_to_use = audio_path

        try:
            print("Creating video with subtitles...")
            srt_abs_path = os.path.abspath(srt_path)
            if not os.path.exists(srt_abs_path):
                raise FileNotFoundError(f"SRT file not found: {srt_abs_path}")

            if not self._subtitles_filter_available():
                raise RuntimeError(
                    "当前 FFmpeg 没有 subtitles 字幕滤镜（需要 libass 支持）。"
                    "请安装完整版 FFmpeg（如 macOS: brew install ffmpeg）后重试。"
                )

            print(f"Using font: {self.font_path}")
            subtitles_filter, env = build_subtitles_filter(
                srt_abs_path,
                self.font_path,
                font_size=font_size,
                subtitle_position=subtitle_position,
                outline=2,
            )

            # Single encoding pass: scale/pad the looping image and burn the
            # subtitles in one filter chain.
            video_filter = (
                "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,"
                f"{subtitles_filter}"
            )
            print(f"Video filter: {video_filter}")

            cmd = [
                "ffmpeg", "-y",
                "-loop", "1",
                "-i", image_path,
                "-i", audio_to_use,
                "-t", str(video_duration),
                "-vf", video_filter,
                "-c:v", "libx264",
                "-c:a", "aac",
                "-b:a", "192k",
                "-pix_fmt", "yuv420p",
                "-r", "24",
                "-shortest",
                output_path,
            ]

            subprocess.run(cmd, check=True, env=env)
            print(f"Video with subtitles completed: {output_path}")
            return output_path

        finally:
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.unlink(temp_audio_path)
                except OSError:
                    pass

    def create_video_from_existing_files(
        self,
        audio_path: str,
        lyrics_path: str,
        image_path: str,
        output_path: str,
        **kwargs,
    ) -> str:
        """Create video from existing audio, lyrics (LRC or SRT), and image."""
        lyrics_ext = Path(lyrics_path).suffix.lower()

        temp_srt_fd = None
        temp_srt_path = None

        if lyrics_ext == ".srt":
            srt_path = lyrics_path
        elif lyrics_ext == ".lrc":
            converter = SubtitleConverter()
            temp_srt_fd, temp_srt_path = tempfile.mkstemp(suffix=".srt", text=True)
            try:
                with open(lyrics_path, "r", encoding="utf-8") as f:
                    lrc_content = f.read()
                srt_content = converter.lrc_to_srt(lrc_content)
                os.write(temp_srt_fd, srt_content.encode("utf-8"))
                os.close(temp_srt_fd)
                temp_srt_fd = None
            except Exception:
                if temp_srt_fd is not None:
                    os.close(temp_srt_fd)
                if temp_srt_path and os.path.exists(temp_srt_path):
                    os.unlink(temp_srt_path)
                raise
            srt_path = temp_srt_path
        else:
            raise ValueError(f"Unsupported lyrics format: {lyrics_ext}")

        try:
            return self.create_video_with_subtitles(audio_path, srt_path, image_path, output_path, **kwargs)
        finally:
            if temp_srt_path and os.path.exists(temp_srt_path):
                try:
                    os.unlink(temp_srt_path)
                except OSError:
                    pass


def generate_video_with_subtitles(
    audio_path: str,
    subtitles_path: str,
    image_path: str,
    output_path: str,
    **kwargs,
) -> str:
    """Convenience function to generate video with subtitles."""
    generator = FinalVideoGenerator()
    return generator.create_video_from_existing_files(audio_path, subtitles_path, image_path, output_path, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 5:
        print("Usage: python final_video_generator.py <audio.mp3> <subtitles.srt> <image.jpg> <output.mp4>")
        sys.exit(1)

    audio_file = sys.argv[1]
    subtitles_file = sys.argv[2]
    image_file = sys.argv[3]
    output_file = sys.argv[4]

    try:
        generator = FinalVideoGenerator()
        result = generator.create_video_with_subtitles(
            audio_file, subtitles_file, image_file, output_file
        )
        print(f"Video generated successfully: {result}")
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
