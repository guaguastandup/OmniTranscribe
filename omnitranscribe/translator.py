import os
import time
import re
from pathlib import Path
from typing import Optional, List, Dict

from .languages import (
    LANGUAGE_NAMES as LANGUAGE_NAMES,
    language_prompt_name,
    normalize_google_target,
)

try:
    from dotenv import load_dotenv
except ImportError:  # optional dependency; fall back to system env vars
    def load_dotenv(*args, **kwargs):
        return False

# Google Translate support (free, no API key required)
try:
    from deep_translator import GoogleTranslator
    GOOGLETRANS_AVAILABLE = True
except ImportError:
    GOOGLETRANS_AVAILABLE = False
    print("Warning: deep-translator not available. Install with: pip install deep-translator")


# Per-request timeout (seconds); prevents a hung API call from blocking the
# whole pipeline forever. Override with the TRANSLATION_TIMEOUT env var.
DEFAULT_TIMEOUT = float(os.getenv("TRANSLATION_TIMEOUT", "120"))


def _default_concurrency() -> int:
    """Parallel LLM requests per translate_srt call (1-8, env TRANSLATION_CONCURRENCY)."""
    try:
        value = int(os.getenv("TRANSLATION_CONCURRENCY", "4"))
    except ValueError:
        value = 4
    return max(1, min(8, value))


DEFAULT_CONCURRENCY = _default_concurrency()


def get_project_root() -> Path:
    """Get the project root directory (parent of src directory)"""
    # Start from the current file's location and go up to find project root
    current_file = Path(__file__).resolve()
    src_dir = current_file.parent
    return src_dir.parent


def get_prompt_path(prompt_path: str = "prompt.md") -> str:
    """
    Get the absolute path to prompt.md

    Args:
        prompt_path: Path to the prompt file (can be relative or absolute)

    Returns:
        Absolute path to the prompt file
    """
    # If already absolute, return as is
    if os.path.isabs(prompt_path):
        return prompt_path

    # If relative, resolve from project root
    project_root = get_project_root()
    absolute_path = project_root / prompt_path

    # If not found in project root, try current directory (for backward compatibility)
    if not absolute_path.exists():
        # Try as-is from current directory
        if os.path.exists(prompt_path):
            return prompt_path
        raise FileNotFoundError(f"Prompt file not found: {prompt_path} (tried: {absolute_path}, {os.path.abspath(prompt_path)})")

    return str(absolute_path)


class UniversalTranslator:
    def __init__(self, api_key: Optional[str] = None, model: str = "deepseek-chat", base_url: Optional[str] = None):
        """
        Initialize the universal translator for different models

        Args:
            api_key: API key for the model. If not provided, will try to load from environment
            model: Model name to use (e.g., "deepseek-chat", "gemini", "qwen")
            base_url: Custom base URL for the API (if different from default)
        """
        load_dotenv()

        # Read from environment variables if not provided
        self.model = model or os.getenv('TRANSLATION_MODEL', 'deepseek-chat')
        self.base_url = base_url or os.getenv('TRANSLATION_URL')

        # Service provider configurations
        service_configs = {
            "deepseek": {
                "env_key": "DEEPSEEK_API_KEY",
                "default_url": "https://api.deepseek.com",
                "model_env": "DEEPSEEK_MODEL",
                "default_model": "deepseek-chat"
            },
            "gemini": {
                "env_key": "GEMINI_API_KEY",
                # Google's documented OpenAI-compatible endpoint
                "default_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "model_env": "GEMINI_MODEL",
                "default_model": "gemini-2.5-flash"
            },
            "qwen": {
                "env_key": "QWEN_API_KEY",
                "default_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "model_env": "QWEN_MODEL",
                "default_model": "qwen-plus"
            },
            "claude": {
                "env_key": "ANTHROPIC_API_KEY",
                # Anthropic's documented OpenAI-compatible endpoint
                "default_url": "https://api.anthropic.com/v1",
                "model_env": "CLAUDE_MODEL",
                "default_model": "claude-3-5-sonnet-20241022"
            },
            "gpt": {
                "env_key": "OPENAI_API_KEY",
                "default_url": "https://api.openai.com/v1",
                "model_env": "OPENAI_MODEL",
                "default_model": "gpt-3.5-turbo"
            },
            "google": {
                "env_key": None,  # No API key required for Google Translate
                "default_url": None,
                "model_env": None,
                "default_model": "google-translate"
            }
        }

        # Handle backward compatibility for old model names
        service_mapping = {
            "deepseek-chat": "deepseek",
            "gemini": "gemini",
            "gemini-pro": "gemini",
            "gemini-2.5-pro": "gemini",
            "qwen": "qwen",
            "qwen-max": "qwen",
            "claude": "claude",
            "claude-opus": "claude",
            "gpt": "gpt",
            "gpt-4": "gpt",
            "gpt-4-turbo": "gpt",
            "google": "google",
            "google-translate": "google"
        }

        # Determine service provider
        if model == "custom":
            self.service = "custom"
        elif model in service_mapping:
            self.service = service_mapping[model]
        elif model in service_configs:
            self.service = model
        else:
            # For unknown models, treat as custom
            self.service = "custom"

        # Handle custom model
        if self.service == "custom":
            if not api_key and not os.getenv('TRANSLATION_API_KEY'):
                raise ValueError("API key is required for custom model. Set TRANSLATION_API_KEY environment variable or pass api_key parameter.")
            if not base_url and not os.getenv('TRANSLATION_URL'):
                raise ValueError("Base URL is required for custom model. Set TRANSLATION_URL environment variable or pass base_url parameter.")

            self.api_key = api_key or os.getenv('TRANSLATION_API_KEY')
            configured_url = base_url or os.getenv('TRANSLATION_URL')
            self.actual_model_name = (
                os.getenv('CUSTOM_TRANSLATION_MODEL') or model
                if model == "custom"
                else model
            )
            import openai  # deferred so pure helpers stay importable without the SDK
            self.client = openai.OpenAI(api_key=self.api_key, base_url=configured_url, timeout=DEFAULT_TIMEOUT)
        elif self.service == "google":
            # Google Translate doesn't need API key or OpenAI client
            self.api_key = None
            configured_url = None
            self.actual_model_name = "google-translate"
            self.client = None
            if not GOOGLETRANS_AVAILABLE:
                raise ImportError("Google Translate is not available. Please install deep-translator: pip install deep-translator")
            # deep-translator doesn't need persistent initialization
            self.google_translator = None
        else:
            service_config = service_configs[self.service]
            self.api_key = api_key or os.getenv(service_config["env_key"]) or os.getenv('TRANSLATION_API_KEY')
            if not self.api_key:
                raise ValueError(f"API key is required for {self.service}. Set {service_config['env_key']} or TRANSLATION_API_KEY environment variable or pass api_key parameter.")

            configured_url = base_url or os.getenv('TRANSLATION_URL') or service_config["default_url"]

            # Get model name from environment variable or use default
            self.actual_model_name = os.getenv(service_config["model_env"]) or service_config["default_model"]

            # Configure OpenAI client
            import openai  # deferred so pure helpers stay importable without the SDK
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=configured_url,
                timeout=DEFAULT_TIMEOUT
            )

    def load_prompt(self, prompt_path: str = "prompt.md") -> str:
        """
        Load translation prompt from file

        Args:
            prompt_path: Path to the prompt file

        Returns:
            Prompt content as string
        """
        # Resolve to absolute path
        absolute_prompt_path = get_prompt_path(prompt_path)

        if not os.path.exists(absolute_prompt_path):
            raise FileNotFoundError(f"Prompt file not found: {absolute_prompt_path}")

        with open(absolute_prompt_path, 'r', encoding='utf-8') as f:
            return f.read().strip()

    def translate_srt(self, srt_content: str, prompt_path: str = "prompt.md",
                     max_retries: int = 3, chunk_size: int = 20, target_language: str = "zh",
                     max_concurrent_chunks: Optional[int] = None) -> str:
        """
        Translate SRT content to target language using the configured model with chunking

        Args:
            srt_content: Original SRT content in any language
            prompt_path: Path to the translation prompt file
            max_retries: Maximum number of retries for failed requests
            chunk_size: Number of subtitle entries per chunk (default: 20)
            target_language: Target language code (default: zh for Chinese)
            max_concurrent_chunks: Parallel API requests (default: env
                TRANSLATION_CONCURRENCY, clamped 1-8; 1 keeps the old serial
                behavior)

        Returns:
            Translated SRT content in target language
        """
        print(f"Starting translation to {target_language} with {self.model} model...")

        # Use Google Translate if service is google
        if self.service == "google":
            return self._translate_with_google(srt_content, target_language)

        # Parse SRT content into chunks
        chunks = self._split_srt_into_chunks(srt_content, chunk_size)
        print(f"Split into {len(chunks)} chunks for translation")

        # Load the translation prompt
        system_prompt = self.load_prompt(prompt_path)

        # Pre-compute each chunk's global numbering offset (read-only, thread-safe)
        start_indexes = []
        offset = 0
        for chunk in chunks:
            start_indexes.append(offset)
            offset += len(self._parse_srt_content(chunk))

        workers = DEFAULT_CONCURRENCY if max_concurrent_chunks is None else max(1, max_concurrent_chunks)
        if workers == 1 or len(chunks) < 2:
            translated_chunks = []
            for i, chunk in enumerate(chunks):
                print(f"Translating chunk {i + 1}/{len(chunks)}...")
                translated_chunks.append(
                    self._translate_chunk(chunk, system_prompt, max_retries, start_indexes[i], target_language)
                )
                # Small delay between requests to stay gentle on rate limits
                if i + 1 < len(chunks):
                    time.sleep(0.1)
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            workers = min(workers, len(chunks))
            print(f"Translating {len(chunks)} chunks with {workers} parallel workers...")
            translated_chunks = [None] * len(chunks)
            # A failed chunk re-raises after in-flight requests settle; retries
            # already happened inside _translate_chunk at that point.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        self._translate_chunk, chunk, system_prompt,
                        max_retries, start_indexes[i], target_language
                    ): i
                    for i, chunk in enumerate(chunks)
                }
                done = 0
                for future in as_completed(futures):
                    index = futures[future]
                    translated_chunks[index] = future.result()
                    done += 1
                    print(f"Translated chunk {index + 1}/{len(chunks)} ({done}/{len(chunks)} done)")

        # Combine all translated chunks
        final_translation = self._combine_translated_chunks(translated_chunks)
        print("Translation completed successfully!")

        return final_translation

    def save_translated_srt(self, content: str, output_path: str) -> None:
        """
        Save translated SRT content to file

        Args:
            content: Translated SRT content
            output_path: Output file path
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Saved translated subtitles to: {output_path}")

    def _translate_with_google(self, srt_content: str, target_language: str = "zh") -> str:
        """
        Translate SRT content using Google Translate (free, no API key required).

        Args:
            srt_content: Original SRT content
            target_language: Target language code (zh, zh-CN, zh-TW, en, ja, etc.)

        Returns:
            Translated SRT content
        """
        google_target = normalize_google_target(target_language)
        print(f"Using Google Translate (free service via deep-translator, target={google_target})...")

        # Validate the target language up front so unsupported codes fail fast
        # instead of being silently swallowed per line.
        try:
            google_client = GoogleTranslator(source='auto', target=google_target)
        except Exception as e:
            raise ValueError(
                f"Google Translate does not support target language '{target_language}' "
                f"(normalized to '{google_target}'): {e}"
            ) from e

        # Parse SRT content
        subtitle_blocks = self._parse_srt_content(srt_content)
        print(f"Translating {len(subtitle_blocks)} subtitle entries with Google Translate...")

        translated_blocks = []
        for i, block in enumerate(subtitle_blocks, 1):
            try:
                # Extract the text content from SRT block
                lines = block.split('\n')
                # Keep index and timestamps
                index = lines[0]
                timestamp = lines[1]
                # Translate the text content
                text_lines = lines[2:]
                translated_text_lines = []

                for line in text_lines:
                    if line.strip():  # Only translate non-empty lines
                        try:
                            translated = google_client.translate(line)
                            translated_text_lines.append(translated or line)
                        except Exception as e:
                            print(f"Warning: Failed to translate line {i}: {e}")
                            translated_text_lines.append(line)  # Keep original on error
                    else:
                        translated_text_lines.append(line)

                # Reconstruct the block
                translated_block = f"{index}\n{timestamp}\n" + "\n".join(translated_text_lines)
                translated_blocks.append(translated_block)

                # Print progress
                if i % 10 == 0:
                    print(f"Translated {i}/{len(subtitle_blocks)} entries...")

                # Small delay to avoid rate limiting
                time.sleep(0.1)

            except Exception as e:
                print(f"Warning: Failed to translate block {i}: {e}")
                translated_blocks.append(block)  # Keep original on error

        print("Google Translate completed!")
        return "\n\n".join(translated_blocks)

    def _split_srt_into_chunks(self, srt_content: str, chunk_size: int) -> List[str]:
        """
        Split SRT content into chunks of specified size

        Args:
            srt_content: Complete SRT content
            chunk_size: Number of subtitle entries per chunk

        Returns:
            List of SRT content chunks
        """
        # Parse SRT into individual subtitle blocks
        subtitle_blocks = self._parse_srt_content(srt_content)

        # Split into chunks
        chunks = []
        for i in range(0, len(subtitle_blocks), chunk_size):
            chunk = subtitle_blocks[i:i + chunk_size]
            chunk_content = '\n\n'.join(chunk)
            chunks.append(chunk_content)

        return chunks

    def _parse_srt_content(self, srt_content: str) -> List[str]:
        """
        Parse SRT content into individual subtitle blocks

        Args:
            srt_content: SRT content string

        Returns:
            List of subtitle blocks
        """
        # Split by empty lines to get individual subtitle blocks
        blocks = re.split(r'\n\s*\n', srt_content.strip())
        return [block.strip() for block in blocks if block.strip()]

    def _translate_chunk(self, chunk: str, system_prompt: str, max_retries: int,
                         start_index: int, target_language: str = "zh") -> str:
        """
        Translate a single chunk of SRT content

        Args:
            chunk: SRT chunk to translate
            system_prompt: System prompt for translation
            max_retries: Maximum number of retries
            start_index: Starting subtitle index for this chunk
            target_language: Target language code (zh, en, ja, etc.)

        Returns:
            Translated chunk content
        """
        # Get target language name for the prompt
        target_lang_name = language_prompt_name(target_language)

        # Enhanced user message with context about chunking
        user_message = f"""请翻译以下SRT字幕文件内容到{target_lang_name}。这是一个长字幕文件的第{start_index + 1}部分，请严格遵守以下所有规则：

1. 【格式保真】: 严格保持原文的SRT格式，包括但不限于序号、时间码（`HH:MM:SS,mmm --> HH:MM:SS,mmm`）以及空行，不得有任何改动
2. 【内容忠实】: 必须逐句、精准地翻译原文对话，不得添加、删减或篡改原文信息。翻译必须忠实于说话者的原始意图、情绪和语气
3. 【语气词处理】: 对于原文中频繁出现的无实义语气词，需根据上下文灵活处理。如果该语气词传递了犹豫、肯定、惊讶等情绪，则应翻译为对应的{target_lang_name}语气词；如果仅为口头禅或无意义的停顿，则可酌情省略，以保证{target_lang_name}文本的流畅性
4. 【错误推测】: 如果原文中存在疑似语音识别错误或语义不通顺的句子，请结合上下文进行最合理的推测性翻译，不需要括号注明
5. 【字幕序号处理】: 字幕序号从{start_index + 1}开始递增，确保序号连续性
6. 【输出格式】: **重要**：直接输出SRT格式内容，不要使用markdown代码块（```），不要添加任何额外格式

字幕内容：

{chunk}

请严格按照翻译规则进行翻译，并保持完整的SRT格式。"""

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.actual_model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=0.1,
                    max_tokens=6000  # Increased max_tokens for larger chunks
                )

                translated_content = response.choices[0].message.content

                if not translated_content:
                    raise ValueError(f"Empty response from {self.actual_model_name} API")

                # Clean the response to remove any markdown formatting
                cleaned_content = self._clean_srt_content(translated_content)

                return cleaned_content.strip()

            except Exception as e:
                print(f"Chunk translation attempt {attempt + 1} failed: {str(e)}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"Retrying chunk in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"Chunk translation failed after {max_retries} attempts: {str(e)}")

    def _combine_translated_chunks(self, translated_chunks: List[str]) -> str:
        """
        Combine translated chunks into final SRT content
        Args:
            translated_chunks: List of translated chunk contents
        Returns:
            Combined SRT content
        """
        # Remove empty lines at the beginning and end of each chunk
        cleaned_chunks = []
        for chunk in translated_chunks:
            cleaned_chunk = chunk.strip()
            if cleaned_chunk:
                cleaned_chunks.append(cleaned_chunk)

        # Join chunks with double newlines
        return '\n\n'.join(cleaned_chunks)

    def _clean_srt_content(self, content: str) -> str:
        """
        Clean SRT content by removing markdown formatting and other artifacts

        Args:
            content: Raw content from translation API

        Returns:
            Cleaned SRT content
        """
        if not content:
            return content

        # Remove JSON objects that might appear in the content
        content = re.sub(r'\{[^}]*"translated_srt"[^}]*\}', '', content, flags=re.DOTALL)

        # Remove lines that contain "json" (with or without surrounding whitespace)
        content = re.sub(r'^\s*json\s*$', '', content, flags=re.MULTILINE)
        content = re.sub(r'^\s*\{\s*$', '', content, flags=re.MULTILINE)
        content = re.sub(r'^\s*\}\s*$', '', content, flags=re.MULTILINE)

        # Remove markdown code blocks (```srt, ```, ```text, etc.)
        # Pattern to match ``` followed by optional language identifier and content until closing ```
        content = re.sub(r'```(?:srt|text)?\s*\n?(.*?)\n?```', r'\1', content, flags=re.DOTALL)

        # Remove any remaining standalone ``` markers
        content = re.sub(r'```\s*', '', content)

        # Remove any markdown-style headers or formatting that might have been added
        content = re.sub(r'^#+\s*', '', content, flags=re.MULTILINE)

        # Remove any explanatory text that might appear before or after SRT content
        lines = content.split('\n')
        cleaned_lines = []
        in_srt_content = False

        for line in lines:
            line = line.strip()

            # Skip empty lines at the beginning
            if not line and not in_srt_content:
                continue

            # Check if this looks like the start of SRT content
            if line.isdigit() or '-->' in line:
                in_srt_content = True
                cleaned_lines.append(line)
            elif in_srt_content:
                # Once we're in SRT content, keep all lines (including empty ones for spacing)
                cleaned_lines.append(line)
            elif any(keyword in line.lower() for keyword in ['翻译', 'translation', '字幕', 'subtitle']):
                # Skip explanatory lines but start looking for SRT content after this
                continue

        # If we didn't find any SRT-like content, return the original content cleaned of markdown
        if not cleaned_lines:
            # Final fallback: just remove markdown and return
            cleaned_content = re.sub(r'```[^`]*```', '', content, flags=re.DOTALL)
            return cleaned_content.strip()

        # Rejoin the lines, preserving the structure
        result = '\n'.join(cleaned_lines)

        # Final cleanup: remove any multiple consecutive empty lines
        result = re.sub(r'\n\s*\n\s*\n', '\n\n', result)

        return result.strip()

    @classmethod
    def create_translator(cls, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None) -> 'UniversalTranslator':
        """
        Create a translator instance for a specific model

        Args:
            model: Model name (deepseek-chat, gemini, qwen, claude, gpt)
            api_key: API key for the model
            base_url: Custom base URL for the API

        Returns:
            Configured translator instance
        """
        return cls(api_key=api_key, model=model, base_url=base_url)

    @staticmethod
    def list_supported_models() -> List[str]:
        """
        List all supported service providers and models

        Returns:
            List of supported model names
        """
        return [
            "google", "google-translate",
            "deepseek", "deepseek-chat",
            "gemini", "gemini-pro", "gemini-2.5-pro",
            "qwen", "qwen-max",
            "claude", "claude-opus",
            "gpt", "gpt-4", "gpt-4-turbo",
            "custom"
        ]

    @staticmethod
    def list_supported_services() -> List[str]:
        """
        List all supported service providers

        Returns:
            List of supported service provider names
        """
        return ["google", "deepseek", "gemini", "qwen", "claude", "gpt", "custom"]

    @staticmethod
    def get_model_info(model: str) -> Dict[str, str]:
        """
        Get information about a specific model

        Args:
            model: Model name

        Returns:
            Dictionary containing model information
        """
        service_info = {
            "deepseek": {
                "name": "DeepSeek",
                "env_key": "DEEPSEEK_API_KEY",
                "model_env": "DEEPSEEK_MODEL",
                "default_url": "https://api.deepseek.com",
                "default_model": "deepseek-chat",
                "description": "DeepSeek AI service"
            },
            "gemini": {
                "name": "Google Gemini",
                "env_key": "GEMINI_API_KEY",
                "model_env": "GEMINI_MODEL",
                "default_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "default_model": "gemini-2.5-flash",
                "description": "Google's Gemini AI service"
            },
            "qwen": {
                "name": "Alibaba Qwen",
                "env_key": "QWEN_API_KEY",
                "model_env": "QWEN_MODEL",
                "default_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "default_model": "qwen-plus",
                "description": "Alibaba's Qwen AI service"
            },
            "claude": {
                "name": "Anthropic Claude",
                "env_key": "ANTHROPIC_API_KEY",
                "model_env": "CLAUDE_MODEL",
                "default_url": "https://api.anthropic.com/v1",
                "default_model": "claude-3-5-sonnet-20241022",
                "description": "Anthropic's Claude AI service"
            },
            "gpt": {
                "name": "OpenAI GPT",
                "env_key": "OPENAI_API_KEY",
                "model_env": "OPENAI_MODEL",
                "default_url": "https://api.openai.com/v1",
                "default_model": "gpt-3.5-turbo",
                "description": "OpenAI's GPT service"
            },
            "custom": {
                "name": "Custom Service",
                "env_key": "TRANSLATION_API_KEY",
                "model_env": "TRANSLATION_MODEL",
                "default_url": "TRANSLATION_URL",
                "default_model": "custom",
                "description": "Custom OpenAI-compatible service"
            }
        }

        # Handle service mapping for backward compatibility
        service_mapping = {
            "deepseek-chat": "deepseek",
            "gemini": "gemini",
            "gemini-pro": "gemini",
            "gemini-2.5-pro": "gemini",
            "qwen": "qwen",
            "qwen-max": "qwen",
            "claude": "claude",
            "claude-opus": "claude",
            "gpt": "gpt",
            "gpt-4": "gpt",
            "gpt-4-turbo": "gpt"
        }

        # Determine service
        if model in service_mapping:
            service = service_mapping[model]
        elif model in service_info:
            service = model
        else:
            service = "custom"

        if service not in service_info:
            raise ValueError(f"Unsupported service: {service}. Supported services: {list(service_info.keys())}")

        return service_info[service]


# Backward compatibility alias
class DeepSeekTranslator(UniversalTranslator):
    """
    Backward compatibility wrapper for DeepSeek translator
    """
    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key=api_key, model="deepseek-chat")


# Example usage function
def example_usage():
    """
    Example usage of the UniversalTranslator class
    """
    # Example 1: Using DeepSeek (default)
    deepseek_translator = UniversalTranslator(api_key="your_deepseek_api_key", model="deepseek-chat")

    # Example 2: Using Gemini Flash
    UniversalTranslator.create_translator("gemini", api_key="your_gemini_api_key")

    # Example 3: Using Qwen Max with custom URL
    UniversalTranslator.create_translator(
        "qwen-max",
        api_key="your_qwen_api_key",
        base_url="https://custom-qwen-endpoint.com/v1"
    )

    # Example 4: List supported models
    print("Supported models:", UniversalTranslator.list_supported_models())

    # Example 5: Get model information
    model_info = UniversalTranslator.get_model_info("deepseek-chat")
    print(f"Model info: {model_info}")

    # Example 6: Using custom model
    UniversalTranslator.create_translator(
        "custom",
        api_key="your_custom_api_key",
        base_url="https://your-custom-endpoint.com/v1"
    )

    # Translation example
    srt_content = """
1
00:00:01,000 --> 00:00:03,000
こんにちは

2
00:00:04,000 --> 00:00:06,000
お元気ですか？
"""

    # Translate using DeepSeek
    translated_content = deepseek_translator.translate_srt(srt_content)
    print("Translated content:", translated_content)


if __name__ == "__main__":
    example_usage()