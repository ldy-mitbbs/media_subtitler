import json
from pathlib import Path

import pytest
import requests

from app.models.subtitle_pipeline import (
    SubtitlePipeline,
    SubtitleJobManager,
    clean_extracted_subtitle_segments,
    clean_extracted_subtitle_text,
    detect_video_play_res,
    _dedupe_repeated_segments,
    _find_media_tool,
    _is_fatal_http_error,
    format_srt_timestamp,
    language_display_name,
    parse_srt_timestamp,
    read_srt,
    is_generated_translation,
    write_bilingual_ass,
    write_translation_srt,
    ass_source_font,
    ass_translation_font,
    write_srt,
)
from app.routes import _safe_unicode_filename, _supports_json_mode, _adaptive_chunk_size


# ------------------------------------------------------------------ SRT I/O

class TestSRTIO:
    def test_write_and_read_srt_roundtrip(self, tmp_path):
        segments = [
            {"start": 0.5, "end": 2.3, "text": "Hello world"},
            {"start": 3.0, "end": 4.5, "text": "Line one\nLine two"},
        ]
        path = tmp_path / "test.srt"
        write_srt(segments, path)
        loaded = read_srt(path)

        assert len(loaded) == 2
        assert loaded[0]["start"] == pytest.approx(0.5)
        assert loaded[0]["end"] == pytest.approx(2.3)
        assert loaded[0]["text"] == "Hello world"
        assert loaded[1]["text"] == "Line one\nLine two"

    def test_read_srt_skips_malformed_blocks(self, tmp_path):
        path = tmp_path / "bad.srt"
        path.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nOK\n\n"
            "no time line here\n\n"
            "2\n00:00:01,000 --> 00:00:02,000\nAlso OK\n\n",
            encoding="utf-8",
        )
        loaded = read_srt(path)
        assert len(loaded) == 2
        assert loaded[0]["text"] == "OK"
        assert loaded[1]["text"] == "Also OK"

    def test_format_srt_timestamp_zero(self):
        assert format_srt_timestamp(0) == "00:00:00,000"

    def test_format_srt_timestamp_with_millis(self):
        assert format_srt_timestamp(3661.123) == "01:01:01,123"

    def test_parse_srt_timestamp_roundtrip(self):
        ts = "01:23:45,678"
        parsed = parse_srt_timestamp(ts)
        assert parsed == pytest.approx(1 * 3600 + 23 * 60 + 45 + 0.678)

    def test_read_srt_empty_file(self, tmp_path):
        path = tmp_path / "empty.srt"
        path.write_text("", encoding="utf-8")
        assert read_srt(path) == []


class TestExtractedSubtitleCleanup:
    def test_clean_extracted_subtitle_text_strips_arib_markup(self):
        text = (
            '<font face="sans-serif" size="36">{\\an7}(安藤)ここです</font>'
            '<font face="sans-serif" size="36">{\\an7}この部屋です</font>'
        )

        assert clean_extracted_subtitle_text(text) == "(安藤)ここです\nこの部屋です"

    def test_clean_extracted_subtitle_segments_drops_empty_and_repairs_long_end_times(self):
        segments = [
            {"start": 2.219, "end": 4294920.0, "text": '<font size="36"></font>'},
            {"start": 50.350, "end": 4295000.0, "text": "{\\an7}ここです"},
            {"start": 53.353, "end": 55.853, "text": "{\\an7}先に入れ"},
        ]

        cleaned = clean_extracted_subtitle_segments(segments)

        assert [segment["text"] for segment in cleaned] == ["ここです", "先に入れ"]
        assert cleaned[0]["end"] == pytest.approx(53.352)
        assert cleaned[1]["end"] == pytest.approx(55.853)


class TestBilingualASS:
    def test_write_bilingual_ass_uses_custom_play_resolution(self, tmp_path):
        path = tmp_path / "out.ass"
        write_bilingual_ass(
            [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "source_text": "source",
                    "target_text": "translation",
                }
            ],
            path,
            play_res=(1440, 1080),
        )

        content = path.read_text(encoding="utf-8-sig")

        assert "PlayResX: 1440" in content
        assert "PlayResY: 1080" in content
        assert "LayoutResX: 1440" in content
        assert "LayoutResY: 1080" in content
        styles = [line for line in content.splitlines()
                  if line.startswith(("Style: Source,", "Style: Translation,"))]
        assert len(styles) == 2
        assert all(style.split(",")[18] == "2" for style in styles)
        assert all(style.split(",")[5] == "&H70131313" for style in styles)
        assert all(style.split(",")[7] == "0" for style in styles)
        assert all(style.split(",")[15:18] == ["3", "6", "0"] for style in styles)

    def test_write_bilingual_ass_falls_back_to_default_play_resolution(self, tmp_path):
        path = tmp_path / "out.ass"
        write_bilingual_ass([], path, play_res=("bad", 0))

        content = path.read_text(encoding="utf-8-sig")

        assert "PlayResX: 1920" in content
        assert "PlayResY: 1080" in content
        assert "LayoutResX: 1920" in content
        assert "LayoutResY: 1080" in content

    def test_write_bilingual_ass_wraps_long_cjk_lines(self, tmp_path):
        path = tmp_path / "out.ass"
        long_translation = (
            "今天在节目里我想展示一下这款丝袜真的非常顺滑"
            "让腿看起来很美正是接下来凉鞋和出游季节想让大家看到的效果"
        )

        write_bilingual_ass(
            [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "source_text": "こちらの商品は本当にすべすべで脚をきれいに見せてくれます",
                    "target_text": long_translation,
                }
            ],
            path,
            play_res=(1920, 1080),
        )

        content = path.read_text(encoding="utf-8-sig")

        # The font name is resolved against the host's fonts, so assert the
        # style exists rather than pinning a specific family.
        assert f"Style: Translation,{ass_translation_font()}," in content
        assert "Source,,144,144,48,," in content
        assert "接下来凉鞋和\\N{\\fs12\\alpha&HFF&\\bord0}\\h\\N{\\rTranslation}出游季节" in content
        assert long_translation not in content

    @pytest.mark.parametrize("source_font,translation_font,sizes", [
        ("Hiragino Sans W3", "Hiragino Sans GB W3", ("41", "51")),
        ("Hiragino Sans W3", "Microsoft YaHei", ("41", "58")),
        ("Noto Sans CJK JP", "Noto Sans CJK SC", ("46", "64")),
    ])
    def test_write_bilingual_ass_compensates_for_font_line_height(
        self, monkeypatch, tmp_path, source_font, translation_font, sizes
    ):
        # libass sizes fonts by line height, so equal-looking text needs a
        # different Fontsize per font. The translation must stay the larger one.
        monkeypatch.setattr(
            "app.models.subtitle_pipeline.ass_source_font", lambda: source_font)
        monkeypatch.setattr(
            "app.models.subtitle_pipeline.ass_translation_font", lambda: translation_font)
        path = tmp_path / "out.ass"
        write_bilingual_ass([], path, play_res=(1920, 1080))

        content = path.read_text(encoding="utf-8-sig")
        assert f"Style: Source,{source_font},{sizes[0]}," in content
        assert f"Style: Translation,{translation_font},{sizes[1]}," in content

    def test_hiragino_fonts_are_named_with_their_weight(self, monkeypatch):
        # libass on macOS does not match the bare family names.
        monkeypatch.setattr(
            "app.models.subtitle_pipeline._resolve_font", lambda candidates, fallback: fallback)
        monkeypatch.setattr("app.models.subtitle_pipeline.sys.platform", "darwin")
        assert ass_source_font() == "Hiragino Sans W3"
        assert ass_translation_font() == "Hiragino Sans GB W3"

    def test_write_bilingual_ass_spaces_lines_so_padded_boxes_do_not_overlap(self, tmp_path):
        # BorderStyle=3 boxes extend Outline px past every line, so libass
        # overlaps adjacent lines' boxes by 2x padding unless we add space.
        path = tmp_path / "out.ass"
        write_bilingual_ass(
            [{"start": 1.0, "end": 2.0, "source_text": "源", "target_text": "译"}],
            path,
            play_res=(1920, 1080),
        )

        dialogue = next(
            line for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.startswith("Dialogue:")
        )
        # 6px padding -> 12px spacer, plus a 6px gap between the two blocks.
        assert dialogue.endswith(
            r"{\rSource}源\N{\fs18\alpha&HFF&\bord0}\h\N{\rTranslation}译"
        )

    def test_translation_srt_joins_rows_shown_together(self, tmp_path):
        path = tmp_path / "out.zh.srt"
        write_translation_srt(
            [
                {"start": 1.0, "end": 2.0, "source_text": "上の行", "target_text": "第一行"},
                {"start": 1.0, "end": 2.0, "source_text": "下の行", "target_text": "第二行"},
                {"start": 3.0, "end": 4.0, "text": "はい\n是的"},
                {"start": 5.0, "end": 6.0, "source_text": "未翻訳", "target_text": ""},
            ],
            path,
        )

        assert path.read_text(encoding="utf-8") == (
            "0000001\n00:00:01,000 --> 00:00:02,000\n第一行\n第二行\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\n是的\n\n"
        )
        assert is_generated_translation(path)
        assert [s["text"] for s in read_srt(path)] == ["第一行\n第二行", "是的"]

    def test_translation_srt_splits_long_rows_at_punctuation(self, tmp_path):
        path = tmp_path / "out.zh.srt"
        text = "深町君真是的，比起我这样的女孩子，倒对花花草草更感兴趣"
        write_translation_srt([{"start": 1.0, "end": 2.0, "source_text": "x", "target_text": text}], path)
        assert read_srt(path)[0]["text"] == "深町君真是的，比起我这样的女孩子，\n倒对花花草草更感兴趣"

        text = "没有任何标点符号的一句非常非常长的译文也必须分成长度差不多的两行才行"
        write_translation_srt([{"start": 1.0, "end": 2.0, "source_text": "x", "target_text": text}], path)
        rows = read_srt(path)[0]["text"].split("\n")
        assert "".join(rows) == text and abs(len(rows[0]) - len(rows[1])) <= 1

    def test_downloaded_srt_is_not_ours(self, tmp_path):
        path = tmp_path / "out.zh.srt"
        path.write_text("1\n00:00:01,000 --> 00:00:02,000\n你好\n", encoding="utf-8")
        assert not is_generated_translation(path)

    def test_detect_video_play_res_reads_first_video_stream(self, monkeypatch, tmp_path):
        class Completed:
            returncode = 0
            stdout = '{"streams":[{"width":1440,"height":1080}]}'

        monkeypatch.setattr("app.models.subtitle_pipeline.shutil.which", lambda _: "ffprobe")
        monkeypatch.setattr(
            "app.models.subtitle_pipeline.subprocess.run",
            lambda *args, **kwargs: Completed(),
        )

        assert detect_video_play_res(tmp_path / "sample.ts") == (1440, 1080)

    def test_detect_video_play_res_uses_display_width_for_anamorphic_video(
        self, monkeypatch, tmp_path
    ):
        class Completed:
            returncode = 0
            stdout = (
                '{"streams":[{"width":1440,"height":1080,'
                '"sample_aspect_ratio":"4:3","display_aspect_ratio":"16:9"}]}'
            )

        monkeypatch.setattr("app.models.subtitle_pipeline.shutil.which", lambda _: "ffprobe")
        monkeypatch.setattr(
            "app.models.subtitle_pipeline.subprocess.run",
            lambda *args, **kwargs: Completed(),
        )

        assert detect_video_play_res(tmp_path / "sample.ts") == (1920, 1080)


# ------------------------------------------------------------------ dedupe

class TestDedupeRepeatedSegments:
    def test_drops_beyond_two_consecutive(self):
        segments = [
            {"text": "a"}, {"text": "a"}, {"text": "a"}, {"text": "a"},
            {"text": "b"}, {"text": "b"}, {"text": "b"},
        ]
        out = _dedupe_repeated_segments(segments)
        texts = [s["text"] for s in out]
        assert texts == ["a", "a", "b", "b"]

    def test_keeps_two_consecutive(self):
        segments = [{"text": "x"}, {"text": "x"}]
        out = _dedupe_repeated_segments(segments)
        assert [s["text"] for s in out] == ["x", "x"]

    def test_skips_empty_text(self):
        segments = [{"text": ""}, {"text": "  "}, {"text": "ok"}]
        out = _dedupe_repeated_segments(segments)
        assert [s["text"] for s in out] == ["ok"]


# ------------------------------------------------------------------ fatal error detection

class TestFatalHttpError:
    def test_401_is_fatal(self):
        assert _is_fatal_http_error(401, "")

    def test_403_is_fatal(self):
        assert _is_fatal_http_error(403, "")

    def test_404_is_fatal(self):
        assert _is_fatal_http_error(404, "")

    def test_400_with_model_not_found_is_fatal(self):
        assert _is_fatal_http_error(400, "model not found bla")

    def test_400_with_invalid_api_key_is_fatal(self):
        assert _is_fatal_http_error(400, "invalid api key")

    def test_400_generic_is_not_fatal(self):
        assert not _is_fatal_http_error(400, "bad request")

    def test_500_is_not_fatal(self):
        assert not _is_fatal_http_error(500, "server error")

    def test_429_is_not_fatal(self):
        assert not _is_fatal_http_error(429, "rate limited")


# ------------------------------------------------------------------ JSON extraction

class TestExtractJson:
    def test_plain_json(self):
        assert SubtitlePipeline._extract_json('{"items": []}') == {"items": []}

    def test_json_with_markdown_fence(self):
        text = "```json\n{\"target\": \"hello\"}\n```"
        assert SubtitlePipeline._extract_json(text) == {"target": "hello"}

    def test_json_with_generic_fence(self):
        text = "```\n{\"target\": \"hello\"}\n```"
        assert SubtitlePipeline._extract_json(text) == {"target": "hello"}

    def test_json_embedded_in_text(self):
        text = "Sure! Here is the result: {\"target\": \"hello\"} Hope that helps."
        assert SubtitlePipeline._extract_json(text) == {"target": "hello"}

    def test_nested_braces(self):
        text = '{"outer": {"inner": "val"}}'
        assert SubtitlePipeline._extract_json(text) == {"outer": {"inner": "val"}}

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="valid JSON"):
            SubtitlePipeline._extract_json("not json at all")

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="valid JSON"):
            SubtitlePipeline._extract_json("")


# ------------------------------------------------------------------ retry wait parsing

class TestParseRetryWait:
    def test_retry_after_seconds(self):
        class FakeResp:
            headers = {"Retry-After": "10"}
        assert SubtitlePipeline._parse_retry_wait(FakeResp()) == 10.0

    def test_retry_after_capped(self):
        class FakeResp:
            headers = {"Retry-After": "500"}
        assert SubtitlePipeline._parse_retry_wait(FakeResp()) == 120.0

    def test_rate_limit_reset_epoch(self):
        import time
        class FakeResp:
            headers = {"X-RateLimit-Reset": str(int(time.time()) + 5)}
        wait = SubtitlePipeline._parse_retry_wait(FakeResp())
        assert 4.0 < wait < 7.0

    def test_rate_limit_reset_ms_epoch(self):
        import time
        class FakeResp:
            headers = {"X-RateLimit-Reset": str(int((time.time() + 5) * 1000))}
        wait = SubtitlePipeline._parse_retry_wait(FakeResp())
        assert 4.0 < wait < 7.0

    def test_default_fallback(self):
        class FakeResp:
            headers = {}
        assert SubtitlePipeline._parse_retry_wait(FakeResp()) == 5.0


def test_find_media_tool_checks_common_gui_launch_paths(monkeypatch):
    target = "/opt/homebrew/bin/ffprobe"

    monkeypatch.setattr("app.models.subtitle_pipeline.shutil.which", lambda _: None)
    monkeypatch.setattr(
        "app.models.subtitle_pipeline.Path.exists",
        lambda self: self == Path(target),
    )
    monkeypatch.setattr(
        "app.models.subtitle_pipeline.os.access",
        lambda path, mode: Path(path) == Path(target),
    )

    assert _find_media_tool("ffprobe") == str(Path(target))


def test_find_media_tool_finds_whisper_cli_in_homebrew_for_gui_launch(monkeypatch):
    target = "/opt/homebrew/bin/whisper-cli"

    monkeypatch.setattr("app.models.subtitle_pipeline.shutil.which", lambda _: None)
    monkeypatch.setattr(
        "app.models.subtitle_pipeline.Path.exists",
        lambda self: self == Path(target),
    )
    monkeypatch.setattr(
        "app.models.subtitle_pipeline.os.access",
        lambda path, mode: Path(path) == Path(target),
    )

    assert _find_media_tool("whisper-cli") == str(Path(target))


# ------------------------------------------------------------------ record usage

class TestRecordUsage:
    def test_record_usage_updates_counters(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        pipeline._record_usage({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30})
        assert pipeline.translation_usage == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}

    def test_record_usage_computes_total_if_missing(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        pipeline._record_usage({"prompt_tokens": 5, "completion_tokens": 7})
        assert pipeline.translation_usage["total_tokens"] == 12

    def test_record_usage_ignores_non_dict(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        pipeline._record_usage(None)
        assert pipeline.translation_usage["total_tokens"] == 0


# ------------------------------------------------------------------ language / naming

class TestLanguageHelpers:
    def test_language_display_name_known(self):
        assert language_display_name("ja") == "Japanese"
        assert language_display_name("ko") == "Korean"

    def test_language_display_name_unknown(self):
        assert language_display_name("xx") == "xx"

    def test_language_display_name_empty(self):
        assert language_display_name("") == ""

    def test_describe_source_language_known(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._describe_source_language("ja") == "Japanese"

    def test_describe_source_language_unknown(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._describe_source_language("unknown") == "the source language"


# ------------------------------------------------------------------ filename sanitize

class TestSafeUnicodeFilename:
    def test_preserved_cjk(self):
        assert _safe_unicode_filename("さすらい署長.mkv") == "さすらい署長.mkv"

    def test_strips_path_traversal(self):
        assert _safe_unicode_filename("../../etc/passwd") == "passwd"

    def test_strips_control_chars(self):
        assert _safe_unicode_filename("file\x00name.txt") == "filename.txt"

    def test_strips_windows_illegal(self):
        assert _safe_unicode_filename("a<b>.txt") == "ab.txt"

    def test_collapse_whitespace(self):
        assert _safe_unicode_filename("  hello   world  ") == "hello world"

    def test_empty_fallback(self):
        assert _safe_unicode_filename("") == ""


# ------------------------------------------------------------------ backend resolution

class TestResolveBackend:
    def test_auto_prefers_whispercpp_when_available(self, mocker):
        mocker.patch(
            "app.models.subtitle_pipeline._find_media_tool",
            return_value="/usr/bin/whisper-cli",
        )
        cfg = {
            "WHISPER_BACKEND": "auto",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._resolve_backend() == "whispercpp"

    def test_auto_falls_back_to_faster_whisper(self, mocker):
        mocker.patch("app.models.subtitle_pipeline._find_media_tool", return_value=None)
        cfg = {
            "WHISPER_BACKEND": "auto",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._resolve_backend() == "faster-whisper"

    def test_explicit_faster_whisper(self):
        cfg = {
            "WHISPER_BACKEND": "faster-whisper",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._resolve_backend() == "faster-whisper"

    def test_blank_asr_model_uses_default(self):
        cfg = {
            "ASR_BACKEND": "faster-whisper",
            "ASR_MODEL": "",
            "WHISPER_MODEL": "",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline.asr_model_name == "large-v3"
        assert pipeline.whisper_model_name == "large-v3"

    def test_explicit_qwen3_asr(self):
        cfg = {
            "ASR_BACKEND": "qwen3-asr",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._resolve_backend() == "qwen3-asr"

    def test_unsupported_backend_raises(self):
        cfg = {
            "ASR_BACKEND": "unknown",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        with pytest.raises(RuntimeError, match="Unsupported ASR_BACKEND"):
            pipeline._resolve_backend()


class TestWhisperCppModelPath:
    def test_resolve_model_path_checks_user_cache(self, monkeypatch, tmp_path):
        media_path = tmp_path / "input.mp4"
        media_path.write_bytes(b"")
        cached_model = Path.home() / ".cache" / "media_subtitler" / "models" / "ggml-large-v3.bin"

        monkeypatch.setattr(
            "app.models.subtitle_pipeline.Path.exists",
            lambda self: str(self) == str(cached_model),
        )
        cfg = {
            "WHISPER_BACKEND": "whispercpp",
            "WHISPER_MODEL": "large-v3",
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)

        assert pipeline._resolve_whispercpp_model_path(media_path) == cached_model


# ------------------------------------------------------------------ JSON mode support

class TestSupportsJsonMode:
    def test_openrouter_free_disabled(self):
        cfg = {
            "TRANSLATION_BACKEND": "openrouter",
            "TRANSLATION_MODEL": "meta-llama/llama-3.1-8b:free",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert not pipeline._supports_json_mode()

    def test_openrouter_paid_enabled(self):
        cfg = {
            "TRANSLATION_BACKEND": "openrouter",
            "TRANSLATION_MODEL": "google/gemini-2.5-flash-lite",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._supports_json_mode()

    def test_ollama_always_enabled(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "qwen2.5:14b",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert pipeline._supports_json_mode()

    def test_lmstudio_disables_json_object_mode(self):
        # LM Studio rejects response_format={"type": "json_object"}, so JSON
        # mode is intentionally off and we rely on prompt + extraction.
        cfg = {
            "TRANSLATION_BACKEND": "lmstudio",
            "TRANSLATION_MODEL": "qwen2.5-14b-instruct",
            "TARGET_LANGUAGE": "zh",
        }
        pipeline = SubtitlePipeline(cfg)
        assert not pipeline._supports_json_mode()


# ------------------------------------------------------------------ adaptive chunk size

class TestAdaptiveChunkSize:
    def test_ollama_small(self):
        assert _adaptive_chunk_size("ollama", "qwen2.5:14b") == 8

    def test_lmstudio_small(self):
        assert _adaptive_chunk_size("lmstudio", "qwen2.5-14b-instruct") == 8

    def test_deepseek_v4(self):
        assert _adaptive_chunk_size("deepseek", "deepseek-flash") == 60
        assert _adaptive_chunk_size("openrouter", "deepseek/deepseek-flash") == 60
        # legacy alias still routes to the same model
        assert _adaptive_chunk_size("deepseek", "deepseek-v4-flash") == 60

    def test_openrouter_free(self):
        assert _adaptive_chunk_size("openrouter", "meta-llama/llama-3.1-8b:free") == 5

    def test_unknown_defaults_to_10(self):
        assert _adaptive_chunk_size("unknown", "") == 10


# ------------------------------------------------------------------ error budget / circuit breaker

class TestTranslationErrorBudget:
    def test_error_budget_triggers_fatal(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
            "TRANSLATION_ERROR_BUDGET": 4,
        }
        pipeline = SubtitlePipeline(cfg)
        error = ValueError("Model returned invalid JSON")
        pipeline._note_translation_error(error)
        pipeline._note_translation_error(error)
        pipeline._note_translation_error(error)
        # 4th error should trigger (count == budget)
        with pytest.raises(RuntimeError, match="Aborting after 4 translation errors") as caught:
            pipeline._note_translation_error(error)
        assert "Last error: ValueError: Model returned invalid JSON" in str(caught.value)
        assert caught.value.__cause__ is error

    def test_zero_budget_disables_check(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
            "TRANSLATION_ERROR_BUDGET": 0,
        }
        pipeline = SubtitlePipeline(cfg)
        for _ in range(100):
            pipeline._note_translation_error(ValueError("invalid JSON"))  # should not raise


# ------------------------------------------------------------------ cancel event

class TestCancelEvent:
    def test_cancel_event_stops_translation(self):
        cfg = {
            "TRANSLATION_BACKEND": "ollama",
            "TRANSLATION_MODEL": "dummy",
            "TARGET_LANGUAGE": "zh",
            "TRANSLATION_CHUNK_SIZE": 2,
        }
        pipeline = SubtitlePipeline(cfg)
        cancel = __import__("threading").Event()
        cancel.set()

        segments = [
            {"start": 0.0, "end": 1.0, "text": "a"},
            {"start": 1.0, "end": 2.0, "text": "b"},
        ]
        with pytest.raises(RuntimeError, match="cancelled"):
            pipeline._translate_segments(segments, source_language="ja", cancel_event=cancel)


# ------------------------------------------------------------------ job manager basics

class TestJobManagerBasics:
    def test_list_media_files_recursive(self, tmp_path):
        cfg = {"MEDIA_DIR": str(tmp_path)}
        manager = SubtitleJobManager(cfg)

        (tmp_path / "collection" / "part1").mkdir(parents=True)
        (tmp_path / "collection" / "part1" / "sample01.mkv").write_text("fake")
        (tmp_path / "collection" / "sample02.mp4").write_text("fake")
        (tmp_path / "readme.txt").write_text("not media")

        files = manager.list_media_files()
        assert sorted(files) == ["collection/part1/sample01.mkv", "collection/sample02.mp4"]

    def test_start_and_get_job(self, tmp_path):
        media = tmp_path / "vid.mp4"
        media.write_text("fake")
        cfg = {"MEDIA_DIR": str(tmp_path)}
        manager = SubtitleJobManager(cfg)
        job_id = manager.start_job(media)
        job = manager.get_job(job_id)
        assert job["status"] in ("queued", "running", "failed")
        assert job["media_path"] == str(media)

    def test_cancel_job_sets_event(self, tmp_path):
        media = tmp_path / "vid.mp4"
        media.write_text("fake")
        cfg = {"MEDIA_DIR": str(tmp_path)}
        manager = SubtitleJobManager(cfg)
        job_id = manager.start_job(media)
        manager.cancel_job(job_id)
        job = manager.get_job(job_id)
        assert job["cancel_event"].is_set()

    def test_cancel_nonexistent_raises(self, tmp_path):
        cfg = {"MEDIA_DIR": str(tmp_path)}
        manager = SubtitleJobManager(cfg)
        with pytest.raises(KeyError):
            manager.cancel_job("no-such-id")
