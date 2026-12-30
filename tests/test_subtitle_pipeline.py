import json
import subprocess
from pathlib import Path

import pytest
import requests

from app.models.subtitle_pipeline import (
    EmptyEmbeddedSubtitleError,
    FatalTranslationError,
    SubtitlePipeline,
    _collapse_degenerate_repeats,
    _text_for_translation,
    _translation_token_budget,
    merge_simultaneous_segments,
    read_ass_segments,
)


def _pipeline(**overrides):
    cfg = {
        "MEDIA_DIR": overrides.pop("MEDIA_DIR", "media"),
        "TRANSLATION_BACKEND": "ollama",
        "TRANSLATION_MODEL": "qwen2.5:14b",
        "TRANSLATION_CHUNK_SIZE": overrides.pop("TRANSLATION_CHUNK_SIZE", 4),
        "TRANSLATION_TIMEOUT": 120,
        "TARGET_LANGUAGE": "zh",
    }
    cfg.update(overrides)
    return SubtitlePipeline(cfg)


def test_load_json_with_fallback_handles_cp932_bytes(tmp_path):
    payload = {
        "result": {"language": "ja"},
        "transcription": [
            {"text": "圖師 凜", "offsets": {"from": 0, "to": 1250}},
        ],
    }
    json_path = tmp_path / "transcription.json"
    json_path.write_bytes(json.dumps(payload, ensure_ascii=False).encode("cp932"))

    loaded = SubtitlePipeline._load_json_with_fallback(json_path)

    assert loaded == payload


def test_load_json_with_fallback_handles_cp949_bytes(tmp_path):
    payload = {
        "result": {"language": "ko"},
        "transcription": [
            {"text": "안녕하세요", "offsets": {"from": 0, "to": 1500}},
        ],
    }
    json_path = tmp_path / "transcription_ko.json"
    json_path.write_bytes(json.dumps(payload, ensure_ascii=False).encode("cp949"))

    loaded = SubtitlePipeline._load_json_with_fallback(json_path)

    assert loaded == payload


def test_load_json_with_fallback_handles_utf8_bom(tmp_path):
    payload = {"result": {"language": "ja"}, "transcription": []}
    json_path = tmp_path / "transcription_bom.json"
    json_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))

    loaded = SubtitlePipeline._load_json_with_fallback(json_path)

    assert loaded == payload


def test_count_cjk_chars_includes_hangul():
    assert SubtitlePipeline._count_cjk_chars("안녕하세요") == 5
    assert SubtitlePipeline._count_cjk_chars("こんにちは") == 5
    assert SubtitlePipeline._count_cjk_chars("你好") == 2
    assert SubtitlePipeline._count_cjk_chars("hello") == 0


def test_repair_mojibake_text_restores_utf8_interpreted_as_latin1():
    # Build the mojibake form deterministically from real Japanese text by
    # round-tripping through latin-1, which models the bug pattern observed
    # when whisper.cpp output is mis-decoded.
    original = "午後一番のおすすめ商品"
    mojibake = original.encode("utf-8").decode("latin-1")

    assert SubtitlePipeline._repair_mojibake_text(mojibake) == original


def test_repair_mojibake_segments_handles_single_short_clip_segment():
    original = "こんにちは。これは字幕テスト用の短い動画です。"
    mojibake = original.encode("utf-8").decode("latin-1")
    segments = [{"start": 0.0, "end": 4.0, "text": mojibake}]

    repaired = SubtitlePipeline._repair_mojibake_segments(segments)

    assert repaired[0]["text"] == original


@pytest.mark.parametrize("error_type", [requests.Timeout, requests.ConnectionError])
def test_translate_with_recovery_retries_same_batch_on_network_error(mocker, error_type):
    pipeline = _pipeline(TRANSLATION_ERROR_BUDGET=1)
    expected = [{"target": "你好"}, {"target": "再见"}]
    translate = mocker.patch.object(
        pipeline, "_translate_chunk",
        side_effect=[error_type("Can't assign requested address"), error_type("offline"), expected],
    )
    sleep = mocker.patch("app.models.subtitle_pipeline.time.sleep")
    warnings = []

    result = pipeline._translate_with_recovery(
        ["こんにちは", "さようなら"], source_language="ja", error_cb=warnings.append,
    )

    assert result == expected
    assert translate.call_count == 3
    assert all(call.args[0] == ["こんにちは", "さようなら"] for call in translate.call_args_list)
    assert sleep.call_args_list == [mocker.call(2), mocker.call(4)]
    assert pipeline._translation_error_count == 0
    assert "Can't assign requested address" in warnings[0]
    assert "retry 2/3" in warnings[1]


@pytest.mark.parametrize("single_line_fallback", [False, True])
def test_network_failure_aborts_without_splitting_or_retaining_source(mocker, single_line_fallback):
    pipeline = _pipeline()
    error = requests.ConnectionError("[Errno 49] Can't assign requested address")
    chunk = mocker.patch.object(pipeline, "_translate_chunk", side_effect=error)
    single = mocker.patch.object(pipeline, "_translate_single", side_effect=error)
    sleep = mocker.patch("app.models.subtitle_pipeline.time.sleep")
    translate = pipeline._fallback_translations if single_line_fallback else pipeline._translate_with_recovery

    with pytest.raises(FatalTranslationError, match="network request failed after 4 attempts") as caught:
        translate(["a", "b", "c", "d"], source_language="ja")

    assert "Can't assign requested address" in str(caught.value)
    assert "credentials/quota" not in str(caught.value)
    assert caught.value.__cause__ is error
    assert sleep.call_args_list == [mocker.call(2), mocker.call(4), mocker.call(8)]
    assert chunk.call_count == (0 if single_line_fallback else 4)
    assert single.call_count == (4 if single_line_fallback else 0)
    assert pipeline._translation_error_count == 0


def test_single_line_fallback_recovers_from_network_error(mocker):
    pipeline = _pipeline()
    translate = mocker.patch.object(
        pipeline, "_translate_single",
        side_effect=[requests.Timeout("read timed out"), {"target": "你好"}],
    )
    mocker.patch("app.models.subtitle_pipeline.time.sleep")

    assert pipeline._fallback_translations(["こんにちは"], source_language="ja") == [{"target": "你好"}]
    assert translate.call_count == 2


@pytest.mark.parametrize("cancel_before_request", [False, True])
def test_network_retry_honors_cancellation(mocker, cancel_before_request):
    pipeline = _pipeline()
    event = mocker.Mock()
    event.is_set.return_value = cancel_before_request
    event.wait.return_value = True
    pipeline._active_cancel_event = event
    translate = mocker.patch.object(
        pipeline, "_translate_single", side_effect=requests.ConnectionError("offline"),
    )

    with pytest.raises(FatalTranslationError, match="cancelled by user"):
        pipeline._fallback_translations(["a", "b"], source_language="ja")

    assert translate.call_count == (0 if cancel_before_request else 1)
    if cancel_before_request:
        event.wait.assert_not_called()
    else:
        event.wait.assert_called_once_with(2)


def test_auth_failure_is_not_retried_as_a_network_error(mocker):
    pipeline = _pipeline()
    response = requests.Response()
    response.status_code = 401
    response._content = b"Invalid API key"
    translate = mocker.patch.object(
        pipeline, "_translate_chunk", side_effect=requests.HTTPError(response=response),
    )
    sleep = mocker.patch("app.models.subtitle_pipeline.time.sleep")

    with pytest.raises(FatalTranslationError, match="unrecoverable HTTP 401: Invalid API key"):
        pipeline._translate_with_recovery(["a", "b"], source_language="ja")

    assert translate.call_count == 1
    sleep.assert_not_called()


def test_translate_with_recovery_still_splits_batch_on_item_count_mismatch(mocker):
    pipeline = _pipeline()

    def translate_chunk(texts, source_language, target_language=None, stream_cb=None, context=None):
        if len(texts) > 1:
            return []
        return [{"target": f"zh:{texts[0]}"}]

    mocked = mocker.patch.object(pipeline, "_translate_chunk", side_effect=translate_chunk)

    translations = pipeline._translate_with_recovery(
        ["a", "b", "c", "d"], source_language="ja"
    )

    assert translations == [
        {"target": "zh:a"},
        {"target": "zh:b"},
        {"target": "zh:c"},
        {"target": "zh:d"},
    ]
    assert mocked.call_count == 7


def test_translate_chunk_accepts_zh_key(mocker):
    pipeline = _pipeline()

    def fake_chat(messages, stream_cb=None, json_mode=False, max_tokens=None):
        return json.dumps({"items": [{"zh": "你好"}, {"target": "再见"}]})

    mocker.patch.object(pipeline, "_chat_completion", side_effect=fake_chat)

    out = pipeline._translate_chunk(["こんにちは", "さようなら"], source_language="ja")
    assert out == [{"target": "你好"}, {"target": "再见"}]


def test_collapse_degenerate_repeats_tames_whisper_loop():
    # Real failure: a 30s whisper segment came back as 洋館屋 + 97 more 屋, which
    # made the translation model echo the loop until it hit max_tokens.
    segments = [
        {"start": 0.0, "end": 30.0, "text": "あの、洋館屋、洋館屋" + "屋" * 95},
        {"start": 30.0, "end": 31.0, "text": "そっか" + "っ" * 88},
    ]

    out = _collapse_degenerate_repeats(segments)

    assert out[0]["text"] == "あの、洋館屋、洋館屋屋"
    assert out[1]["text"] == "そっか" + "っっ"


def test_collapse_degenerate_repeats_leaves_real_dialogue_alone():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "まあまあ、いいじゃない!!!"},
        {"start": 1.0, "end": 2.0, "text": "そうそう"},
    ]

    out = _collapse_degenerate_repeats(segments)

    assert [seg["text"] for seg in out] == [
        "まあまあ、いいじゃない!!!",
        "そうそう",
    ]


def test_translation_token_budget_is_bounded():
    # Short lines get a small cap; nothing ever gets the provider's 8192 default.
    assert _translation_token_budget(["こんにちは"]) < 512
    assert _translation_token_budget(["あ" * 100000]) == 8192


def test_translate_chunk_caps_output_tokens(mocker):
    pipeline = _pipeline()
    spy = mocker.patch.object(
        pipeline,
        "_chat_completion",
        return_value=json.dumps({"items": [{"target": "你好"}]}),
    )

    pipeline._translate_chunk(["こんにちは"], source_language="ja")

    assert spy.call_args.kwargs["max_tokens"] == _translation_token_budget(["こんにちは"])


@pytest.mark.parametrize("stream", [False, True])
def test_truncated_openrouter_response_retries_same_batch_with_more_tokens(mocker, stream):
    pipeline = _pipeline(
        TRANSLATION_BACKEND="openrouter", TRANSLATION_MODEL="z-ai/glm-5.3-flash",
        OPENROUTER_API_KEY="test-key",
    )
    texts = ["こんにちは", "さようなら"]
    expected = [{"target": "你好"}, {"target": "再见"}]

    def response(content, reason):
        reply = mocker.MagicMock()
        reply.__enter__.return_value = reply
        reply.json.return_value = {"choices": [
            {"message": {"content": content}, "finish_reason": reason},
        ]}
        reply.iter_lines.return_value = [
            "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}),
            "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": reason}]}),
            'data: {"choices": [], "usage": {"completion_tokens": 10}}',
            "data: [DONE]",
        ]
        return reply

    post = mocker.patch.object(pipeline, "_translation_post", side_effect=[
        response('{"items": [', "length"),
        response(json.dumps({"items": expected}), "stop"),
    ])
    result = pipeline._translate_with_recovery(
        texts, source_language="ja", stream_cb=(lambda _: None) if stream else None,
    )

    assert result == expected
    first, retry = [call.kwargs["json"] for call in post.call_args_list]
    assert first["reasoning"] == {"effort": "low"}
    assert first["max_tokens"] == _translation_token_budget(texts)
    assert retry == {**first, "max_tokens": 2048}
    assert pipeline._translation_error_count == 0


def test_repeated_token_truncation_stops_without_splitting_at_ceiling(mocker):
    pipeline = _pipeline(TRANSLATION_BACKEND="openrouter", OPENROUTER_API_KEY="test-key")
    request = mocker.patch.object(
        pipeline, "_request_openai_compatible_translation", return_value=("", "length"),
    )
    with pytest.raises(FatalTranslationError, match="token limit \\(16384\\)"):
        pipeline._translate_with_recovery(["こんにちは", "さようなら"], source_language="ja")

    payloads = [call.args[2] for call in request.call_args_list]
    assert all("reasoning" not in payload for payload in payloads)
    assert [payload["max_tokens"] for payload in payloads][1:] == [2048, 4096, 8192, 16384]
    assert all(payload["messages"] == payloads[0]["messages"] for payload in payloads)


def test_fallback_keeps_source_text_when_a_single_line_wont_parse(mocker):
    """One pathological line must not throw away the rest of the run."""
    pipeline = _pipeline()

    def translate_single(text, source_language, target_language=None, stream_cb=None, context=None):
        if text == "bad":
            raise ValueError("Model did not return valid JSON")
        return {"target": f"zh:{text}"}

    mocker.patch.object(pipeline, "_translate_single", side_effect=translate_single)

    out = pipeline._fallback_translations(["a", "bad", "b"], source_language="ja")

    assert out == [{"target": "zh:a"}, {"target": ""}, {"target": "zh:b"}]
    assert pipeline._translation_error_count == 1


def test_fallback_still_aborts_once_the_error_budget_is_spent(mocker):
    pipeline = _pipeline(TRANSLATION_ERROR_BUDGET=2)
    mocker.patch.object(
        pipeline,
        "_translate_single",
        side_effect=ValueError("Model did not return valid JSON"),
    )

    with pytest.raises(FatalTranslationError, match="Last error: ValueError: Model did not return valid JSON"):
        pipeline._fallback_translations(["a", "b", "c"], source_language="ja")


def test_unsupported_translation_backend_raises():
    with pytest.raises(RuntimeError, match="Unsupported TRANSLATION_BACKEND"):
        _pipeline(TRANSLATION_BACKEND="nope")


def test_lmstudio_backend_routes_to_openai_compatible(mocker):
    pipeline = _pipeline(
        TRANSLATION_BACKEND="lmstudio",
        TRANSLATION_MODEL="qwen2.5-14b-instruct",
        LMSTUDIO_BASE_URL="http://192.168.0.209:1234/v1",
    )
    spy = mocker.patch.object(
        pipeline, "_chat_completion_openai_compatible", return_value="你好"
    )

    out = pipeline._chat_completion([{"role": "user", "content": "こんにちは"}])

    assert out == "你好"
    _, kwargs = spy.call_args
    assert kwargs["base_url"] == "http://192.168.0.209:1234/v1"
    # LM Studio ignores the bearer token but the OpenAI client needs a non-empty one.
    assert kwargs["api_key"]


def test_translate_segments_emits_source_plus_target(mocker):
    pipeline = _pipeline(TRANSLATION_CHUNK_SIZE=10)
    mocker.patch.object(
        pipeline,
        "_translate_chunk",
        return_value=[{"target": "你好"}, {"target": "谢谢"}],
    )

    segments = [
        {"start": 0.0, "end": 1.0, "text": "こんにちは"},
        {"start": 1.0, "end": 2.0, "text": "ありがとう"},
    ]
    out = pipeline._translate_segments(segments, source_language="ja")

    assert [seg["text"] for seg in out] == [
        "こんにちは\n你好",
        "ありがとう\n谢谢",
    ]


def test_process_skip_transcription_uses_existing_orig_srt(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")

    orig_srt = media_path.with_suffix(".orig.srt")
    orig_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n안녕\n\n",
        encoding="utf-8",
    )

    pipeline = _pipeline(TRANSLATION_CHUNK_SIZE=10)
    transcribe_mock = mocker.patch.object(pipeline, "_transcribe")
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[
            {
                "start": 0.0,
                "end": 1.0,
                "source_text": "안녕\n먼저 갈게요",
                "target_text": "你好\n我先走了",
                "text": "안녕\n먼저 갈게요\n你好\n我先走了",
            }
        ],
    )

    result = pipeline.process(
        media_path, skip_transcription=True, source_language_hint="ko"
    )

    transcribe_mock.assert_not_called()
    assert result["segment_count"] == 1
    assert result["source_language"] == "ko"
    assert result["target_language"] == "zh"
    bilingual = Path(result["bilingual_srt"])
    assert bilingual.exists()
    assert bilingual.name.endswith(".bilingual.srt")
    styled = Path(result["bilingual_ass"])
    assert styled.exists()
    assert styled.name.endswith(".zh.srt")
    # The playback subtitle holds only the translation by default.
    assert styled.read_text(encoding="utf-8") == (
        "0000001\n00:00:00,000 --> 00:00:01,000\n你好\n我先走了\n\n")


def test_regenerating_removes_our_older_translation_ass(tmp_path, mocker):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"fake")
    media_path.with_suffix(".orig.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nはい\n\n", encoding="utf-8")
    old = media_path.with_suffix(".zh.ass")
    old.write_text("[Script Info]\n; Media Subtitler translation v1\n", encoding="utf-8-sig")
    pipeline = SubtitlePipeline({"TRANSLATION_BACKEND": "ollama", "TARGET_LANGUAGE": "zh"})
    mocker.patch.object(pipeline, "_translate_with_recovery", return_value=[{"target": "是的"}])

    pipeline.process(media_path, skip_transcription=True, source_language_hint="ja")

    assert not old.exists()
    assert media_path.with_suffix(".zh.srt").exists()


@pytest.mark.parametrize("include_source", [False, True])
def test_playback_name_follows_layout_and_keeps_foreign_subtitles(
    tmp_path, mocker, include_source
):
    media_path = tmp_path / "clip.mp4"
    media_path.write_bytes(b"fake")
    media_path.with_suffix(".orig.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nはい\n\n", encoding="utf-8")
    foreign = media_path.with_suffix(".zh.srt")
    foreign.write_text("1\n00:00:00,000 --> 00:00:01,000\nfansub\n", encoding="utf-8")
    foreign_ass = media_path.with_suffix(".zh.ass")
    foreign_ass.write_text("[Script Info]\n; fansub\n", encoding="utf-8")
    media_path.with_suffix(".bilingual.ass").write_text("old", encoding="utf-8")
    pipeline = SubtitlePipeline({
        "TRANSLATION_BACKEND": "ollama", "TARGET_LANGUAGE": "zh",
        "ASS_INCLUDE_SOURCE": include_source,
    })
    mocker.patch.object(pipeline, "_translate_with_recovery", return_value=[{"target": "是的"}])

    for _ in range(2):  # regenerating replaces our own file, without new backups
        result = pipeline.process(media_path, skip_transcription=True, source_language_hint="ja")

    names = {p.name for p in tmp_path.iterdir()} - {
        "clip.mp4", "clip.orig.srt", "clip.bilingual.srt"}
    if include_source:
        assert names == {"clip.bilingual.ass", "clip.zh.ass", "clip.zh.srt"}
        assert "fansub" in foreign.read_text(encoding="utf-8")
    else:
        assert names == {"clip.zh.srt", "clip.zh.backup1.srt", "clip.zh.ass"}
        assert "fansub" in (tmp_path / "clip.zh.backup1.srt").read_text(encoding="utf-8")
    assert "fansub" in foreign_ass.read_text(encoding="utf-8")
    assert "是的" in Path(result["bilingual_ass"]).read_text(encoding="utf-8-sig")


def test_process_skip_transcription_requires_existing_orig_srt(tmp_path):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline()

    with pytest.raises(RuntimeError, match="original SRT not found"):
        pipeline.process(media_path, skip_transcription=True)


@pytest.mark.parametrize("network_fails", [False, True])
def test_process_reuses_translation_session_and_always_closes_it(tmp_path, mocker, network_fails):
    media = tmp_path / "sample.ts"
    media.write_bytes(b"fake")
    media.with_suffix(".orig.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nありがとう\n\n", encoding="utf-8",
    )
    pipeline = _pipeline(
        TRANSLATION_BACKEND="deepseek", DEEPSEEK_API_KEY="test-key", TRANSLATION_CHUNK_SIZE=1,
    )
    session = requests.Session()
    session_factory = mocker.patch("requests.Session", return_value=session)
    close = mocker.spy(session, "close")
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps({
        "choices": [{"message": {"content": '{"items":[{"target":"你好"}]}'}}],
    }).encode()
    post = mocker.patch.object(session, "post", return_value=response)
    fresh_post = mocker.patch("requests.post", side_effect=AssertionError("unexpected fresh session"))
    mocker.patch("app.models.subtitle_pipeline.time.sleep")
    mocker.patch("app.models.subtitle_pipeline.detect_video_play_res", return_value=(1920, 1080))
    if network_fails:
        post.side_effect = requests.ConnectionError("offline")
        with pytest.raises(FatalTranslationError, match="network request failed"):
            pipeline.process(media, skip_transcription=True)
        assert post.call_count == 4
    else:
        result = pipeline.process(media, skip_transcription=True)
        assert result["stage"] == "completed"
        assert post.call_count == 3  # glossary + one request per caption
    fresh_post.assert_not_called()
    session_factory.assert_called_once_with()
    close.assert_called_once_with()
    assert pipeline._translation_session is None
    assert pipeline._active_cancel_event is None


@pytest.mark.parametrize("hd_pid", ["0x130", "0x240"])
def test_broadcast_subtitles_follow_hd_program_before_language(hd_pid, mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffprobe")
    run = mocker.patch("subprocess.run", return_value=mocker.Mock(
        returncode=0, stdout=json.dumps({
            "streams": [
                {"index": 0, "codec_type": "video", "width": 320, "height": 180},
                {"index": 2, "codec_name": "arib_caption", "id": "0x887",
                 "tags": {"language": "ja"}},
                {"index": 8, "codec_type": "video", "width": 1440, "height": 1080},
                {"index": 9, "codec_name": "arib_caption", "id": hd_pid},
            ],
            "programs": [
                {"program_id": 1, "streams": [{"index": 0}, {"index": 2}]},
                {"program_id": 2, "streams": [{"index": 8}, {"index": 9}]},
            ],
        }),
    ))
    selected = pipeline._find_embedded_subtitle_stream("broadcast.ts", language_hint="ja")
    assert selected["index"] == 9
    assert selected["stream_id"] == hd_pid
    assert "1440x1080" in selected["label"]
    assert run.call_args.kwargs["timeout"] == 60


def test_subtitle_probe_retries_same_command_after_timeout(mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffprobe")
    response = mocker.Mock(returncode=0, stdout=json.dumps({"streams": [
        {"index": 3, "codec_name": "arib_caption", "id": "0x1303"},
    ]}))
    run = mocker.patch("subprocess.run", side_effect=[
        subprocess.TimeoutExpired("ffprobe", 60), response,
    ])
    progress = mocker.Mock()

    result = pipeline._find_embedded_subtitle_stream("broadcast.ts", progress_cb=progress)

    assert result["stream_id"] == "0x1303"
    first, retry = run.call_args_list
    assert first.args == retry.args
    assert [first.kwargs["timeout"], retry.kwargs["timeout"]] == [60, 180]
    progress.assert_called_once_with(5, "Subtitle stream probe timed out; retrying with a 180s limit")


def test_subtitle_probe_reports_error_if_retry_times_out(mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffprobe")
    run = mocker.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ffprobe", 180))

    with pytest.raises(RuntimeError, match="probing timed out after retry"):
        pipeline._find_embedded_subtitle_stream("broadcast.ts")

    assert run.call_count == 2


def test_main_program_without_captions_does_not_borrow_mobile_captions(mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffprobe")
    mocker.patch("subprocess.run", return_value=mocker.Mock(
        returncode=0, stdout=json.dumps({
            "streams": [
                {"index": 0, "codec_type": "video", "width": 320, "height": 180},
                {"index": 2, "codec_name": "arib_caption"},
                {"index": 8, "codec_type": "video", "width": 1920, "height": 1080},
            ],
            "programs": [
                {"streams": [{"index": 0}, {"index": 2}]},
                {"streams": [{"index": 8}]},
            ],
        }),
    ))
    assert pipeline._find_embedded_subtitle_stream("broadcast.ts") is None


def test_non_broadcast_language_selection_still_works(mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffprobe")
    mocker.patch("subprocess.run", return_value=mocker.Mock(
        returncode=0, stdout=json.dumps({"streams": [
            {"index": 0, "codec_type": "video", "width": 1920, "height": 1080},
            {"index": 2, "codec_name": "subrip", "tags": {"language": "en"}},
            {"index": 3, "codec_name": "subrip", "tags": {"language": "ja"}},
        ]}),
    ))
    assert pipeline._find_embedded_subtitle_stream("movie.mkv", "ja")["index"] == 3


def test_arib_extraction_maps_stable_pid_even_if_probe_indices_change(tmp_path, mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_ffmpeg_has_decoder", return_value=True)
    commands = []

    def extract(cmd, **kwargs):
        commands.append(cmd)
        Path(cmd[-1]).write_text(
            (Path(__file__).parent / "fixtures/arib-positioned.ass").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return 0, ""

    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=extract)
    mocker.patch.object(pipeline, "_probe_media_duration", return_value=1.0)
    segments, _ = pipeline._extract_arib_layout(
        tmp_path / "broadcast.ts", {"index": 2, "stream_id": "0x240"},
        tmp_path / "broadcast.orig.srt",
    )
    assert segments
    cmd = commands[0]
    assert cmd[cmd.index("-map") + 1] == "0:i:0x240"


def test_arib_extraction_compensates_for_late_first_caption_packet(tmp_path, mocker):
    pipeline = _pipeline()
    media = tmp_path / "broadcast.ts"
    media.write_bytes(b"fake")
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_ffmpeg_has_decoder", return_value=True)
    probe = mocker.patch("subprocess.run", return_value=mocker.Mock(
        returncode=0,
        stdout=json.dumps({
            "format": {"start_time": "62662.866833"},
            "packets": [{"pts_time": "62829.815133"}],
        }),
    ))
    commands = []

    def extract(cmd, **kwargs):
        commands.append(cmd)
        Path(cmd[-1]).write_text(
            (Path(__file__).parent / "fixtures/arib-positioned.ass").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return 0, ""

    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=extract)
    mocker.patch.object(pipeline, "_probe_media_duration", return_value=1.0)
    pipeline._extract_arib_layout(
        media, {"index": 6, "stream_id": "0x1201"}, tmp_path / "broadcast.orig.srt",
    )
    cmd = commands[0]
    assert cmd[cmd.index("-output_ts_offset") + 1] == "166.948300"
    assert probe.call_args.args[0][probe.call_args.args[0].index("-read_intervals") + 1] == "%+#1"


def test_sparse_arib_extraction_is_rejected_as_incomplete(tmp_path, mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_ffmpeg_has_decoder", return_value=True)

    def extract(cmd, **kwargs):  # noqa: ARG001
        text = (Path(__file__).parent / "fixtures/arib-positioned.ass").read_text(encoding="utf-8")
        Path(cmd[-1]).write_text(
            text.replace("0:00:00.00,0:00:01.00", "0:44:35.00,0:45:35.00"),
            encoding="utf-8",
        )
        return 0, ""

    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=extract)
    mocker.patch.object(pipeline, "_probe_media_duration", return_value=6907.054711)
    with pytest.raises(EmptyEmbeddedSubtitleError, match="incomplete ARIB captions"):
        pipeline._extract_arib_layout(
            tmp_path / "broadcast.ts", {"index": 2, "stream_id": "0x240"},
            tmp_path / "broadcast.orig.srt",
        )
    assert not (tmp_path / "broadcast.orig.srt").exists()
    assert not (tmp_path / "broadcast.orig.ass").exists()


# Real libaribcaption output for a broadcast whose caption PID only ever
# sends clear-screen commands: well-formed ASS, but every dialogue is empty.
EMPTY_ARIB_ASS = """[Script Info]
ScriptType: v4.00+
PlayResX: 960
PlayResY: 540
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,sans-serif,36,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,4,0,4,2,10,10,10,0

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,
Dialogue: 0,0:00:01.00,0:00:05.00,Default,,0,0,0,,
"""


def test_empty_arib_extraction_raises_empty_embedded_subtitle_error(tmp_path, mocker):
    pipeline = _pipeline()
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_ffmpeg_has_decoder", return_value=True)

    def extract(cmd, **kwargs):  # noqa: ARG001
        Path(cmd[-1]).write_text(EMPTY_ARIB_ASS, encoding="utf-8")
        return 0, ""

    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=extract)
    with pytest.raises(EmptyEmbeddedSubtitleError, match="No positioned ARIB"):
        pipeline._extract_arib_layout(
            tmp_path / "broadcast.ts", {"index": 2, "stream_id": "0x240"},
            tmp_path / "broadcast.orig.srt",
        )


def test_empty_arib_track_falls_back_to_transcription(tmp_path, mocker):
    media = tmp_path / "empty.ts"
    media.write_bytes(b"fake")
    pipeline = _pipeline()
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value={
        "index": 9, "codec": "arib_caption", "stream_id": "0x130",
        "label": "ARIB / PID 0x130 / main video 1440x1080",
    })
    mocker.patch.object(
        pipeline, "_extract_embedded_subtitle",
        side_effect=EmptyEmbeddedSubtitleError("No positioned ARIB subtitle rows found"),
    )
    transcribe = mocker.patch.object(pipeline, "_transcribe", return_value=(
        [{"start": 0.0, "end": 1.0, "text": "こんにちは"}], "ja",
    ))
    mocker.patch.object(pipeline, "_translate_segments", return_value=[
        {"start": 0.0, "end": 1.0, "text": "こんにちは\n你好"},
    ])
    messages = []

    result = pipeline.process(
        media, progress_cb=lambda _p, message: messages.append(message),
    )

    transcribe.assert_called_once()
    assert result["stage"] == "completed"
    assert result["source_language"] == "ja"
    assert result["transcript_source"] == "whisper"
    assert any("empty or incomplete" in message for message in messages)


def test_generic_arib_extraction_error_keeps_reason_instead_of_starting_whisper(tmp_path, mocker):
    media = tmp_path / "empty.ts"
    media.write_bytes(b"fake")
    pipeline = _pipeline()
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value={
        "index": 9, "codec": "arib_caption", "stream_id": "0x130",
        "label": "ARIB / PID 0x130 / main video 1440x1080",
    })
    mocker.patch.object(pipeline, "_extract_embedded_subtitle", side_effect=ValueError(
        "ARIB layout requires static, top-left positioned single-line ASS events",
    ))
    transcribe = mocker.patch.object(pipeline, "_transcribe")
    with pytest.raises(RuntimeError, match="PID 0x130.*static, top-left positioned"):
        pipeline.process(media)
    transcribe.assert_not_called()


def test_process_uses_embedded_subtitles_before_whisper(tmp_path, mocker):
    media_path = tmp_path / "sample01.mkv"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline(TRANSLATION_CHUNK_SIZE=10)

    def fake_which(command):
        return f"/usr/bin/{command}" if command in {"ffprobe", "ffmpeg"} else None

    def fake_run(cmd, **kwargs):  # noqa: ARG001
        if cmd[0].endswith("ffprobe"):
            return mocker.Mock(
                returncode=0,
                stdout=json.dumps(
                    {
                        "streams": [
                            {
                                "index": 2,
                                "codec_name": "subrip",
                                "tags": {"language": "ko", "title": "Korean"},
                            }
                        ]
                    }
                ),
                stderr="",
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    seen = {}
    def fake_ffmpeg(cmd, **kwargs):  # noqa: ARG001
        seen["cmd"] = cmd
        Path(cmd[-1]).write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n안녕\n\n",
            encoding="utf-8",
        )
        return 0, ""

    mocker.patch("shutil.which", side_effect=fake_which)
    mocker.patch("subprocess.run", side_effect=fake_run)
    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=fake_ffmpeg)
    transcribe_mock = mocker.patch.object(pipeline, "_transcribe")
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[{"start": 0.0, "end": 1.0, "text": "안녕\n你好"}],
    )

    result = pipeline.process(media_path)

    transcribe_mock.assert_not_called()
    assert result["source_language"] == "ko"
    assert result["transcript_source"] == "embedded"
    assert result["segment_count"] == 1
    assert Path(result["original_srt"]).read_text(encoding="utf-8").count("안녕") == 1
    ffmpeg_cmd = seen["cmd"]
    map_arg = ffmpeg_cmd.index("-map")
    assert ffmpeg_cmd[map_arg:map_arg + 2] == ["-map", "0:2"]
    # -fix_sub_duration drops the final cue of text subtitle tracks.
    assert "-fix_sub_duration" not in ffmpeg_cmd


def test_process_stops_when_embedded_subtitle_extract_fails(tmp_path, mocker):
    media_path = tmp_path / "sample01.mkv"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline(TRANSLATION_CHUNK_SIZE=10)

    def fake_which(command):
        return f"/usr/bin/{command}" if command in {"ffprobe", "ffmpeg"} else None

    def fake_run(cmd, **kwargs):  # noqa: ARG001
        if cmd[0].endswith("ffprobe"):
            return mocker.Mock(
                returncode=0,
                stdout=json.dumps(
                    {"streams": [{"index": 3, "codec_name": "ass", "tags": {"language": "ja"}}]}
                ),
                stderr="",
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    mocker.patch("shutil.which", side_effect=fake_which)
    mocker.patch("subprocess.run", side_effect=fake_run)
    mocker.patch.object(pipeline, "_run_ffmpeg_command", return_value=(1, "cannot convert"))
    transcribe_mock = mocker.patch.object(pipeline, "_transcribe")
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[{"start": 0.0, "end": 1.0, "text": "こんにちは\n你好"}],
    )

    with pytest.raises(RuntimeError, match="ffmpeg subtitle extraction failed"):
        pipeline.process(media_path)

    transcribe_mock.assert_not_called()


def test_arib_caption_requires_ffmpeg_decoder(tmp_path, mocker):
    media_path = tmp_path / "sample01.ts"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline()

    def fake_which(command):
        return f"/usr/bin/{command}" if command in {"ffprobe", "ffmpeg"} else None

    mocker.patch("shutil.which", side_effect=fake_which)

    def fake_run(cmd, **kwargs):  # noqa: ARG001
        if "-decoders" in cmd:
            return mocker.Mock(returncode=0, stdout=" S..... subrip SubRip subtitle\n", stderr="")
        return mocker.Mock(
            returncode=0,
            stdout=json.dumps({"streams": [{"index": 3, "codec_name": "arib_caption"}]}),
            stderr="",
        )

    mocker.patch("subprocess.run", side_effect=fake_run)
    transcribe_mock = mocker.patch.object(pipeline, "_transcribe")

    with pytest.raises(RuntimeError, match="cannot decode arib_caption"):
        pipeline.process(media_path)

    transcribe_mock.assert_not_called()


def test_arib_caption_accepts_libaribcaption_decoder(tmp_path, mocker):
    media_path = tmp_path / "sample01.ts"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline()

    def fake_which(command):
        return f"/usr/bin/{command}" if command in {"ffprobe", "ffmpeg"} else None

    mocker.patch("shutil.which", side_effect=fake_which)

    def fake_run(cmd, **kwargs):  # noqa: ARG001
        if "-decoders" in cmd:
            return mocker.Mock(
                returncode=0,
                stdout=" S..... libaribcaption ARIB STD-B24 caption decoder\n",
                stderr="",
            )
        if cmd[0].endswith("ffprobe"):
            return mocker.Mock(
                returncode=0,
                stdout=json.dumps({"streams": [{"index": 3, "codec_name": "arib_caption"}]}),
                stderr="",
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    mocker.patch("subprocess.run", side_effect=fake_run)
    def fake_ffmpeg(cmd, **kwargs):  # noqa: ARG001
        Path(cmd[-1]).write_text(
            (Path(__file__).parent / "fixtures/arib-positioned.ass").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return 0, ""

    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=fake_ffmpeg)
    transcribe_mock = mocker.patch.object(pipeline, "_transcribe")
    mocker.patch.object(
        pipeline,
        "_translate_with_recovery",
        return_value=[{"target": "你好"}],
    )

    result = pipeline.process(media_path)

    transcribe_mock.assert_not_called()
    assert result["source_language"] == "ja"
    assert result["segment_count"] == 1


    assert Path(result["original_ass"]).exists()
    assert result["bilingual_ass"].endswith(".zh.srt")
    assert "你好" in Path(result["bilingual_ass"]).read_text(encoding="utf-8")
    assert result["translation_ass"] is None


def test_process_stop_after_transcription_skips_translation(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline()
    mocker.patch.object(
        pipeline,
        "_transcribe",
        return_value=(
            [{"start": 0.0, "end": 1.0, "text": "안녕"}],
            "ko",
        ),
    )
    translate_mock = mocker.patch.object(pipeline, "_translate_segments")

    result = pipeline.process(media_path, stop_after_transcription=True)

    translate_mock.assert_not_called()
    assert result["stage"] == "transcribed"
    assert result["bilingual_srt"] is None
    assert result["bilingual_ass"] is None
    assert result["segment_count"] == 1
    assert Path(result["original_srt"]).exists()


def test_remote_faster_whisper_backend_posts_audio_and_writes_srt(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline(
        WHISPER_BACKEND="remote-faster-whisper",
        REMOTE_WHISPER_BASE_URL="http://gpu.example:5051",
    )
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    def fake_run(cmd, **kwargs):  # noqa: ARG001
        Path(cmd[-1]).write_bytes(b"wav")
        return mocker.Mock(returncode=0, stderr="", stdout="")

    mocker.patch("subprocess.run", side_effect=fake_run)

    class FakeResponse:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {
                "language": "ko",
                "elapsed_seconds": 1.2,
                "segments": [{"start": 0.0, "end": 1.0, "text": "안녕"}],
            }

    post_mock = mocker.patch("requests.post", return_value=FakeResponse())
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[{"start": 0.0, "end": 1.0, "text": "안녕\n你好"}],
    )

    result = pipeline.process(media_path)

    assert result["source_language"] == "ko"
    assert result["whisper_backend"] == "remote-faster-whisper"
    assert Path(result["original_srt"]).read_text(encoding="utf-8").count("안녕") == 1
    assert post_mock.call_args.args[0] == "http://gpu.example:5051/transcribe"


def test_qwen3_asr_backend_writes_aligned_srt(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline(
        ASR_BACKEND="qwen3-asr",
        ASR_MODEL="Qwen/Qwen3-ASR-1.7B",
        QWEN_ASR_CHUNK_SECONDS=90,
    )
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value=None)
    mocker.patch("app.models.subtitle_pipeline.Qwen3ASRModel", autospec=True)
    mocker.patch("app.models.subtitle_pipeline.torch", autospec=True)
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_extract_audio_mono_16k")
    mocker.patch.object(pipeline, "_probe_audio_duration", return_value=90.0)
    wav_path = tmp_path / "chunk.wav"
    wav_path.write_bytes(b"wav")
    mocker.patch.object(pipeline, "_split_audio_chunks", return_value=[wav_path])

    class FakeResult:
        language = "Japanese"
        text = "こんにちは。ありがとう。"
        time_stamps = [
            {"text": "こんにちは。", "start_time": 1.0, "end_time": 2.0},
            {"text": "ありがとう。", "start_time": 3.0, "end_time": 4.0},
        ]

    class FakeModel:
        def transcribe(self, **kwargs):  # noqa: ARG002
            return [FakeResult()]

    from_pretrained = mocker.patch(
        "app.models.subtitle_pipeline.Qwen3ASRModel.from_pretrained",
        return_value=FakeModel(),
    )
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[{"start": 0.0, "end": 90.0, "text": "こんにちは\n你好"}],
    )

    result = pipeline.process(media_path)

    assert result["source_language"] == "Japanese"
    assert result["asr_backend"] == "qwen3-asr"
    assert result["transcript_source"] == "qwen3-asr"
    assert Path(result["original_srt"]).read_text(encoding="utf-8").count("こんにちは") == 1
    from_pretrained.assert_called_once()
    assert from_pretrained.call_args.kwargs["forced_aligner"] == "Qwen/Qwen3-ForcedAligner-0.6B"


def test_qwen3_asr_uses_forced_alignment_for_subtitle_cues():
    class Item:
        def __init__(self, text, start_time, end_time):
            self.text = text
            self.start_time = start_time
            self.end_time = end_time

    class Alignment:
        items = [
            Item("こんにちは", 0.5, 1.4),
            Item("。", 1.4, 1.5),
            Item("ありがとう", 2.0, 3.2),
            Item("。", 3.2, 3.3),
        ]

    segments = SubtitlePipeline._segments_from_qwen_timestamps(Alignment(), offset=90.0)

    assert segments == [
        {"start": 90.5, "end": 91.5, "text": "こんにちは。"},
        {"start": 92.0, "end": 93.3, "text": "ありがとう。"},
    ]


def test_qwen3_asr_auto_language_uses_model_detection():
    assert SubtitlePipeline._qwen_language_name("auto") is None
    assert SubtitlePipeline._qwen_language_name("ja") == "Japanese"


def test_qwen3_asr_aligner_can_be_disabled():
    pipeline = _pipeline(
        ASR_BACKEND="qwen3-asr",
        QWEN_ASR_FORCED_ALIGNER="none",
    )
    assert pipeline.qwen_asr_forced_aligner is None


def test_reazonspeech_result_uses_token_timestamps_without_padding():
    class Subword:
        def __init__(self, token, seconds):
            self.token = token
            self.seconds = seconds

    class Result:
        text = "こんにちは。"
        subwords = [
            Subword("こん", 1.0),
            Subword("にちは", 1.5),
            Subword("。", 2.1),
        ]

    segments = SubtitlePipeline._segments_from_reazon_result(
        Result(), offset=10.0, duration=3.0
    )

    assert segments == [{"start": 10.1, "end": 13.0, "text": "こんにちは。"}]


def test_reazonspeech_vad_chunks_respect_max_duration(mocker):
    fake_librosa = mocker.Mock()
    fake_librosa.effects.split.return_value = [
        [0, 160000],
        [192000, 640000],
        [672000, 800000],
    ]
    mocker.patch.dict("sys.modules", {"librosa": fake_librosa})
    audio = mocker.Mock(samplerate=16000)

    chunks = SubtitlePipeline._reazon_speech_chunks(audio, max_seconds=25)

    assert chunks == [[0, 160000], [192000, 592000], [592000, 800000]]


def test_reazonspeech_backend_replaces_whisper_default_model_name():
    pipeline = _pipeline(ASR_BACKEND="reazonspeech-k2", ASR_MODEL="large-v3")
    assert pipeline.asr_model_name == "reazon-research/reazonspeech-k2-v2"


def test_kotoba_backend_uses_faster_whisper_and_labels_source(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")
    pipeline = _pipeline(ASR_BACKEND="kotoba-whisper", ASR_MODEL="large-v3")
    assert pipeline.asr_model_name == "kotoba-tech/kotoba-whisper-v2.0-faster"
    assert pipeline._resolve_backend() == "kotoba-whisper"
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value=None)
    transcribe = mocker.patch.object(
        pipeline,
        "_transcribe_with_faster_whisper",
        return_value=([{"start": 0.0, "end": 1.0, "text": "こんにちは"}], "ja"),
    )

    result = pipeline.process(media_path, stop_after_transcription=True)

    transcribe.assert_called_once()
    assert result["asr_backend"] == "kotoba-whisper"
    assert result["transcript_source"] == "kotoba-whisper"
    assert "こんにちは" in Path(result["original_srt"]).read_text(encoding="utf-8")


def test_faster_whisper_auto_language_uses_model_detection(mocker):
    pipeline = _pipeline(ASR_BACKEND="kotoba-whisper")
    model = mocker.Mock()
    model.transcribe.return_value = (iter([]), mocker.Mock(language="ja"))
    mocker.patch(
        "app.models.subtitle_pipeline.WhisperModel", return_value=model
    )

    pipeline._transcribe_with_faster_whisper("sample.wav", language_hint="auto")

    assert "language" not in model.transcribe.call_args.kwargs


def test_reazonspeech_backend_writes_srt(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")
    pipeline = _pipeline(
        ASR_BACKEND="reazonspeech-k2",
        ASR_MODEL="reazon-research/reazonspeech-k2-v2",
        ASR_DEVICE="cpu",
    )
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value=None)
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_extract_audio_mono_16k")
    audio = mocker.Mock(waveform=[0.0] * 32000, samplerate=16000)
    mocker.patch(
        "app.models.subtitle_pipeline.reazon_audio_from_path", return_value=audio
    )
    mocker.patch(
        "app.models.subtitle_pipeline.reazon_audio_from_numpy",
        side_effect=lambda waveform, samplerate: mocker.Mock(
            waveform=waveform, samplerate=samplerate
        ),
    )
    mocker.patch.object(pipeline, "_reazon_speech_chunks", return_value=[(0, 32000)])
    load_model = mocker.patch(
        "app.models.subtitle_pipeline.reazon_load_model", return_value=mocker.Mock()
    )

    class Subword:
        def __init__(self, token, seconds):
            self.token = token
            self.seconds = seconds

    result = mocker.Mock(
        text="こんにちは。",
        subwords=[Subword("こんにちは", 1.0), Subword("。", 1.8)],
    )
    mocker.patch(
        "app.models.subtitle_pipeline.reazon_transcribe", return_value=result
    )
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[{"start": 0.1, "end": 2.0, "text": "こんにちは。\n你好"}],
    )

    processed = pipeline.process(media_path)

    assert processed["source_language"] == "ja"
    assert processed["asr_backend"] == "reazonspeech-k2"
    assert processed["transcript_source"] == "reazonspeech-k2"
    assert "こんにちは" in Path(processed["original_srt"]).read_text(encoding="utf-8")
    load_model.assert_called_once_with(device="cpu", precision="fp32", language="ja")


def test_start_translation_resumes_with_overrides(tmp_path, mocker):
    from app.models.subtitle_pipeline import SubtitleJobManager

    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")
    orig_srt = media_path.with_suffix(".orig.srt")
    orig_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n안녕\n\n",
        encoding="utf-8",
    )

    cfg = {
        "MEDIA_DIR": str(tmp_path),
        "TRANSLATION_BACKEND": "ollama",
        "TRANSLATION_MODEL": "qwen2.5:14b",
        "TRANSLATION_CHUNK_SIZE": 4,
        "TARGET_LANGUAGE": "zh",
    }
    manager = SubtitleJobManager(cfg)

    seen = {}

    def fake_process(self, media_path, **kwargs):  # noqa: ARG001
        seen["model"] = self.translation_model
        seen["target"] = kwargs.get("target_language")
        seen["skip"] = kwargs.get("skip_transcription")
        # Ensure orig.srt always exists so a translate phase reading it works.
        Path(orig_srt).touch()
        return {
            "source_language": "ko",
            "target_language": kwargs.get("target_language") or "zh",
            "segment_count": 1,
            "original_srt": str(orig_srt),
            "bilingual_srt": str(media_path).replace(".mp4", ".bilingual.srt"),
            "bilingual_ass": str(media_path).replace(".mp4", ".bilingual.ass"),
            "translation_model": self.translation_model,
            "translation_backend": self.translation_backend,
            "whisper_model": self.whisper_model_name,
            "whisper_backend": self.whisper_backend,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "stage": "completed",
        }

    mocker.patch.object(
        SubtitlePipeline,
        "process",
        autospec=True,
        side_effect=fake_process,
    )

    job_id = manager.start_job(media_path, stop_after_transcription=True)
    # Wait for the queued thread to finish.
    for _ in range(50):
        job = manager.get_job(job_id)
        if job and job.get("status") in ("awaiting_translation", "failed"):
            break
        import time as _t
        _t.sleep(0.02)
    assert manager.get_job(job_id)["status"] == "awaiting_translation"

    manager.start_translation(
        job_id,
        target_language="en",
        translation_model="my/test-model",
    )
    for _ in range(50):
        job = manager.get_job(job_id)
        if job and job.get("status") in ("completed", "failed", "awaiting_translation"):
            if job.get("status") == "completed":
                break
        import time as _t
        _t.sleep(0.02)

    job = manager.get_job(job_id)
    assert job["status"] == "completed", f"error={job.get('error')!r}"
    assert seen["model"] == "my/test-model"
    assert seen["target"] == "en"
    assert seen["skip"] is True


def test_job_manager_update_config_refreshes_cached_pipeline(tmp_path):
    from app.models.subtitle_pipeline import SubtitleJobManager

    cfg = {
        "MEDIA_DIR": str(tmp_path),
        "TRANSLATION_BACKEND": "deepseek",
        "TRANSLATION_MODEL": "deepseek-flash",
        "DEEPSEEK_API_KEY": "",
    }
    manager = SubtitleJobManager(cfg)

    cfg["DEEPSEEK_API_KEY"] = "sk-test"
    manager.update_config(cfg)

    assert manager.pipeline.deepseek_api_key == "sk-test"
    assert manager._build_pipeline({}).deepseek_api_key == "sk-test"


def test_openrouter_asr_backend_posts_audio_and_writes_srt(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")

    pipeline = _pipeline(
        ASR_BACKEND="openrouter",
        ASR_MODEL="qwen/qwen3-asr-flash-2026-02-10",
        OPENROUTER_API_KEY="sk-or-test-key",
        QWEN_ASR_CHUNK_SECONDS=90,
    )
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value=None)
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_extract_audio_mono_16k")
    mocker.patch.object(pipeline, "_probe_audio_duration", return_value=90.0)
    wav_path = tmp_path / "chunk.wav"
    wav_path.write_bytes(b"wav")
    mocker.patch.object(pipeline, "_split_audio_chunks", return_value=[wav_path])

    class FakeResponse:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {
                "text": "こんにちは。ありがとう。",
            }

    post_mock = mocker.patch("requests.post", return_value=FakeResponse())
    mocker.patch.object(
        pipeline,
        "_translate_segments",
        return_value=[{"start": 0.0, "end": 90.0, "text": "こんにちは\n你好"}],
    )

    result = pipeline.process(media_path)

    assert result["source_language"] == "unknown"
    assert result["asr_backend"] == "openrouter"
    assert result["transcript_source"] == "openrouter"
    assert Path(result["original_srt"]).read_text(encoding="utf-8").count("こんにちは") == 1
    post_mock.assert_called_once()
    url_called = post_mock.call_args.args[0]
    assert url_called == "https://openrouter.ai/api/v1/audio/transcriptions"

    # Verify base64 audio and JSON payload structure
    kwargs = post_mock.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer sk-or-test-key"
    payload = kwargs["json"]
    assert payload["model"] == "qwen/qwen3-asr-flash-2026-02-10"
    assert "data" in payload["input_audio"]
    assert payload["input_audio"]["format"] == "wav"


# ---------------------------------------------------------------------------
# Multi-window language vote (whisper.cpp auto-detect is first-30s only)
# ---------------------------------------------------------------------------

from app.models.subtitle_pipeline import (
    _language_vote_offsets,
    _tally_language_votes,
)


def test_language_vote_offsets_spread_over_duration():
    offsets = _language_vote_offsets(7200.0)
    assert len(offsets) == 5
    assert offsets[0] == 0.0
    assert offsets[-1] == 7200.0 * 0.95
    assert offsets == sorted(offsets)
    assert all(later - earlier >= 1.0 for earlier, later in zip(offsets, offsets[1:]))


def test_language_vote_offsets_short_files_get_overlapping_windows():
    # Windows may overlap when the file is short; they stay within bounds.
    offsets = _language_vote_offsets(60.0)
    assert offsets[0] == 0.0
    assert all(0.0 <= off <= 30.0 for off in offsets)


def test_language_vote_offsets_tiny_file_collapses_to_single_window():
    assert _language_vote_offsets(20.0) == [0.0]


def test_language_vote_offsets_zero_duration():
    assert _language_vote_offsets(0.0) == []
    assert _language_vote_offsets(-5.0) == []


def test_tally_language_votes_majority_wins():
    assert _tally_language_votes(["en", "ja", "ja", "ja", "ko"]) == "ja"
    assert _tally_language_votes(["ko", "ko", "ja", None, None]) == "ko"


def test_tally_language_votes_tie_goes_to_earliest_window():
    # Stock whisper trusts the first window; keep that behaviour on ties.
    assert _tally_language_votes(["en", "ja", "en", "ja"]) == "en"
    assert _tally_language_votes(["ko", "ja", "ko", "ja"]) == "ko"


def test_tally_language_votes_no_usable_detection():
    assert _tally_language_votes([None, None, None]) is None
    assert _tally_language_votes([]) is None


class _Completed:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def _whispercpp_pipeline(tmp_path, mocker, votes):
    """Pipeline wired so whisper-cli runs are fully faked.

    ``votes`` lists the per-window detection results ("ja", "en", or None for
    a failed detection); each None beyond the vote list ends detection.
    Returns (pipeline, whisper_cli_mock, media_path).
    """
    mocker.patch(
        "app.models.subtitle_pipeline._find_media_tool",
        side_effect=lambda name: f"/usr/bin/{name}",
    )
    pipeline = _pipeline(WHISPER_BACKEND="whispercpp")
    mocker.patch.object(
        pipeline, "_resolve_whispercpp_model_path", return_value=tmp_path / "model.bin"
    )
    mocker.patch.object(pipeline, "_extract_audio_for_whispercpp",
                        lambda *a, **k: (tmp_path / "input.wav").touch())
    mocker.patch.object(pipeline, "_probe_media_duration", return_value=3600.0)

    vote_iter = iter(votes)

    def fake_run(cmd, **kwargs):
        if "-dl" in cmd:
            # Language-vote detection window: materialise the clip and answer
            # the way `whisper-cli -dl -ojf` does (result JSON on disk).
            clip = Path(cmd[cmd.index("-f") + 1])
            clip.touch()
            vote = next(vote_iter, None)
            if vote is None:
                return _Completed(stdout="", stderr="", returncode=1)
            base = Path(cmd[cmd.index("-of") + 1])
            base.with_suffix(".json").write_text(
                json.dumps({"result": {"language": vote}})
            )
            return _Completed(stderr=f"auto-detected language: {vote} (p = 0.9)")
        # Main transcription run: emit the JSON output whisper-cli would write.
        output_base = Path(cmd[cmd.index("-of") + 1])
        (output_base.with_suffix(".json")).write_text(json.dumps({
            "result": {"language": cmd[cmd.index("-l") + 1]},
            "transcription": [
                {"text": "こんにちは", "offsets": {"from": 0, "to": 1000}},
            ],
        }))
        return _Completed()

    mock_run = mocker.patch("app.models.subtitle_pipeline.subprocess.run",
                            side_effect=fake_run)

    def fake_ffmpeg(cmd, **kwargs):
        # ffmpeg slice: materialise the output clip so the existence check passes.
        Path(cmd[-1]).touch()
        return 0, ""

    mocker.patch.object(pipeline, "_run_ffmpeg_command", side_effect=fake_ffmpeg)
    media_path = tmp_path / "show.ts"
    media_path.touch()
    return pipeline, mock_run, media_path


def test_whispercpp_cancel_stops_and_reaps_child(mocker):
    import subprocess
    import threading

    cancel = threading.Event()
    proc = mocker.patch("app.models.subtitle_pipeline.subprocess.Popen").return_value.__enter__.return_value

    def communicate(timeout=None):
        if timeout is not None:
            cancel.set()
            raise subprocess.TimeoutExpired("whisper-cli", timeout)
        return b"", b""

    proc.communicate.side_effect = communicate
    with pytest.raises(RuntimeError, match="cancelled"):
        _pipeline()._run_whispercpp_command(["whisper-cli"], cancel)
    proc.kill.assert_called_once_with()
    proc.communicate.assert_called_with()


def test_whispercpp_auto_hint_triggers_vote_and_uses_winner(tmp_path, mocker):
    pipeline, mock_run, media_path = _whispercpp_pipeline(
        tmp_path, mocker, votes=["en", "ja", "ja", "ja", "ko"]
    )

    segments, source_language = pipeline._transcribe_with_whispercpp(
        media_path, language_hint="auto"
    )

    main_cmds = [c for c in mock_run.call_args_list if "-dl" not in c.args[0]]
    assert len(main_cmds) == 1
    main_cmd = main_cmds[0].args[0]
    assert main_cmd[main_cmd.index("-l") + 1] == "ja"
    assert source_language == "ja"
    detect_calls = [c for c in mock_run.call_args_list if "-dl" in c.args[0]]
    assert len(detect_calls) == 5


def test_whispercpp_explicit_hint_skips_vote(tmp_path, mocker):
    pipeline, mock_run, media_path = _whispercpp_pipeline(tmp_path, mocker, votes=[])

    _, source_language = pipeline._transcribe_with_whispercpp(
        media_path, language_hint="ko"
    )

    assert all("-dl" not in c.args[0] for c in mock_run.call_args_list)
    main_cmd = mock_run.call_args_list[0].args[0]
    assert main_cmd[main_cmd.index("-l") + 1] == "ko"
    assert source_language == "ko"


def test_whispercpp_vote_failure_falls_back_to_auto(tmp_path, mocker):
    pipeline, mock_run, media_path = _whispercpp_pipeline(
        tmp_path, mocker, votes=[None, None, None, None, None]
    )

    _, source_language = pipeline._transcribe_with_whispercpp(
        media_path, language_hint="auto"
    )

    main_cmd = [c for c in mock_run.call_args_list if "-dl" not in c.args[0]][0].args[0]
    assert main_cmd[main_cmd.index("-l") + 1] == "auto"
    assert source_language == "auto"



def test_openrouter_deepgram_uses_native_segments_and_language(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")
    pipeline = _pipeline(
        ASR_BACKEND="openrouter",
        ASR_MODEL="deepgram/nova-3",
        OPENROUTER_API_KEY="sk-or-test-key",
        QWEN_ASR_CHUNK_SECONDS=90,
    )
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_extract_audio_mono_16k")
    mocker.patch.object(pipeline, "_probe_audio_duration", return_value=90.0)
    wav_path = tmp_path / "chunk.wav"
    wav_path.write_bytes(b"wav")
    mocker.patch.object(pipeline, "_split_audio_chunks", return_value=[wav_path])

    class FakeResponse:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {
                "language": "ja",
                "segments": [
                    {"start": 0.72, "end": 4.48, "text": "こんにちは。"},
                    {"start": 5.0, "end": 8.0, "text": "ありがとう。"},
                ],
            }

    post = mocker.patch("requests.post", return_value=FakeResponse())

    segments, language = pipeline._transcribe_with_openrouter(
        media_path, language_hint="ja"
    )

    assert language == "ja"
    assert segments == [
        {"start": 0.72, "end": 4.48, "text": "こんにちは。"},
        {"start": 5.0, "end": 8.0, "text": "ありがとう。"},
    ]
    payload = post.call_args.kwargs["json"]
    assert payload["language"] == "ja"
    assert payload["response_format"] == "verbose_json"
    assert payload["timestamp_granularities"] == ["segment"]


def test_openrouter_deepgram_auto_uses_multilingual_mode(tmp_path, mocker):
    media_path = tmp_path / "sample01.mp4"
    media_path.write_bytes(b"fake")
    pipeline = _pipeline(
        ASR_BACKEND="openrouter",
        ASR_MODEL="deepgram/nova-3",
        OPENROUTER_API_KEY="sk-or-test-key",
    )
    mocker.patch("shutil.which", return_value="/usr/bin/ffmpeg")
    mocker.patch.object(pipeline, "_extract_audio_mono_16k")
    mocker.patch.object(pipeline, "_probe_audio_duration", return_value=10.0)
    wav_path = tmp_path / "chunk.wav"
    wav_path.write_bytes(b"wav")
    mocker.patch.object(pipeline, "_split_audio_chunks", return_value=[wav_path])
    response = mocker.Mock(status_code=200, text="")
    response.json.return_value = {
        "language": "multi",
        "segments": [{"start": 0.0, "end": 1.0, "text": "こんにちは。"}],
    }
    post = mocker.patch("requests.post", return_value=response)

    _, language = pipeline._transcribe_with_openrouter(
        media_path, language_hint="auto"
    )

    assert language == "multi"
    assert post.call_args.kwargs["json"]["language"] == "multi"


def test_mlx_qwen_session_reuse_and_alignment(tmp_path, mocker):
    import sys
    from types import SimpleNamespace
    from app.models import subtitle_pipeline as module
    module._QWEN_MODELS.clear()
    result = SimpleNamespace(text="こんにちは。", language="Japanese", truncated=False,
                             segments=[{"text": "こんにちは。", "start": 1.25, "end": 2.5}])
    session = mocker.Mock()
    session.transcribe.return_value = result
    factory = mocker.Mock(return_value=session)
    aligner = mocker.Mock()
    mocker.patch.dict(sys.modules, {"mlx_qwen3_asr": SimpleNamespace(Session=factory, ForcedAligner=aligner)})
    for _ in range(2):
        pipeline = _pipeline(ASR_BACKEND="mlx-qwen3-asr", AUDIO_STREAM_INDEX=2)
        extract = mocker.patch.object(pipeline, "_extract_audio_mono_16k")
        segments, language = pipeline._transcribe(tmp_path / "release-tags.mp4", "mlx-qwen3-asr", language_hint="ja")
        assert segments == [{"text": "こんにちは。", "start": 1.25, "end": 2.5}]
        assert language == "Japanese"
        assert extract.call_args.args[2] == 2
    factory.assert_called_once_with(model="Qwen/Qwen3-ASR-1.7B")
    assert session.transcribe.call_args.kwargs["context"] == ""
    assert session.transcribe.call_args.kwargs["language"] == "Japanese"
    assert session.transcribe.call_args.kwargs["return_timestamps"] is True
    assert pipeline.asr_model_name == "Qwen/Qwen3-ASR-1.7B"
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake")
    mocker.patch.object(pipeline, "_find_embedded_subtitle_stream", return_value=None)
    mocker.patch.object(pipeline, "_translate_segments", return_value=[
        {"text": "こんにちは。\n你好。", "start": 1.25, "end": 2.5},
    ])
    completed = pipeline.process(media, source_language_hint="ja")
    assert completed["transcript_source"] == "mlx-qwen3-asr"
    assert completed["asr_model"] == "Qwen/Qwen3-ASR-1.7B"
    assert Path(completed["bilingual_ass"]).is_file()
    assert "你好" in Path(completed["bilingual_srt"]).read_text(encoding="utf-8")
    result.truncated = True
    with pytest.raises(RuntimeError, match="truncated"):
        pipeline._transcribe(tmp_path / "clip.mp4", "mlx-qwen3-asr")
    result.truncated = False
    result.segments = []
    with pytest.raises(RuntimeError, match="no timestamps"):
        pipeline._transcribe(tmp_path / "clip.mp4", "mlx-qwen3-asr")
    module._QWEN_MODELS.clear()


def test_audio_extraction_maps_selected_stream(mocker, tmp_path):
    mocker.patch("app.models.subtitle_pipeline._find_media_tool", return_value="ffmpeg")
    run = mocker.patch("app.models.subtitle_pipeline.subprocess.run")
    run.return_value.returncode = 0
    SubtitlePipeline._extract_audio_mono_16k("video.mkv", tmp_path / "audio.wav", 3)
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-map") + 1] == "0:3"


def test_qwen_missing_alignment_is_not_silently_estimated(mocker, tmp_path):
    from types import SimpleNamespace
    pipeline = _pipeline(ASR_BACKEND="qwen3-asr")
    mocker.patch.object(pipeline, "_extract_audio_mono_16k")
    mocker.patch.object(pipeline, "_qwen_asr_device", return_value="cpu")
    mocker.patch.object(pipeline, "_qwen_asr_dtype", return_value="float32")
    mocker.patch("app.models.subtitle_pipeline._find_media_tool", return_value="ffmpeg")
    # qwen-asr and torch are optional extras; mock both so this runs without them.
    mocker.patch("app.models.subtitle_pipeline.torch", mocker.MagicMock())
    factory = mocker.patch("app.models.subtitle_pipeline.Qwen3ASRModel")
    factory.from_pretrained.return_value.transcribe.return_value = [SimpleNamespace(text="こんにちは", time_stamps=None)]
    with pytest.raises(RuntimeError, match="valid forced-alignment"):
        pipeline._transcribe_with_qwen3_asr(tmp_path / "clip.wav")


POSITIONED_ASS = """[Script Info]
PlayResX: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour
Style: Default,MS UI Gothic,90,&H00FFFFFF
Style: Rubi,MS UI Gothic,50,&H00FFFFFF

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:23:18.70,0:23:21.70,Rubi,,0000,0000,0000,,{\\pos(900,898)}けん\\N
Dialogue: 0,0:23:18.70,0:23:21.70,Default,,0000,0000,0000,,{\\pos(540,1018)}あの山本 健さんです》\\N
Dialogue: 0,0:23:18.70,0:23:21.70,Default,,0000,0000,0000,,{\\pos(540,838)}チームの監督だった\\N
Dialogue: 0,0:23:21.70,0:23:23.70,Default,,0000,0000,0000,,{\\pos(820,1018)}うん, そう\\N
Dialogue: 0,0:23:24.00,0:23:25.00,Rubi,,0000,0000,0000,,ねえ\\N
"""


def test_read_ass_segments_drops_furigana_and_merges_rows(tmp_path):
    path = tmp_path / "source.ass"
    path.write_text(POSITIONED_ASS, encoding="utf-8")

    segments = merge_simultaneous_segments(read_ass_segments(path))

    assert [s["text"] for s in segments] == [
        "チームの監督だった\nあの山本 健さんです》",
        "うん, そう",
        "ねえ",  # small text on its own is dialogue, not a reading aid
    ]
    assert segments[0]["start"] == pytest.approx(1398.7)
    assert segments[0]["end"] == pytest.approx(1401.7)


def test_text_for_translation_drops_broadcast_marks():
    assert _text_for_translation("《ほら\n夢中になってたころ・") == "ほら 夢中になってたころ"
    assert _text_for_translation("ジョン・スミス") == "ジョン・スミス"
    assert _text_for_translation("・") == "・"


@pytest.mark.parametrize("text,expected", [
    # The opening mark was in an earlier caption.
    ("チームの監督だった\n山本さんです》", "チームの監督だった 山本さんです"),
    ("今日は\n店じまいだ", "今日は 店じまいだ"),
    # Possibly two speakers: the break stays.
    ("何だ？\n働かせてください", "何だ？\n働かせてください"),
    ("それで\n(客)800円？", "それで\n(客)800円？"),
    ("《行くよ》\n《待って》", "行くよ\n待って"),
])
def test_text_for_translation_only_joins_wrapped_sentences(text, expected):
    assert _text_for_translation(text) == expected


def _request_payload(content):
    return json.JSONDecoder().raw_decode(content[content.index("{"):])[0]


def test_translation_requests_carry_neighbouring_captions(mocker):
    pipeline = _pipeline(TRANSLATION_CHUNK_SIZE=2)
    requests_sent = []

    def fake_chat(messages, **kwargs):  # noqa: ARG001
        content = messages[1]["content"]
        request = _request_payload(content)
        requests_sent.append(request)
        return json.dumps(
            {"items": [{"id": i["id"], "target": f"zh:{i['source']}"} for i in request["items"]]}
        )

    mocker.patch.object(pipeline, "_chat_completion", side_effect=fake_chat)
    segments = [{"start": n, "end": n + 1, "text": text} for n, text in enumerate("abcd")]

    result = pipeline._translate_segments(segments, "ja")

    assert [s["target_text"] for s in result] == ["zh:a", "zh:b", "zh:c", "zh:d"]
    assert requests_sent[0]["before"] == []
    assert requests_sent[0]["after"] == ["c", "d"]
    assert requests_sent[1]["before"] == [
        {"source": "a", "target": "zh:a"}, {"source": "b", "target": "zh:b"},
    ]
    assert requests_sent[1]["after"] == []


def test_translate_chunk_rejects_misnumbered_items(mocker):
    pipeline = _pipeline()
    mocker.patch.object(
        pipeline, "_chat_completion",
        return_value=json.dumps({"items": [{"id": 1, "target": "x"}, {"id": 3, "target": "y"}]}),
    )
    with pytest.raises(ValueError, match="ids"):
        pipeline._translate_chunk(["a", "b"], source_language="ja")


@pytest.mark.parametrize("glossary_reply", [
    json.dumps({"glossary": [{"source": "監督", "target": "教练", "note": "山本"}, {"source": "x"}]}),
    "not json",
])
def test_cloud_translation_shares_a_glossary_between_batches(mocker, glossary_reply):
    pipeline = _pipeline(
        TRANSLATION_BACKEND="deepseek", DEEPSEEK_API_KEY="test-key", TRANSLATION_CHUNK_SIZE=1,
    )
    seen = []

    def fake_chat(messages, **kwargs):  # noqa: ARG001
        content = messages[1]["content"]
        if "glossaries" in messages[0]["content"]:
            assert content == "監督！\nはい"
            return glossary_reply
        request = _request_payload(content)
        seen.append(request.get("glossary"))
        return json.dumps({"items": [{"id": 1, "target": "ok"}]})

    mocker.patch.object(pipeline, "_chat_completion", side_effect=fake_chat)
    segments = [{"start": 0, "end": 1, "text": "監督！"}, {"start": 1, "end": 2, "text": "はい"}]

    result = pipeline._translate_segments(segments, "ja")

    assert [s["target_text"] for s in result] == ["ok", "ok"]
    expected = (
        [{"source": "監督", "target": "教练", "note": "山本"}]
        if glossary_reply != "not json" else None
    )
    assert seen == [expected, expected]


def test_translate_with_recovery_retries_blank_translations(mocker):
    pipeline = _pipeline()
    calls = []

    def fake_chat(messages, **kwargs):  # noqa: ARG001
        content = messages[1]["content"]
        request = _request_payload(content)
        if "text" in request:
            return json.dumps({"target": f"zh:{request['text']}"})
        calls.append([i["source"] for i in request["items"]])
        if len(calls) == 1:
            return json.dumps({"items": [{"id": i["id"]} for i in request["items"]]})
        return json.dumps({"items": [
            {"id": i["id"], "target": "" if i["source"] == "b" else f"zh:{i['source']}"}
            for i in request["items"]
        ]})

    mocker.patch.object(pipeline, "_chat_completion", side_effect=fake_chat)

    result = pipeline._translate_with_recovery(["a", "b", "c", "d"], source_language="ja")

    assert [r["target"] for r in result] == ["zh:a", "zh:b", "zh:c", "zh:d"]
    assert calls == [["a", "b", "c", "d"], ["a", "b"], ["c", "d"]]


def test_translate_chunk_accepts_source_key_unless_it_echoes_the_source(mocker):
    pipeline = _pipeline()
    mocker.patch.object(pipeline, "_chat_completion", return_value=json.dumps(
        {"items": [{"id": 1, "source": "你好"}, {"id": 2, "source": "はい"}]}))
    result = pipeline._translate_chunk(["こんにちは", "はい"], source_language="ja")
    assert [r["target"] for r in result] == ["你好", ""]
