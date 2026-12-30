from pathlib import Path
import re

import pytest

from media_subtitler.ass_layout import (
    CACHE_MARKER,
    EmptyAribLayoutError,
    LayoutError,
    load_cached_layout,
    read_arib_ass,
)
from app.models.subtitle_pipeline import SubtitlePipeline, write_srt


HEADER = (Path(__file__).parent / "fixtures/arib-positioned.ass").read_text(encoding="utf-8").split("Dialogue:")[0]


def event(text, x=118, y=389, start="0:00:01.00", end="0:00:04.00", tags=""):
    return f"Dialogue: 0,{start},{end},Default,,0,0,0,," + rf"{{\an7}}{{\pos({x},{y})}}{{\fsp4}}{{\bord3}}" + tags + text


def layout_for(tmp_path, events, height=540):
    p = tmp_path / "test.orig.ass"
    p.write_text(HEADER.replace("PlayResY: 540", f"PlayResY: {height}") + "\n".join(events) + "\n",
                 encoding="utf-8")
    return read_arib_ass(p)


def translations(layout, targets):
    return [dict(s, target_text=t) for s, t in zip(layout.segments(), targets)]


def shrunk(line, x, y):
    """The bilingual file's version of an event: 2/3 size, moved to (x, y)."""
    head, text = line.split(",,0,0,0,,")
    text = re.sub(r"\\(fs|fsp|bord)([\d.]+)",
                  lambda m: rf"\{m.group(1)}{float(m.group(2)) * 2 / 3:g}", text)
    text = re.sub(r"\\pos\([^)]*\)", lambda m: rf"\pos({x:g},{y:g})", text)
    return head + r",,0,0,0,,{\fs24}" + text


def test_empty_caption_track_raises_distinct_empty_error(tmp_path):
    # A broadcast whose caption PID only sends clear-screen commands yields a
    # well-formed ASS where every dialogue is empty. That is not a layout
    # problem -- signal it separately so callers can transcribe instead.
    p = tmp_path / "empty.ass"
    p.write_text(
        HEADER
        + "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,\n"
        + "Dialogue: 0,0:00:01.00,0:00:05.00,Default,,0,0,0,,\n",
        encoding="utf-8",
    )
    with pytest.raises(EmptyAribLayoutError, match="No positioned ARIB"):
        read_arib_ass(p)
    assert issubclass(EmptyAribLayoutError, LayoutError)


def test_moves_upper_row_and_uses_one_chinese_size_for_stacked_rows(tmp_path):
    originals = [event("どうして", tags=r"{\1c&H00ffff&}"), event("絶対 駄目よ｡", x=158, y=449)]
    layout = layout_for(tmp_path, originals)
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["为什么", "绝对不行。"]), out, "PingFang SC")
    text = out.read_text(encoding="utf-8-sig")
    assert shrunk(originals[0], 118, 388) in text
    assert shrunk(originals[1], 158, 449) in text
    assert layout.events == originals
    assert "PlayResX: 960" in text and "Style: Default,sans-serif,36," in text
    assert r"\pos(118,415)\fs30.00" in text
    assert r"\pos(158,476)\fs30.00" in text
    chinese = [l for l in text.splitlines() if l.startswith("Dialogue: 1,")]
    assert len(chinese) == 2
    assert all(
        "0:00:01.00,0:00:04.00,AribTranslation" in l for l in chinese
    )
    sizes = [float(re.search(r"\\fs([\d.]+)", line).group(1)) for line in chinese]
    assert sizes == [30, 30]
    assert 415 + sizes[0] + 1 < 449


def test_translation_overlay_shares_size_without_moving_embedded_japanese(tmp_path):
    layout = layout_for(tmp_path, [event("上の行"), event("下の行", x=158, y=449)])
    out = tmp_path / "translation.ass"
    layout.write(
        translations(layout, ["上一行", "下一行"]), out, "PingFang SC", include_source=False,
    )
    chinese = [line for line in out.read_text(encoding="utf-8-sig").splitlines()
               if line.startswith("Dialogue: 1,")]
    sizes = [float(re.search(r"\\fs([\d.]+)", line).group(1)) for line in chinese]
    assert sizes == [17, 17]
    assert r"\pos(118,428)" in chinese[0]
    assert r"\pos(158,488)" in chinese[1]


def test_stacked_rows_also_share_width_limited_translation_size(tmp_path):
    originals = [event("上", x=700), event("下", x=700, y=449)]
    layout = layout_for(tmp_path, originals)
    out = tmp_path / "bilingual.ass"
    layout.write(
        translations(layout, ["短", "这是一句需要明显缩小才能放进剩余宽度的中文翻译"]),
        out, "PingFang SC",
    )
    chinese = [line for line in out.read_text(encoding="utf-8-sig").splitlines()
               if line.startswith("Dialogue: 1,")]
    sizes = [float(re.search(r"\\fs([\d.]+)", line).group(1)) for line in chinese]
    assert sizes[0] == sizes[1] < 30


def test_ruby_preserved_without_duplicate_translation_and_color_runs_joined(tmp_path):
    ruby = event("なまえ", y=359, tags=r"{\fs18}")
    originals = [ruby, event("名前"), event("です", x=198, tags=r"{\1c&H00ffff&}")]
    layout = layout_for(tmp_path, originals)
    assert [s["text"] for s in layout.segments()] == ["名前です"]
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["是名字。"]), out, "PingFang SC")
    text = out.read_text(encoding="utf-8-sig")
    assert shrunk(ruby, 118, 369) in text
    assert r"{\fs12}なまえ" in text
    # The second color run closes up toward the row's left edge.
    assert shrunk(originals[1], 118, 389) in text
    assert shrunk(originals[2], 118 + 80 * 2 / 3, 389) in text


def test_literal_angle_brackets_and_repeated_broadcast_rows_are_retained(tmp_path):
    layout = layout_for(tmp_path, [
        event("<サントリー>", start=f"0:00:0{i}.00", end=f"0:00:0{i+1}.00")
        for i in range(1, 5)
    ])
    assert len(layout.segments()) == 4
    assert all(s["text"] == "<サントリー>" for s in layout.segments())


def test_long_translation_shrinks_and_escapes_override_injection(tmp_path):
    layout = layout_for(tmp_path, [event("はい", x=720, y=449)])
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["这是一句比较长的中文翻译内容啊"]), out, "PingFang SC")
    last = out.read_text(encoding="utf-8-sig").splitlines()[-1]
    size = float(re.search(r"\\fs([\d.]+)", last).group(1))
    assert 10 <= size < 16
    layout.write(translations(layout, [r"是的{\pos(0,0)}\N" + "\n好的"]), out, "PingFang SC")
    last = out.read_text(encoding="utf-8-sig").splitlines()[-1]
    assert r"\pos(0,0)" not in last and r"\N" not in last


def test_lowest_caption_lifts_just_enough_to_fit_translation(tmp_path):
    layout = layout_for(tmp_path, [event("画面下端", y=520)])
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["画面底部"]), out, "PingFang SC")
    text = out.read_text(encoding="utf-8-sig")
    assert r"\pos(118,463)" in text
    assert r"\pos(118,490)\fs30.00" in text


def test_side_by_side_caption_does_not_block_translation(tmp_path):
    originals = [
        event("あんな男の面倒を見るいわれは", x=170, y=359, start="0:26:39.00", end="0:26:42.00"),
        event("ないんだからね ねっ？", x=190, y=419, start="0:26:39.00", end="0:26:42.00"),
        event("母さん…", x=630, y=449, start="0:26:39.00", end="0:26:42.00"),
    ]
    layout = layout_for(tmp_path, originals)
    out = tmp_path / "bilingual.ass"
    layout.write(
        translations(layout, ["我又没理由照顾那种男人", "又不是没有嘛，对吧？", "妈妈……"]),
        out,
        "PingFang SC",
    )
    text = out.read_text(encoding="utf-8-sig")
    assert r"\pos(190,446)\fs30.00\q2}又不是没有嘛，对吧？" in text
    assert shrunk(originals[0], 170, 358) in text
    assert shrunk(originals[1], 190, 419) in text
    assert shrunk(originals[2], 630, 449) in text


def test_ruby_between_rows_does_not_block_translation(tmp_path):
    # オバベン 2026-09-20 failure at 6175.69s: a small ruby glyph sits above
    # the next caption row, inside the gap where the translation goes.
    originals = [
        event("《恋人に", x=190),
        event("こ", x=350, y=419, tags=r"{\fs18}{\fsp2}"),
        event("何でも買うてあげられるわよ》", x=230, y=449),
    ]
    layout = layout_for(tmp_path, originals)
    assert [s["text"] for s in layout.segments()] == ["《恋人に", "何でも買うてあげられるわよ》"]
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["给恋人", "我什么都能买给你。"]), out, "PingFang SC")
    text = out.read_text(encoding="utf-8-sig")
    assert "给恋人" in text
    assert shrunk(originals[0], 190, 388) in text
    assert shrunk(originals[1], 310, 429) in text
    assert shrunk(originals[2], 230, 449) in text


def test_source_and_ruby_spacing_preserve_arib_character_grid(tmp_path):
    originals = [
        event("とう", x=450, y=359, tags=r"{\fs18}{\fsp2}"),
        event("よっしゃ お義父さんのために", x=210, y=389),
        event("歌でも歌おうかな", x=230, y=449),
    ]
    layout = layout_for(tmp_path, originals)
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["好嘞，为了岳父", "唱首歌吧"]), out, "PingFang SC")
    text = out.read_text(encoding="utf-8-sig")
    assert layout.events == originals
    assert shrunk(originals[0], 370, 368) in text
    assert shrunk(originals[1], 210, 388) in text
    assert shrunk(originals[2], 230, 449) in text


@pytest.mark.parametrize("bad", [
    event("未確定", end="9:59:59.99"),
    event(r"二行\N字幕"),
    event("動く", tags=r"{\move(0,0,10,10)}"),
])
def test_unsupported_input_reports_a_layout_error(tmp_path, bad):
    with pytest.raises(LayoutError):
        layout_for(tmp_path, [bad])


def test_translation_retry_restores_rows_and_detects_edited_srt(tmp_path, mocker):
    media = tmp_path / "test.ts"
    media.write_bytes(b"test")
    layout = layout_for(tmp_path, [event("はい"), event("はい", y=449)])
    source_ass = media.with_suffix(".orig.ass")
    source_ass.write_text(source_ass.read_text(encoding="utf-8").replace(
        "[Script Info]", "[Script Info]\n" + CACHE_MARKER + "\n; Source stream index: 2"
    ), encoding="utf-8")
    write_srt(layout.segments(), media.with_suffix(".orig.srt"))
    pipeline = SubtitlePipeline({
        "TRANSLATION_BACKEND": "ollama", "TARGET_LANGUAGE": "zh", "ASS_INCLUDE_SOURCE": "true",
    })
    mocker.patch.object(pipeline, "_translate_with_recovery", return_value=[{"target": "是的"}, {"target": "好的"}])
    probe = mocker.patch.object(pipeline, "_find_embedded_subtitle_stream")
    result = pipeline.process(media, skip_transcription=True)
    probe.assert_not_called()
    assert result["source_language"] == "ja"
    assert result["transcript_source"] == "arib"
    assert result["original_ass"] == str(source_ass)
    output = Path(result["bilingual_ass"]).read_text(encoding="utf-8-sig")
    assert output.count("AribTranslation,,0,0,0,,") == 2
    overlay = Path(result["translation_ass"]).read_text(encoding="utf-8-sig")
    assert "はい" not in overlay
    assert "; Source stream index: 2" in overlay
    assert "是的" in overlay and "好的" in overlay
    changed = layout.segments()
    changed[0]["text"] = "edited"
    with pytest.raises(LayoutError, match="no longer matches"):
        load_cached_layout(source_ass, changed)


def test_missing_row_mapping_is_rejected(tmp_path):
    layout = layout_for(tmp_path, [event("はい")])
    with pytest.raises(LayoutError, match="row mapping"):
        layout.write([{"target_text": "是的"}], tmp_path / "out.ass", "PingFang SC")


def test_layout_module_import_does_not_load_source_tree_facade():
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c", "import sys; import media_subtitler.ass_layout; "
         "assert 'media_subtitler.pipeline' not in sys.modules"],
        check=True,
    )


@pytest.mark.parametrize("include_source", [True, False])
def test_arib_display_canvas_prevents_anamorphic_video_stretch(tmp_path, include_source):
    layout = layout_for(tmp_path, [event("全身が包まれています｡")])
    original_header = list(layout.header)
    out = tmp_path / "output.ass"
    layout.write(translations(layout, ["包裹着全身。"]), out, "PingFang SC", include_source=include_source)
    text = out.read_text(encoding="utf-8-sig")
    assert "LayoutResX: 960\nLayoutResY: 540" in text
    assert "PlayResX: 960" in text and "PlayResY: 540" in text
    assert layout.header == original_header
    assert (r"\pos(118,416)" if include_source else r"\pos(118,428)") in text
    moved_source = shrunk(layout.events[0], 118, 389)
    assert (moved_source in text) == include_source


@pytest.mark.parametrize("backcolour", ["&H0", "&H00000000", "&H7F000000", "&HFF000000"])
def test_background_default_is_translucent_and_explicit_alphas_survive(tmp_path, backcolour):
    originals = [
        event("標準背景"),
        event("不透明", x=158, y=449, tags=r"{\4a&H00&}"),
        event("透明", start="0:00:05.00", end="0:00:06.00", tags=r"{\4a&Hff&}"),
    ]
    layout = layout_for(tmp_path, originals)
    layout.header = [line.replace(",&H0,&H0,", f",&H0,{backcolour},") for line in layout.header]
    original_header = list(layout.header)
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["标准背景", "不透明背景", "透明背景"]), out, "PingFang SC")
    text = out.read_text(encoding="utf-8-sig")
    source_style = next(line for line in text.splitlines() if line.startswith("Style: Default,"))
    assert source_style.split(",")[6] == "&H80000000"
    assert shrunk(originals[0], 118, 388) in text
    assert shrunk(originals[1], 158, 449) in text
    assert shrunk(originals[2], 118, 389) in text
    assert layout.header == original_header
    translated_style = next(line for line in text.splitlines() if line.startswith("Style: AribTranslation,"))
    assert translated_style.split(",")[6] == "&H00000000"
    assert translated_style.split(",")[15] == "1"


@pytest.mark.parametrize("name,backcolour,borderstyle", [
    ("Default", "&H40000000", "4"),
    ("Default", "&H000000FF", "4"),
    ("Default", "&H0", "1"),
    ("Custom", "&H0", "4"),
])
def test_translucent_background_preserves_other_style_settings(name, backcolour, borderstyle):
    from media_subtitler.ass_layout import translucent_arib_background
    fmt = ["name", "backcolour", "borderstyle"]
    header = [f"Style: {name},{backcolour},{borderstyle}"]
    assert translucent_arib_background(header, fmt) == header


@pytest.mark.parametrize("height", [540, 480])
def test_source_shrinks_so_translation_is_larger(tmp_path, height):
    originals = [event("なまえ", y=359, tags=r"{\fs18}"), event("名前")]
    layout = layout_for(tmp_path, originals, height=height)
    original_header = list(layout.header)
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["名字"]), out, "PingFang SC")
    lines = out.read_text(encoding="utf-8-sig").splitlines()
    source = next(line for line in lines if line.startswith("Style: Default,"))
    assert float(source.split(",")[2]) == 36
    assert source.split(",")[6] == "&H80000000"
    assert shrunk(originals[0], 118, 369) in lines
    assert shrunk(originals[1], 118, 389) in lines
    assert layout.header == original_header
    translation = next(line for line in lines if line.startswith("Dialogue: 1,"))
    expected_y = 389 + 24 + max(2, height / 180)
    translation_size = height * 30 / 540
    assert rf"\pos(118,{expected_y:g})\fs{translation_size:.2f}" in translation


def test_background_normalization_is_idempotent_and_preserves_custom_styles(tmp_path):
    from media_subtitler.ass_layout import arib_playback_header

    layout = layout_for(tmp_path, [event("はい", tags=r"{\fs42}")])
    adjusted = arib_playback_header(layout.header, layout.style_format, layout.height)
    assert arib_playback_header(adjusted, layout.style_format, layout.height) == adjusted
    for style in ("Default,sans-serif,24,", "Custom,sans-serif,36,", "Default,Hiragino Sans,36,"):
        custom = [line.replace("Default,sans-serif,36,", style) for line in layout.header]
        result = arib_playback_header(custom, layout.style_format, layout.height)
        assert any(line.startswith("Style: " + style) for line in result)
    out = tmp_path / "bilingual.ass"
    layout.write(translations(layout, ["是的"]), out, "PingFang SC")
    assert shrunk(layout.events[0], 118, 389) in out.read_text(encoding="utf-8-sig")
    assert r"\pos(118,420)\fs30.00" in out.read_text(encoding="utf-8-sig")
