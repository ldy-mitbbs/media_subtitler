"""Subtitle pipeline for Japanese / Korean spoken dialogue.

Produces bilingual SRT files: original transcript + translated line per cue.
Prompts are tuned for natural spoken dialogue rather than generic copy.
"""

from concurrent.futures import ThreadPoolExecutor
import functools
import html
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tempfile
import uuid
import collections
import queue
from fractions import Fraction
from locale import getpreferredencoding
from pathlib import Path

import requests

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover - optional dep
    WhisperModel = None

try:
    import torch
    from qwen_asr import Qwen3ASRModel
except ImportError:  # pragma: no cover - optional dep
    torch = None
    Qwen3ASRModel = None

try:
    from reazonspeech.k2.asr import (
        audio_from_numpy as reazon_audio_from_numpy,
        audio_from_path as reazon_audio_from_path,
        load_model as reazon_load_model,
        transcribe as reazon_transcribe,
    )
except ImportError:  # pragma: no cover - optional dep
    reazon_audio_from_numpy = None
    reazon_audio_from_path = None
    reazon_load_model = None
    reazon_transcribe = None


# Keep Metal model creation and inference on the same thread across Flask jobs.
_QWEN_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-asr")
_QWEN_MODELS = {}  # bounded to the last backend/model configuration


# Languages supported by Whisper (and broadly available in modern translation
# models). The display name is what gets injected into translation prompts;
# unknown codes fall back to the raw code.
LANGUAGE_NAMES = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "az": "Azerbaijani",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "bs": "Bosnian",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "eu": "Basque",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "gl": "Galician",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "hy": "Armenian",
    "id": "Indonesian",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "jw": "Javanese",
    "ka": "Georgian",
    "kk": "Kazakh",
    "km": "Khmer",
    "kn": "Kannada",
    "ko": "Korean",
    "la": "Latin",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mn": "Mongolian",
    "mr": "Marathi",
    "ms": "Malay",
    "my": "Burmese",
    "ne": "Nepali",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sq": "Albanian",
    "sr": "Serbian",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Simplified Chinese",
    "zh-tw": "Traditional Chinese",
}

TEXT_SUBTITLE_CODECS = {
    "arib_caption",
    "ass",
    "mov_text",
    "ssa",
    "subrip",
    "text",
    "webvtt",
}


def language_display_name(code):
    """Return a human-readable language name for a code, falling back to the code."""
    if not code:
        return ""
    normalized = str(code).strip().lower()
    return LANGUAGE_NAMES.get(normalized, normalized)


def format_srt_timestamp(seconds):
    total_ms = max(0, int(seconds * 1000))
    hours = total_ms // 3600000
    minutes = (total_ms % 3600000) // 60000
    secs = (total_ms % 60000) // 1000
    millis = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _find_media_tool(name):
    """Find media CLIs even when launched from macOS GUI with a tiny PATH."""
    found = shutil.which(name)
    if found:
        return found

    for directory in (
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/opt/local/bin",
        "/usr/bin",
        "/bin",
    ):
        candidate = Path(directory) / name
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


#: Fractions of the file duration at which to sample audio when voting on
#: Whisper's auto-detected language. whisper.cpp decides auto-detect from the
#: first ~30 s only; broadcast intros (music, sparse dialogue) can flip that
#: single window to the wrong language — after which whisper *translates* the
#: whole file into English instead of erroring.
_LANGUAGE_VOTE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 0.95)
#: Length (seconds) of each sampled detection window.
_LANGUAGE_VOTE_WINDOW_S = 30.0


def _language_vote_offsets(duration_s, window_s=_LANGUAGE_VOTE_WINDOW_S,
                           fractions=_LANGUAGE_VOTE_FRACTIONS):
    """Return detection window start offsets (seconds) spread over the file."""
    if duration_s <= 0:
        return []
    latest = max(0.0, duration_s - window_s)
    offsets = []
    for frac in fractions:
        offset = min(duration_s * frac, latest)
        if all(abs(offset - seen) >= 1.0 for seen in offsets):
            offsets.append(offset)
    return offsets or [0.0]


def _tally_language_votes(votes):
    """Majority language from per-window detections; ties go to the earliest
    window (matching stock whisper's trust-the-start behaviour).

    ``votes`` is a list of detected language codes, with None for windows
    whose detection failed. Returns None when no window produced a vote.
    """
    tally = {}
    for vote in votes:
        if vote:
            tally[vote] = tally.get(vote, 0) + 1
    if not tally:
        return None
    best = max(tally.values())
    for vote in votes:  # file order; first-to-reach the max wins ties
        if tally.get(vote) == best:
            return vote
    return None


def format_ass_timestamp(seconds):
    total_cs = max(0, int(seconds * 100))
    hours = total_cs // 360000
    minutes = (total_cs % 360000) // 6000
    secs = (total_cs % 6000) // 100
    centis = total_cs % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def escape_ass_text(text):
    text = (text or "").strip()
    text = text.replace("{", "｛").replace("}", "｝")
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")


def _truncate(text, limit):
    text = (text or "").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "\u2026"


class RateLimitError(RuntimeError):
    """Raised when the translation API rate-limits us beyond what we can wait out."""


class EmptyEmbeddedSubtitleError(RuntimeError):
    """The embedded subtitle track has no usable full-recording cues.

    Not an actionable failure: some broadcast TS files carry a caption PID
    that only sends clear-screen data or captions for a small part of the
    recording. The caller should fall back to audio transcription instead of
    failing the job.
    """


class FatalTranslationError(RuntimeError):
    """Stop translation when further batch splitting cannot recover the job."""


_FATAL_PROVIDER_HINTS = (
    "model not found",
    "invalid model",
    "unauthorized",
    "invalid api key",
    "insufficient credit",
)


def _is_fatal_http_error(status_code, body):
    if status_code in (401, 403, 404):
        return True
    if status_code != 400:
        return False
    body_l = (body or "").lower()
    return any(hint in body_l for hint in _FATAL_PROVIDER_HINTS)


def _dedupe_repeated_segments(segments):
    """Collapse runs of consecutive identical segments to at most 2 in a row.

    Whisper sometimes hallucinates the same phrase for hundreds of segments
    on quiet/noisy audio. We keep up to two consecutive copies (in case a
    line is genuinely repeated in dialogue) and drop the rest.
    """
    cleaned = []
    prev_text = None
    repeat_count = 0
    for segment in segments:
        text = (segment.get("text") or "").strip()
        if not text:
            continue
        if text == prev_text:
            repeat_count += 1
            if repeat_count >= 2:
                continue
        else:
            prev_text = text
            repeat_count = 0
        cleaned.append(segment)
    return cleaned


# Whisper's repetition loop can also stay *inside* one segment: a 30s segment
# (its max length) comes back as "洋館屋屋屋屋屋…" with the same unit repeated
# a hundred times. Left alone it poisons translation too -- the LLM happily
# echoes the loop until it hits max_tokens, so the reply is a truncated,
# unparseable JSON blob and the whole job dies on one bad line.
_DEGENERATE_RUN_RE = re.compile(r"(.{1,8}?)\1{3,}")


def _collapse_degenerate_repeats(segments):
    """Collapse a unit repeated 4+ times inside one segment down to 2 copies.

    Deliberately conservative: real dialogue does repeat ("まあまあ", "www",
    "!!!"), so we only touch runs of four or more and keep two.
    """
    for segment in segments:
        text = segment.get("text") or ""
        if not text:
            continue
        collapsed = _DEGENERATE_RUN_RE.sub(lambda m: m.group(1) * 2, text)
        if collapsed != text:
            segment["text"] = collapsed
    return segments


# Neighbouring captions sent with each request for reference only.
TRANSLATION_CONTEXT_BEFORE = 12
TRANSLATION_CONTEXT_AFTER = 6
# Source characters read when building the glossary (a long film is ~20k).
GLOSSARY_SOURCE_LIMIT = 60000


def _translation_guidelines(source_name, target_name, target_lang):
    """Shared instructions for batch and single-caption translation."""
    guidelines = f"""You are an experienced film and television subtitle translator. Translate {source_name} captions into {target_name} that sounds as if it had been written by a native speaker for the screen.

Understanding:
- Read everything first, including the context in `before` (already translated) and `after`. Work out who is speaking to whom, what omitted subjects refer to, and where each sentence starts and ends.
- A caption is everything on screen at one moment. Line breaks inside it are only the original screen layout, so rebuild the sentence instead of translating row by row.
- A short kana-only row that merely spells the reading of a name or word in the same caption is furigana. Leave it out.

Writing:
- Translate the meaning, not the words. Use the word order, idioms and sentence rhythm of everyday spoken {target_name}, and match each speaker's personality, emotion and politeness.
- When one sentence runs over several captions, plan the whole sentence first, then divide it so that each caption is a natural phrase and they read smoothly one after another. Keep each part close to its original timing. Never drop, merge or repeat a caption.
- Follow `glossary` when present. An entry only covers the people and situations in its note: when the scene shows the word means someone or something else, translate it for that scene. Without an entry, keep names, forms of address and terms consistent with `before`.
- Be concise. Put different speakers in the same caption on separate lines. Otherwise ignore the source line breaks: use one line whenever the caption fits, and only when it is too long break it into two balanced lines (separated by \\n) at a natural pause. Never leave a single word, a connective or a speaker name alone on a line.
- Keep speaker names and sound descriptions in parentheses when the source has them, but never add any. Add no explanations or notes."""
    if target_lang in ("zh", "zh-cn", "zh-hans"):
        guidelines += """

Chinese style:
- Write idiomatic Simplified Chinese as in professionally released subtitles. Avoid translationese: do not mirror source word order, overuse 的, 被, 着 or 进行, or keep pronouns that Chinese would omit.
- Use simplified forms for kanji names. Use full-width Chinese punctuation, with no 。 or ， at the end of a line. Keep ？ ！ and …… where the tone needs them.
- Use full-width parentheses （） too.
- A caption of up to 18 characters from one speaker is always a single line, for example 不过我很好，请放心 and not 不过\\n我很好，请放心."""
    return guidelines


def _translation_token_budget(texts):
    """Initial output-token cap for one translation request.

    Without a cap, a model that starts echoing a repetitive line burns the
    provider's full default (8192 on DeepSeek) before returning a truncated,
    unparseable reply. Sized generously -- a translation that legitimately
    needs more than this is not a translation.
    """
    chars = sum(len(t or "") for t in texts)
    return max(256, min(8192, chars * 4 + len(texts) * 64 + 256))


def write_srt(segments, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for idx, segment in enumerate(segments, start=1):
            f.write(f"{idx}\n")
            f.write(
                f"{format_srt_timestamp(segment['start'])} --> {format_srt_timestamp(segment['end'])}\n"
            )
            f.write(f"{segment['text'].strip()}\n\n")


DEFAULT_ASS_PLAY_RES = (1920, 1080)
ASS_HORIZONTAL_MARGIN = 144
ASS_VERTICAL_MARGIN = 48
# On-screen size of one full-width character, in pixels at 1080p. This is not
# the ASS Fontsize: libass scales a font so that its *line height* equals
# Fontsize, so the same number gives different glyph sizes per font (at 50,
# PingFang SC draws 36px characters but Hiragino Sans GB draws 43px ones).
# _ass_font_size converts using the ratios below.
ASS_SOURCE_GLYPH_SIZE = 32
ASS_TRANSLATION_GLYPH_SIZE = 44
# Line height / em, i.e. (usWinAscent + usWinDescent) / unitsPerEm.
ASS_FONT_LINE_HEIGHTS = {
    "Noto Sans CJK JP": 1.448,
    "Noto Sans CJK SC": 1.448,
    "Hiragino Sans W3": 1.28,
    "Hiragino Sans GB W3": 1.162,
    "PingFang SC": 1.4,
    "Microsoft YaHei": 1.32,
}
ASS_DEFAULT_FONT_LINE_HEIGHT = 1.3
ASS_BOX_PADDING = 6
# Extra space between the source block and the translation block, on top of
# the spacer that keeps the padded boxes from overlapping (see _ass_line_break).
ASS_BLOCK_GAP = 6

# Font names are baked into the .ass as plain strings. libass can substitute a
# *glyph* from another font, but only once the named font itself resolves --
# if the name matches nothing at all, the whole line renders as tofu boxes.
# "PingFang SC" was hardcoded here and is absent on recent macOS (it ships as
# an on-demand asset), so every translated line rendered as boxes.
#
# Probe fontconfig, which is what libass uses, and fall back to a name that is
# merely plausible when fontconfig is unavailable (e.g. on Windows).
ASS_SOURCE_FONT_CANDIDATES = (
    "Noto Sans CJK JP",
    "Hiragino Sans",
    "Yu Gothic",
    "MS Gothic",
)
ASS_TRANSLATION_FONT_CANDIDATES = (
    "Noto Sans CJK SC",
    "Hiragino Sans GB",
    "PingFang SC",
    "Microsoft YaHei",
    "SimHei",
)

# On macOS, libass cannot find the Hiragino fonts by family name. It then picks
# a substitute per missing character, mixing Japanese and Chinese fonts of
# different sizes within one line. The full name (with weight) does match.
ASS_FONT_FULL_NAMES = {
    "Hiragino Sans": "Hiragino Sans W3",
    "Hiragino Sans GB": "Hiragino Sans GB W3",
}


@functools.lru_cache(maxsize=8)
def _resolve_font(candidates, fallback):
    """Return the first candidate fontconfig can actually resolve.

    fc-match always returns *something*, so compare the resolved family
    against the request rather than trusting a zero exit status.
    """
    fc_match = shutil.which("fc-match")
    if not fc_match:
        return fallback
    for name in candidates:
        try:
            out = subprocess.run(
                [fc_match, "-f", "%{family}", name],
                capture_output=True, text=True, timeout=5,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        # fc-match returns comma-separated aliases for the matched family.
        families = [f.strip().lower() for f in out.split(",")]
        if name.lower() in families:
            return name
    return fallback


def ass_source_font():
    font = _resolve_font(ASS_SOURCE_FONT_CANDIDATES, "Hiragino Sans")
    return ASS_FONT_FULL_NAMES.get(font, font)


def ass_translation_font():
    # macOS usually has no fc-match, and YaHei is not installed there.
    fallback = "Hiragino Sans GB" if sys.platform == "darwin" else "Microsoft YaHei"
    font = _resolve_font(ASS_TRANSLATION_FONT_CANDIDATES, fallback)
    return ASS_FONT_FULL_NAMES.get(font, font)


def _ass_font_size(font, glyph_size):
    """Return the ASS Fontsize that draws ``font`` at ``glyph_size`` pixels."""
    line_height = ASS_FONT_LINE_HEIGHTS.get(font, ASS_DEFAULT_FONT_LINE_HEIGHT)
    return max(1, round(glyph_size * line_height))


def _normalize_ass_play_res(play_res=None):
    if not play_res:
        return DEFAULT_ASS_PLAY_RES
    try:
        width, height = play_res
        width = int(width)
        height = int(height)
    except (TypeError, ValueError):
        return DEFAULT_ASS_PLAY_RES
    if width <= 0 or height <= 0:
        return DEFAULT_ASS_PLAY_RES
    return width, height


def _parse_ffprobe_ratio(value):
    if not value or value == "N/A":
        return None
    value = str(value)
    try:
        if ":" in value:
            numerator, denominator = value.split(":", 1)
            ratio = Fraction(int(numerator), int(denominator))
        else:
            ratio = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    if ratio <= 0:
        return None
    return ratio


def _display_play_res_from_stream(stream):
    play_res = _normalize_ass_play_res((stream.get("width"), stream.get("height")))
    width, height = play_res
    if play_res == DEFAULT_ASS_PLAY_RES and not (
        stream.get("width") and stream.get("height")
    ):
        return play_res

    sample_aspect = _parse_ffprobe_ratio(stream.get("sample_aspect_ratio"))
    if sample_aspect and sample_aspect != 1:
        display_width = round(width * sample_aspect)
        return _normalize_ass_play_res((display_width, height))

    display_aspect = _parse_ffprobe_ratio(stream.get("display_aspect_ratio"))
    encoded_aspect = Fraction(width, height)
    if display_aspect and display_aspect != encoded_aspect:
        display_width = round(height * display_aspect)
        return _normalize_ass_play_res((display_width, height))

    return play_res


def _ass_char_display_units(char):
    codepoint = ord(char)
    if char.isspace():
        return 0.5
    if (
        0x1100 <= codepoint <= 0x11FF
        or 0x2E80 <= codepoint <= 0xA4CF
        or 0xAC00 <= codepoint <= 0xD7AF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0xFE10 <= codepoint <= 0xFE6F
        or 0xFF00 <= codepoint <= 0xFFEF
    ):
        return 1.0
    if codepoint < 0x0080:
        return 0.55
    return 0.85


def _ass_wrap_unit_limit(play_res_x, glyph_size, margin=ASS_HORIZONTAL_MARGIN):
    usable_width = max(glyph_size * 8, play_res_x - (margin * 2))
    return max(8, int(usable_width / glyph_size))


def _wrap_ass_plain_line(line, unit_limit):
    line = (line or "").strip()
    if not line:
        return []

    wrapped = []
    current = []
    current_units = 0.0
    last_space_idx = -1

    for char in line:
        char_units = _ass_char_display_units(char)
        if current and current_units + char_units > unit_limit:
            if last_space_idx > 0:
                wrapped.append("".join(current[:last_space_idx]).rstrip())
                current = current[last_space_idx + 1 :]
            else:
                wrapped.append("".join(current).rstrip())
                current = []
            current_units = sum(_ass_char_display_units(c) for c in current)
            last_space_idx = next(
                (idx for idx in range(len(current) - 1, -1, -1) if current[idx].isspace()),
                -1,
            )

        current.append(char)
        current_units += char_units
        if char.isspace():
            last_space_idx = len(current) - 1

    if current:
        wrapped.append("".join(current).strip())
    return [line for line in wrapped if line]


def _wrap_ass_text(text, play_res_x, glyph_size):
    unit_limit = _ass_wrap_unit_limit(play_res_x, glyph_size)
    lines = []
    for raw_line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        lines.extend(_wrap_ass_plain_line(raw_line, unit_limit))
    return "\n".join(lines)


def detect_video_play_res(media_path):
    ffprobe_path = _find_media_tool("ffprobe")
    if not ffprobe_path:
        return DEFAULT_ASS_PLAY_RES

    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,sample_aspect_ratio,display_aspect_ratio",
        "-of",
        "json",
        str(media_path),
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return DEFAULT_ASS_PLAY_RES
    if completed.returncode != 0:
        return DEFAULT_ASS_PLAY_RES

    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return DEFAULT_ASS_PLAY_RES

    for stream in payload.get("streams", []):
        play_res = _display_play_res_from_stream(stream)
        if play_res != DEFAULT_ASS_PLAY_RES:
            return play_res
        if stream.get("width") and stream.get("height"):
            return play_res
    return DEFAULT_ASS_PLAY_RES


def _ass_line_break(spacer_size):
    r"""Hard line break that keeps BorderStyle=3 boxes from overlapping.

    libass pads every line's box by Outline on all sides but advances lines by
    font height alone, so the boxes of consecutive lines overlap by twice the
    padding (a darker strip with translucent boxes). An invisible, borderless
    spacer line of ``spacer_size`` pushes the next line down by at least that.
    """
    return rf"\N{{\fs{spacer_size}\alpha&HFF&\bord0}}\h\N"


def _ass_block(text, style, play_res_x, glyph_size, spacer_size):
    lines = _wrap_ass_text(text, play_res_x, glyph_size).split("\n")
    start = rf"{{\r{style}}}"
    return start + (_ass_line_break(spacer_size) + start).join(
        escape_ass_text(line) for line in lines
    )


# "<video>.zh.srt" is also a common name for downloaded subtitles, which must
# not be overwritten or deleted. SRT has no comments, so ours is recognized by
# its zero-padded first cue number, which players ignore.
TRANSLATION_SRT_MARKER = "0000001"
# Translation-only files were styled ASS before 2026-12-26.
TRANSLATION_ASS_MARKER = "; Media Subtitler translation v1"


def is_generated_translation(path):
    """Whether a "<video>.<lang>.srt/.ass" file was written by this program."""
    path = Path(path)
    if not path.is_file():
        return False
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head = f.read(4096)
    if path.suffix == ".srt":
        return head.split("\n", 1)[0].strip() == TRANSLATION_SRT_MARKER
    return TRANSLATION_ASS_MARKER in head


def _playback_subtitle_path(media_path, target_language, include_source):
    """Pick the playback subtitle's name, setting aside one we did not create."""
    if include_source:
        return media_path.with_suffix(".bilingual.ass")
    path = media_path.with_suffix(f".{target_language}.srt")
    if path.exists() and not is_generated_translation(path):
        number = 1
        while True:
            backup = media_path.with_suffix(f".{target_language}.backup{number}.srt")
            if not backup.exists():
                break
            number += 1
        path.rename(backup)
        logging.getLogger(__name__).warning("Kept existing subtitle %s as %s", path.name, backup.name)
    return path


def _remove_superseded_subtitles(media_path, target_language, current):
    """Drop our other playback variants so players do not offer a stale one."""
    bilingual = media_path.with_suffix(".bilingual.ass")
    if current != bilingual:
        bilingual.unlink(missing_ok=True)
    for suffix in (".srt", ".ass"):
        translated = media_path.with_suffix(f".{target_language}{suffix}")
        if translated != current and is_generated_translation(translated):
            translated.unlink()


def _segment_texts(segment):
    """Return a segment's (source, translation) text."""
    source = (segment.get("source_text") or "").strip()
    translation = (segment.get("target_text") or "").strip()
    if not source:
        lines = [line.strip() for line in segment.get("text", "").splitlines()]
        lines = [line for line in lines if line]
        if lines:
            source = lines[0]
            translation = translation or "\n".join(lines[1:])
    return source, translation


def _translation_captions(segments):
    """Yield (start, end, text), joining rows shown together into one caption.

    ARIB splits a caption into one segment per row. As separate cues players
    would stack them upwards from the bottom, i.e. in reverse order.
    """
    captions = []
    for segment in segments:
        _, translation = _segment_texts(segment)
        if not translation:
            continue
        timing = (segment["start"], segment["end"])
        if captions and captions[-1][:2] == timing:
            translation = captions.pop()[2] + "\n" + translation
        captions.append((*timing, translation))
    return captions


# Longest row, in full-width characters, before a translation is split in two.
# Not every player wraps text without spaces, and those that do break anywhere.
SRT_MAX_ROW_UNITS = 24


def _split_long_row(row):
    """Split an overlong row near its middle, preferably after punctuation."""
    units = [_ass_char_display_units(char) for char in row]
    total = sum(units)
    if total <= SRT_MAX_ROW_UNITS:
        return [row]
    best = None
    position = 0.0
    for index in range(1, len(row)):
        position += units[index - 1]
        before, after = row[index - 1], row[index]
        if after in "，。！？、；：）」』”…,.!?;:)" or before in "（「『“(":
            continue
        if before.isascii() and before.isalnum() and after.isascii() and after.isalnum():
            continue
        cost = abs(position - total / 2)
        if not (before in "，。！？；…,!?;" or before.isspace()):
            cost += total / 4
        if best is None or cost < best[0]:
            best = (cost, index)
    if best is None:
        return [row]
    first, second = row[:best[1]].strip(), row[best[1]:].strip()
    return _split_long_row(first) + _split_long_row(second)


def write_translation_srt(segments, output_path):
    """Write only the translation, leaving font and size to the player."""
    with open(output_path, "w", encoding="utf-8") as f:
        for number, (start, end, text) in enumerate(_translation_captions(segments), start=1):
            rows = [
                part for row in text.splitlines() if row.strip()
                for part in _split_long_row(row.strip())
            ]
            f.write(
                f"{TRANSLATION_SRT_MARKER if number == 1 else number}\n"
                f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
                + "\n".join(rows) + "\n\n"
            )


def write_bilingual_ass(segments, output_path, play_res=None):
    """Write styled captions at the bottom, source text above translation."""
    play_res_x, play_res_y = _normalize_ass_play_res(play_res)
    source_font = ass_source_font()
    translation_font = ass_translation_font()

    # Font size, box padding, and margins below are tuned against
    # DEFAULT_ASS_PLAY_RES (1920x1080). Scale them to the actual PlayRes so a
    # low-resolution source (e.g. a 320x240 clip) doesn't end up with subtitles
    # sized as if the frame were 1080p tall -- at PlayResY=240 a fixed 50pt
    # font is ~21% of the frame height instead of the intended ~4.6%.
    scale = play_res_y / DEFAULT_ASS_PLAY_RES[1]
    source_glyph_size = ASS_SOURCE_GLYPH_SIZE * scale
    translation_glyph_size = ASS_TRANSLATION_GLYPH_SIZE * scale
    source_font_size = _ass_font_size(source_font, source_glyph_size)
    translation_font_size = _ass_font_size(translation_font, translation_glyph_size)
    box_padding = max(1, round(ASS_BOX_PADDING * scale))
    horizontal_margin = max(0, round(ASS_HORIZONTAL_MARGIN * scale))
    vertical_margin = max(0, round(ASS_VERTICAL_MARGIN * scale))
    line_spacer = 2 * box_padding
    block_spacer = line_spacer + max(1, round(ASS_BLOCK_GAP * scale))

    header = f"""[Script Info]
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: {play_res_x}
PlayResY: {play_res_y}
LayoutResX: {play_res_x}
LayoutResY: {play_res_y}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Source,{source_font},{source_font_size},&H00F7DFA6,&H000000FF,&H70131313,&H70000000,0,0,0,0,100,100,0,0,3,{box_padding},0,2,{horizontal_margin},{horizontal_margin},{vertical_margin},1
Style: Translation,{translation_font},{translation_font_size},&H00FFFFFF,&H000000FF,&H70131313,&H70000000,0,0,0,0,100,100,0,0,3,{box_padding},0,2,{horizontal_margin},{horizontal_margin},{vertical_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(header)
        for segment in segments:
            start = format_ass_timestamp(segment["start"])
            end = format_ass_timestamp(segment["end"])
            source, translation = _segment_texts(segment)
            if not source:
                continue
            text = _ass_block(source, "Source", play_res_x, source_glyph_size, line_spacer)
            if translation:
                text += _ass_line_break(block_spacer) + _ass_block(
                    translation, "Translation", play_res_x, translation_glyph_size, line_spacer
                )
            f.write(
                f"Dialogue: 0,{start},{end},Source,,"
                f"{horizontal_margin},{horizontal_margin},{vertical_margin},,"
                f"{text}\n"
            )


def parse_srt_timestamp(value):
    hours, minutes, remainder = value.split(":", 2)
    seconds, millis = remainder.split(",", 1)
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + (int(millis) / 1000.0)
    )


def read_srt(input_path):
    content = Path(input_path).read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", content.strip(), flags=re.MULTILINE)
    segments = []

    for block in blocks:
        lines = [line.rstrip("\r") for line in block.splitlines() if line.strip()]
        if len(lines) < 3:
            continue

        time_line = lines[1]
        if "-->" not in time_line:
            continue

        start_raw, end_raw = [part.strip() for part in time_line.split("-->", 1)]
        text = "\n".join(lines[2:]).strip()
        if not text:
            continue

        segments.append(
            {
                "start": parse_srt_timestamp(start_raw),
                "end": parse_srt_timestamp(end_raw),
                "text": text,
            }
        )

    return segments


_KANA_ONLY_RE = re.compile(r"[\u3040-\u30ff\s]+")


def read_ass_segments(input_path):
    """Read dialogue from an ASS track, leaving out furigana and drawings.

    Converting to SRT discards font sizes, after which a small reading aid
    such as "けん" above 健 is indistinguishable from a line of dialogue.
    """
    section, style_format, event_format = "", [], []
    style_sizes, events = {}, []
    for line in Path(input_path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line.lower()
        key, _, value = line.partition(":")
        if key == "Format":
            fields = [f.strip().lower() for f in value.split(",")]
            if section == "[events]":
                event_format = fields
            else:
                style_format = fields
        elif key == "Style" and style_format:
            style = dict(zip(style_format, value.strip().split(",")))
            try:
                style_sizes[style.get("name")] = float(style.get("fontsize", 0))
            except ValueError:
                pass
        elif key == "Dialogue" and event_format:
            event = dict(zip(event_format, value.strip().split(",", len(event_format) - 1)))
            raw = event.get("text", "")
            if re.search(r"\\p[1-9]", raw):
                continue
            text = clean_extracted_subtitle_text(
                re.sub(r"\\[Nn]", "\n", re.sub(r"\{[^}]*\}", "", raw)).replace(r"\h", " "))
            if not text:
                continue
            override = re.match(r"(?:\{[^}]*\})*?\{[^}]*\\fs(\d+(?:\.\d+)?)", raw)
            position = re.search(r"\\pos\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", raw)
            times = []
            for field in ("start", "end"):
                hours, minutes, seconds = event[field].strip().split(":")
                times.append(int(hours) * 3600 + int(minutes) * 60 + float(seconds))
            events.append({
                "start": times[0], "end": times[1], "text": text,
                "size": float(override.group(1)) if override
                else style_sizes.get(event.get("style", "").strip(), 0),
                "pos": (float(position.group(2)), float(position.group(1))) if position else None,
            })

    events.sort(key=lambda e: e["start"])
    segments = []
    for _, group in itertools.groupby(events, key=lambda e: (e["start"], e["end"])):
        group = list(group)
        largest = max(e["size"] for e in group)
        group = [e for e in group
                 if e["size"] > largest * 0.65 or not _KANA_ONLY_RE.fullmatch(e["text"])]
        if all(e["pos"] for e in group):
            group.sort(key=lambda e: e["pos"])
        segments.extend({k: e[k] for k in ("start", "end", "text")} for e in group)
    return segments


def merge_simultaneous_segments(segments):
    """Join rows that are on screen together, so a sentence is translated whole."""
    merged = []
    for segment in segments:
        previous = merged[-1] if merged else None
        if (previous and abs(previous["start"] - segment["start"]) < 0.02
                and abs(previous["end"] - segment["end"]) < 0.02):
            previous["text"] += "\n" + segment["text"]
        else:
            merged.append({k: segment[k] for k in ("start", "end", "text")})
    return merged


_UNFINISHED_ROW_RE = re.compile(r"(?:[はがをにへのもとでて]|から|まで|ので|たり|けど)$")


def _join_wrapped_rows(text):
    """Undo row breaks that fall inside one speaker's sentence.

    Models copy a break they are shown, so only leave the ones that may
    separate sentences or speakers. A break is a wrap when it falls inside an
    unclosed 《》 or ⸨⸩, or when the row stops on a Japanese particle.
    """
    rows = text.split("\n")
    joined = rows[0]
    for index, row in enumerate(rows[1:], start=1):
        opened = re.findall(r"[《》⸨⸩]", joined)
        closing = re.search(r"[《》⸨⸩]", "\n".join(rows[index:]))
        inside = (opened and opened[-1] in "《⸨") or (
            not opened and closing and closing.group() in "》⸩")
        wrapped = inside or _UNFINISHED_ROW_RE.search(joined.rstrip())
        new_speaker = re.match(r"\s*・?[（(《⸨]", row)
        joined += (" " if wrapped and not new_speaker else "\n") + row
    return joined


def _text_for_translation(text):
    """Drop caption marks that only make sense on a Japanese broadcast.

    《》 and ⸨⸩ mark off-screen or inner speech and ＜＞ narration, often opening
    in one caption and closing in another; a trailing ・ or arrow means the
    sentence continues. Copied into a translation they are stray punctuation.
    """
    lines = []
    for line in _join_wrapped_rows(text).splitlines():
        line = re.sub(r"[《》⸨⸩｟｠⟪⟫＜＞<>]", "", line)
        line = re.sub(r"[・･→➡￫]+\s*$", "", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines) or text


def clean_extracted_subtitle_segments(segments):
    cleaned = []

    for segment in segments:
        text = clean_extracted_subtitle_text(segment.get("text", ""))
        if not text:
            continue
        cleaned.append(
            {
                "start": float(segment.get("start", 0)),
                "end": float(segment.get("end", 0)),
                "text": text,
            }
        )

    for idx, segment in enumerate(cleaned):
        duration = segment["end"] - segment["start"]
        if 0 < duration <= 30:
            continue

        next_start = None
        if idx + 1 < len(cleaned):
            candidate = cleaned[idx + 1]["start"]
            if candidate > segment["start"]:
                next_start = candidate

        if next_start is not None:
            segment["end"] = max(segment["start"] + 0.5, next_start - 0.001)
        else:
            segment["end"] = segment["start"] + 5.0

    return cleaned


def clean_extracted_subtitle_text(text):
    text = str(text or "")
    text = re.sub(r"</font>\s*<font\b[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</?font\b[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{\\[^}]+\}", "", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


class SubtitlePipeline:
    def __init__(self, config):
        # Accept either MEDIA_DIR (media_subtitler) or DOWNLOAD_DIR (legacy).
        media_dir = config.get("MEDIA_DIR") or config.get("DOWNLOAD_DIR") or "media"
        self.media_dir = Path(media_dir)

        self.asr_backend = self._config_text(
            config, "ASR_BACKEND", "WHISPER_BACKEND", default="faster-whisper"
        )
        self.asr_model_name = self._config_text(
            config, "ASR_MODEL", "WHISPER_MODEL", default="large-v3"
        )
        if (
            self.asr_backend.strip().lower() in {"reazonspeech-k2", "reazonspeech", "reazon"}
            and not self.asr_model_name.startswith("reazon-research/")
        ):
            self.asr_model_name = "reazon-research/reazonspeech-k2-v2"
        if (
            self.asr_backend.strip().lower() in {"kotoba-whisper", "kotoba"}
            and not self.asr_model_name.startswith("kotoba-tech/")
        ):
            self.asr_model_name = "kotoba-tech/kotoba-whisper-v2.0-faster"
        self.asr_device = self._config_text(
            config, "ASR_DEVICE", "WHISPER_DEVICE", default="auto"
        )
        self.asr_compute_type = self._config_text(
            config, "ASR_COMPUTE_TYPE", "WHISPER_COMPUTE_TYPE", default="auto"
        )
        # Backward-compatible aliases used by older result/UI code.
        self.whisper_backend = self.asr_backend
        self.whisper_model_name = self.asr_model_name
        self.whisper_device = self.asr_device
        self.whisper_compute_type = self.asr_compute_type
        self.whisper_cpp_command = config.get("WHISPER_CPP_COMMAND", "whisper-cli")
        self.whisper_cpp_model_path = config.get("WHISPER_CPP_MODEL_PATH", "")
        self.whisper_cpp_threads = int(config.get("WHISPER_CPP_THREADS", 0) or 0)
        self.qwen_asr_model_name = config.get("QWEN_ASR_MODEL") or (
            self.asr_model_name
            if str(self.asr_model_name).startswith("Qwen/")
            else "Qwen/Qwen3-ASR-1.7B"
        )
        self.audio_stream_index = config.get("AUDIO_STREAM_INDEX")
        if self.asr_backend in {"qwen3-asr", "mlx-qwen3-asr"}:
            self.asr_model_name = self.whisper_model_name = self.qwen_asr_model_name
        self.qwen_asr_chunk_seconds = int(config.get("QWEN_ASR_CHUNK_SECONDS", 90) or 90)
        self.qwen_asr_forced_aligner = config.get(
            "QWEN_ASR_FORCED_ALIGNER", "Qwen/Qwen3-ForcedAligner-0.6B"
        ) or None
        if str(self.qwen_asr_forced_aligner).lower() in {"none", "off", "disabled"}:
            self.qwen_asr_forced_aligner = None
        self.reazon_precision = str(config.get("REAZON_PRECISION", "fp32") or "fp32")
        self.reazon_max_chunk_seconds = int(
            config.get("REAZON_MAX_CHUNK_SECONDS", 25) or 25
        )
        self.gpu_base_url = str(config.get("GPU_BASE_URL", "") or "").rstrip("/").rstrip(":")
        self.remote_whisper_base_url = (
            str(config.get("REMOTE_WHISPER_BASE_URL", "") or "").rstrip("/")
            or (f"{self.gpu_base_url}:5051" if self.gpu_base_url else "")
        )
        self.openai_api_key = config.get("OPENAI_API_KEY", "") or ""

        self.ollama_base_url = config.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.lmstudio_base_url = config.get(
            "LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1"
        )
        self.translation_backend = (
            str(config.get("TRANSLATION_BACKEND", "deepseek")).strip().lower() or "deepseek"
        )
        if self.translation_backend not in {"ollama", "lmstudio", "openrouter", "deepseek"}:
            raise RuntimeError(
                f"Unsupported TRANSLATION_BACKEND: {self.translation_backend!r} "
                "(expected 'ollama', 'lmstudio', 'openrouter', or 'deepseek')"
            )
        self.openrouter_base_url = config.get(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        )
        self.openrouter_api_key = config.get("OPENROUTER_API_KEY", "") or ""
        self.openrouter_referer = config.get("OPENROUTER_REFERER", "") or ""
        self.openrouter_app_title = config.get("OPENROUTER_APP_TITLE", "") or ""
        self.deepseek_base_url = config.get(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        )
        self.deepseek_api_key = config.get("DEEPSEEK_API_KEY", "") or ""
        self.translation_model = config.get("TRANSLATION_MODEL", "deepseek-flash")
        self.translation_chunk_size = int(config.get("TRANSLATION_CHUNK_SIZE", 20))
        self.translation_timeout = int(config.get("TRANSLATION_TIMEOUT", 120))
        self.embedded_subtitle_timeout = int(
            config.get("EMBEDDED_SUBTITLE_TIMEOUT", 600) or 0
        )
        self.embedded_subtitle_idle_timeout = int(
            config.get("EMBEDDED_SUBTITLE_IDLE_TIMEOUT", 0) or 0
        )
        self.fallback_on_embedded_subtitle_error = bool(
            config.get("FALLBACK_ON_EMBEDDED_SUBTITLE_ERROR", False)
        )

        # Languages
        self.target_language = str(config.get("TARGET_LANGUAGE", "zh")).strip().lower() or "zh"

        # Whether to write a styled ASS with the source text above the
        # translation, instead of a plain SRT with only the translation.
        self.ass_include_source = str(
            config.get("ASS_INCLUDE_SOURCE", False)
        ).strip().lower() in ("1", "true", "yes", "on")

        # Cumulative LLM token usage for the most recent process() call.
        self.translation_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self._active_cancel_event = None
        self._translation_session = None
        # Circuit-breaker state for the current process() call.
        self._translation_error_count = 0
        self._translation_error_budget = int(
            config.get("TRANSLATION_ERROR_BUDGET", 10)
        )
        # Per-run JSON-mode flag; reset on each process() call. Auto-disables
        # if the model rejects response_format mid-run. Seeded from the backend
        # so direct _translate_* calls (e.g. tests) also respect it.
        self._json_mode_enabled = self._supports_json_mode()

    @staticmethod
    def _config_text(config, primary_key, legacy_key=None, default=""):
        for key in (primary_key, legacy_key):
            if not key:
                continue
            val = config.get(key)
            if isinstance(val, str):
                val = val.strip()
            if val not in (None, ""):
                return val
        return default

    def _note_translation_error(self, error):
        self._translation_error_count += 1
        if (
            self._translation_error_budget > 0
            and self._translation_error_count >= self._translation_error_budget
        ):
            raise FatalTranslationError(
                f"Aborting after {self._translation_error_count} translation errors "
                f"(budget: {self._translation_error_budget}). "
                f"Last error: {type(error).__name__}: {error}"
            ) from error

    # ------------------------------------------------------------------ public

    def process(
        self,
        media_path,
        progress_cb=None,
        skip_transcription=False,
        translation_stream_cb=None,
        source_language_hint=None,
        target_language=None,
        stop_after_transcription=False,
        cancel_event=None,
    ):
        media_path = Path(media_path)
        if not media_path.exists():
            raise FileNotFoundError(f"Media file not found: {media_path}")
        self._active_cancel_event = cancel_event

        # Per-run layout state; never reuse it for another media file.
        self._source_ass_layout = None

        target_lang = (
            (target_language or "").strip().lower() or self.target_language
        )

        # Reset usage counters for this run.
        self.translation_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self._translation_error_count = 0
        self._json_mode_enabled = self._supports_json_mode()

        original_srt = media_path.with_suffix(".orig.srt")
        transcript_source = "unknown"
        if skip_transcription:
            if not original_srt.exists():
                raise RuntimeError(
                    f"Skip-transcription enabled but original SRT not found: {original_srt}"
                )

            if progress_cb:
                progress_cb(55, f"Loading existing transcription: {original_srt.name}")

            segments = read_srt(original_srt)
            from media_subtitler.ass_layout import load_cached_layout

            self._source_ass_layout = load_cached_layout(
                media_path.with_suffix(".orig.ass"), segments
            )
            if self._source_ass_layout:
                segments = self._source_ass_layout.segments()
                transcript_source = "arib"
            else:
                segments = self._repair_mojibake_segments(segments)
                segments = _dedupe_repeated_segments(segments)
                segments = _collapse_degenerate_repeats(segments)
            source_language = source_language_hint or ("ja" if self._source_ass_layout else "unknown")
            if not segments:
                raise RuntimeError(f"No subtitle segments found in: {original_srt}")
        else:
            segments = []
            source_language = None
            if progress_cb:
                progress_cb(5, "Probing for embedded subtitles")
            embedded_subtitle = self._find_embedded_subtitle_stream(
                media_path, language_hint=source_language_hint, progress_cb=progress_cb,
            )
            if embedded_subtitle:
                if progress_cb:
                    label = embedded_subtitle.get("label") or "embedded subtitle"
                    progress_cb(10, f"Found {label}; extracting subtitles")
                try:
                    segments, source_language = self._extract_embedded_subtitle(
                        media_path,
                        embedded_subtitle,
                        original_srt,
                        progress_cb=progress_cb,
                        language_hint=source_language_hint,
                    )
                except EmptyEmbeddedSubtitleError as exc:
                    # The track exists and decodes, but is empty or covers only
                    # a small part of the recording. Transcribe the audio.
                    segments = []
                    source_language = None
                    if progress_cb:
                        progress_cb(
                            None,
                            f"Embedded subtitle track is empty or incomplete ({exc}); "
                            "transcribing audio instead",
                        )
                except Exception as exc:
                    if not self.fallback_on_embedded_subtitle_error:
                        label = embedded_subtitle.get("label") or "embedded subtitle"
                        raise RuntimeError(
                            f"Embedded subtitle extraction failed ({label}): {exc}"
                        ) from exc
                    segments = []
                    source_language = None
                    if progress_cb:
                        progress_cb(
                            None,
                            "Embedded subtitle extraction did not finish; "
                            f"falling back to transcription ({exc})",
                        )
                else:
                    transcript_source = "arib" if self._source_ass_layout else "embedded"
                    if not self._source_ass_layout:
                        segments = self._repair_mojibake_segments(segments)
                        segments = _dedupe_repeated_segments(segments)
                        segments = _collapse_degenerate_repeats(segments)
                    if progress_cb:
                        progress_cb(
                            55,
                            f"Using embedded subtitles ({len(segments)} segments)",
                        )

            if not segments:
                if progress_cb:
                    progress_cb(5, "Preparing transcription backend")

                backend = self._resolve_backend()
                segments, source_language = self._transcribe(
                    media_path, backend, progress_cb, language_hint=source_language_hint
                )

                if not segments:
                    raise RuntimeError("No speech segments detected")

                transcript_source = (
                    backend
                    if backend in {
                        "qwen3-asr", "mlx-qwen3-asr", "reazonspeech-k2", "kotoba-whisper", "openrouter"
                    }
                    else "whisper"
                )
                write_srt(segments, original_srt)

        normalized_lang = (source_language or "unknown").strip().lower()

        if stop_after_transcription:
            if progress_cb:
                progress_cb(55, "Transcription complete; awaiting translation")
            return {
                "source_language": source_language,
                "target_language": target_lang,
                "segment_count": len(segments),
                "original_srt": str(original_srt),
                "transcript_source": transcript_source,
                "original_ass": str(media_path.with_suffix(".orig.ass")) if self._source_ass_layout else None,
                "bilingual_srt": None,
                "bilingual_ass": None,
                "translation_ass": None,
                "translation_model": None,
                "translation_backend": None,
                "asr_model": self.asr_model_name,
                "asr_backend": self.asr_backend,
                "whisper_model": self.asr_model_name,
                "whisper_backend": self.asr_backend,
                "usage": dict(self.translation_usage),
                "stage": "transcribed",
            }

        target_name = LANGUAGE_NAMES.get(target_lang, target_lang)
        if progress_cb:
            progress_cb(60, f"Translating subtitles to {target_name}")

        if not self.ass_include_source:
            # Only the row-by-row bilingual layout needs separate rows.
            segments = merge_simultaneous_segments(segments)

        # Keep one HTTPS connection alive across batches and recovery requests.
        # requests.post() alone creates and discards a session on every call.
        with requests.Session() as session:
            self._translation_session = session
            try:
                bilingual_segments = self._translate_segments(
                    segments,
                    source_language=normalized_lang,
                    target_language=target_lang,
                    progress_cb=progress_cb,
                    stream_cb=translation_stream_cb,
                    error_cb=translation_stream_cb,
                    cancel_event=cancel_event,
                )
            finally:
                self._translation_session = None
                self._active_cancel_event = None
        bilingual_srt = media_path.with_suffix(".bilingual.srt")
        # The "bilingual_ass" result key names the playback file in either
        # layout: "<video>.bilingual.ass", or "<video>.zh.srt" without source.
        bilingual_ass = _playback_subtitle_path(media_path, target_lang, self.ass_include_source)
        translation_ass = None
        if not self.ass_include_source:
            write_translation_srt(bilingual_segments, bilingual_ass)
        elif self._source_ass_layout:
            self._source_ass_layout.write(bilingual_segments, bilingual_ass, ass_translation_font())
            translation_ass = media_path.with_suffix(".translation.ass")
            self._source_ass_layout.write(
                bilingual_segments, translation_ass, ass_translation_font(), include_source=False
            )
        else:
            write_bilingual_ass(
                bilingual_segments,
                bilingual_ass,
                play_res=detect_video_play_res(media_path),
            )
        write_srt(bilingual_segments, bilingual_srt)
        _remove_superseded_subtitles(media_path, target_lang, bilingual_ass)

        result = {
            "source_language": source_language,
            "target_language": target_lang,
            "segment_count": len(segments),
            "original_srt": str(original_srt),
            "transcript_source": transcript_source,
            "original_ass": str(media_path.with_suffix(".orig.ass")) if self._source_ass_layout else None,
            "bilingual_srt": str(bilingual_srt),
            "bilingual_ass": str(bilingual_ass),
            "translation_ass": str(translation_ass) if translation_ass else None,
            "translation_model": self.translation_model,
            "translation_backend": self.translation_backend,
            "asr_model": self.asr_model_name,
            "asr_backend": self.asr_backend,
            "whisper_model": self.asr_model_name,
            "whisper_backend": self.asr_backend,
            "usage": dict(self.translation_usage),
            "stage": "completed",
        }

        if progress_cb:
            progress_cb(100, "Completed")

        return result

    # ------------------------------------------------------------------ ASR

    def _resolve_backend(self):
        backend = (self.asr_backend or "faster-whisper").strip().lower()
        if backend in {"whispercpp", "whisper.cpp"}:
            return "whispercpp"
        if backend in {"faster-whisper", "faster_whisper"}:
            return "faster-whisper"
        if backend in {"remote-faster-whisper", "remote_faster_whisper"}:
            return "remote-faster-whisper"
        if backend == "mlx-qwen3-asr":
            return backend
        if backend in {"qwen3-asr", "qwen-asr", "qwen3_asr", "qwen_asr"}:
            return "qwen3-asr"
        if backend in {"reazonspeech-k2", "reazonspeech", "reazon"}:
            return "reazonspeech-k2"
        if backend in {"kotoba-whisper", "kotoba"}:
            return "kotoba-whisper"
        if backend == "openai":
            return "openai"
        if backend == "openrouter":
            return "openrouter"
        if backend == "auto":
            return "whispercpp" if _find_media_tool(self.whisper_cpp_command) else "faster-whisper"
        raise RuntimeError(f"Unsupported ASR_BACKEND: {self.asr_backend}")

    def _transcribe(self, media_path, backend, progress_cb=None, language_hint=None):
        if backend == "whispercpp":
            return self._transcribe_with_whispercpp(media_path, progress_cb, language_hint)
        if backend == "openai":
            return self._transcribe_with_openai(media_path, progress_cb, language_hint)
        if backend == "remote-faster-whisper":
            return self._transcribe_with_remote_faster_whisper(
                media_path, progress_cb, language_hint
            )
        if backend in {"qwen3-asr", "mlx-qwen3-asr"}:
            method = (self._transcribe_with_mlx_qwen3_asr if backend == "mlx-qwen3-asr"
                      else self._transcribe_with_qwen3_asr)
            return _QWEN_EXECUTOR.submit(method, media_path, progress_cb, language_hint).result()
        if backend == "reazonspeech-k2":
            return self._transcribe_with_reazonspeech(media_path, progress_cb, language_hint)
        if backend == "kotoba-whisper":
            return self._transcribe_with_faster_whisper(media_path, progress_cb, language_hint)
        if backend == "openrouter":
            return self._transcribe_with_openrouter(media_path, progress_cb, language_hint)
        return self._transcribe_with_faster_whisper(media_path, progress_cb, language_hint)

    def _transcribe_with_reazonspeech(self, media_path, progress_cb=None, language_hint=None):
        if reazon_load_model is None or reazon_transcribe is None:
            raise RuntimeError(
                "ReazonSpeech K2 is not installed. Install media_subtitler's 'reazon' extra."
            )
        hint = str(language_hint or "auto").strip().lower()
        if hint not in {"auto", "ja", "jpn", "japanese"}:
            raise RuntimeError("ReazonSpeech K2 supports Japanese audio only")
        if not _find_media_tool("ffmpeg"):
            raise RuntimeError("ffmpeg is required to prepare audio for ReazonSpeech")

        with tempfile.TemporaryDirectory(prefix="media-subtitler-reazon-") as temp_dir:
            audio_path = Path(temp_dir) / "audio.wav"
            if progress_cb:
                progress_cb(5, "Extracting audio for ReazonSpeech K2")
            self._extract_audio_mono_16k(media_path, audio_path)
            audio = reazon_audio_from_path(str(audio_path))
            max_chunk_seconds = min(
                30, max(5, int(self.reazon_max_chunk_seconds or 25))
            )
            chunks = self._reazon_speech_chunks(audio, max_chunk_seconds)

            if progress_cb:
                progress_cb(10, "Loading ReazonSpeech K2 v2 (Japanese)")
            model = reazon_load_model(
                device=self._reazon_device(),
                precision=self.reazon_precision,
                language="ja",
            )
            segments = []
            for index, (start_sample, end_sample) in enumerate(chunks):
                if progress_cb:
                    progress = min(55, 10 + int(index / max(1, len(chunks)) * 45))
                    progress_cb(
                        progress,
                        f"ReazonSpeech transcribing chunk {index + 1}/{len(chunks)}",
                    )
                chunk = reazon_audio_from_numpy(
                    audio.waveform[start_sample:end_sample], audio.samplerate
                )
                result = reazon_transcribe(model, chunk)
                offset = start_sample / audio.samplerate
                duration = (end_sample - start_sample) / audio.samplerate
                segments.extend(
                    self._segments_from_reazon_result(result, offset, duration)
                )

        segments = self._repair_mojibake_segments(segments)
        segments = _dedupe_repeated_segments(segments)
        segments = _collapse_degenerate_repeats(segments)
        if progress_cb:
            progress_cb(55, f"ReazonSpeech transcription complete ({len(segments)} segments)")
        return segments, "ja"

    def _reazon_device(self):
        requested = str(self.asr_device or "auto").strip().lower()
        if requested == "mps":
            return "coreml"
        if requested != "auto":
            return requested
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
        import platform
        return "coreml" if platform.system() == "Darwin" else "cpu"

    @staticmethod
    def _reazon_speech_chunks(audio, max_seconds=25):
        import librosa

        sample_rate = audio.samplerate
        max_samples = int(max_seconds * sample_rate)
        max_gap = int(2.0 * sample_rate)
        intervals = librosa.effects.split(
            y=audio.waveform,
            top_db=30,
            frame_length=2048,
            hop_length=512,
        )
        chunks = []
        for interval_start, interval_end in intervals:
            start = int(interval_start)
            end = int(interval_end)
            while end - start > max_samples:
                chunk_end = start + max_samples
                chunks.append([start, chunk_end])
                start = chunk_end
            if (
                chunks
                and start - chunks[-1][1] <= max_gap
                and end - chunks[-1][0] <= max_samples
            ):
                chunks[-1][1] = end
            else:
                chunks.append([start, end])

        if not chunks and len(audio.waveform):
            for start in range(0, len(audio.waveform), max_samples):
                chunks.append([start, min(len(audio.waveform), start + max_samples)])
        return chunks

    @staticmethod
    def _segments_from_reazon_result(result, offset, duration):
        subwords = list(getattr(result, "subwords", []) or [])
        items = []
        for index, subword in enumerate(subwords):
            text = str(getattr(subword, "token", "") or "").replace("▁", " ")
            if not text or text in {"<blk>", "<s>", "</s>"}:
                continue
            chunk_end = offset + duration
            start = min(
                chunk_end, max(offset, offset + float(subword.seconds) - 0.9)
            )
            if index + 1 < len(subwords):
                end = min(
                    chunk_end,
                    max(start, offset + float(subwords[index + 1].seconds) - 0.9),
                )
            else:
                end = chunk_end
            items.append((text, start, end))
        if items:
            return SubtitlePipeline._segments_from_timed_items(items)
        text = str(getattr(result, "text", "") or "").strip()
        if text:
            return [{"start": offset, "end": offset + duration, "text": text}]
        return []

    def _transcribe_with_openrouter(self, media_path, progress_cb=None, language_hint=None):
        import base64

        api_key = self.openrouter_api_key
        if not api_key:
            raise RuntimeError(
                "OpenRouter API key is not set. Set OPENROUTER_API_KEY in config or environment."
            )

        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to prepare audio for OpenRouter")

        chunk_seconds = max(15, int(self.qwen_asr_chunk_seconds or 90))
        with tempfile.TemporaryDirectory(prefix="media-subtitler-openrouter-") as temp_dir:
            temp_dir_path = Path(temp_dir)
            audio_path = temp_dir_path / "audio.wav"
            if progress_cb:
                progress_cb(5, "Extracting audio for OpenRouter")
            self._extract_audio_mono_16k(media_path, audio_path, self.audio_stream_index)
            duration = self._probe_audio_duration(audio_path) or 0.0
            chunk_paths = self._split_audio_chunks(audio_path, temp_dir_path, chunk_seconds)

            url = f"{self.openrouter_base_url.rstrip('/')}/audio/transcriptions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            if self.openrouter_referer:
                headers["HTTP-Referer"] = self.openrouter_referer
            if self.openrouter_app_title:
                headers["X-Title"] = self.openrouter_app_title

            model_name = self.asr_model_name
            # Default to qwen/qwen3-asr-flash-2026-02-10 if not overridden
            if not model_name or model_name == "large-v3":
                model_name = "qwen/qwen3-asr-flash-2026-02-10"

            segments = []
            source_language = language_hint or "unknown"
            for index, chunk_path in enumerate(chunk_paths):
                start = index * chunk_seconds
                end = min(duration, start + chunk_seconds) if duration else start + chunk_seconds
                if progress_cb:
                    progress = min(55, 10 + int(index / max(1, len(chunk_paths)) * 45))
                    progress_cb(progress, f"OpenRouter transcribing chunk {index + 1}/{len(chunk_paths)}")

                with open(chunk_path, "rb") as f:
                    base64_audio = base64.b64encode(f.read()).decode("utf-8")

                payload = {
                    "model": model_name,
                    "response_format": "verbose_json",
                    "timestamp_granularities": ["segment"],
                    "input_audio": {
                        "data": base64_audio,
                        "format": "wav"
                    }
                }
                explicit_language = (
                    language_hint and str(language_hint).strip().lower() != "auto"
                )
                if model_name.startswith("deepgram/"):
                    payload["language"] = language_hint if explicit_language else "multi"
                elif explicit_language:
                    payload["language"] = language_hint

                resp = requests.post(url, headers=headers, json=payload, timeout=600)
                if resp.status_code != 200:
                    try:
                        err = resp.json()
                        msg = err.get("error", {}).get("message", resp.text)
                    except Exception:
                        msg = resp.text
                    raise RuntimeError(
                        f"OpenRouter audio transcription API error ({resp.status_code}): {msg}"
                    )

                resp_payload = resp.json()
                reported_language = resp_payload.get("language")
                if reported_language:
                    source_language = reported_language
                native_segments = resp_payload.get("segments") or []
                for native in native_segments:
                    text = str(native.get("text", "")).strip()
                    if not text:
                        continue
                    native_start = start + float(native.get("start", 0))
                    native_end = min(end, start + float(native.get("end", 0)))
                    if native_end > native_start:
                        segments.append({
                            "start": native_start,
                            "end": native_end,
                            "text": text,
                        })
                if not native_segments:
                    text = str(resp_payload.get("text", "")).strip()
                    segments.extend(self._segments_from_qwen_text(text, start, end))

        segments = self._repair_mojibake_segments(segments)
        segments = _dedupe_repeated_segments(segments)
        segments = _collapse_degenerate_repeats(segments)
        if progress_cb:
            progress_cb(55, f"OpenRouter transcription complete ({len(segments)} segments)")
        return segments, source_language

    def _transcribe_with_mlx_qwen3_asr(self, media_path, progress_cb=None, language_hint=None):
        # Lazy import: MLX is optional and Metal is unavailable on other platforms.
        try:
            from mlx_qwen3_asr import Session, ForcedAligner
        except ImportError as exc:
            raise RuntimeError("Install media_subtitler[mlx-qwen-asr] in nasorg's venv") from exc
        if not self.qwen_asr_forced_aligner:
            raise RuntimeError("MLX subtitle generation requires the Qwen forced aligner")

        def progress(event):
            if self._active_cancel_event is not None and self._active_cancel_event.is_set():
                raise RuntimeError("Subtitle job cancelled")
            if progress_cb:
                progress_cb(10 + int(45 * event.get("progress", 0)),
                            "MLX Qwen3-ASR: " + event.get("event", "transcribing"))

        progress({"event": "loading Qwen3-ASR-1.7B and forced aligner"})
        key = ("mlx", self.qwen_asr_model_name, self.qwen_asr_forced_aligner)
        if key not in _QWEN_MODELS:
            _QWEN_MODELS.clear()
            _QWEN_MODELS[key] = (Session(model=self.qwen_asr_model_name),
                                 ForcedAligner(self.qwen_asr_forced_aligner))
        session, aligner = _QWEN_MODELS[key]
        with tempfile.TemporaryDirectory(prefix="media-subtitler-mlx-") as temp_dir:
            wav = Path(temp_dir) / "audio.wav"
            self._extract_audio_mono_16k(media_path, wav, self.audio_stream_index)
            result = session.transcribe(
                str(wav), language=self._qwen_language_name(language_hint), context="",
                return_timestamps=True, forced_aligner=aligner, on_progress=progress,
            )
        if result.truncated:
            raise RuntimeError("Qwen transcription was truncated; refusing incomplete subtitles")
        items = [(x["text"], float(x["start"]), float(x["end"]))
                 for x in (result.segments or [])]
        segments = self._segments_from_timed_items(items)
        if result.text.strip() and not segments:
            raise RuntimeError("Qwen forced alignment returned no timestamps")
        return segments, result.language or language_hint or "unknown"

    def _transcribe_with_qwen3_asr(self, media_path, progress_cb=None, language_hint=None):
        if Qwen3ASRModel is None or torch is None:
            raise RuntimeError(
                "qwen-asr is not installed. Install it with: pip install qwen-asr"
            )

        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to prepare audio for Qwen3-ASR")

        if not self.qwen_asr_forced_aligner:
            raise RuntimeError("Qwen subtitle generation requires the forced aligner")
        with tempfile.TemporaryDirectory(prefix="media-subtitler-qwen-asr-") as temp_dir:
            audio_path = Path(temp_dir) / "audio.wav"
            if progress_cb:
                progress_cb(5, "Extracting audio for Qwen3-ASR")
            self._extract_audio_mono_16k(media_path, audio_path, self.audio_stream_index)

            if progress_cb:
                progress_cb(10, f"Loading Qwen3-ASR model ({self.qwen_asr_model_name})")

            device = self._qwen_asr_device()
            dtype = self._qwen_asr_dtype(device)
            model_kwargs = {
                "max_inference_batch_size": 1,
                "max_new_tokens": 4096,
                "dtype": dtype,
            }
            if device:
                model_kwargs["device_map"] = device
            if self.qwen_asr_forced_aligner:
                model_kwargs["forced_aligner"] = self.qwen_asr_forced_aligner
                model_kwargs["forced_aligner_kwargs"] = {
                    "dtype": dtype,
                    **({"device_map": device} if device else {}),
                }

            key = ("torch", self.qwen_asr_model_name, self.qwen_asr_forced_aligner, device, str(dtype), id(Qwen3ASRModel))
            if key not in _QWEN_MODELS:
                _QWEN_MODELS.clear()
                _QWEN_MODELS[key] = Qwen3ASRModel.from_pretrained(self.qwen_asr_model_name, **model_kwargs)
            model = _QWEN_MODELS[key]
            if progress_cb:
                progress_cb(10, "Qwen3-ASR transcribing with low-energy audio boundaries")
            result = model.transcribe(
                audio=str(audio_path), language=self._qwen_language_name(language_hint),
                context="", return_time_stamps=True,
            )[0]
            source_language = getattr(result, "language", None) or language_hint or "unknown"
            text = str(getattr(result, "text", "") or "").strip()
            segments = self._segments_from_qwen_timestamps(getattr(result, "time_stamps", None))
            if text and not segments:
                raise RuntimeError("Qwen subtitle generation requires valid forced-alignment timestamps")

        if progress_cb:
            progress_cb(55, f"Qwen3-ASR transcription complete ({len(segments)} segments)")
        return segments, source_language

    @staticmethod
    def _qwen_language_name(language_hint):
        if not language_hint or str(language_hint).strip().lower() == "auto":
            return None
        code = str(language_hint).strip().lower()
        return {
            "ja": "Japanese",
            "jpn": "Japanese",
            "ko": "Korean",
            "kor": "Korean",
            "zh": "Chinese",
            "zh-cn": "Chinese",
            "zh-tw": "Chinese",
            "en": "English",
        }.get(code, language_display_name(code) or None)

    def _qwen_asr_device(self):
        requested = str(self.asr_device or "auto").strip().lower()
        if requested != "auto":
            return requested
        if torch is None:
            return None
        try:
            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            return None
        return None

    def _qwen_asr_dtype(self, device):
        requested = str(self.asr_compute_type or "auto").strip().lower()
        explicit = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(requested)
        if explicit is not None:
            return explicit
        if device and device.startswith("cuda"):
            return torch.bfloat16
        if device == "mps":
            return torch.float16
        return torch.float32

    @staticmethod
    def _segments_from_qwen_timestamps(time_stamps, offset=0.0):
        if not time_stamps:
            return []
        raw_items = getattr(time_stamps, "items", time_stamps)
        items = []
        for item in raw_items:
            get = item.get if isinstance(item, dict) else lambda key: getattr(item, key)
            text = str(get("text") or "")
            try:
                start = float(get("start_time"))
                end = float(get("end_time"))
            except (TypeError, ValueError):
                continue
            if text:
                items.append((text, start, end))
        return SubtitlePipeline._segments_from_timed_items(items, offset)

    @staticmethod
    def _segments_from_timed_items(items, offset=0.0):
        segments = []
        group = []

        def flush():
            if not group:
                return
            text = re.sub(r"\s+", " ", "".join(item[0] for item in group)).strip()
            if text:
                start = offset + group[0][1]
                end = max(start + 0.2, offset + group[-1][2])
                segments.append({"start": start, "end": end, "text": text})
            group.clear()

        for item in items:
            if group:
                current_text = "".join(part[0] for part in group)
                elapsed = item[2] - group[0][1]
                pause = item[1] - group[-1][2]
                if pause >= 0.8 or elapsed > 8.0 or len(current_text) + len(item[0]) > 60:
                    flush()
            group.append(item)
            if re.search(r"[。！？!?][\"'）】]*$", "".join(part[0] for part in group)):
                flush()
        flush()
        return segments

    @staticmethod
    def _qwen_asr_context(media_path):
        # Raw release filenames are not a trusted vocabulary prompt.
        return ""

    @staticmethod
    def _extract_audio_mono_16k(media_path, wav_path, audio_stream_index=None):
        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to prepare audio")
        cmd = [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        if audio_stream_index is not None:
            if isinstance(audio_stream_index, bool) or not isinstance(audio_stream_index, int) or audio_stream_index < 0:
                raise ValueError("audio_stream_index must be a nonnegative integer")
            cmd[-1:-1] = ["-map", f"0:{audio_stream_index}"]
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            msg = (completed.stderr or completed.stdout or "unknown ffmpeg error").strip()
            raise RuntimeError(f"ffmpeg audio extraction failed: {msg[:500]}")

    @staticmethod
    def _probe_audio_duration(audio_path):
        ffprobe_path = _find_media_tool("ffprobe")
        if not ffprobe_path:
            return None
        completed = subprocess.run(
            [
                ffprobe_path,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            return None
        try:
            return float((completed.stdout or "").strip())
        except ValueError:
            return None

    @staticmethod
    def _split_audio_chunks(audio_path, temp_dir_path, chunk_seconds):
        duration = SubtitlePipeline._probe_audio_duration(audio_path)
        if not duration or duration <= chunk_seconds:
            return [audio_path]
        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to split audio")
        chunk_paths = []
        offset = 0.0
        index = 0
        while offset < duration:
            actual = min(chunk_seconds, max(0.1, duration - offset))
            chunk_path = temp_dir_path / f"qwen_chunk_{index:04d}.wav"
            cmd = [
                ffmpeg_path,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{offset:.3f}",
                "-t",
                f"{actual:.3f}",
                "-i",
                str(audio_path),
                "-c:a",
                "pcm_s16le",
                str(chunk_path),
            ]
            completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                msg = (completed.stderr or completed.stdout or "unknown ffmpeg error").strip()
                raise RuntimeError(f"ffmpeg audio chunking failed: {msg[:500]}")
            chunk_paths.append(chunk_path)
            offset += chunk_seconds
            index += 1
        return chunk_paths

    @staticmethod
    def _segments_from_qwen_text(text, start, end):
        text = re.sub(r"\s+", " ", (text or "").strip())
        if not text:
            return []
        parts = [
            part.strip()
            for part in re.split(r"(?<=[。！？!?])\s*", text)
            if part.strip()
        ] or [text]
        total_chars = sum(max(1, len(part)) for part in parts)
        duration = max(0.5, end - start)
        cursor = start
        segments = []
        for index, part in enumerate(parts):
            if index == len(parts) - 1:
                seg_end = end
            else:
                seg_duration = duration * (max(1, len(part)) / total_chars)
                seg_end = min(end, cursor + max(0.5, seg_duration))
            if seg_end <= cursor:
                seg_end = cursor + 0.5
            segments.append({"start": cursor, "end": seg_end, "text": part})
            cursor = seg_end
        return segments

    def _find_embedded_subtitle_stream(self, media_path, language_hint=None, progress_cb=None):
        ffprobe_path = _find_media_tool("ffprobe")
        if not ffprobe_path:
            return None

        cmd = [
            ffprobe_path,
            "-v",
            "error",
            "-probesize",
            "20M",
            "-analyzeduration",
            "20M",
            "-show_entries",
            "program=program_id:program_stream=index:"
            "stream=index,id,codec_name,codec_type,width,height:"
            "stream_tags=language,title:stream_disposition=default,attached_pic",
            "-of",
            "json",
            str(media_path),
        ]
        # Stream discovery on an SMB recording can take longer than on disk.
        # A timeout is inconclusive, so retry without reducing the probe window.
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        except subprocess.TimeoutExpired:
            if progress_cb:
                progress_cb(5, "Subtitle stream probe timed out; retrying with a 180s limit")
            try:
                completed = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Subtitle stream probing timed out after retry (180s)") from exc
        if completed.returncode != 0:
            return None

        try:
            payload = json.loads(completed.stdout or "{}")
        except json.JSONDecodeError:
            return None

        raw_streams = payload.get("streams", [])
        # Broadcast TS can contain both an HD programme and a mobile simulcast.
        # Subtitle order is not programme preference: mobile often comes first.
        videos = [s for s in raw_streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")]
        main_video = max(videos, key=lambda s: (
            int(s.get("width") or 0) * int(s.get("height") or 0),
            int((s.get("disposition") or {}).get("default") or 0),
        ), default=None)
        main_indices = set()
        if main_video is not None:
            for program in payload.get("programs", []):
                indices = {s.get("index") for s in program.get("streams", [])}
                if main_video.get("index") in indices:
                    main_indices.update(indices)

        streams = []
        for stream in raw_streams:
            if main_indices and stream.get("index") not in main_indices:
                continue
            codec_name = str(stream.get("codec_name") or "").strip().lower()
            if codec_name not in TEXT_SUBTITLE_CODECS:
                continue
            tags = stream.get("tags") or {}
            language = str(tags.get("language") or "").strip().lower()
            title = str(tags.get("title") or "").strip()
            index = stream.get("index")
            if index is None:
                continue
            selected = {
                    "index": int(index),
                    "codec": codec_name,
                    "language": language,
                    "title": title,
                    "label": self._format_subtitle_stream_label(index, codec_name, language, title),
            }
            if codec_name == "arib_caption" and stream.get("id") is not None:
                # A TS PID is stable even when probe sizes discover streams in
                # a different order; a numeric stream index is not.
                try:
                    selected["stream_id"] = hex(int(str(stream["id"]), 0))
                except ValueError:
                    pass
                else:
                    selected["label"] += f" / PID {selected['stream_id']}"
            if main_indices and main_video is not None:
                selected["label"] += (
                    f" / main video {main_video.get('width', 0)}x"
                    f"{main_video.get('height', 0)}"
                )
            streams.append(selected)

        if not streams:
            return None

        hint = (language_hint or "").strip().lower()
        if hint:
            hinted = [
                stream
                for stream in streams
                if stream.get("language") == hint
                or stream.get("language", "").split("-", 1)[0] == hint.split("-", 1)[0]
            ]
            if hinted:
                return hinted[0]

        non_target = [
            stream
            for stream in streams
            if stream.get("language") and stream.get("language") != self.target_language
        ]
        return (non_target or streams)[0]

    @staticmethod
    def _format_subtitle_stream_label(index, codec_name, language, title):
        parts = [f"subtitle stream #{index}", codec_name]
        if language:
            parts.append(language)
        if title:
            parts.append(title)
        return " / ".join(parts)

    def _extract_embedded_subtitle(
        self,
        media_path,
        subtitle_stream,
        output_srt,
        progress_cb=None,
        language_hint=None,
    ):
        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to extract embedded subtitles")

        codec_name = str(subtitle_stream.get("codec") or "").strip().lower()
        if codec_name == "arib_caption":
            return self._extract_arib_layout(
                media_path, subtitle_stream, output_srt, progress_cb, language_hint
            )
        output_srt = Path(output_srt)
        is_ass = codec_name in ("ass", "ssa")
        temp_format = "ass" if is_ass else "srt"
        temp_srt = output_srt.with_suffix(f".embedded.tmp.{temp_format}")
        try:
            if progress_cb:
                progress_cb(15, "Extracting embedded subtitles")
            cmd = [
                ffmpeg_path,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                # Broadcast TS files carry ~10 streams (multi-audio + ARIB
                # caption/data); default probesize can miss the caption PID.
                # No -fix_sub_duration here: ARIB uses _extract_arib_layout,
                # and for text tracks it drops the final cue.
                "-analyzeduration",
                "200M",
                "-probesize",
                "200M",
                "-i",
                str(media_path),
                "-map",
                f"0:{subtitle_stream['index']}",
                "-c:s",
                temp_format,
                "-progress",
                "pipe:1",
                str(temp_srt),
            ]
            returncode, output = self._run_ffmpeg_command(
                cmd,
                label="Extracting embedded subtitles",
                progress_cb=progress_cb,
                timeout=self.embedded_subtitle_timeout,
                idle_timeout=self.embedded_subtitle_idle_timeout,
                cancel_event=getattr(self, "_active_cancel_event", None),
            )
            if returncode != 0:
                msg = (output or "unknown ffmpeg error").strip()
                raise RuntimeError(f"ffmpeg subtitle extraction failed: {msg[:500]}")

            segments = clean_extracted_subtitle_segments(
                read_ass_segments(temp_srt) if is_ass else read_srt(temp_srt)
            )
            if not segments:
                raise EmptyEmbeddedSubtitleError("extracted subtitle track was empty")

            write_srt(segments, output_srt)
            source_language = (
                language_hint
                or subtitle_stream.get("language")
                or ("ja" if codec_name == "arib_caption" else "")
                or "unknown"
            )
            return segments, source_language
        finally:
            # Best-effort cleanup. On macOS SMB mounts, unlinking right after
            # ffmpeg exits (or is killed) can raise EBUSY while the server
            # still holds the handle — never let cleanup mask the real error.
            for attempt in range(3):
                try:
                    if temp_srt.exists():
                        temp_srt.unlink()
                    break
                except OSError:
                    if attempt == 2:
                        break
                    time.sleep(0.5)

    @staticmethod
    def _probe_arib_output_ts_offset(ffprobe_path, media_path, subtitle_stream):
        if not ffprobe_path or not Path(media_path).is_file():
            return 0.0
        cmd = [
            ffprobe_path, "-v", "error", "-select_streams", str(subtitle_stream["index"]),
            "-read_intervals", "%+#1", "-show_entries", "format=start_time:packet=pts_time",
            "-of", "json", str(media_path),
        ]
        try:
            completed = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30, check=False,
            )
            if completed.returncode != 0:
                return 0.0
            payload = json.loads(completed.stdout or "{}")
            program_start = float(payload.get("format", {}).get("start_time"))
            first_packet = float(payload["packets"][0]["pts_time"])
            return max(0.0, first_packet - program_start)
        except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError):
            return 0.0

    def _extract_arib_layout(self, media_path, subtitle_stream, output_srt,
                             progress_cb=None, language_hint=None):
        from media_subtitler.ass_layout import (
            CACHE_MARKER,
            EmptyAribLayoutError,
            read_arib_ass,
        )

        if not self._ffmpeg_has_decoder("libaribcaption"):
            raise RuntimeError(
                "This ffmpeg build cannot decode arib_caption with preserved layout. "
                "Install FFmpeg with libaribcaption support, then run translation again."
            )
        if progress_cb:
            progress_cb(15, "Extracting ARIB captions with their original positions and styles")
        with tempfile.TemporaryDirectory(prefix="media-subtitler-arib-") as temp_dir:
            temp_ass = Path(temp_dir) / "captions.ass"
            stream_map = (
                f"0:i:{subtitle_stream['stream_id']}"
                if subtitle_stream.get("stream_id") else f"0:{subtitle_stream['index']}"
            )
            output_ts_offset = self._probe_arib_output_ts_offset(
                _find_media_tool("ffprobe"), media_path, subtitle_stream,
            )
            cmd = [
                _find_media_tool("ffmpeg"), "-y", "-nostdin", "-hide_banner",
                "-loglevel", "error", "-fix_sub_duration", "-c:s", "libaribcaption",
                "-analyzeduration", "200M", "-probesize", "200M", "-i", str(media_path),
                "-map", stream_map, "-c:s", "ass",
            ]
            if output_ts_offset > 0:
                cmd.extend(["-output_ts_offset", f"{output_ts_offset:.6f}"])
            cmd.extend(["-progress", "pipe:1", str(temp_ass)])
            returncode, output = self._run_ffmpeg_command(
                cmd, label="Extracting positioned ARIB subtitles", progress_cb=progress_cb,
                timeout=self.embedded_subtitle_timeout,
                idle_timeout=self.embedded_subtitle_idle_timeout,
                cancel_event=getattr(self, "_active_cancel_event", None),
            )
            if returncode != 0:
                raise RuntimeError(f"ffmpeg subtitle extraction failed: {(output or '')[:500]}")
            try:
                layout = read_arib_ass(temp_ass)
            except EmptyAribLayoutError as exc:
                raise EmptyEmbeddedSubtitleError(str(exc)) from exc
            layout.stream_index = int(subtitle_stream["index"])
            segments = layout.segments()
            ffprobe_path = _find_media_tool("ffprobe")
            media_duration = (
                self._probe_media_duration(ffprobe_path, media_path)
                if ffprobe_path else 0.0
            )
            last_caption_end = max(
                (float(segment.get("end") or 0.0) for segment in segments),
                default=0.0,
            )
            if media_duration and last_caption_end < media_duration / 2:
                raise EmptyEmbeddedSubtitleError(
                    "incomplete ARIB captions: last caption ends at "
                    f"{format_srt_timestamp(last_caption_end)} in a "
                    f"{format_srt_timestamp(media_duration)} recording"
                )
            original_ass = Path(output_srt).with_suffix(".ass")
            document = temp_ass.read_text(encoding="utf-8-sig")
            document = document.replace(
                "[Script Info]", "[Script Info]\n" + CACHE_MARKER
                + f"\n; Source stream index: {layout.stream_index}", 1
            )
            original_ass.write_text(document, encoding="utf-8-sig")
            write_srt(segments, output_srt)
        self._source_ass_layout = layout
        return segments, language_hint or subtitle_stream.get("language") or "ja"

    @staticmethod
    def _ffmpeg_has_decoder(codec_name):
        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            return False

        completed = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-decoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            return False

        pattern = re.compile(rf"^\s*\S+\s+{re.escape(codec_name)}\b", re.MULTILINE)
        return bool(pattern.search(completed.stdout or ""))

    @staticmethod
    def _ffmpeg_has_arib_caption_decoder():
        return (
            SubtitlePipeline._ffmpeg_has_decoder("arib_caption")
            or SubtitlePipeline._ffmpeg_has_decoder("libaribcaption")
        )

    @staticmethod
    def _run_ffmpeg_command(
        cmd,
        *,
        label="Running ffmpeg",
        progress_cb=None,
        timeout=0,
        idle_timeout=0,
        cancel_event=None,
    ):
        """Run ffmpeg while pulsing progress so long media jobs don't look stuck."""
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        started = time.monotonic()
        last_pulse = 0.0
        last_output_activity = started
        last_output_size = -1
        output_lines = []
        output_path = Path(cmd[-1]) if cmd else None
        line_queue = queue.Queue()

        def read_output():
            try:
                for line in proc.stdout:  # type: ignore[union-attr]
                    line_queue.put(line)
            finally:
                line_queue.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()

        def pulse(message):
            nonlocal last_pulse
            now = time.monotonic()
            if progress_cb and now - last_pulse >= 2:
                progress_cb(None, message)
                last_pulse = now

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.kill()
                    proc.wait(timeout=5)
                    return 130, "cancelled"

                if timeout and time.monotonic() - started > timeout:
                    proc.kill()
                    proc.wait(timeout=5)
                    return 124, f"{label} timed out after {timeout}s"

                now = time.monotonic()
                if output_path is not None and output_path.exists():
                    try:
                        output_size = output_path.stat().st_size
                    except OSError:
                        output_size = last_output_size
                    if output_size != last_output_size:
                        last_output_size = output_size
                        last_output_activity = now

                if idle_timeout and now - last_output_activity > idle_timeout:
                    proc.kill()
                    proc.wait(timeout=5)
                    return 125, f"{label} made no output for {idle_timeout}s"

                elapsed = int(now - started)
                if elapsed and elapsed % 10 == 0:
                    pulse(f"{label}: still running ({elapsed}s elapsed)")

                try:
                    line = line_queue.get(timeout=0.2)
                except queue.Empty:
                    line = ""
                if line is None:
                    proc.wait(timeout=5)
                    break
                if line:
                    line = line.strip()
                    if line:
                        output_lines.append(line)
                        # Any ffmpeg stdout chatter (progress blocks print
                        # out_time=N/A for subtitle-only outputs) proves the
                        # process is alive — count it as activity, not just
                        # output-file growth, which stalls for sparse captions.
                        last_output_activity = now
                    if line.startswith("out_time="):
                        pulse(f"{label}: {line.split('=', 1)[1]}")
                    elif line.startswith("out_time_ms="):
                        try:
                            seconds = int(line.split("=", 1)[1]) / 1_000_000
                            pulse(f"{label}: {format_srt_timestamp(seconds)}")
                        except ValueError:
                            pass
                    elif line.startswith("progress="):
                        pulse(f"{label}: {line.split('=', 1)[1]}")
                    continue

                returncode = proc.poll()
                if returncode is not None:
                    break
        finally:
            if proc.stdout:
                proc.stdout.close()
            reader.join(timeout=2)

        return proc.returncode, "\n".join(output_lines[-20:])

    def _transcribe_with_remote_faster_whisper(self, media_path, progress_cb=None, language_hint=None):
        server_url = (self.remote_whisper_base_url or "").rstrip("/")
        if not server_url:
            raise RuntimeError(
                "Remote faster-whisper is selected but no server URL is set. "
                "Set GPU_BASE_URL=http://<gpu-pc-ip> or REMOTE_WHISPER_BASE_URL=http://<host>:5051."
            )

        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to prepare audio for remote faster-whisper")

        with tempfile.TemporaryDirectory(prefix="media-subtitler-remote-") as temp_dir:
            temp_dir_path = Path(temp_dir)
            wav_path = temp_dir_path / "audio.wav"

            if progress_cb:
                progress_cb(5, "Extracting audio for remote faster-whisper")

            cmd = [
                ffmpeg_path,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(media_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav_path),
            ]
            completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg audio extraction failed: {(completed.stderr or completed.stdout or '')[:500]}"
                )

            size_mb = wav_path.stat().st_size / (1024 * 1024)
            if progress_cb:
                progress_cb(10, f"Uploading {size_mb:.1f} MB audio to {server_url}")

            data = {}
            if language_hint:
                data["language"] = language_hint
            with open(wav_path, "rb") as f:
                resp = requests.post(
                    f"{server_url}/transcribe",
                    data=data,
                    files={"audio": (wav_path.name, f, "audio/wav")},
                    timeout=900,
                )
            if resp.status_code != 200:
                try:
                    msg = resp.json().get("error", resp.text)
                except Exception:
                    msg = resp.text
                raise RuntimeError(
                    f"Remote faster-whisper error ({resp.status_code}): {msg[:500]}"
                )

        payload = resp.json()
        segments = []
        for seg in payload.get("segments", []):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            segments.append(
                {
                    "start": float(seg.get("start", 0)),
                    "end": float(seg.get("end", 0)),
                    "text": text,
                }
            )
            if progress_cb:
                progress = min(55, 10 + int(len(segments) / 200 * 45))
                progress_cb(progress, f"Remote transcribing ({len(segments)} segments)")

        source_language = payload.get("language", language_hint or "unknown")
        segments = self._repair_mojibake_segments(segments)
        segments = _dedupe_repeated_segments(segments)
        segments = _collapse_degenerate_repeats(segments)
        if progress_cb:
            elapsed = payload.get("elapsed_seconds")
            progress_cb(
                55,
                f"Remote transcription complete ({len(segments)} segments"
                f"{', ' + str(elapsed) + 's' if elapsed else ''})",
            )
        return segments, source_language

    def _transcribe_with_faster_whisper(self, media_path, progress_cb=None, language_hint=None):
        if WhisperModel is None:
            raise RuntimeError(
                "faster-whisper is not installed. Install dependencies or set WHISPER_BACKEND=whispercpp."
            )

        if progress_cb:
            progress_cb(5, "Loading faster-whisper model")

        model = WhisperModel(
            self.whisper_model_name,
            device=self.whisper_device,
            compute_type=self.whisper_compute_type,
        )

        if progress_cb:
            progress_cb(10, "Transcribing audio")

        kwargs = {
            "vad_filter": True,
            # Hallucination-loop mitigations: when condition_on_previous_text is
            # True (the default), the decoder feeds its own previous output back
            # in, which on quiet/noisy audio causes the model to lock onto a
            # single phrase and emit it for hundreds of segments in a row.
            "condition_on_previous_text": False,
            "no_repeat_ngram_size": 3,
            "repetition_penalty": 1.05,
            "compression_ratio_threshold": 2.4,
        }
        if language_hint and str(language_hint).strip().lower() != "auto":
            kwargs["language"] = language_hint

        raw_segments, info = model.transcribe(str(media_path), **kwargs)
        segments = []
        prev_text = None
        repeat_count = 0
        for segment in raw_segments:
            text = segment.text.strip()
            if not text:
                continue
            if text == prev_text:
                repeat_count += 1
                # Drop runs of >2 consecutive identical segments — these are
                # almost always Whisper hallucination loops, not real dialogue.
                if repeat_count >= 2:
                    continue
            else:
                repeat_count = 0
                prev_text = text
            segments.append(
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": text,
                }
            )
            if progress_cb:
                progress = min(55, 10 + int(len(segments) / 200 * 45))
                progress_cb(progress, f"Transcribing ({len(segments)} segments)")

        return segments, getattr(info, "language", language_hint or "unknown")

    @staticmethod
    def _run_whispercpp_command(cmd, cancel_event):
        """Drain whisper-cli output while allowing a job restart to stop it."""
        if cancel_event is None:
            return subprocess.run(cmd, capture_output=True, check=False)
        if cancel_event.is_set():
            raise RuntimeError("cancelled")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            while True:
                try:
                    stdout, stderr = proc.communicate(timeout=0.25)
                    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    if cancel_event.is_set():
                        proc.kill()
                        proc.communicate()
                        raise RuntimeError("cancelled") from None

    def _transcribe_with_whispercpp(self, media_path, progress_cb=None, language_hint=None):
        command_path = _find_media_tool(self.whisper_cpp_command)
        if not command_path:
            raise RuntimeError(
                f"whisper.cpp CLI not found: {self.whisper_cpp_command}. Install whisper.cpp or set WHISPER_CPP_COMMAND to the full whisper-cli path."
            )

        model_path = self._resolve_whispercpp_model_path(media_path)

        with tempfile.TemporaryDirectory(prefix="media-subtitler-") as temp_dir:
            temp_dir_path = Path(temp_dir)
            wav_path = temp_dir_path / "input.wav"
            output_base = temp_dir_path / "transcription"

            if progress_cb:
                progress_cb(5, "Extracting audio for whisper.cpp")

            self._extract_audio_for_whispercpp(
                media_path,
                wav_path,
                progress_cb=progress_cb,
                cancel_event=getattr(self, "_active_cancel_event", None),
            )

            if progress_cb:
                progress_cb(10, f"Running whisper.cpp ({self.whisper_model_name})")

            effective_hint = (language_hint or "").strip().lower()
            if effective_hint in ("", "auto"):
                voted = self._detect_language_vote_whispercpp(
                    wav_path,
                    model_path,
                    progress_cb=progress_cb,
                    cancel_event=getattr(self, "_active_cancel_event", None),
                )
                if voted:
                    effective_hint = voted

            cmd = [
                command_path,
                "-m",
                str(model_path),
                "-f",
                str(wav_path),
                "-ojf",
                "-of",
                str(output_base),
                "-l",
                effective_hint or "auto",
                "-np",
                # --- Hallucination-loop mitigations (matches faster-whisper). ---
                # Don't carry previous text as context; this is the main cause
                # of whisper getting stuck repeating one phrase for hundreds
                # of segments on quiet/noisy audio.
                "-mc", "0",
                # Suppress non-speech tokens (music/silence markers) which
                # often trigger the loop.
                "-sns",
                # Tighten the entropy threshold so a low-entropy (repetitive)
                # decode triggers temperature fallback / segment skip.
                "-et", "2.4",
                "-lpt", "-1.0",
            ]
            if self.whisper_cpp_threads > 0:
                cmd.extend(["-t", str(self.whisper_cpp_threads)])

            completed = self._run_whispercpp_command(cmd, self._active_cancel_event)
            if completed.returncode != 0:
                stderr = (
                    completed.stderr.decode("utf-8", errors="replace").strip()
                    or completed.stdout.decode("utf-8", errors="replace").strip()
                    or "unknown whisper.cpp error"
                )
                raise RuntimeError(f"whisper.cpp failed: {stderr}")

            json_path = output_base.with_suffix(".json")
            if not json_path.exists():
                raise RuntimeError(f"whisper.cpp did not produce JSON output: {json_path}")

            payload = self._load_json_with_fallback(json_path)
            transcription = payload.get("transcription", [])
            segments = []
            for item in transcription:
                offsets = item.get("offsets", {}) if isinstance(item, dict) else {}
                text = str(item.get("text", "")).strip() if isinstance(item, dict) else ""
                start_ms = offsets.get("from")
                end_ms = offsets.get("to")
                if start_ms is None or end_ms is None or not text:
                    continue
                segments.append(
                    {
                        "start": float(start_ms) / 1000.0,
                        "end": float(end_ms) / 1000.0,
                        "text": text,
                    }
                )
                if progress_cb:
                    progress = min(55, 10 + int(len(segments) / 200 * 45))
                    progress_cb(progress, f"Transcribing ({len(segments)} segments)")

            source_language = payload.get("result", {}).get("language", language_hint or "unknown")
            segments = self._repair_mojibake_segments(segments)
            segments = _dedupe_repeated_segments(segments)
            segments = _collapse_degenerate_repeats(segments)
            return segments, source_language

    @staticmethod
    def _load_json_with_fallback(json_path):
        # whisper.cpp output may not be UTF-8 on macOS/Japanese locale setups.
        raw_bytes = Path(json_path).read_bytes()
        encodings = [
            "utf-8",
            "utf-8-sig",
            "cp932",
            "shift_jis",
            "cp949",
            "euc-kr",
            "latin-1",
        ]
        # Try the locale's encoding early only if it can hold CJK text. A
        # Western one such as cp1252 decodes almost any bytes, so it would turn
        # Japanese or Korean output into mojibake instead of failing.
        preferred = getpreferredencoding(False) or "utf-8"
        try:
            "中".encode(preferred)
            encodings.insert(2, preferred)
        except (LookupError, UnicodeEncodeError):
            encodings.insert(-1, preferred)
        tried = set()

        for encoding in encodings:
            if not encoding or encoding in tried:
                continue
            tried.add(encoding)
            try:
                return json.loads(raw_bytes.decode(encoding))
            except (LookupError, UnicodeDecodeError, json.JSONDecodeError):
                continue

        # Last resort: handle a UTF-8 BOM without relying on the optional
        # encodings.utf_8_sig module, which can be missing in packaged builds.
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raw_bytes = raw_bytes[3:]
        return json.loads(raw_bytes.decode("utf-8", errors="replace"))

    @staticmethod
    def _repair_mojibake_text(text):
        if not text:
            return text

        suspicious_chars = sum(
            text.count(char)
            for char in ("ã", "å", "ç", "æ", "è", "é", "ê", "ë", "ì", "í", "î", "ï", "ð")
        )
        if suspicious_chars < 2:
            return text

        try:
            repaired = text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            return text

        if SubtitlePipeline._count_cjk_chars(repaired) > SubtitlePipeline._count_cjk_chars(text):
            return repaired
        return text

    @staticmethod
    def _repair_mojibake_segments(segments):
        """Detect mojibake at the corpus level and repair every segment uniformly.

        Per-segment heuristics can't see whether a short line like 'おお' is
        correct or coincidentally mojibake-free. Decide once for the whole
        job: if a meaningful share of segments contain Latin-1-decoded UTF-8,
        repair every segment that round-trips cleanly. This handles JA/KO
        and any other CJK content produced by whisper.cpp on systems that
        emit non-UTF-8 JSON.
        """
        if not segments:
            return segments

        suspicious_marker_chars = ("ã", "å", "ç", "æ", "è", "é", "ê", "ë", "ì", "í", "î", "ï", "ð")
        affected = 0
        for seg in segments:
            text = seg.get("text", "") or ""
            if any(c in text for c in suspicious_marker_chars):
                affected += 1
        # If at least 5% of segments contain mojibake markers, treat the
        # whole job as mojibake. Tiny diagnostic clips may only have one
        # segment, so the minimum threshold must stay at one.
        threshold = max(1, int(len(segments) * 0.05))
        if affected < threshold:
            return segments

        repaired_count = 0
        for seg in segments:
            text = seg.get("text", "") or ""
            if not text:
                continue
            try:
                raw = text.encode("latin-1")
            except UnicodeError:
                continue
            try:
                repaired = raw.decode("utf-8")
            except UnicodeDecodeError:
                # Tail of the segment may have been truncated mid-byte (SRT
                # line wrapping). Drop the trailing partial bytes instead of
                # giving up entirely.
                repaired = raw.decode("utf-8", errors="ignore")
            # Only swap if the repaired version has at least as many CJK
            # characters as the original; this prevents corrupting lines that
            # happen to already be valid UTF-8 (e.g. ASCII phone numbers).
            if SubtitlePipeline._count_cjk_chars(repaired) >= SubtitlePipeline._count_cjk_chars(text):
                if repaired != text:
                    seg["text"] = repaired
                    repaired_count += 1
        return segments

    @staticmethod
    def _count_cjk_chars(text):
        total = 0
        for char in text:
            codepoint = ord(char)
            # Hiragana/katakana
            if 0x3040 <= codepoint <= 0x30FF:
                total += 1
            # CJK unified ideographs
            elif 0x4E00 <= codepoint <= 0x9FFF:
                total += 1
            # Hangul syllables
            elif 0xAC00 <= codepoint <= 0xD7A3:
                total += 1
            # Hangul jamo
            elif 0x1100 <= codepoint <= 0x11FF:
                total += 1
        return total

    def _resolve_whispercpp_model_path(self, media_path):
        if self.whisper_cpp_model_path:
            model_path = Path(self.whisper_cpp_model_path).expanduser()
            if model_path.exists():
                return model_path.resolve()
            raise RuntimeError(f"WHISPER_CPP_MODEL_PATH not found: {model_path}")

        model_candidates = []
        model_name = self.whisper_model_name
        if model_name.endswith(".bin"):
            model_candidates.append(Path(model_name).expanduser())
        else:
            model_candidates.extend(
                [
                    Path("models") / f"ggml-{model_name}.bin",
                    Path(media_path).parent / f"ggml-{model_name}.bin",
                    self.media_dir / f"ggml-{model_name}.bin",
                    Path.home() / ".cache" / "media_subtitler" / "models" / f"ggml-{model_name}.bin",
                ]
            )

        for candidate in model_candidates:
            expanded = candidate.expanduser()
            if expanded.exists():
                return expanded.resolve()

        searched = ", ".join(str(path) for path in model_candidates)
        raise RuntimeError(
            "whisper.cpp model not found. Set WHISPER_CPP_MODEL_PATH or place the model at one of: "
            f"{searched}"
        )

    def _extract_audio_for_whispercpp(
        self,
        media_path,
        wav_path,
        progress_cb=None,
        cancel_event=None,
    ):
        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to prepare audio for whisper.cpp")

        cmd = [
            ffmpeg_path,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-i",
            str(media_path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-progress",
            "pipe:1",
            str(wav_path),
        ]
        returncode, output = self._run_ffmpeg_command(
            cmd,
            label="Extracting audio for whisper.cpp",
            progress_cb=progress_cb,
            timeout=600,
            cancel_event=cancel_event,
        )
        if returncode != 0:
            raise RuntimeError(
                f"ffmpeg audio extraction failed: {(output or 'unknown ffmpeg error')[:500]}"
            )

    def _detect_language_vote_whispercpp(
        self, wav_path, model_path, progress_cb=None, cancel_event=None
    ):
        """Vote on the spoken language by auto-detecting on windows across
        the extracted WAV.

        whisper.cpp's own auto-detect inspects only the first ~30 s, which
        broadcast intros (music, sparse dialogue) can mislead; once the
        language token is wrong, whisper *translates* the whole file into
        English instead of failing. Sampling several windows and taking the
        majority makes ``auto`` reliable for mixed ja/ko libraries.

        Returns a language code, or None when no window produced a usable
        detection (the caller then keeps whisper's single-window auto mode).
        """
        ffmpeg_path = _find_media_tool("ffmpeg")
        ffprobe_path = _find_media_tool("ffprobe")
        command_path = _find_media_tool(self.whisper_cpp_command)
        if not (ffmpeg_path and ffprobe_path and command_path):
            return None

        duration = self._probe_media_duration(ffprobe_path, wav_path)
        offsets = _language_vote_offsets(duration)
        if not offsets:
            return None

        votes = []
        with tempfile.TemporaryDirectory(prefix="media-subtitler-langvote-") as temp_dir:
            for index, offset in enumerate(offsets, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    return None
                clip_path = Path(temp_dir) / f"window-{index}.wav"
                slice_cmd = [
                    ffmpeg_path, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{offset:.3f}",
                    "-t", str(int(_LANGUAGE_VOTE_WINDOW_S)),
                    "-i", str(wav_path),
                    "-c:a", "pcm_s16le",
                    str(clip_path),
                ]
                returncode, _ = self._run_ffmpeg_command(
                    slice_cmd,
                    label="Sampling audio for language vote",
                    timeout=120,
                    cancel_event=cancel_event,
                )
                if returncode != 0 or not clip_path.exists():
                    votes.append(None)
                    continue

                detect_base = Path(temp_dir) / f"window-{index}"
                detect_cmd = [
                    command_path, "-m", str(model_path),
                    "-f", str(clip_path),
                    "-l", "auto", "-dl",
                    # -dl exits right after detecting; -ojf makes it write the
                    # result as JSON. Parse that (not the console log — the
                    # auto-detected line is suppressed by -np in some builds).
                    "-ojf", "-of", str(detect_base),
                    "-np",
                ]
                if self.whisper_cpp_threads > 0:
                    detect_cmd.extend(["-t", str(self.whisper_cpp_threads)])
                completed = self._run_whispercpp_command(detect_cmd, cancel_event)
                vote = None
                json_path = detect_base.with_suffix(".json")
                if completed.returncode == 0 and json_path.exists():
                    try:
                        payload = json.loads(
                            json_path.read_text(encoding="utf-8", errors="replace")
                        )
                        vote = (payload.get("result") or {}).get("language")
                    except ValueError:
                        vote = None
                votes.append((vote or "").strip().lower() or None)
                if progress_cb:
                    progress_cb(
                        None,
                        f"Language vote {index}/{len(offsets)}: "
                        f"{votes[-1] or '?'} (@{int(offset)}s)",
                    )

        winner = _tally_language_votes(votes)
        if progress_cb:
            detail = ", ".join(vote or "?" for vote in votes)
            if winner:
                progress_cb(None, f"Language vote: {winner} [{detail}]")
            else:
                progress_cb(
                    None, "Language vote: no result; using whisper auto-detect"
                )
        return winner

    @staticmethod
    def _probe_media_duration(ffprobe_path, media_path):
        """Duration in seconds via ffprobe; 0.0 when it cannot be determined."""
        try:
            completed = subprocess.run(
                [ffprobe_path, "-v", "error", "-show_entries", "format=duration",
                 "-of", "json", str(media_path)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            payload = json.loads(completed.stdout or "{}")
            return float(payload.get("format", {}).get("duration") or 0.0)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0.0

    @staticmethod
    def _run_ffmpeg_progress(cmd, *, label: str = "Extracting audio", progress_cb=None):
        """Run ffmpeg and stream progress messages from stderr/stdout.

        ffmpeg prints lines like ``size=  1234kB time=00:02:30.00 ...``
        to stderr. We parse the ``time=`` field and pulse it through
        *progress_cb* so the UI doesn't look frozen during a long extract.
        """
        import re

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        time_re = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
        last_msg = ""

        def _reader():
            nonlocal last_msg
            for line in proc.stdout:  # type: ignore[union-attr]
                m = time_re.search(line)
                if m:
                    h, mi, s = m.groups()
                    last_msg = f"{label}: {h}:{mi}:{s[:5]}"
                    if progress_cb:
                        progress_cb(None, last_msg)

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()
        proc.wait()
        reader.join(timeout=2)
        return proc.returncode, last_msg

    def _transcribe_with_openai(self, media_path, progress_cb=None, language_hint=None):
        api_key = self.openai_api_key
        if not api_key:
            raise RuntimeError(
                "OpenAI API key is not set. Set OPENAI_API_KEY in config or environment."
            )

        if progress_cb:
            progress_cb(5, "Preparing audio for OpenAI Whisper API")

        ffmpeg_path = _find_media_tool("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required to prepare audio for OpenAI API")

        max_bytes = 25 * 1024 * 1024

        with tempfile.TemporaryDirectory(prefix="media-subtitler-openai-") as temp_dir:
            temp_dir_path = Path(temp_dir)
            audio_path = temp_dir_path / "audio.mp3"

            # Extract audio to MP3 at 24 kbps mono to stay under the 25 MB limit.
            cmd = [
                ffmpeg_path,
                "-y",
                "-i",
                str(media_path),
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "24k",
                str(audio_path),
            ]
            if progress_cb:
                progress_cb(6, "Extracting audio from video...")
            rc, _ = self._run_ffmpeg_progress(
                cmd, label="Extracting audio", progress_cb=progress_cb
            )
            if rc != 0:
                raise RuntimeError("ffmpeg audio extraction failed")

            # Re-compress at a lower bitrate if still too large.
            if audio_path.stat().st_size > max_bytes:
                if progress_cb:
                    progress_cb(7, "Compressing audio further for OpenAI API")
                compressed_path = temp_dir_path / "audio_compressed.mp3"
                cmd = [
                    ffmpeg_path,
                    "-y",
                    "-i",
                    str(audio_path),
                    "-vn",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-b:a",
                    "16k",
                    str(compressed_path),
                ]
                if progress_cb:
                    progress_cb(7, "Re-compressing audio...")
                rc, _ = self._run_ffmpeg_progress(
                    cmd, label="Re-compressing audio", progress_cb=progress_cb
                )
                if rc != 0:
                    raise RuntimeError("ffmpeg re-compression failed")
                if compressed_path.stat().st_size > max_bytes:
                    raise RuntimeError(
                        f"Audio file is too large even after compression "
                        f"({compressed_path.stat().st_size / 1e6:.1f} MB > 25 MB). "
                        "Consider splitting the media into smaller files."
                    )
                audio_path = compressed_path

            audio_size_mb = audio_path.stat().st_size / (1024 * 1024)
            if progress_cb:
                progress_cb(8, f"Audio ready ({audio_size_mb:.1f} MB), uploading to OpenAI Whisper API")

            url = "https://api.openai.com/v1/audio/transcriptions"
            data = {
                "model": "whisper-1",
                "response_format": "verbose_json",
            }
            if language_hint:
                data["language"] = language_hint

            if progress_cb:
                progress_cb(10, "Waiting for OpenAI Whisper API (this may take 2–5 min for a full media file)...")

            # Pulse a heartbeat message every 10 s so the UI doesn't look frozen
            # while requests.post blocks on the upload + server-side processing.
            _heartbeat_done = threading.Event()
            def _heartbeat():
                for _ in range(30):
                    _heartbeat_done.wait(10)
                    if _heartbeat_done.is_set():
                        break
                    if progress_cb:
                        progress_cb(10, "Still waiting for OpenAI Whisper API...")
            _heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
            _heartbeat_thread.start()

            with open(audio_path, "rb") as f:
                files = {"file": (audio_path.name, f, "audio/mpeg")}
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    data=data,
                    files=files,
                    timeout=600,
                )

            _heartbeat_done.set()

            if progress_cb:
                progress_cb(50, "Received response from OpenAI Whisper API")

            if resp.status_code != 200:
                try:
                    err = resp.json()
                    msg = err.get("error", {}).get("message", resp.text)
                except Exception:
                    msg = resp.text
                raise RuntimeError(
                    f"OpenAI Whisper API error ({resp.status_code}): {msg}"
                )

            if progress_cb:
                progress_cb(55, "Parsing OpenAI transcription response")

            payload = resp.json()
            segments = []
            for seg in payload.get("segments", []):
                text = str(seg.get("text", "")).strip()
                if not text:
                    continue
                segments.append(
                    {
                        "start": float(seg.get("start", 0)),
                        "end": float(seg.get("end", 0)),
                        "text": text,
                    }
                )

            source_language = payload.get("language", language_hint or "unknown")
            segments = self._repair_mojibake_segments(segments)
            segments = _dedupe_repeated_segments(segments)
            segments = _collapse_degenerate_repeats(segments)
            return segments, source_language

    # --------------------------------------------------------------- translation

    def _translate_segments(
        self,
        segments,
        source_language,
        target_language=None,
        progress_cb=None,
        stream_cb=None,
        error_cb=None,
        cancel_event=None,
    ):
        target_lang = (target_language or self.target_language)
        # Stash for low-level HTTP retry loop to honor cancellation.
        self._active_cancel_event = cancel_event
        bilingual_segments = []
        total = len(segments)
        chunks = [
            segments[i : i + self.translation_chunk_size]
            for i in range(0, total, self.translation_chunk_size)
        ]

        def emit(line):
            if stream_cb:
                stream_cb(line if line.endswith("\n") else line + "\n")

        emit(
            f"Translating {total} lines via {self.translation_backend}/{self.translation_model} "
            f"(chunk size {self.translation_chunk_size})"
        )

        glossary = []
        if len(chunks) > 1 and self.translation_backend not in ("ollama", "lmstudio"):
            glossary = self._build_glossary(segments, source_language, target_lang, emit)

        for chunk_index, chunk in enumerate(chunks):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Translation cancelled by user")

            texts = [_text_for_translation(s["text"]) for s in chunk]
            next_start = (chunk_index + 1) * self.translation_chunk_size
            context = {
                **({"glossary": glossary} if glossary else {}),
                "before": [
                    {"source": _text_for_translation(s["source_text"]), "target": s["target_text"]}
                    for s in bilingual_segments[-TRANSLATION_CONTEXT_BEFORE:]
                ],
                "after": [
                    _text_for_translation(s["text"])
                    for s in segments[next_start:next_start + TRANSLATION_CONTEXT_AFTER]
                ],
            }
            emit(f"--- chunk {chunk_index + 1}/{len(chunks)} ({len(texts)} lines) ---")

            try:
                translations = self._translate_with_recovery(
                    texts,
                    source_language=source_language,
                    target_language=target_lang,
                    stream_cb=None,  # raw token streaming would flood the log
                    error_cb=emit,
                    context=context,
                )
            except RateLimitError as exc:
                emit(f"  \u26a0 aborting translation: {exc}")
                raise
            except FatalTranslationError as exc:
                emit(f"  \u26a0 aborting translation: {exc}")
                raise

            empty_targets = sum(1 for t in translations if not t.get("target", "").strip())
            if empty_targets:
                emit(
                    f"  \u26a0 {empty_targets}/{len(translations)} responses had no 'target' field "
                    "(falling back to source text — check model response format / JSON support)"
                )

            unchanged = 0
            for original, translated in zip(chunk, translations):
                src = original["text"].strip()
                target_text = "\n".join(
                    line.strip() for line in translated.get("target", "").splitlines()
                    if line.strip()
                ) or src
                if target_text == src:
                    unchanged += 1
                bilingual_segments.append(
                    {
                        "start": original["start"],
                        "end": original["end"],
                        "source_text": src,
                        "target_text": target_text,
                        "text": f"{src}\n{target_text}",
                        **({"ass_row": original["ass_row"]} if "ass_row" in original else {}),
                    }
                )
                # Emit a compact preview line; truncate long subtitles.
                emit(f"  {_truncate(src, 60)}  \u2192  {_truncate(target_text, 80)}")

            if unchanged and unchanged == len(chunk):
                emit(
                    f"  \u26a0 model returned identical text for all {len(chunk)} lines "
                    "in this chunk (translation may not be working)"
                )
            elif unchanged:
                emit(f"  \u26a0 {unchanged}/{len(chunk)} lines unchanged in this chunk")

            if progress_cb:
                completed = min(total, (chunk_index + 1) * self.translation_chunk_size)
                progress = 60 + int((completed / total) * 35)
                progress_cb(progress, f"Translating ({completed}/{total})")

        return bilingual_segments

    def _build_glossary(self, segments, source_language, target_lang, emit):
        """Read the whole script once and fix how names and terms are translated.

        Batches only see a few neighbouring captions, so without this the same
        form of address drifts between translations over a film. Best effort:
        translation goes ahead without a glossary when the request fails.
        """
        source_name = self._describe_source_language(source_language)
        target_name = LANGUAGE_NAMES.get(target_lang, target_lang)
        script = "\n".join(
            _text_for_translation(s["text"]).replace("\n", " / ") for s in segments
        )[:GLOSSARY_SOURCE_LIMIT]
        messages = [
            {
                "role": "system",
                "content": (
                    f"You prepare glossaries for subtitle translators working from {source_name} "
                    f"into {target_name}. Read the whole script and work out the story, the "
                    "characters and how they relate. List the character names (with nicknames and "
                    "forms of address), place names, titles and recurring terms whose translation "
                    "must stay the same throughout, at most 40 entries, most frequent first.\n"
                    "Judge ambiguous words by the story, not by their most common meaning: a title "
                    "such as 監督 may be a sports coach, a film director or a site foreman. "
                    "Check each scene where a title appears, including speaker labels in "
                    "parentheses and one-off scenes with other people. When "
                    "one word refers to different people or things, give each its own entry and "
                    "say in the note who uses it and when. Keep notes under 25 words. Write "
                    f"targets as they should appear in {target_name} subtitles.\n"
                    'Output valid JSON only: {"glossary": [{"source": "...", "target": "...", '
                    '"note": "..."}]}'
                ),
            },
            {"role": "user", "content": script},
        ]
        emit("Reading the whole script to fix names and terms")
        try:
            parsed = self._extract_json(self._with_translation_network_retry(
                self._chat_completion, messages,
                json_mode=self._json_mode_enabled, max_tokens=4096, error_cb=emit,
            ))
        except (RateLimitError, FatalTranslationError):
            raise
        except (requests.HTTPError, ValueError) as exc:
            emit(f"  \u26a0 no glossary ({type(exc).__name__}: {exc}); continuing without one")
            return []
        entries = parsed.get("glossary") if isinstance(parsed, dict) else None
        glossary = [
            {key: str(entry[key]).strip() for key in ("source", "target", "note") if entry.get(key)}
            for entry in (entries if isinstance(entries, list) else [])
            if isinstance(entry, dict) and entry.get("source") and entry.get("target")
        ][:40]
        for entry in glossary:
            emit(f"  {entry['source']}  \u2192  {entry['target']}  {entry.get('note', '')}")
        return glossary

    def _with_translation_network_retry(self, translate, *args, error_cb=None, **kwargs):
        """Retry transport failures without fanning out into smaller batches.

        Network retries have their own bound and do not spend the model-output
        error budget. An exhausted connection retry stops the entire job rather
        than silently leaving source text in place of translations.
        """
        delays = (2, 4, 8)
        cancel_event = self._active_cancel_event
        for attempt in range(len(delays) + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise FatalTranslationError("Translation cancelled by user")
            try:
                return translate(*args, **kwargs)
            except requests.HTTPError:
                # HTTP status handling (auth, quota, JSON mode) belongs to the
                # existing recovery logic, not the network retry loop.
                raise
            except requests.RequestException as exc:
                if attempt == len(delays):
                    raise FatalTranslationError(
                        f"Translation API network request failed after {attempt + 1} "
                        f"attempts ({len(delays)} retries). "
                        f"Last error: {type(exc).__name__}: {exc}"
                    ) from exc
                delay = delays[attempt]
                if error_cb:
                    error_cb(
                        f"  ⚠ translation API network error: {type(exc).__name__}: {exc}; "
                        f"retrying the same request in {delay}s "
                        f"(retry {attempt + 1}/{len(delays)})"
                    )
                if cancel_event is not None:
                    if cancel_event.wait(delay):
                        raise FatalTranslationError("Translation cancelled by user") from exc
                else:
                    time.sleep(delay)

    def _translate_with_recovery(
        self, texts, source_language, target_language=None, stream_cb=None, error_cb=None,
        context=None,
    ):
        if not texts:
            return []

        target_lang = target_language or self.target_language
        context = context or {"before": [], "after": []}
        try:
            translations = self._with_translation_network_retry(
                self._translate_chunk,
                texts,
                source_language=source_language,
                target_language=target_lang,
                stream_cb=stream_cb,
                error_cb=error_cb,
                context=context,
            )
            if len(translations) == len(texts):
                blank = [
                    i for i, (text, item) in enumerate(zip(texts, translations))
                    if not item.get("target", "").strip() and re.search(r"\w", text)
                ]
                if len(texts) > 1 and len(blank) > len(texts) // 2:
                    # Accepting this would leave a whole scene untranslated.
                    raise ValueError(f"{len(blank)}/{len(texts)} items had no translation")
                for i in blank:
                    translations[i] = self._fallback_translations(
                        [texts[i]], source_language=source_language,
                        target_language=target_lang, stream_cb=stream_cb,
                        error_cb=error_cb, context=context,
                    )[0]
                return translations
            if error_cb:
                error_cb(
                    f"  \u26a0 model returned {len(translations)} items for {len(texts)} inputs; "
                    "splitting and retrying"
                )
        except (RateLimitError, FatalTranslationError):
            # Don't fan out more requests — propagate so the whole job stops.
            raise
        except requests.HTTPError as exc:
            body = ""
            status = exc.response.status_code if exc.response is not None else None
            try:
                body = exc.response.text[:300] if exc.response is not None else ""
            except Exception:
                pass
            if error_cb:
                error_cb(f"  \u26a0 HTTP {status} from translation API: {body}")
            # Auto-recover from "JSON mode not supported" by disabling it for
            # the rest of the run and retrying once.
            if (
                status == 400
                and "json mode is not supported" in (body or "").lower()
                and self._json_mode_enabled
            ):
                self._json_mode_enabled = False
                if error_cb:
                    error_cb(
                        "  \u2192 disabling JSON mode for this model and retrying "
                        "(model doesn't support response_format)"
                    )
                return self._translate_with_recovery(
                    texts,
                    source_language=source_language,
                    target_language=target_lang,
                    stream_cb=stream_cb,
                    error_cb=error_cb,
                    context=context,
                )
            if _is_fatal_http_error(status, body):
                raise FatalTranslationError(
                    f"Translation API returned unrecoverable HTTP {status}: {body[:200]}"
                ) from exc
            self._note_translation_error(exc)
        except ValueError as exc:
            if error_cb:
                error_cb(f"  \u26a0 could not parse translation JSON: {exc}")
            self._note_translation_error(exc)

        if len(texts) == 1:
            return self._fallback_translations(
                texts,
                source_language=source_language,
                target_language=target_lang,
                stream_cb=stream_cb,
                error_cb=error_cb,
                context=context,
            )

        midpoint = max(1, len(texts) // 2)
        left = self._translate_with_recovery(
            texts[:midpoint],
            source_language=source_language,
            target_language=target_lang,
            stream_cb=stream_cb,
            error_cb=error_cb,
            context={
                **context,
                "after": (texts[midpoint:] + context["after"])[:TRANSLATION_CONTEXT_AFTER],
            },
        )
        right = self._translate_with_recovery(
            texts[midpoint:],
            source_language=source_language,
            target_language=target_lang,
            stream_cb=stream_cb,
            error_cb=error_cb,
            context={
                **context,
                "before": (context["before"] + [
                    {"source": text, "target": item.get("target", "")}
                    for text, item in zip(texts, left)
                ])[-TRANSLATION_CONTEXT_BEFORE:],
            },
        )
        return left + right

    def _describe_source_language(self, source_language):
        normalized = (source_language or "").strip().lower()
        if normalized in LANGUAGE_NAMES:
            return LANGUAGE_NAMES[normalized]
        if normalized and normalized != "unknown":
            return normalized
        return "the source language"

    def _translate_chunk(
        self, texts, source_language, target_language=None, stream_cb=None, context=None
    ):
        source_name = self._describe_source_language(source_language)
        target_lang = (target_language or self.target_language).strip().lower()
        target_name = LANGUAGE_NAMES.get(target_lang, target_lang)

        request = {
            **(context or {}),
            "items": [{"id": n, "source": text} for n, text in enumerate(texts, start=1)],
        }
        messages = [
            {
                "role": "system",
                "content": (
                    f"{_translation_guidelines(source_name, target_name, target_lang)}\n\n"
                    "Output valid JSON only, in this shape: "
                    '{"items": [{"id": 1, "target": "..."}]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Translate the {len(texts)} captions in `items`. Return exactly "
                    f"{len(texts)} items with the same ids, in order. Do not return the "
                    f"captions in `before` or `after`.\n\n"
                    f"{json.dumps(request, ensure_ascii=False)}\n\n"
                    # Small models lose track of a format given only up front.
                    f"Answer with the {target_name} translation in `target`: "
                    '{"items": [{"id": 1, "target": "..."}]}'
                ),
            },
        ]

        content = self._chat_completion(
            messages,
            stream_cb=stream_cb,
            json_mode=self._json_mode_enabled,
            max_tokens=_translation_token_budget(texts),
        )
        parsed = self._extract_json(content)

        items = parsed.get("items", []) if isinstance(parsed, dict) else []
        ids = [item.get("id") for item in items if isinstance(item, dict)]
        if len(items) == len(texts) and any(i is not None for i in ids):
            # The right number of items can still hide a skipped caption.
            if [str(i) for i in ids] != [str(n) for n in range(1, len(texts) + 1)]:
                raise ValueError("translation item ids do not match the request")
        normalized = []
        for index, item in enumerate(items):
            if isinstance(item, dict):
                # Accept several shapes: {target}, {<lang_code>}, {translation},
                # or the request's own {source} unless it echoes the source.
                echoed = index < len(texts) and item.get("source") == texts[index]
                target = (
                    item.get("target")
                    or item.get(target_lang)
                    or item.get("translation")
                    or ("" if echoed else item.get("source"))
                    or ""
                )
                normalized.append({"target": str(target).strip()})
            elif isinstance(item, str):
                normalized.append({"target": item.strip()})
        return normalized

    def _fallback_translations(
        self, texts, source_language, target_language=None, stream_cb=None, error_cb=None,
        context=None,
    ):
        """Translate one line at a time -- the last resort after halving.

        A line that still fails here is left untranslated (empty target, which
        the caller renders as the source text) instead of killing the run: one
        pathological line should not throw away the hundreds of lines already
        translated. Every failure still spends error budget, so a model that is
        broken rather than merely confused by one line aborts as before.
        """
        results = []
        target_lang = target_language or self.target_language
        for text in texts:
            try:
                results.append(
                    self._with_translation_network_retry(
                        self._translate_single,
                        text,
                        source_language=source_language,
                        target_language=target_lang,
                        stream_cb=stream_cb,
                        error_cb=error_cb,
                        context=context,
                    )
                )
            except (RateLimitError, FatalTranslationError):
                raise
            except requests.HTTPError as exc:
                body = ""
                status = exc.response.status_code if exc.response is not None else None
                try:
                    body = exc.response.text[:300] if exc.response is not None else ""
                except Exception:
                    pass
                if _is_fatal_http_error(status, body):
                    raise FatalTranslationError(
                        f"Translation API returned unrecoverable HTTP {status}: {body[:200]}"
                    ) from exc
                if error_cb:
                    error_cb(
                        f"  \u26a0 single-line translation failed (HTTP {status}); "
                        "keeping source text for this line"
                    )
                # Raises FatalTranslationError once the error budget is spent.
                self._note_translation_error(exc)
                results.append({"target": ""})
            except Exception as exc:
                if error_cb:
                    error_cb(
                        f"  \u26a0 single-line translation failed ({type(exc).__name__}): {exc}; "
                        "keeping source text for this line"
                    )
                self._note_translation_error(exc)
                results.append({"target": ""})
        return results

    def _translate_single(
        self, text, source_language, target_language=None, stream_cb=None, context=None
    ):
        source_name = self._describe_source_language(source_language)
        target_lang = (target_language or self.target_language).strip().lower()
        target_name = LANGUAGE_NAMES.get(target_lang, target_lang)
        messages = [
            {
                "role": "system",
                "content": (
                    f"{_translation_guidelines(source_name, target_name, target_lang)}\n\n"
                    "Translate only the caption in `text`. "
                    "Return JSON only: {\"target\":\"...\"}."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({**(context or {}), "text": text}, ensure_ascii=False),
            },
        ]

        content = self._chat_completion(
            messages,
            stream_cb=stream_cb,
            json_mode=self._json_mode_enabled,
            max_tokens=_translation_token_budget([text]),
        )
        parsed = self._extract_json(content)
        if isinstance(parsed, dict):
            target = (
                parsed.get("target")
                or parsed.get(target_lang)
                or parsed.get("translation")
                or ""
            )
            return {"target": str(target).strip() or text}
        return {"target": text}

    # ----------------------------------------------------------- chat completion

    def _translation_post(self, url, **kwargs):
        client = self._translation_session or requests
        return client.post(url, **kwargs)

    def _chat_completion(self, messages, stream_cb=None, json_mode=False, max_tokens=None):
        kwargs = {"stream_cb": stream_cb, "json_mode": json_mode, "max_tokens": max_tokens}
        if self.translation_backend == "openrouter":
            return self._chat_completion_openrouter(messages, **kwargs)
        if self.translation_backend == "deepseek":
            return self._chat_completion_deepseek(messages, **kwargs)
        if self.translation_backend == "lmstudio":
            return self._chat_completion_lmstudio(messages, **kwargs)
        return self._chat_completion_ollama(messages, **kwargs)

    def _chat_completion_ollama(self, messages, stream_cb=None, json_mode=False, max_tokens=None):
        payload = {
            "model": self.translation_model,
            "stream": bool(stream_cb),
            "messages": messages,
            "options": {"temperature": 0.2, "top_p": 0.9, "repeat_penalty": 1.05},
        }
        if max_tokens:
            payload["options"]["num_predict"] = int(max_tokens)
        if json_mode:
            payload["format"] = "json"

        url = f"{self.ollama_base_url.rstrip('/')}/api/chat"

        if stream_cb:
            response = self._translation_post(
                url, json=payload, timeout=self.translation_timeout, stream=True
            )
            response.raise_for_status()

            chunks = []
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                packet = json.loads(line)
                piece = packet.get("message", {}).get("content", "")
                if piece:
                    chunks.append(piece)
                    stream_cb(piece)
            return "".join(chunks)

        response = self._translation_post(url, json=payload, timeout=self.translation_timeout)
        response.raise_for_status()
        data = response.json()
        # Ollama usage fields are eval_count / prompt_eval_count.
        usage = {
            "prompt_tokens": data.get("prompt_eval_count") or 0,
            "completion_tokens": data.get("eval_count") or 0,
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        self._record_usage(usage)
        return data.get("message", {}).get("content", "")

    def _chat_completion_openrouter(self, messages, stream_cb=None, json_mode=False, max_tokens=None):
        if not self.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export it in the environment to use the openrouter backend."
            )
        extra_headers = {}
        if self.openrouter_referer:
            extra_headers["HTTP-Referer"] = self.openrouter_referer
        if self.openrouter_app_title:
            extra_headers["X-Title"] = self.openrouter_app_title
        extra_payload = None
        if (self.translation_model or "").strip().lower() == "z-ai/glm-5.3-flash":
            # Reasoning shares the output budget with the subtitle JSON.
            extra_payload = {"reasoning": {"effort": "low"}}
        return self._chat_completion_openai_compatible(
            base_url=self.openrouter_base_url,
            api_key=self.openrouter_api_key,
            extra_headers=extra_headers,
            messages=messages,
            stream_cb=stream_cb,
            json_mode=json_mode,
            max_tokens=max_tokens,
            extra_payload=extra_payload,
        )

    def _chat_completion_lmstudio(self, messages, stream_cb=None, json_mode=False, max_tokens=None):
        # LM Studio exposes an OpenAI-compatible server (default :1234/v1) and
        # ignores the bearer token unless the user enabled API tokens, so any
        # non-empty placeholder works. Runs entirely on the local/LAN GPU box,
        # so there is no usage cost to track.
        return self._chat_completion_openai_compatible(
            base_url=self.lmstudio_base_url,
            api_key="lm-studio",
            extra_headers=None,
            messages=messages,
            stream_cb=stream_cb,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )

    def _chat_completion_deepseek(self, messages, stream_cb=None, json_mode=False, max_tokens=None):
        if not self.deepseek_api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Export it in the environment to use the deepseek backend."
            )
        # deepseek-flash / v4-pro default to thinking mode, which produces
        # long internal reasoning traces and is too slow / expensive for
        # line-by-line subtitle translation, so force non-thinking mode.
        # Covers `deepseek-flash`, the legacy `deepseek-v4-*` aliases that
        # still route to it, and the removed `deepseek-chat` id.
        extra_payload = {}
        model = (self.translation_model or "").lower()
        if (
            model.startswith("deepseek-flash")
            or model.startswith("deepseek-v4-")
            or model == "deepseek-chat"
        ):
            extra_payload["thinking"] = {"type": "disabled"}
        return self._chat_completion_openai_compatible(
            base_url=self.deepseek_base_url,
            api_key=self.deepseek_api_key,
            extra_headers=None,
            messages=messages,
            stream_cb=stream_cb,
            json_mode=json_mode,
            max_tokens=max_tokens,
            extra_payload=extra_payload or None,
        )

    def _chat_completion_openai_compatible(
        self,
        *,
        base_url,
        api_key,
        extra_headers,
        messages,
        stream_cb=None,
        json_mode=False,
        max_tokens=None,
        extra_payload=None,
    ):
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        payload = {
            "model": self.translation_model,
            "messages": messages,
            "temperature": 0.2,
            "top_p": 0.9,
            "stream": bool(stream_cb),
        }
        if stream_cb:
            payload["stream_options"] = {"include_usage": True}
        if max_tokens:
            payload["max_tokens"] = int(max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if extra_payload:
            payload.update(extra_payload)

        url = f"{base_url.rstrip('/')}/chat/completions"

        while True:
            if self._active_cancel_event is not None and self._active_cancel_event.is_set():
                raise FatalTranslationError("Translation cancelled by user")
            content, finish_reason = self._request_openai_compatible_translation(
                url, headers, payload, stream_cb,
            )
            if finish_reason not in ("length", "max_tokens"):
                return content

            token_limit = payload.get("max_tokens")
            retry_ceiling = 16384
            if token_limit is None or token_limit >= retry_ceiling:
                raise FatalTranslationError(
                    f"Translation output hit its token limit ({token_limit or 'provider default'}); "
                    "cannot increase the limit further"
                )
            next_limit = min(retry_ceiling, max(2048, token_limit * 2))
            logging.getLogger(__name__).warning(
                "%s translation hit its %d-token limit; retrying the same request with %d tokens",
                self.translation_model, token_limit, next_limit,
            )
            payload = {**payload, "max_tokens": next_limit}

    def _request_openai_compatible_translation(self, url, headers, payload, stream_cb):
        if stream_cb:
            with self._translation_post(
                url,
                headers=headers,
                json=payload,
                timeout=self.translation_timeout,
                stream=True,
            ) as response:
                response.raise_for_status()
                chunks = []
                finish_reason = None
                for raw in response.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    if raw.startswith(":"):
                        continue
                    if raw.startswith("data:"):
                        raw = raw[5:].lstrip()
                    if not raw or raw == "[DONE]":
                        if raw == "[DONE]":
                            break
                        continue
                    try:
                        packet = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(packet.get("usage"), dict):
                        self._record_usage(packet["usage"])
                    choices = packet.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        chunks.append(piece)
                        stream_cb(piece)
                return "".join(chunks), finish_reason

        response = self._post_with_rate_limit_retry(
            url, headers=headers, json=payload, timeout=self.translation_timeout
        )
        response.raise_for_status()
        data = response.json()
        self._record_usage(data.get("usage"))
        choices = data.get("choices") or []
        if not choices:
            return "", None
        choice = choices[0]
        content = (choice.get("message") or {}).get("content") or ""
        return content, choice.get("finish_reason")

    def _post_with_rate_limit_retry(self, url, *, max_retries=3, **kwargs):
        """POST that respects OpenRouter / standard rate-limit headers.

        On HTTP 429, waits according to ``Retry-After`` or
        ``X-RateLimit-Reset`` (capped) and retries up to ``max_retries`` times.
        Raises RateLimitError if still rate-limited after the retries so the
        caller can abort the whole job instead of fanning out more requests.
        """
        attempt = 0
        while True:
            response = self._translation_post(url, **kwargs)
            if response.status_code != 429:
                return response

            attempt += 1
            wait_s = self._parse_retry_wait(response)
            cancel_event = getattr(self, "_active_cancel_event", None)
            if attempt > max_retries:
                raise RateLimitError(
                    f"Rate limited by translation API after {max_retries} retries "
                    f"(last wait would have been {wait_s:.1f}s). "
                    f"Body: {response.text[:200]}"
                )
            # Slept in 1s slices so cancel is responsive.
            slept = 0.0
            while slept < wait_s:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Translation cancelled by user")
                time.sleep(min(1.0, wait_s - slept))
                slept += 1.0

    @staticmethod
    def _parse_retry_wait(response):
        """Return seconds to wait before retrying a 429 response."""
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.5, min(120.0, float(retry_after)))
            except ValueError:
                pass
        reset = response.headers.get("X-RateLimit-Reset")
        if reset:
            try:
                # OpenRouter returns ms-since-epoch.
                reset_ts = float(reset)
                if reset_ts > 1e12:
                    reset_ts /= 1000.0
                wait = reset_ts - time.time()
                # Body sometimes also has a reset header nested; fall back to a
                # sane window if the reset is in the past or absurdly far away.
                if 0 < wait < 120:
                    return wait + 0.5  # small cushion
            except ValueError:
                pass
        return 5.0

    def _record_usage(self, usage):
        if not isinstance(usage, dict):
            return
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        self.translation_usage["prompt_tokens"] += prompt
        self.translation_usage["completion_tokens"] += completion
        self.translation_usage["total_tokens"] += total

    @staticmethod
    def _extract_json(text):
        text = (text or "").strip()
        # Strip markdown code fences (```json ... ``` or ``` ... ```).
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
            text = re.sub(r"```\s*$", "", text).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Find the largest balanced { ... } substring.
        start = text.find("{")
        if start != -1:
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(text[start : i + 1])
                            except json.JSONDecodeError:
                                break
        raise ValueError("Model did not return valid JSON")

    # Models / providers known to reject response_format=json_object on OpenRouter.
    # We strip JSON mode for these and rely on the prompt + robust extraction.
    _NO_JSON_MODE_PATTERNS = (
        ":free",  # most free providers (e.g. SiliconFlow) don't honor JSON mode
        "gemma",  # Google Gemma family on OpenRouter
        "tencent/",
    )

    def _supports_json_mode(self):
        # LM Studio's OpenAI-compatible server rejects
        # response_format={"type": "json_object"} (it only accepts "json_schema"
        # or "text"), so we skip JSON mode and rely on the prompt + robust
        # JSON extraction instead.
        if self.translation_backend == "lmstudio":
            return False
        if self.translation_backend != "openrouter":
            return True  # Ollama 'format: json' is widely supported
        model = (self.translation_model or "").lower()
        return not any(p in model for p in self._NO_JSON_MODE_PATTERNS)


# --------------------------------------------------------------------- jobs

class SubtitleJobManager:
    def __init__(self, config):
        self.base_config = dict(config)
        self.pipeline = SubtitlePipeline(config)
        self.jobs = {}
        self.lock = threading.Lock()

    def update_config(self, config):
        with self.lock:
            self.base_config = dict(config)
            self.pipeline = SubtitlePipeline(config)

    def list_media_files(self):
        allowed_ext = {
            ".mp4",
            ".m4a",
            ".mp3",
            ".wav",
            ".mkv",
            ".mov",
            ".webm",
            ".aac",
            ".flac",
            ".ts",
            ".avi",
        }
        media_files = []
        base_dir = Path(self.pipeline.media_dir)
        if not base_dir.exists():
            return media_files

        for file_path in sorted(base_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in allowed_ext:
                rel = file_path.relative_to(base_dir)
                media_files.append(rel.as_posix())
        return media_files

    def start_job(
        self,
        media_path,
        source_language_hint=None,
        target_language=None,
        overrides=None,
        stop_after_transcription=False,
        skip_transcription=False,
    ):
        job_id = str(uuid.uuid4())
        merged_overrides = {
            k: v for k, v in (overrides or {}).items() if v not in (None, "")
        }
        with self.lock:
            self.jobs[job_id] = {
                "status": "queued",
                "progress": 0,
                "message": "Queued",
                "created_at": int(time.time()),
                "media_path": str(media_path),
                "result": None,
                "error": None,
                "overrides": dict(merged_overrides),
                "source_language_hint": source_language_hint,
                "target_language": target_language,
                "stop_after_transcription": bool(stop_after_transcription),
                "skip_transcription": bool(skip_transcription),
                "log": collections.deque(maxlen=400),
                "cancel_event": threading.Event(),
            }

        thread = threading.Thread(
            target=self._run_job,
            args=(
                job_id,
                media_path,
                source_language_hint,
                target_language,
                merged_overrides,
                bool(stop_after_transcription),
                bool(skip_transcription),
            ),
            daemon=True,
        )
        thread.start()
        return job_id

    def _build_pipeline(self, overrides):
        if not overrides:
            return self.pipeline
        merged = dict(self.base_config)
        merged.update(overrides)
        return SubtitlePipeline(merged)

    def _run_job(
        self,
        job_id,
        media_path,
        source_language_hint,
        target_language=None,
        overrides=None,
        stop_after_transcription=False,
        skip_transcription=False,
    ):
        self._update_job(job_id, status="running", progress=1, message="Starting")

        def progress_cb(progress, message):
            self._update_job(job_id, status="running", progress=progress, message=message)

        cancel_event = self._get_cancel_event(job_id)
        stream_cb = self._make_stream_cb(job_id)

        try:
            pipeline = self._build_pipeline(overrides)
            result = pipeline.process(
                media_path,
                progress_cb=progress_cb,
                source_language_hint=source_language_hint,
                target_language=target_language,
                stop_after_transcription=stop_after_transcription,
                skip_transcription=skip_transcription,
                translation_stream_cb=stream_cb,
                cancel_event=cancel_event,
            )
            if stop_after_transcription:
                self._update_job(
                    job_id,
                    status="awaiting_translation",
                    progress=55,
                    message="语音识别完成；可继续翻译（不填模型则使用默认值）",
                    result=result,
                )
            else:
                self._update_job(
                    job_id,
                    status="completed",
                    progress=100,
                    message="Completed",
                    result=result,
                )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                progress=100,
                message="Failed",
                error=str(exc),
            )

    def start_translation(
        self,
        job_id,
        target_language=None,
        translation_model=None,
        translation_backend=None,
        translation_chunk_size=None,
    ):
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"Job not found: {job_id}")
            if job.get("status") not in ("awaiting_translation", "completed"):
                raise RuntimeError(
                    f"Job is not ready for translation (status={job.get('status')})"
                )
            media_path = job.get("media_path")
            existing_overrides = dict(job.get("overrides") or {})
            source_language_hint = (
                (job.get("result") or {}).get("source_language")
                or job.get("source_language_hint")
            )

        # Apply per-translation overrides on top of the original job overrides.
        if translation_model:
            existing_overrides["TRANSLATION_MODEL"] = translation_model
        if translation_backend:
            existing_overrides["TRANSLATION_BACKEND"] = translation_backend
        if translation_chunk_size:
            existing_overrides["TRANSLATION_CHUNK_SIZE"] = int(translation_chunk_size)

        target_lang = target_language or job.get("target_language")

        self._update_job(
            job_id,
            status="running",
            progress=60,
            message="Translating subtitles",
            error=None,
        )

        thread = threading.Thread(
            target=self._run_translation,
            args=(job_id, media_path, source_language_hint, target_lang, existing_overrides),
            daemon=True,
        )
        thread.start()
        return job_id

    def cancel_job(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"Job not found: {job_id}")
            event = job.get("cancel_event")
            if event is None:
                event = threading.Event()
                job["cancel_event"] = event
            event.set()
            log = job.get("log")
            if log is not None:
                log.append("\u26a0 Cancellation requested by user")
        return True

    def _get_cancel_event(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            event = job.get("cancel_event")
            if event is None:
                event = threading.Event()
                job["cancel_event"] = event
            else:
                # Reset for a fresh run (e.g., translation phase after transcription).
                event.clear()
            return event

    def _make_stream_cb(self, job_id):
        buffer = {"line": ""}

        def append_line(text):
            with self.lock:
                job = self.jobs.get(job_id)
                if job is not None:
                    log = job.get("log")
                    if log is None:
                        log = collections.deque(maxlen=400)
                        job["log"] = log
                    log.append(text)

        def stream_cb(piece):
            if not piece:
                return
            buffer["line"] += piece
            while "\n" in buffer["line"]:
                line, _, rest = buffer["line"].partition("\n")
                buffer["line"] = rest
                if line.strip():
                    append_line(line.rstrip())

        return stream_cb

    def _run_translation(
        self,
        job_id,
        media_path,
        source_language_hint,
        target_language,
        overrides,
    ):
        def progress_cb(progress, message):
            self._update_job(job_id, status="running", progress=progress, message=message)

        cancel_event = self._get_cancel_event(job_id)
        stream_cb = self._make_stream_cb(job_id)

        try:
            pipeline = self._build_pipeline(overrides)
            result = pipeline.process(
                media_path,
                progress_cb=progress_cb,
                skip_transcription=True,
                source_language_hint=source_language_hint,
                target_language=target_language,
                translation_stream_cb=stream_cb,
                cancel_event=cancel_event,
            )
            with self.lock:
                job = self.jobs.get(job_id)
                if job:
                    job["overrides"] = dict(overrides)
                    if target_language:
                        job["target_language"] = target_language
            self._update_job(
                job_id,
                status="completed",
                progress=100,
                message="Completed",
                result=result,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="awaiting_translation",
                progress=55,
                message="翻译失败；可调整模型后重试，或留空使用默认值",
                error=str(exc),
            )

    def _update_job(self, job_id, **fields):
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(fields)

    def get_job(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def list_jobs(self):
        with self.lock:
            return dict(self.jobs)
