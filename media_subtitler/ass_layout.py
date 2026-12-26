"""Keep ARIB captions where they were broadcast, with a translation under each row.

This deliberately handles static, positioned ARIB output, not arbitrary ASS
typesetting. The bilingual file shrinks the Japanese (SOURCE_SCALE) so that the
translation is the larger text; the translation-only overlay cannot, because
the player draws the embedded Japanese. Captions get a translucent dark background. Simultaneous source events and ruby move as one
block, preserving their relative positions. Stacked bilingual rows share one
translation size; the upper Japanese row and its ruby move up when needed to
make room. Unsupported geometry or unrecoverable space raises a clear error.
"""

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path


CACHE_MARKER = "; Media Subtitler ARIB layout v1"
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


# Sizes are ASS Fontsize values on a 540-line canvas. Broadcast body text is 36
# with rows 60 apart, so a 24 + 30 pair still fits in one row pitch.
SOURCE_SCALE = 2 / 3
BILINGUAL_TRANSLATION_SIZE = 30
OVERLAY_TRANSLATION_SIZE = 24


class LayoutError(ValueError):
    pass


class EmptyAribLayoutError(LayoutError):
    """The caption track decoded fine but carries no text rows.

    Distinct from a malformed/unsupported ASS: some broadcasts include an
    arib_caption PID that only ever sends clear-screen commands, so there is
    nothing wrong to report -- the caller should transcribe the audio instead.
    """


def _timestamp(value):
    hours, minutes, seconds = value.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _units(text):
    # Conservative estimate with extra width reserved by the writer. Explicit
    # positioning disables libass collision avoidance, so do not auto-wrap.
    return sum(
        0 if unicodedata.combining(c) else
        0.5 if c.isspace() else
        1.0 if unicodedata.east_asian_width(c) in "WF" or c in "MW@" else 0.7
        for c in text
    )


def _plain(text):
    return re.sub(r"\{[^}]*\}", "", text).replace(r"\h", " ").strip()


def _escape(text):
    # Model output must never introduce ASS commands, hard breaks or drawings.
    return " ".join(text.split()).replace("\\", "＼").replace("{", "｛").replace("}", "｝")


def _annotates(ruby, row):
    """Whether a small caption is the reading aid printed just above ``row``."""
    return (
        _overlap(ruby, row)
        and ruby["height"] <= row["height"] * 0.65
        and 0 <= row["y"] - ruby["y"] - ruby["height"] <= row["height"] * 0.6
        and ruby["x"] < row["x"] + row["width"]
        and ruby["x"] + ruby["width"] > row["x"]
    )


def _overlap(a, b):
    # FFmpeg's centisecond rounding can overlap successive cues by 0.01s.
    return min(a["end"], b["end"]) - max(a["start"], b["start"]) > 0.015


def translucent_arib_background(header, style_format):
    """Add the broadcast's translucent dark backing to default ARIB captions.

    Normalize FFmpeg's opaque default box and our previous transparent fallback
    to 50% alpha. Keep BorderStyle=4 and event overrides so explicitly styled
    caption backgrounds still render. Other source styles stay intact.
    """
    repaired = []
    for line in header:
        if line.strip().startswith("Style:"):
            fields = line.split(":", 1)[1].strip().split(",", len(style_format) - 1)
            style = dict(zip(style_format, fields))
            if (style.get("name") == "Default" and style.get("borderstyle") == "4"
                    and re.fullmatch(
                        r"&H(?:0+|7f000000|ff000000)&?",
                        style.get("backcolour", ""), re.I,
                    )):
                fields[style_format.index("backcolour")] = "&H80000000"
                line = "Style: " + ",".join(fields)
        repaired.append(line)
    return repaired


def arib_playback_header(header, style_format, height):
    """Retain the decoded broadcast typography and normalize its background."""
    return translucent_arib_background(header, style_format)


@dataclass
class AribLayout:
    header: list
    events: list
    event_format: list
    style_format: list
    style_names: set
    rows: list
    boxes: list
    width: float
    height: float
    stream_index: int | None = None

    def segments(self):
        return [
            {"start": r["start"], "end": r["end"], "text": r["text"], "ass_row": i}
            for i, r in enumerate(self.rows)
        ]

    def matches(self, segments):
        return len(segments) == len(self.rows) and all(
            s["text"].strip() == r["text"]
            and abs(s["start"] - r["start"]) < 0.002
            and abs(s["end"] - r["end"]) < 0.002
            for s, r in zip(segments, self.rows)
        )

    def _scaled_source(self, scale):
        """Return a copy whose Japanese is ``scale`` times the broadcast size.

        Each row shrinks toward its own top-left corner, carrying its color
        runs and ruby along, so the relative character grid is preserved.
        """
        anchors = {i: row for row in self.rows for i in row["event_indices"]}
        events, boxes = list(self.events), []
        for box in self.boxes:
            index = box["event_index"]
            anchor = anchors.get(index) or next(
                (row for row in self.rows if _annotates(box, row)), box)
            scaled = dict(
                box,
                x=anchor["x"] + (box["x"] - anchor["x"]) * scale,
                y=anchor["y"] + (box["y"] - anchor["y"]) * scale,
                **{k: box[k] * scale for k in ("height", "display_height", "width")},
            )
            boxes.append(scaled)
            fields = events[index].split(":", 1)[1].strip().split(",", len(self.event_format) - 1)
            text = re.sub(
                r"\\(fs|fsp|bord|[xy]bord|shad|[xy]shad)(" + _NUMBER + ")",
                lambda m: rf"\{m.group(1)}{float(m.group(2)) * scale:g}", fields[-1],
            )
            text = re.sub(
                r"\\pos\([^)]*\)", lambda m: rf"\pos({scaled['x']:g},{scaled['y']:g})", text, count=1)
            # The style's size applies until an explicit \fs overrides it.
            fields[-1] = rf"{{\fs{box['style_size'] * scale:g}}}" + text
            events[index] = "Dialogue: " + ",".join(fields)
        rows = [
            dict(row, **{k: row[k] * scale for k in ("height", "display_height", "width")})
            for row in self.rows
        ]
        return replace(self, events=events, boxes=boxes, rows=rows)

    def write(self, segments, output_path, font, include_source=True):
        if include_source:
            self._scaled_source(SOURCE_SCALE)._write(
                segments, output_path, font, True, BILINGUAL_TRANSLATION_SIZE, SOURCE_SCALE)
        else:
            self._write(segments, output_path, font, False, OVERLAY_TRANSLATION_SIZE, 1)

    def _write(self, segments, output_path, font, include_source, translation_size, source_scale):
        indexed = {}
        for segment in segments:
            row_id = segment.get("ass_row")
            if not isinstance(row_id, int) or row_id in indexed or not 0 <= row_id < len(self.rows):
                raise LayoutError("Translated captions lost their original ASS row mapping")
            indexed[row_id] = segment
        if len(indexed) != len(self.rows):
            raise LayoutError("Translated captions do not match the original ASS rows")

        translation_size *= self.height / 540
        name = "AribTranslation"
        while name in self.style_names:
            name += "_"
        values = {
            "name": name, "fontname": font.replace(",", " "), "fontsize": f"{translation_size:g}",
            "primarycolour": "&H00FFFFFF", "secondarycolour": "&H00FFFFFF",
            "outlinecolour": "&H00000000", "backcolour": "&H00000000",
            "scalex": "100", "scaley": "100", "borderstyle": "1",
            "outline": "1", "alignment": "7", "encoding": "1",
        }
        style = "Style: " + ",".join(values.get(k, "0") for k in self.style_format)
        # ARIB coordinates describe the display canvas, with square pixels.
        # Without LayoutRes, libass inherits the TS storage pixel aspect ratio
        # (e.g. 1440x1080 displayed at 16:9) and stretches glyphs a second time.
        header = [line for line in arib_playback_header(self.header, self.style_format, self.height)
                  if not line.strip().lower().startswith(("layoutresx:", "layoutresy:"))]
        info_index = next(i for i, line in enumerate(header) if line.strip().lower() == "[script info]")
        header[info_index + 1:info_index + 1] = [
            f"LayoutResX: {self.width:g}", f"LayoutResY: {self.height:g}",
        ]
        if not include_source:
            info_index = next(i for i, line in enumerate(header) if line.strip().lower() == "[script info]")
            header.insert(info_index + 1, "; Media Subtitler ARIB translation v1")
            if self.stream_index is not None:
                header.insert(info_index + 2, f"; Source stream index: {self.stream_index}")
        # Insert the new style immediately before [Events]. PlayRes, the ARIB
        # character grid, explicit event styling, and ruby stay intact.
        event_index = next(i for i, line in enumerate(header) if line.strip().lower() == "[events]")
        header.insert(event_index, style)
        gap = max(2.0, self.height / 180)
        targets = []
        size_limits = []
        for row_id, row in enumerate(self.rows):
            target = str(indexed[row_id].get("target_text") or "").strip()
            target = "" if not target or target == row["text"] else _escape(target)
            targets.append(target)
            x = max(2.0, row["x"])
            width = self.width - x - gap
            full_size = min(row["display_height"] / source_scale * 0.85, translation_size)
            size_limits.append(min(full_size, width / max(1, _units(target) + 2)))

        by_timing = {}
        for row_id, row in enumerate(self.rows):
            if targets[row_id]:
                by_timing.setdefault((row["start_ass"], row["end_ass"]), []).append(row_id)
        stacked_groups = []
        for row_ids in by_timing.values():
            stack = []
            for row_id in row_ids:
                if stack:
                    previous = self.rows[stack[-1]]
                    row = self.rows[row_id]
                    horizontal_overlap = (
                        row["x"] < previous["x"] + previous["width"]
                        and row["x"] + row["width"] > previous["x"]
                    )
                    if row["y"] <= previous["y"] or not horizontal_overlap:
                        if len(stack) > 1:
                            stacked_groups.append(stack)
                        stack = []
                stack.append(row_id)
            if len(stack) > 1:
                stacked_groups.append(stack)

        # Keep the broadcast position (usually the bottom of the frame), but
        # lift a caption whose translation would run off the bottom edge.
        lifts = {}
        if include_source:
            lowest = self.height * (1 - 1 / 27)
            for row_id, row in enumerate(self.rows):
                bottom = row["y"] + row["display_height"]
                if targets[row_id]:
                    bottom += gap + size_limits[row_id]
                timing = (row["start_ass"], row["end_ass"])
                lifts[timing] = max(lifts.get(timing, 0), bottom - lowest)
        row_y = [
            row["y"] - lifts.get((row["start_ass"], row["end_ass"]), 0)
            for row in self.rows
        ]
        for group in stacked_groups:
            common_size = min(size_limits[row_id] for row_id in group)
            for row_id in group:
                size_limits[row_id] = common_size
            if not include_source:
                continue
            for lower_pos in range(len(group) - 1, 0, -1):
                lower_id = group[lower_pos]
                upper_id = group[lower_pos - 1]
                upper = self.rows[upper_id]
                deficit = (
                    row_y[upper_id] + upper["display_height"] + gap
                    + common_size + 4 - row_y[lower_id]
                )
                if deficit > 0:
                    shift = min(deficit, row_y[upper_id])
                    for earlier_id in group[:lower_pos]:
                        row_y[earlier_id] -= shift

        box_y = {}
        for box in self.boxes:
            box_y[box["event_index"]] = box["y"] - lifts.get((box["start_ass"], box["end_ass"]), 0)
        for row_id, row in enumerate(self.rows):
            delta = row_y[row_id] - row["y"]
            if not delta:
                continue
            for box in self.boxes:
                if (box["event_index"] in row["event_indices"]
                        or box.get("ruby") and _annotates(box, row)):
                    box_y[box["event_index"]] = box["y"] + delta

        translated = []
        placements = {}
        layer = max((b["layer"] for b in self.boxes), default=0) + 1
        for row_id, row in enumerate(self.rows):
            target = targets[row_id]
            if not target:
                continue
            x = max(2.0, row["x"])
            source_height = row["display_height"]
            y = row_y[row_id] + source_height + gap
            bottom = self.height - gap
            width = self.width - x - gap
            target_units = _units(target)
            full_size = size_limits[row_id]
            target_right = x + min(width, target_units * full_size) + 1
            for box in self.boxes:
                # Ruby annotations are excluded from rows; do not let these
                # small glyphs block translation placement either.
                if box.get("ruby") or not _overlap(row, box):
                    continue
                if box["x"] >= target_right or box["x"] + box["width"] <= x - 1:
                    continue
                if box["y"] >= row["y"] + source_height - 0.1:
                    bottom = min(bottom, box_y[box["event_index"]] - 2)
            room = bottom - y - 2  # reserve the translation outline
            size = min(full_size, room)
            minimum = min(row["height"] / source_scale * 0.3, self.height / 54)
            placements[row_id] = {
                "size": size, "minimum": minimum, "width": width,
                "layer": str(layer), "start": row["start_ass"], "end": row["end_ass"],
                "style": name, "name": "", "marginl": "0", "marginr": "0",
                "marginv": "0", "effect": "",
                "text": rf"{{\an7\pos({x:g},{y:g})\q2}}" + target,
            }
        for group in stacked_groups:
            common_size = min(placements[row_id]["size"] for row_id in group)
            for row_id in group:
                placements[row_id]["size"] = common_size
        for row_id, placement in placements.items():
            size = placement.pop("size")
            minimum = placement.pop("minimum")
            width = placement.pop("width")
            if size < minimum or width <= 0:
                row = self.rows[row_id]
                raise LayoutError(
                    f"Not enough space below ARIB caption at {row['start']:.2f}s: "
                    f"{row['text'][:40]}. Shorten the translation or use another layout."
                )
            placement["text"] = placement["text"].replace(r"\q2}", rf"\fs{size:.2f}\q2}}", 1)
            translated.append("Dialogue: " + ",".join(placement.get(k, "") for k in self.event_format))

        source_events = []
        if include_source:
            for event_id, line in enumerate(self.events):
                if event_id in box_y:
                    fields = line.split(":", 1)[1].strip().split(",", len(self.event_format) - 1)
                    fields[-1] = re.sub(
                        r"\\pos\((" + _NUMBER + r"),(" + _NUMBER + r")\)",
                        lambda match: rf"\pos({match.group(1)},{box_y[event_id]:g})",
                        fields[-1], count=1,
                    )
                    line = "Dialogue: " + ",".join(fields)
                source_events.append(line)
        # Compute every placement before opening the destination, so a layout
        # error cannot leave a half-written bilingual file.
        Path(output_path).write_text(
            "\n".join(header + source_events + translated) + "\n",
            encoding="utf-8-sig",
        )


def read_arib_ass(path):
    """Read FFmpeg/libaribcaption ASS extracted with -fix_sub_duration."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    header, events, boxes = [], [], []
    styles = {}
    style_format = event_format = None
    width = height = 0
    section = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped.lower()
        if section != "[events]" or not stripped.startswith(("Dialogue:", "Comment:")):
            header.append(line)
        else:
            events.append(line)
        if section == "[script info]":
            if stripped.lower().startswith("playresx:"):
                width = float(stripped.split(":", 1)[1])
            if stripped.lower().startswith("playresy:"):
                height = float(stripped.split(":", 1)[1])
        if stripped.startswith("Format:"):
            fields = [f.strip().lower() for f in stripped.split(":", 1)[1].split(",")]
            if section == "[v4+ styles]":
                style_format = fields
            elif section == "[events]":
                event_format = fields
        elif section == "[v4+ styles]" and stripped.startswith("Style:") and style_format:
            fields = stripped.split(":", 1)[1].strip().split(",", len(style_format) - 1)
            style = dict(zip(style_format, fields))
            styles[style["name"]] = style
        elif section == "[events]" and stripped.startswith("Dialogue:"):
            if not event_format or event_format[-1] != "text":
                raise LayoutError("Unsupported ARIB ASS event format")
            fields = stripped.split(":", 1)[1].strip().split(",", len(event_format) - 1)
            event = dict(zip(event_format, fields))
            text = event.get("text", "")
            plain = _plain(text)
            if not plain:
                continue
            position = re.search(r"\\pos\((" + _NUMBER + r"),(" + _NUMBER + r")\)", text)
            alignment = re.findall(r"\\an([1-9])", text)
            if (not position or not alignment or alignment[-1] != "7"
                    or re.search(r"\\(?:move|t|org)\(|\\(?:fr[xyz]?|fax|fay)", text)
                    or re.search(r"\\p[1-9]", text) or r"\N" in text or r"\n" in text):
                raise LayoutError("ARIB layout requires static, top-left positioned single-line ASS events")
            style = styles.get(event.get("style"))
            if not style:
                raise LayoutError("ARIB ASS event references an unknown style")
            sizes = [float(style.get("fontsize", 36))] + [float(n) for n in re.findall(r"\\fs(" + _NUMBER + ")", text)]
            # Leading overrides replace the style size (e.g. 18-point ruby).
            size = sizes[-1] if len(sizes) == 2 else max(sizes)
            display_size = size
            sy = re.findall(r"\\fscy(" + _NUMBER + ")", text)
            sx = re.findall(r"\\fscx(" + _NUMBER + ")", text)
            spacing = re.findall(r"\\fsp(" + _NUMBER + ")", text)
            glyph_height = size * float(sy[-1] if sy else style.get("scaley", 100)) / 100
            glyph_width = size * float(sx[-1] if sx else style.get("scalex", 100)) / 100
            advance = float(spacing[-1] if spacing else style.get("spacing", 0))
            start, end = _timestamp(event["start"]), _timestamp(event["end"])
            if not 0 <= start < end < 35999:
                raise LayoutError("ARIB ASS has unresolved durations; extract again with -fix_sub_duration")
            x, y = map(float, position.groups())
            boxes.append({
                "start": start, "end": end, "start_ass": event["start"], "end_ass": event["end"],
                "x": x, "y": y, "height": glyph_height,
                "display_height": display_size * float(sy[-1] if sy else style.get("scaley", 100)) / 100,
                "width": _units(plain) * glyph_width + len(plain) * advance,
                "text": plain, "layer": int(event.get("layer", 0)),
                "event_index": len(events) - 1,
                "style_size": float(style.get("fontsize", 36)),
            })
    if not width or not height or not style_format or not event_format:
        raise LayoutError("ARIB ASS is missing header or format rows")
    if not boxes:
        raise EmptyAribLayoutError("No positioned ARIB subtitle rows found")

    groups = {}
    for box in boxes:
        # Keep small reading annotations (ruby) in the source ASS, but translate
        # the associated main line only. Standalone small captions still count.
        box["ruby"] = any(
            other is not box and _annotates(box, other) for other in boxes
        )
        if not box["ruby"]:
            groups.setdefault((box["start"], box["end"], box["y"]), []).append(box)
    rows = []
    for key in sorted(groups):
        parts = sorted(groups[key], key=lambda b: b["x"])
        row = dict(parts[0])
        text = parts[0]["text"]
        for previous, part in zip(parts, parts[1:]):
            space = " " if part["x"] - previous["x"] - previous["width"] > part["height"] * 0.35 else ""
            text += space + part["text"]
        row["text"] = text
        row["height"] = max(p["height"] for p in parts)
        row["display_height"] = max(p["display_height"] for p in parts)
        row["event_indices"] = [p["event_index"] for p in parts]
        rows.append(row)
    layout = AribLayout(header, events, event_format, style_format, set(styles), rows, boxes, width, height)
    stream_index = re.search(r"^; Source stream index: (\d+)$", "\n".join(lines), re.MULTILINE)
    if stream_index:
        layout.stream_index = int(stream_index.group(1))
    return layout


def load_cached_layout(ass_path, segments):
    path = Path(ass_path)
    if not path.exists() or CACHE_MARKER not in path.read_text(encoding="utf-8-sig"):
        return None
    layout = read_arib_ass(path)
    if not layout.matches(segments):
        raise LayoutError(
            "The saved .orig.srt no longer matches .orig.ass. Re-extract without "
            "--skip-transcription to preserve the original caption layout."
        )
    return layout
