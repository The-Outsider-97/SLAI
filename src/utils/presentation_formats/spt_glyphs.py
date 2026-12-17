"""Temporary OpenType outlines. Only locally installed, embeddable fonts are considered."""

from functools import lru_cache
from pathlib import Path
import re
from threading import RLock
import unicodedata

from .spt_morph_geometry import Incompatible, Outline, flatten
from .utils.spt_helpers import finite

_lock = RLock()


@lru_cache(maxsize=12)
def _font(family, weight, italic):
    from matplotlib.font_manager import FontProperties, findfont
    from fontTools.ttLib import TTFont

    if not isinstance(family, str) or family and not re.fullmatch(r"[\w .-]{1,80}", family):
        raise Incompatible("Invalid font family.")
    names = [family] if family else ["Arial", "Liberation Sans", "DejaVu Sans"]
    for name in names:
        try:
            path = Path(
                findfont(
                    FontProperties(family=[name], weight=weight, style="italic" if italic else "normal"),
                    fallback_to_default=False,
                )
            )
        except ValueError:
            continue
        if path.suffix.lower() not in (".ttf", ".otf") or path.stat().st_size > 24 << 20:
            raise Incompatible("Unsupported font format or size.")
        font = TTFont(path)
        # Reject restricted, preview/print-only, no-subsetting and bitmap-only faces.
        if "OS/2" not in font or font["OS/2"].fsType & 0x306:
            raise Incompatible("Font embedding restrictions prevent outline export.")
        if "COLR" in font or "SVG " in font:
            raise Incompatible("Colour glyphs require native text rendering.")
        try:
            import uharfbuzz as hb
        except ImportError:
            hb = None
        shaping = hb.Font(hb.Face(path.read_bytes())) if hb else None
        return font, shaping
    raise Incompatible("Requested font unavailable on this system.")


@lru_cache(maxsize=512)
def _outline(face, name, n):
    from fontTools.pens.basePen import BasePen

    font, _ = _font(*face)
    scale = font["head"].unitsPerEm
    contours = []

    class Pen(BasePen):
        def _moveTo(self, p):
            if len(contours) >= 96:
                raise Incompatible("Too many glyph contours.")
            contours.append([complex(*p) / scale])

        def _lineTo(self, p):
            if len(contours[-1]) >= 512:
                raise Incompatible("Glyph contour exceeds point limit.")
            contours[-1].append(complex(*p) / scale)

        def _curveToOne(self, *points):
            flatten(contours[-1], [complex(*p) / scale for p in points], 1 / n**1.65)

        _qCurveToOne = _curveToOne

    glyph_set = font.getGlyphSet()
    glyph_set[name].draw(Pen(glyph_set))
    return [tuple(ps) for ps in contours if len(ps) >= 3]


def _shape(face, text, spacing):
    font, shaping = _font(*face)
    if shaping:
        import uharfbuzz as hb

        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(shaping, buf, {"liga": not spacing, "kern": True})
        for item, pos in zip(buf.glyph_infos, buf.glyph_positions):
            if not item.codepoint:
                raise Incompatible("Font does not cover every character.")
            yield font.getGlyphName(item.codepoint), pos.x_advance, pos.x_offset, pos.y_offset
        return
    if any(
        unicodedata.combining(ch)
        or unicodedata.bidirectional(ch) in ("R", "AL", "AN")
        or "\u0900" <= ch <= "\u109f"
        or ch == "\u200d"
        for ch in text
    ):
        raise Incompatible("Install uharfbuzz to shape this script.")
    cmap = font.getBestCmap()
    kern = next((t.kernTable for t in font["kern"].kernTables if t.format == 0), {}) if "kern" in font else {}
    names = [cmap.get(ord(ch)) for ch in text]
    if not all(names):
        raise Incompatible("Font does not cover every character.")
    if "GSUB" in font and not spacing:
        table = font["GSUB"].table
        if table.FeatureList:
            lookups = {
                i
                for f in table.FeatureList.FeatureRecord
                if f.FeatureTag == "liga"
                for i in f.Feature.LookupListIndex
            }
            for i in sorted(lookups):
                for sub in table.LookupList.Lookup[i].SubTable:
                    for k, name in enumerate(names):
                        for lig in getattr(sub, "ligatures", {}).get(name, ()):
                            if names[k + 1 : k + lig.CompCount] == lig.Component:
                                names[k : k + lig.CompCount] = [lig.LigGlyph]
                                break
    for name, following in zip(names, names[1:] + [None]):
        yield name, font["hmtx"][name][0] + kern.get((name, following), 0), 0, 0


def _layout(c, n):
    style, paragraphs = c["style"], c["payload"]["paragraphs"]
    w, h = c["bounds"]["width"], c["bounds"]["height"]
    pad = finite(style.get("padding", 0), minimum=0)
    if len(paragraphs) > 64 or sum(len(r["text"]) + 1 for p in paragraphs for r in p["runs"]) > 256:
        raise Incompatible("Use at most 256 characters and runs for text outlines.")
    y, word, glyph, lines = pad, 0, 0, []
    for index, p in enumerate(paragraphs):
        base = {**style, **p.get("style", {})}
        align = base.get("align", "left")
        if align == "justify":
            raise Incompatible("Justified text requires browser layout.")
        if index:
            y += finite(style.get("paragraph_spacing", 0))
        x, line, height = 0, [], 0

        def flush():
            nonlocal x, y, line, height
            offset = max(0, w - 2 * pad - x) * {"center": 0.5, "right": 1}.get(align, 0)
            for item in line:
                lines.append((pad + offset, y + height / 2, item))
            x, y, line, height = 0, y + (height or base.get("font_size", 24) * 1.15), [], 0

        for run in p["runs"]:
            s = {**base, **run.get("style", {})}
            face = (
                s.get("font_family", ""),
                int(finite(s.get("font_weight", 700 if s.get("bold") else 400), minimum=1, maximum=1000)),
                bool(s.get("italic")),
            )
            size = finite(s.get("font_size", 24), minimum=0.1, maximum=10000)
            spacing = finite(s.get("letter_spacing", 0), minimum=-100, maximum=500)
            line_height = size * finite(s.get("line_spacing", 1.15), minimum=0.1, maximum=10)
            font, _ = _font(*face)
            scale = size / font["head"].unitsPerEm
            mid = (font["hhea"].ascent + font["hhea"].descent) * scale / 2
            text = unicodedata.normalize("NFC", run["text"]).replace("\r\n", "\n").replace("\t", "    ")
            tokens = re.findall(r"\n|[^\S\n]+|\S+", text)
            if any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text):
                if len(tokens) != 1:
                    raise Incompatible("Bi-directional line layout requires native text rendering.")
            for token in tokens:
                if token == "\n":
                    flush()
                    continue
                shapes = list(_shape(face, token, spacing))
                wrap = style.get("wrap", True)
                if (
                    x
                    and wrap
                    and not token.isspace()
                    and x + sum(a * scale + spacing for _, a, _, _ in shapes) > w - 2 * pad
                ):
                    flush()
                for name, advance, dx, dy in shapes:
                    if x and wrap and not token.isspace() and x + advance * scale > w - 2 * pad:
                        flush()
                    height = max(height, line_height)
                    if not token.isspace():
                        line.append(
                            (x + dx * scale, mid - dy * scale, size, _outline(face, name, n), word, glyph)
                        )
                        glyph += 1
                    x += advance * scale + spacing
                if not token.isspace():
                    word += 1
        flush()
    shift = max(0, h - pad - y) * {"middle": 0.5, "bottom": 1}.get(style.get("vertical_align"), 0)
    ratio = min(1.0, (h - 2 * pad) / max(0.001, y - pad)) if style.get("text_fit") == "auto" else 1.0
    result = []
    for x, top, (dx, dy, size, contours, word, glyph) in lines:
        for ps in contours:
            pts = [
                complex(
                    (pad + (x - pad + dx + p.real * size) * ratio) / w,
                    (pad + shift + (top - pad + dy - p.imag * size) * ratio) / h,
                )
                for p in ps
            ]
            result.append(Outline(pts, word=word, glyph=glyph))
            if len(result) > 96:
                raise Incompatible("Text exceeds 96 contours.")
    return result


def glyphs(c, n):
    try:
        with _lock:
            return _layout(c, n)
    except Incompatible:
        raise
    except (
        ImportError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        ArithmeticError,
        IndexError,
    ) as exc:
        raise Incompatible("Unable to extract validated OpenType outlines.") from exc
