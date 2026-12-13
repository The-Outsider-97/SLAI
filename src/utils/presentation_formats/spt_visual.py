"""Checked image imports and SDRW previews. Source bytes always belong to the deck."""
from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET
from pathlib import PurePath

from .utils.spt_errors import ValidationError

SDRW = "application/vnd.slai.sdrw+zip"
SVG = "image/svg+xml"
LIMIT = 32 * 1024 * 1024
MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
         ".svg": SVG, ".sdrw": SDRW}
NS = "{http://www.w3.org/2000/svg}"
TAGS = set("svg g title desc path circle ellipse rect polygon polyline line text tspan".split())
ATTRS = set(("xmlns version width height viewBox preserveAspectRatio x y x1 y1 x2 y2 r rx ry cx cy d points "
             "stroke stroke-width stroke-linecap stroke-linejoin stroke-dasharray stroke-dashoffset stroke-miterlimit "
             "fill fill-rule fill-opacity stroke-opacity opacity transform font-family font-size font-weight "
             "font-style text-anchor dominant-baseline id class color vector-effect").split())


def safe_svg(raw):
    """Allow only inert drawing primitives. Never serve the original XML or interpret CSS."""
    if len(raw) > 4 * 1024 * 1024:
        raise ValidationError("SVG exceeds 4 MiB")
    try:
        text = raw.decode("utf-8-sig").strip()
        text = re.sub(r"^<\?xml\s+[^?]*\?>", "", text, count=1)
        if "<!" in re.sub(r"<!--.*?-->", "", text, flags=re.S) or "<?" in text or "\0" in text:
            raise ValueError()
        root = ET.fromstring(text)
        if root.tag not in ("svg", NS+"svg"):
            raise ValueError()
        pending = [(root, 0)]
        count = 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if count > 20000 or depth > 32 or node.tag.removeprefix(NS) not in TAGS:
                raise ValueError()
            node.tag = node.tag.removeprefix(NS)
            for k, v in node.attrib.items():
                if k not in ATTRS or re.search(r"url|javascript|[\\@:;]|/\*", v, re.I) or len(v) > 500000:
                    raise ValueError()
                if k in {"fill", "stroke", "color"} and not re.fullmatch(r"#[a-fA-F0-9]{3,8}|[a-zA-Z]+|rgba?\([\d.,% ]+\)", v):
                    raise ValueError()
            pending.extend((child, depth + 1) for child in node)
        if root.get("viewBox"):
            _, _, width, height = map(float, root.get("viewBox").replace(",", " ").split())
        else:
            width, height = (float(root.attrib[k].removesuffix("px")) for k in ("width", "height"))
            root.set("viewBox", f"0 0 {width} {height}")
        if not (0 < width <= 1e7 and 0 < height <= 1e7):
            raise ValueError()
        root.set("xmlns", NS[1:-1])
        root.set("width", str(width))
        root.set("height", str(height))
        return ET.tostring(root, encoding="utf-8"), width, height
    except (ValueError, KeyError, ET.ParseError, UnicodeError) as exc:
        raise ValidationError("Use a static SVG with dimensions, basic shapes and no external links, styles or scripts.") from exc


def drawing_preview(raw):
    """Use the spatial subsystem for decoding, validation, units, styling and curve expansion."""
    from src.utils.sdrw import SDRWDocument, SpatialFormatError
    try:
        doc = SDRWDocument.from_bytes(raw, mode="read")
        doc.validate().raise_for_errors()
        if not 0 < doc.count() <= 10000:
            raise ValidationError("Choose a drawing with 1 to 10,000 entities.")
        (x, y), (right, top) = doc.bounds()
        scale = max(right-x, top-y, .001)
        pad = scale * .015
        w, h = right-x+2*pad, top-y+2*pad
        svg, _ = doc.to_svg()
        if len(svg) > 8_000_000 or not math.isfinite(w+h):
            raise ValidationError("The drawing is too complex for a slide.")
        root = ET.fromstring(svg)
        root.set("viewBox", f"{x-pad} {-top-pad} {w} {h}")
        root.set("width", str(1000*w/max(w,h)))
        root.set("height", str(1000*h/max(w,h)))
        group = ET.Element(NS+"g", {"transform": "scale(1,-1)", "fill": "none",
                                    "stroke": "#26394a", "stroke-width": str(scale/300)})
        for child in list(root):
            if child.tag == NS+"text":
                child.set("fill", child.get("fill", "#26394a"))
                child.set("stroke", "none")
            group.append(child)
        root[:] = [group]
        # Only a single unambiguous outline is offered for vertex animation.
        extra = {"unit": doc.unit, "bounds": [x, y, right, top]}
        if len(group) == 1 and group[0].get("data-kind") in ("line", "polyline") and group[0].get("data-id"):
            ident = group[0].get("data-id")
            g = doc.get(ident)["geometry"]
            points = g["points"] if "points" in g else [g["start"], g["end"]]
            if 2 <= len(points) <= 64:
                extra["outline"] = {"closed": bool(g.get("closed")), "component": ident,
                                    "vertices": [{"id": str(i), "x": (a-x+pad)/w, "y": (top-b+pad)/h}
                                                 for i, (a, b) in enumerate(points)]}
                extra["paint"] = {"stroke": group[0].get("stroke", "#26394a"),
                                  "fill": group[0].get("fill", "#00000000"),
                                  "stroke_width": float(group[0].get("stroke-width", scale/300))/w}
        if "outline" in extra:
            from .spt_interpolation import checked_geometry
            try:
                checked_geometry(extra["outline"])
            except ValidationError:
                extra.pop("outline")
                extra.pop("paint")
        return ET.tostring(root, encoding="utf-8"), w, h, extra
    except (SpatialFormatError, ValueError, TypeError, KeyError, ArithmeticError, ET.ParseError) as exc:
        raise ValidationError("Invalid or unsupported SDRW drawing.") from exc


def inspect_visual(name, raw):
    """Return portable metadata and a bounded thumbnail. Decode all raster frames at the trust boundary."""
    mime = MIMES.get(PurePath(name).suffix.lower())
    if not mime or not raw or len(raw) > LIMIT:
        raise ValidationError("Choose PNG, JPEG, GIF, WebP, BMP, static SVG or SDRW up to 32 MiB.")
    extra = {}
    if mime == SDRW:
        thumb, w, h, extra = drawing_preview(raw)
    elif mime == SVG:
        thumb, w, h = safe_svg(raw)
    else:
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise ValidationError("Install Pillow in the SLAI environment to import raster pictures.") from exc
        try:
            with Image.open(io.BytesIO(raw), formats=[mime.split("/")[1].upper()]) as image:
                w, h = image.size
                if max(w, h) > 16384 or w*h > 32_000_000:
                    raise ValidationError("Picture exceeds 32 megapixels or 16,384 pixels per side.")
                if image.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
                for index in range(501):
                    try:
                        image.seek(index)
                    except EOFError:
                        break
                    if index == 500 or (index+1)*w*h > 100_000_000:
                        raise ValidationError("Too many animated image frames or pixels.")
                    image.load()
                    if not index:
                        frame = ImageOps.exif_transpose(image).convert("RGBA")
                        frame.thumbnail((280, 200))
                        out = io.BytesIO()
                        frame.save(out, "PNG")
                        thumb = out.getvalue()
        except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
            raise ValidationError("Corrupt image or filename does not match the image format.") from exc
    if not .001 <= w/h <= 1000:
        raise ValidationError("The image is too narrow or too wide.")
    return {"media_type": mime, "width": w, "height": h, "size": len(raw), **extra}, thumb


def preview_bytes(raw, mime):
    if mime == SDRW:
        return SVG, drawing_preview(raw)[0]
    if mime == SVG:
        return SVG, safe_svg(raw)[0]
    from .spt_embeds import _detect_type
    if mime not in MIMES.values() or _detect_type(raw) != mime:
        raise ValidationError("Invalid visual asset.")
    return mime, raw
