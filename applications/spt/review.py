"""Read native presentation content once per check and address each finding precisely."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import PurePath

from applications.tools.errors import BadRequest

MAX_TEXT = 200_000
MAX_BLOCKS = 10_000
MAX_FINDINGS = 500
WHERE = {
    "deck": "Presentation title", "title": "Title", "text": "Text", "notes": "Speaker notes",
    "alt": "Image description", "table": "Table", "category": "Chart category", "series": "Chart series",
    "equation": "Equation", "comment": "Comment", "name": "Object name", "source": "Source file",
    "slide": "Slide", "object": "Object",
}


@dataclass(frozen=True)
class Scope:
    kind: str = "deck"
    slide: str | None = None
    ids: frozenset[str] = frozenset()

    @classmethod
    def parse(cls, data):
        kind = data.get("scope", "deck")
        if kind == "deck":
            return cls()
        if kind not in ("slide", "selection") or not isinstance(data.get("slide"), str):
            raise BadRequest("Choose a deck, slide or selection to review.")
        ids = data.get("element_ids") if kind == "selection" else []
        if kind == "selection" and (
            not isinstance(ids, list) or not ids or not all(isinstance(key, str) for key in ids)
        ):
            raise BadRequest("Select one or more objects to review.")
        return cls(kind, data["slide"], frozenset(ids))

    def slides(self, doc):
        rows = doc.query_slides(limit=None)
        if self.slide is not None and not any(row["id"] == self.slide for row in rows):
            raise BadRequest("That slide is no longer in the presentation.")
        for number, row in enumerate(rows, 1):
            if self.slide is not None and row["id"] != self.slide:
                continue
            slide = doc.slide_details(row["id"])
            if self.ids:
                if not self.ids.issubset(slide["object_ids"]):
                    raise BadRequest("The selection contains objects from another slide.")
                slide["elements"] = [e for e in slide["elements"] if e["id"] in self.ids]
            yield number, slide


def location(item):
    where = item["where"]
    label = WHERE[where]
    if where == "table":
        label += f" · row {item['entry'] + 1}, column {item['line'] + 1}"
    elif where == "notes" and (item.get("entry") or item.get("line")):
        label += f" · note {item['entry'] + 1}, line {item['line'] + 1}"
    elif where in {"category", "series", "text", "comment"} and item.get("line"):
        label += f" · {item['line'] + 1}"
    return {
        "where": label, "field": where, "element_id": item["element_id"],
        "slide_number": item["slide_number"], "slide_id": item["slide_id"],
        "locked": item.get("locked", False), "hidden": item.get("hidden", False),
    }


def _lines(value):
    for index, entry in enumerate(value):
        text = entry.get("text") if isinstance(entry, dict) else entry
        if isinstance(text, str):
            yield index, text


def deck_texts(doc, *, alt_text=False, privacy=False, scope=Scope()):
    """Only collect content inside the requested scope. Keep native addresses on the server."""
    out, size = [], 0
    for number, slide in scope.slides(doc):
        def add(where, text, element=None, line=0, entry=0, offset=0):
            nonlocal size
            if not isinstance(text, str) or not text.strip():
                return
            size += len(text)
            if size > MAX_TEXT or len(out) >= MAX_BLOCKS:
                raise BadRequest("Too much text for one check. Try a slide or a selection.")
            out.append({
                "slide_id": slide["id"], "slide_number": number, "where": where,
                "element_id": element["id"] if element else None, "entry": entry, "line": line,
                "text": text, "offset": offset, "locked": bool(element and element["locked"]),
                "hidden": where != "deck" and (slide["hidden"] or bool(element and not element["visible"])),
            })

        if scope.kind == "deck" and number == 1 and doc.title != "Untitled":
            add("deck", doc.title)
        if not scope.ids:
            add("title", slide["title"])
        for obj in slide["elements"]:
            payload = obj["payload"]
            if obj["kind"] in {"shape", "text"}:
                offset = 0  # Native character positions must also address the browser's UTF-16 text fields.
                for line, paragraph in enumerate(payload.get("paragraphs", ())):
                    value = "".join(r["text"] for r in paragraph["runs"])
                    add("text", value, obj, line, offset=offset)
                    offset += len(value.encode("utf-16-le")) // 2 + 1
            elif obj["kind"] == "table":
                for row, cells in enumerate(payload["rows"]):
                    for column, cell in enumerate(cells):
                        value = cell.get("text") if isinstance(cell, dict) else cell
                        if privacy and isinstance(value, (int, float)):
                            value = str(value)
                        add("table", value, obj, column, row)
            elif obj["kind"] == "chart":
                for pos, series in enumerate(payload["series"]):
                    add("series", series.get("name"), obj, pos)
                categories = payload.get("categories")
                if isinstance(categories, list):
                    for pos, value in enumerate(categories):
                        add("category", value, obj, pos)
            elif privacy and obj["kind"] == "equation":
                add("equation", payload.get("source"), obj)
            if alt_text or privacy:
                add("alt", obj["accessibility"].get("alt_text"), obj)
            if privacy:
                add("name", obj.get("name"), obj)
        if not scope.ids:
            offset = 0
            for entry, text in _lines(slide["notes"]):
                for line, part in enumerate(text.split("\n")):
                    add("notes", part, line=line, entry=entry, offset=offset)
                    offset += len(part.encode("utf-16-le")) // 2 + 1
            if privacy:
                for index, text in _lines(slide["comments"]):
                    add("comment", text, line=index)
                for source in slide["source_refs"]:
                    if isinstance(source, dict):
                        add("source", source.get("name"))
    return out


def slide_checks(doc, scope):
    """SPT's structural checks are independent of any installed model or language pack."""
    found, scanned, count = [], 0, 0
    titles = Counter(row["title"].strip().casefold() for row in doc.query_slides(limit=None)) if scope.kind == "deck" else {}
    for number, slide in scope.slides(doc):
        scanned += 1

        def flag(field, message, obj=None):
            nonlocal count
            count += 1
            if len(found) < MAX_FINDINGS:
                found.append({
                    **location({"slide_id": slide["id"], "slide_number": number, "where": field,
                                "element_id": obj["id"] if obj else None, "locked": bool(obj and obj["locked"]),
                                "hidden": slide["hidden"] or bool(obj and not obj["visible"])}),
                    "message": message,
                })

        if not scope.ids:
            title = slide["title"].strip().casefold()
            if title in ("", "untitled slide", "title slide"):
                flag("title", "Give this slide a descriptive title for navigation.")
            elif titles.get(title, 0) > 1:
                flag("title", "This title occurs more than once. Check that the slides are easy to tell apart.")
            if slide["hidden"]:
                flag("slide", "Skipped during a linear show. A link can still open this slide.")
            if not any(obj["visible"] and obj["kind"] != "group" for obj in slide["elements"]):
                flag("slide", "This slide has no visible objects.")
        reading_order = set(slide["reading_order"])
        for obj in slide["elements"]:
            if not obj["visible"] or obj["kind"] == "group":
                continue
            access = obj["accessibility"]
            if obj["kind"] in ("text", "shape"):
                text = "\n".join("".join(r["text"] for r in paragraph["runs"])
                                for paragraph in obj["payload"].get("paragraphs", ())).strip()
                if obj.get("placeholder") and not text and obj["kind"] in ("text", "shape") and "paragraphs" in obj["payload"]:
                    flag("text", f"This {obj['placeholder']['role']} placeholder is empty. It is left out of the show; fill it in or remove it.", obj)
                elif obj.get("placeholder", {}).get("role") == "image" and obj["kind"] == "shape" and "paragraphs" not in obj["payload"]:
                    flag("object", "This picture placeholder is empty. It is left out of the show; add a picture or remove it.", obj)
                elif text == "Your text" or (not text and obj["kind"] == "text"):
                    flag("text", "Replace the placeholder or remove the empty text box.", obj)
            if access["role"] == "decorative":
                continue
            if obj["id"] not in reading_order:
                flag("object", "This object is absent from the slide reading order.", obj)
            if obj["kind"] in ("image", "sdrw", "sgeo", "chart"):
                alt = (access.get("alt_text") or "").strip().casefold()
                if alt in ("", "image", "picture", "drawing", "chart", "sdrw", "sgeo") or PurePath(alt).suffix in {
                    ".sdrw", ".sgeo", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
                }:
                    flag("alt", "Describe the visual's meaning in the alt text.", obj)
    return {"findings": found, "scanned": scanned, "total": count, "truncated": count > len(found)}


def _splice(runs, start, end, replacement):
    """Replace characters ``start:end`` of a paragraph, each run keeping its own style."""
    out, position = [], 0
    for run in runs:
        text, size = run["text"], len(run["text"])
        if position <= start < position + size:
            text = text[: start - position] + replacement + text[max(end - position, 0) :]
        elif start < position < end:
            text = text[end - position :]
        position += size
        if text:
            out.append({**run, "text": text})
    return out or [{**runs[0], "text": ""}]


def corrections(doc, report, fixes):
    """Build one native transaction for exactly the selected edits, preserving styles and metadata."""
    by_id = {i["id"]: i for i in report["issues"]}
    seen, changes = set(), {}
    if not isinstance(fixes, list) or not fixes or len(fixes) > len(by_id):
        raise BadRequest("Choose one or more corrections from this report.")
    for fix in fixes:
        key = fix.get("id") if isinstance(fix, dict) else None
        issue = by_id.get(key) if isinstance(key, str) else None
        if not issue or key in seen or fix.get("replacement") not in issue["suggestions"]:
            raise BadRequest("Choose each offered correction at most once.")
        if issue["locked"]:
            raise BadRequest("Unlock the object and check it again.")
        seen.add(key)
        changes.setdefault(issue["_block"], []).append((issue["_start"], issue["_end"], fix["replacement"]))

    slides, elements, slide_updates, object_updates, ops = {}, {}, {}, {}, []
    for block, edits in changes.items():
        item = report["texts"][block]
        sid, eid, field = item["slide_id"], item["element_id"], item["where"]
        if sid not in slides:
            slides[sid] = doc.slide_details(sid)
            elements.update({e["id"]: e for e in slides[sid]["elements"]})
        line, entry = item["line"], item["entry"]
        value, limit = item["text"], len(item["text"])
        edits.sort(reverse=True)
        for start, end, replacement in edits:
            if not 0 <= start < end <= limit:
                raise BadRequest("Some corrections overlap. Choose one correction for each passage.")
            value, limit = value[:start] + replacement + value[end:], start
        if field == "deck":
            ops.append({"op": "rename_presentation", "title": value})
        elif field == "title":
            slide_updates.setdefault(sid, {})["title"] = value
        elif field == "notes":
            notes = slide_updates.setdefault(sid, {}).setdefault("notes", slides[sid]["notes"])
            note = notes[entry]
            parts = (note if isinstance(note, str) else note["text"]).split("\n")
            parts[line] = value
            text = "\n".join(parts)
            notes[entry] = text if isinstance(note, str) else {**note, "text": text}
        elif field == "alt":
            object_updates.setdefault(eid, {})["accessibility"] = {**elements[eid]["accessibility"], "alt_text": value}
        else:
            payload = object_updates.setdefault(eid, {}).setdefault("payload", elements[eid]["payload"])
            if field == "text":
                paragraph = payload["paragraphs"][line]
                for start, end, replacement in edits:
                    paragraph["runs"] = _splice(paragraph["runs"], start, end, replacement)
            elif field == "table":
                row = payload["rows"][entry]
                row[line] = {**row[line], "text": value} if isinstance(row[line], dict) else value
            elif field == "series":
                payload["series"][line]["name"] = value
            elif field == "category":
                payload["categories"][line] = value
            else:
                raise BadRequest("This field cannot be corrected.")
    ops.extend({"op": "update_slide", "slide_id": sid, "updates": data} for sid, data in slide_updates.items())
    ops.extend({"op": "update_element", "element_id": eid, "updates": data} for eid, data in object_updates.items())
    return ops, len(seen)
