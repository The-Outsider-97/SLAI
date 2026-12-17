"""References to the sounds a presentation plays: deck music, a slide's arrival and an effect.

The sounds themselves are ordinary content-addressed audio assets inside the package, so a deck stays self-contained.
"""
from __future__ import annotations

import re

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

_ASSET = re.compile(r"sha256-[0-9a-f]{64}")


def validate_sound(value, *, loop=False):
    """`{asset_id, volume}`, plus `loop` for the deck's music. Returns a clean copy."""
    keys = {"asset_id", "volume", "loop"} if loop else {"asset_id", "volume"}
    if not isinstance(value, dict) or set(value) - keys or "asset_id" not in value:
        raise ValidationError("invalid sound")
    if not isinstance(value["asset_id"], str) or not _ASSET.fullmatch(value["asset_id"]):
        raise ValidationError("a sound refers to an audio asset")
    clean = {"asset_id": value["asset_id"],
             "volume": finite(value.get("volume", 1.0), "sound volume", minimum=0, maximum=1)}
    if loop:
        if type(value.get("loop", True)) is not bool:
            raise ValidationError("music loop is either on or off")
        clean["loop"] = value.get("loop", True)
    return clean


def sound_refs(data):
    """The audio asset ids something in the presentation plays."""
    music = data.get("playback", {}).get("music")
    found = {music["asset_id"]} if music else set()
    for slide in data["slides"]:
        sound = slide["transition"].get("sound")
        if sound:
            found.add(sound["asset_id"])
        found.update(t["sound"]["asset_id"] for t in slide["timeline"]["tracks"] if t.get("sound"))
    return found
