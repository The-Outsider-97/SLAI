"""Make an application's window, installer and Android icons from its logo (development tool; the results are committed).

    python tools/packager/icons.py <application folder> <logo.png> [--android-only] [--background "#1b2028"]

The logo is only scaled, never redrawn or recoloured:

    src-tauri/icons/{32x32,128x128,128x128@2x,icon}.png, icon.ico, icon.icns     the Windows installer and window
    src-tauri/splash/logo.png                                                    the start-up page
    src-tauri/mobile/android/res/mipmap-*/ic_launcher*.png                       the Android launcher (legacy, round and adaptive foreground)

Needs Pillow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

DENSITIES = {"mdpi": 1, "hdpi": 1.5, "xhdpi": 2, "xxhdpi": 3, "xxxhdpi": 4}       # launcher icon: 48 dp; adaptive layers: 108 dp


def fitted(logo: Image.Image, side: int, fill: float = 1.0) -> Image.Image:
    """The logo scaled to fit a transparent square, using ``fill`` of its width, centred."""
    inner = max(1, round(side * fill))
    scale = inner / max(logo.size)
    picture = logo.resize((max(1, round(logo.width * scale)), max(1, round(logo.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.alpha_composite(picture, ((side - picture.width) // 2, (side - picture.height) // 2))
    return canvas


ADAPTIVE = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background"/>
    <foreground android:drawable="@mipmap/ic_launcher_foreground"/>
</adaptive-icon>
"""
BACKGROUND = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="ic_launcher_background">{background}</color>
</resources>
"""


def window_icons(logo: Image.Image, tauri: Path) -> None:
    icons = tauri / "icons"
    icons.mkdir(parents=True, exist_ok=True)
    for name, side in (("32x32.png", 32), ("128x128.png", 128), ("128x128@2x.png", 256), ("icon.png", 512)):
        fitted(logo, side).save(icons / name)
    fitted(logo, 256).save(icons / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    fitted(logo, 1024).save(icons / "icon.icns")
    (tauri / "splash").mkdir(parents=True, exist_ok=True)
    fitted(logo, 256).save(tauri / "splash" / "logo.png")


def android_icons(logo: Image.Image, tauri: Path, background: str) -> None:
    res = tauri / "mobile" / "android" / "res"
    for density, factor in DENSITIES.items():
        folder = res / f"mipmap-{density}"
        folder.mkdir(parents=True, exist_ok=True)
        launcher, layer = round(48 * factor), round(108 * factor)
        for name, round_shape in (("ic_launcher.png", False), ("ic_launcher_round.png", True)):
            base = Image.new("RGBA", (launcher, launcher), background)
            base.alpha_composite(fitted(logo, launcher, 0.82))
            if round_shape:
                mask = Image.new("L", (launcher, launcher), 0)
                ImageDraw.Draw(mask).ellipse((0, 0, launcher - 1, launcher - 1), fill=255)
                base.putalpha(mask)
            base.save(folder / name)
        fitted(logo, layer, 0.60).save(folder / "ic_launcher_foreground.png")       # the safe zone of an adaptive icon is its middle 66 %
    for name, text in (("mipmap-anydpi-v26/ic_launcher.xml", ADAPTIVE), ("values/ic_launcher_background.xml", BACKGROUND.format(background=background))):
        (res / name).parent.mkdir(parents=True, exist_ok=True)
        (res / name).write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("app", type=Path)
    ap.add_argument("logo", type=Path)
    ap.add_argument("--android-only", action="store_true")
    ap.add_argument("--background", default="#ffffff", help="behind the logo in the Android launcher")
    args = ap.parse_args()
    logo, tauri = Image.open(args.logo).convert("RGBA"), args.app.resolve() / "src-tauri"
    if not args.android_only:
        window_icons(logo, tauri)
    android_icons(logo, tauri, args.background)
    print(f"Icons written under {tauri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
