"""Renders the app icons (PNG) from the logo. Needs Python + playwright + chromium.
   python scripts/make-icons.py   ->  public/icons/icon-192.png, icon-512.png, icon-maskable-512.png, apple-touch-icon.png
The logo itself is public/icons/mark.svg."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
ICONS = ROOT / "public" / "icons"
mark = (ICONS / "mark.svg").read_text()
inner = mark[mark.index(">") + 1: mark.rindex("</svg>")]          # everything inside <svg>
glyph = inner.split("\n", 3)[3]                                       # drop the two background <rect> lines

def svg(size, background, scale):
    """Full-bleed variants (maskable / apple) get a plain square background and the glyph scaled down
    so it stays inside the safe zone that Android / iOS crop to."""
    bg = f'<rect width="512" height="512" rx="{background}" fill="#191919"/>'
    g = f'<g transform="translate(256 256) scale({scale}) translate(-256 -256)">{glyph}</g>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="{size}" height="{size}" fill="none">{bg}{g}</svg>'

jobs = [
    ("icon-192.png", 192, mark.replace('viewBox="0 0 512 512"', 'viewBox="0 0 512 512" width="192" height="192"'), True),
    ("icon-512.png", 512, mark.replace('viewBox="0 0 512 512"', 'viewBox="0 0 512 512" width="512" height="512"'), True),
    ("icon-maskable-512.png", 512, svg(512, 0, 0.74), False),
    ("apple-touch-icon.png", 180, svg(180, 0, 0.86), False),
]
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, size, markup, transparent in jobs:
        page = b.new_page(viewport={"width": size, "height": size}, device_scale_factor=1)
        page.set_content(f'<body style="margin:0;background:transparent">{markup}</body>')
        page.screenshot(path=str(ICONS / name), omit_background=transparent)
        page.close()
        print("wrote", name)
    b.close()
