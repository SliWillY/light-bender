# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Generate application and document icons from a square mark and an optional silhouette."""

import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import platform
import struct
import subprocess
import warnings

from PIL import Image, ImageDraw

TREE = Path(__file__).resolve().parents[2]
WINDOWS = Path("release/windows")
MAC = Path("release/darwin")
RESOURCES = MAC / "Blender.app/Contents/Resources"
COMPOSER = MAC / "blender_liquid_glass.icon"
UI = Path("release/datafiles/icons_svg")
DESKTOP = Path("release/freedesktop/icons")
DOCS = Path("doc/python_api/static")
ICO_SIZES = [(n, n) for n in (16, 24, 32, 48, 64, 96, 128, 256)]


def read_mark(path):
    if path.suffix.lower() == ".svg":
        try:
            import cairosvg
        except (ImportError, OSError) as error:
            raise SystemExit("SVG input requires CairoSVG and Cairo. A 1024 px PNG only needs Pillow.") from error

        # Let the renderer preserve the aspect ratio so we can reject non-square input.
        path = BytesIO(cairosvg.svg2png(url=str(path.resolve()), output_width=1024))
    with Image.open(path, formats=["PNG"]) as image:
        if image.size != (1024, 1024):
            raise ValueError("Expected a square SVG or a 1024 x 1024 PNG")
        mark = image.convert("RGBA")
    alpha = mark.getchannel("A")
    if alpha.getextrema()[1] < 128:
        raise ValueError("The mark must have a visible foreground")
    if alpha.getextrema()[0] >= 128:
        # An opaque tile needs internal contrast to read as a one-color glyph.
        mask = mark.convert("L")
        if mask.getpixel((0, 0)) > 127:
            mask = mask.point(lambda v: 255 - v)
        # Light Bender (D127), B11 R-3 N7: luminance alone cannot separate a gradient.
        warnings.warn("Opaque icon. Check the monochrome icons for background gradients "
                      "that cross the luminance threshold. Use transparency to exclude them.")
    else:
        mask = alpha
    mask = mask.point(lambda v: 255 if v >= 128 else 0)
    if mask.getextrema() != (0, 255):
        raise ValueError("Use a transparent background or contrasting foreground")
    white = Image.new("RGBA", mark.size, "white")
    white.putalpha(mask)
    return mark, white


def stamp(canvas, mark, center, side):
    x, y = center
    tile = mark.resize((side, side), Image.Resampling.LANCZOS)
    canvas.paste(tile, (x - side // 2, y - side // 2), tile)
    return canvas


def document(mark):
    page = Image.new("RGBA", mark.size)
    pen = ImageDraw.Draw(page)
    pen.polygon([(140, 24), (650, 24), (884, 258), (884, 1000), (140, 1000)],
                fill="white", outline="#737983", width=26)
    pen.polygon([(650, 24), (650, 258), (884, 258)], fill="#b0b6bf")
    tile = mark.resize((660, 660), Image.Resampling.LANCZOS)
    page.alpha_composite(tile, (182, 284))
    return page


def vector_paths(image):
    # NanoSVG cannot display an embedded PNG. Group scan lines into filled paths,
    # keeping one path per color so adjacent rows share an edge at small sizes.
    resolution = 512
    small = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
    colors = small.convert("RGB").quantize(32, dither=Image.Dither.NONE).convert("RGB")
    colors.putalpha(small.getchannel("A").point(lambda v: 255 if v >= 128 else 0))
    rows = defaultdict(list)
    pixels = colors.load()
    for y in range(resolution):
        x = 0
        while x < resolution:
            color = pixels[x, y]
            end = x + 1
            while end < resolution and pixels[end, y] == color:
                end += 1
            if color[3]:
                rows[color[:3]].append(f"M{x} {y}H{end}v1H{x}z")
            x = end
    return "".join('<path fill="#%02x%02x%02x" d="%s"/>' % (*rgb, "".join(runs))
                   for rgb, runs in rows.items())


def svg(paths, width, height, side, x=0, y=0, frame=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">{frame}'
            f'<g transform="translate({x} {y}) scale({side / 512})">{paths}</g></svg>')


def icns(image, *, document_icon=False):
    # Include the small 1x sizes as PNG chunks too. Pillow's default starts at 32 px.
    sizes = {b"icp4": 16, b"icp5": 32, b"ic11": 32, b"ic12": 64,
             b"ic07": 128, b"ic08": 256, b"ic13": 256, b"ic14": 512}
    if document_icon:
        sizes.update({b"ic09": 512, b"ic10": 1024})
    chunks = bytearray()
    for kind, size in sizes.items():
        png = BytesIO()
        image.resize((size, size), Image.Resampling.LANCZOS).save(png, format="PNG")
        chunks.extend(struct.pack(">4sI", kind, png.tell() + 8))
        chunks.extend(png.getvalue())
    return struct.pack(">4sI", b"icns", len(chunks) + 8) + chunks


def splash_template(source, mark):
    # The unused GIMP template has a 96 x 96 RGBA logo layer. Keep every other
    # layer and all offsets intact. Redirect just its four tiles to new RLE data.
    data = bytearray(source.read_bytes())
    if (data[:14] != b"gimp xcf file\0" or
            struct.unpack_from(">6I", data, 3825) != (96, 96, 4, 3849, 18706, 0)):
        raise ValueError("The GIMP template layout changed. Review the logo layer first.")
    original_size = 1267126
    if len(data) == original_size and struct.unpack_from(">4I", data, 3857) == (3877, 10703, 14371, 16987):
        data[3877:18706] = bytes(18706 - 3877)
    elif len(data) == original_size + 96 * 96 * 4 + 48 and struct.unpack_from(">I", data, 3857)[0] == original_size:
        data = data[:original_size]
    else:
        raise ValueError("Unexpected logo tiles in the GIMP template")
    image = mark.resize((96, 96), Image.Resampling.LANCZOS)
    for i, (x, y) in enumerate(((0, 0), (64, 0), (0, 64), (64, 64))):
        struct.pack_into(">I", data, 3857 + 4 * i, len(data))
        tile = image.crop((x, y, min(x + 64, 96), min(y + 64, 96)))
        for channel in tile.split():
            pixels = channel.tobytes()
            data.extend(struct.pack(">BH", 128, len(pixels)))
            data.extend(pixels)
    return data


def generate(mark, white, root):
    def target(name):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        return path

    black = Image.new("RGBA", white.size, "black")
    black.putalpha(white.getchannel("A"))
    page = document(mark)
    for name, image in (("winblender", mark), ("winblenderfile", page)):
        image.save(target(WINDOWS / f"icons/{name}.ico"), sizes=ICO_SIZES)

    assets = WINDOWS / "msix/Assets"
    for path in sorted((TREE / assets).rglob("*.png")):
        with Image.open(path) as original:
            w, h = original.size
        is_target = "targetsize-" in path.name
        variant = path.parent.name
        glyph = {"contrast-black": white, "contrast-white": black}.get(variant, mark)
        background = variant.removeprefix("contrast-") if is_target and glyph is not mark else (0, 0, 0, 0)
        tile = Image.new("RGBA", (w, h), background)
        side = h if is_target or h <= 64 else round(h * 0.66)
        tile.alpha_composite(glyph.resize((side, side), Image.Resampling.LANCZOS),
                             ((w - side) // 2, (h - side) // 2))
        tile.save(target(path.relative_to(TREE)))

    wix = WINDOWS / "installer_wix"
    for name, box in (("WIX_UI_BANNER.bmp", (388, 0, 493, 58)),
                      ("WIX_UI_DIALOG.png", (0, 0, 165, 65))):
        with Image.open(TREE / wix / name) as original:
            panel = original.convert("RGB")
        panel.paste("#232933", box)
        stamp(panel, mark, ((box[0] + box[2]) // 2, box[3] // 2), 48).save(target(wix / name))

    mono = vector_paths(white)
    color = vector_paths(mark)
    files = {
        UI / "blender.svg": svg(mono, 1800, 1500, 1500, 150),
        UI / "blender_logo_large.svg": svg(mono, 5236.3638, 1600, 1600),
        DESKTOP / "scalable/apps/blender.svg": svg(color, 128, 128, 128),
        DESKTOP / "symbolic/apps/blender-symbolic.svg": svg(vector_paths(black), 16, 16, 16),
        COMPOSER / "Assets/Blender Logo.svg": svg(color, 1024, 1024, 1024),
        DOCS / "blender_logo.svg": svg(color, 207.9987, 60.226818, 60, 74),
    }
    for name, dash in (("file_blend", ""), ("file_backup", ' stroke-dasharray="130 100"')):
        frame = (f'<path fill="none" stroke="#fff" stroke-opacity=".6" stroke-width="90"{dash} '
                 'd="M1300 490V120H500L120 500V1480H490M120 500H500V120"/>')
        files[UI / f"{name}.svg"] = svg(mono, 1600, 1600, 980, 560, 560, frame)
    for name, data in files.items():
        target(name).write_text(data + "\n", encoding="utf-8", newline="\n")
    mark.resize((192, 192), Image.Resampling.LANCZOS).save(target(DOCS / "favicon.png"))

    template = Path("release/datafiles/splash_template.xcf")
    target(template).write_bytes(splash_template(TREE / template, mark))
    for name in ("background.tif", "buildbot/background.tif"):
        with Image.open(TREE / MAC / name) as original:
            panel = original.convert("RGB")
        ImageDraw.Draw(panel).rounded_rectangle((376, 48, 683, 157), radius=50, fill="#232933")
        stamp(panel, mark, (530, 102), 96).save(target(MAC / name), compression="tiff_lzw")

    target(RESOURCES / "blender_icon_legacy.icns").write_bytes(icns(mark))
    target(RESOURCES / "Blender_Legacy_Document_Icon.icns").write_bytes(icns(page, document_icon=True))
    if platform.system() == "Darwin":
        if root != TREE:
            metadata = COMPOSER / "icon.json"
            target(metadata).write_bytes((TREE / metadata).read_bytes())
        subprocess.run(["xcrun", "actool", str(root / COMPOSER), "--compile", str(root / RESOURCES),
                        "--platform", "macosx", "--minimum-deployment-target", "26.0",
                        "--app-icon", "blender_liquid_glass", "--output-partial-info-plist",
                        str(root / "icon-info.plist")], check=True)
    else:
        print("Rebuild Assets.car on macOS with Xcode before packaging a Mac release.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--root", type=Path, default=TREE, help="Output tree (default: this checkout)")
    parser.add_argument("--one-colour", type=Path, help="Separate white silhouette on transparency")
    args = parser.parse_args()
    mark, white = read_mark(args.source)
    if args.one_colour is not None:
        # Light Bender (D127), B14 item 6: the small menu glyph has its own outline.
        _, white = read_mark(args.one_colour)
    generate(mark, white, args.root.resolve())


if __name__ == "__main__":
    main()
