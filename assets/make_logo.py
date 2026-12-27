"""Draws the TurboXDNA logo: the NPU's 16 cores (a 4 x 4 grid) with a spark breaking out of one corner.
python assets/make_logo.py writes the mark (PNG, SVG, ICO) and the banner next to this file."""
import math
import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
BG, BG2, DIM = (10, 12, 24), (21, 24, 46), (38, 43, 74)
RAMP = [(255, 236, 190), (255, 176, 84), (255, 104, 104), (178, 86, 214), (92, 84, 200), DIM]
S = 1024                       # the mark's design size
TILE, GAP, R = 150, 30, 38
ORG = (S - 4 * TILE - 3 * GAP) // 2
STAR_C = (ORG + 3 * (TILE + GAP) + TILE // 2, ORG + TILE // 2)


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def ramp(t):
    p = min(max(t, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(p), len(RAMP) - 2)
    return mix(RAMP[i], RAMP[i + 1], p - i)


def tiles():
    """(x, y, colour) of the 15 tiles; the sixteenth is the star"""
    for row in range(4):
        for col in range(4):
            d = math.hypot(3 - col, row) / math.hypot(3, 3)
            if d:
                yield ORG + col * (TILE + GAP), ORG + row * (TILE + GAP), ramp(0.12 + d * 0.95)


def star(r_long=178, r_short=34, n=24):
    """a four-point star with concave sides"""
    cx, cy = STAR_C
    tips = [(cx, cy - r_long), (cx + r_long, cy), (cx, cy + r_long), (cx - r_long, cy)]
    pts = []
    for i in range(4):
        a, b = tips[i], tips[(i + 1) % 4]
        sx, sy = [(1, -1), (1, 1), (-1, 1), (-1, -1)][i]
        c = (cx + sx * r_short, cy + sy * r_short)
        for k in range(n):
            t = k / n
            pts.append(tuple((1 - t) ** 2 * a[j] + 2 * (1 - t) * t * c[j] + t * t * b[j] for j in range(2)))
    return pts


def mark(size, plate=True):
    k = 2                      # drawn at twice the design size, then scaled down
    w = S * k
    img = Image.new("RGBA", (w, w))
    if plate:
        grad = Image.linear_gradient("L").resize((w, w))
        body = Image.composite(Image.new("RGBA", (w, w), BG + (255,)), Image.new("RGBA", (w, w), BG2 + (255,)), grad)
        m = Image.new("L", (w, w))
        ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, w - 1], 220 * k, fill=255)
        img.paste(body, (0, 0), m)

    def glow(draw_on, radius, alpha=255):
        layer = Image.new("RGBA", (w, w))
        draw_on(ImageDraw.Draw(layer))
        layer = layer.filter(ImageFilter.GaussianBlur(radius * k))
        layer.putalpha(layer.getchannel("A").point(lambda v: v * alpha // 255))
        img.alpha_composite(layer)

    def draw_tiles(d):
        for x, y, c in tiles():
            d.rounded_rectangle([x * k, y * k, (x + TILE) * k, (y + TILE) * k], R * k, fill=c + (255,))

    cx, cy = STAR_C
    glow(draw_tiles, 28, 90)
    draw_tiles(ImageDraw.Draw(img))
    glow(lambda d: d.ellipse([(cx - 125) * k, (cy - 125) * k, (cx + 125) * k, (cy + 125) * k], fill=(255, 190, 110, 255)), 55, 170)
    pts = [(x * k, y * k) for x, y in star()]
    glow(lambda d: d.polygon(pts, fill=(255, 214, 150, 255)), 14)
    ImageDraw.Draw(img).polygon(pts, fill=(255, 250, 236, 255))
    return img.resize((size, size), Image.LANCZOS)


def svg():
    hexc = "#%02x%02x%02x"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}">',
           f'<rect width="{S}" height="{S}" rx="220" fill="{hexc % BG}"/>']
    out += [f'<rect x="{x}" y="{y}" width="{TILE}" height="{TILE}" rx="{R}" fill="{hexc % c}"/>' for x, y, c in tiles()]
    out.append('<path fill="#fffaec" d="M' + " L".join(f"{x:.1f} {y:.1f}" for x, y in star()) + 'Z"/>')
    return "\n".join(out) + "\n</svg>\n"


def banner(w=1600, h=640):
    img = Image.new("RGBA", (w, h), BG + (255,))
    haze = Image.new("RGBA", (w, h))
    ImageDraw.Draw(haze).ellipse([120, -60, 700, 520], fill=(122, 70, 170, 110))
    img.alpha_composite(haze.filter(ImageFilter.GaussianBlur(140)))
    img.alpha_composite(mark(420, plate=False), (130, 110))
    d = ImageDraw.Draw(img)
    fonts = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts")
    big = ImageFont.truetype(os.path.join(fonts, "segoeuib.ttf"), 150)
    small = ImageFont.truetype(os.path.join(fonts, "seguisb.ttf"), 34)
    x = 610
    d.text((x, 190), "turbo", font=big, fill=(244, 245, 252))
    d.text((x + d.textlength("turbo", font=big), 190), "XDNA", font=big, fill=(255, 176, 84))
    tx = x + 8
    for ch in "FAST LLMS ON THE AMD PHOENIX NPU":      # letter spacing by hand
        d.text((tx, 412), ch, font=small, fill=(150, 156, 196))
        tx += d.textlength(ch, font=small) + 7
    return img.convert("RGB")


if __name__ == "__main__":
    mark(1024).save(os.path.join(HERE, "turboxdna-mark.png"))
    mark(256).save(os.path.join(HERE, "turboxdna.ico"), sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (256, 256)])
    mark(96).save(os.path.join(HERE, "turboxdna-small.png"))
    banner().save(os.path.join(HERE, "turboxdna-banner.png"))
    with open(os.path.join(HERE, "turboxdna-mark.svg"), "w", encoding="utf-8") as f:
        f.write(svg())
    print("ok")
