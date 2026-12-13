from __future__ import annotations

from PIL import Image, ImageDraw, ImageOps

RENDER_VERSION = "white-stroke-black-v1"


def render(strokes, size=224):
    """Aspect-preserving rasterization; pen-up paths are never connected."""
    points = [p for s in strokes for p in s]
    out = Image.new("L", (size, size), 0)
    if not points:
        return out
    x0, y0 = min(p[0] for p in points), min(p[1] for p in points)
    x1, y1 = max(p[0] for p in points), max(p[1] for p in points)
    scale = (size - 2 * 24) / max(x1 - x0, y1 - y0, 1e-6)
    cx, cy = (x0+x1)/2, (y0+y1)/2
    draw = ImageDraw.Draw(out)
    for stroke in strokes:
        xy = [((x-cx)*scale + size/2, (y-cy)*scale + size/2) for x, y in stroke]
        if len(xy) >= 2:
            draw.line(xy, fill=255, width=7, joint="curve")
        for x, y in xy:
            draw.ellipse((x-3, y-3, x+3, y+3), fill=255)
    return out


def normalize_external(image):
    """Convert external MNIST-style samples to the same black-background canvas."""
    image = ImageOps.grayscale(image)
    # MNIST-like data is expected white on black; reject automatic polarity guesses.
    bbox = image.point(lambda p: 255 if p > 30 else 0).getbbox()
    if bbox is None:
        return Image.new("L", (224, 224), 0)
    crop = image.crop(bbox)
    ratio = min(176/crop.width,176/crop.height)
    crop = crop.resize((max(1,round(crop.width*ratio)),max(1,round(crop.height*ratio))),Image.Resampling.LANCZOS)
    out = Image.new("L", (224, 224), 0)
    out.paste(crop, ((224-crop.width)//2, (224-crop.height)//2))
    return out
