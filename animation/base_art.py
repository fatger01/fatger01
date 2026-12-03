"""Painted source layers and physical scene coordinates."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

GENERATED=Path(__file__).resolve().parent/"art"
WIDTH,HEIGHT=1292,1218
SIZE=WIDTH,HEIGHT
WALK_LEFT,STEP_LEFT,BELLY,CLIMB=range(4)
@dataclass(frozen=True)
class Penguin:
    outfit: int
    offset: float
    size: float
    lane: float


RIDERS = [
    Penguin(0, 1.6, 1.05, 7), Penguin(1, 5.05, .99, -6),
    Penguin(2, 8.9, .99, 5), Penguin(3, 12.8, .95, -8),
    Penguin(4, 16.6, .96, 4), Penguin(5, 20.1, 1.06, -5),
    Penguin(6, 24.1, .96, 6), Penguin(7, 27.8, .98, -3),
]


def source_components(name, expected, columns=4):
    image = Image.open(GENERATED / name).convert("RGBA")
    rgba = np.asarray(image)
    alpha = rgba[:, :, 3]
    label, count = ndimage.label(alpha > 104)
    counts = np.bincount(label.ravel())
    boxes = ndimage.find_objects(label)
    labels = sorted(range(1, count + 1), key=lambda k: counts[k], reverse=True)[:expected]
    assert len(labels) == expected and counts[labels[-1]] > 20_000, name
    rows = sorted(labels, key=lambda k: (boxes[k-1][0].start + boxes[k-1][0].stop) / 2)
    for i in range(0, len(rows), columns):
        row = sorted(rows[i:i+columns], key=lambda k: boxes[k-1][1].start)
        for component in row:
            y, x = boxes[component-1]
            ymin, ymax = max(y.start-3, 0), min(y.stop+3, image.height)
            xmin, xmax = max(x.start-3, 0), min(x.stop+3, image.width)
            crop = rgba[ymin:ymax, xmin:xmax].copy()
            core = label[ymin:ymax, xmin:xmax] == component
            fringe = ndimage.distance_transform_edt(~core)
            crop[:, :, 3] = (crop[:, :, 3] * np.clip(1.9-fringe/1.6, 0, 1)).astype("uint8")
            yield Image.fromarray(crop, "RGBA")


base_penguins=list(source_components("hill-riders.webp",12))
SOURCES={("seat",i-4):im for i,im in enumerate(source_components("carousel-seated-front.webp",8)) if i>=4}
BASE=Image.open(GENERATED/"park.webp").convert("RGBA")
assert BASE.size==SIZE
def cut_plate_box(polygon, blur):
    mask = Image.new("L", SIZE)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(blur))
    layer = BASE.copy()
    layer.putalpha(mask)
    bounds = mask.getbbox()
    return layer.crop(bounds), bounds[:2]


COLUMN_FRONT = cut_plate_box([(184, 376), (235, 376), (236, 507), (182, 507)], 1.1)


@lru_cache(maxsize=50)
def contact_shadow(width, height, opacity):
    yy, xx = np.ogrid[-1:1:height*1j, -1:1:width*1j]
    alpha = np.exp(-(3.6 * xx**2 + 4.2 * yy**2)) * opacity
    shadow = Image.new("RGBA", (width, height), (37, 30, 83, 0))
    shadow.putalpha(Image.fromarray(alpha.astype("uint8")))
    return shadow


def shadow(frame, x, y, width, height, opacity=77):
    cast = contact_shadow(max(2, round(width/4)*4), max(2, round(height/2)*2), opacity)
    frame.alpha_composite(cast, (round(x-cast.width/2+5), round(y-cast.height/2+1)))


def body_size(y):
    return float(np.interp(y, [275, 555, 775, 1040], [73, 97, 115, 133]))

