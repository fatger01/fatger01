"""Upper fairground. All geometry is registered to the selected 1158 × 1358 image."""

from functools import lru_cache
from math import cos, pi
from pathlib import Path
import os
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage


ASSETS = Path(__file__).resolve().parent / "assets" / "backpark"
SIZE = (680, 548)
FPS = 60
CHUNK = 300
TAU = 2 * pi
MAGIC = b"RINKUP02"

# The core of each lit glass bead measured on the enlarged decorated tree.
# White snow caps, reflections on red baubles and the gold ladder are excluded.
TREE_LIGHTS = [
    (218, 133),
    (235, 156),
    (255, 168),
    (215, 174),
    (262, 150),
    (199, 200),
    (235, 211),
    (265, 203),
    (278, 221),
    (235, 239),
    (248, 245),
    (274, 249),
    (218, 236),
    (181, 249),
    (196, 271),
    (210, 278),
    (248, 265),
    (236, 275),
    (291, 273),
    (224, 301),
    (235, 299),
    (247, 295),
    (181, 319),
    (200, 345),
    (254, 341),
    (296, 335),
    (286, 343),
    (193, 386),
    (237, 381),
    (274, 387),
    (315, 393),
    (172, 341),
    (246, 218),
    (199, 194),
    (262, 334),
]


def cache_dir():
    override = os.environ.get("PENGUIN_UPPER_CACHE")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "renders" / "backpark-cache"


class Lights:
    def __init__(self, base):
        # Sample the actual warm painted filaments, in bands along the new boughs.
        image = np.asarray(base.crop((0, 0, 365, 454)).convert("RGB"), dtype=np.float32)
        r, g, b = image.transpose(2, 0, 1)
        hot = (r > 239) & (g > 143) & (g - b > 21)
        weight = ndimage.gaussian_filter(
            hot.astype("float32"), 1.05
        ) * ndimage.gaussian_filter(g, 0.75)
        y, x = np.indices(weight.shape)
        carousel = (
            (x > 14) & (x < 163) & (((y > 157) & (y < 189)) | ((y > 253) & (y < 263)))
        )
        car_peak = (
            (weight == ndimage.maximum_filter(weight, 5)) & (weight > 65) & carousel
        )
        ys, xs = np.nonzero(car_peak)
        ring = []
        for k in np.argsort(-weight[ys, xs]):
            px, py = int(xs[k]), int(ys[k])
            if all((px - a) ** 2 + (py - b) ** 2 >= 5.2**2 for a, b in ring):
                ring.append((px, py))
        tree = []
        for hx, hy in TREE_LIGHTS:
            local = weight[hy - 2 : hy + 3, hx - 2 : hx + 3]
            dy, dx = np.unravel_index(np.argmax(local), local.shape)
            tree.append((hx + int(dx) - 2, hy + int(dy) - 2))
        self.bulbs = []
        for name, centers in (("tree", tree), ("carousel", ring)):
            centers.sort(key=lambda q: (q[1], q[0]))
            for j, (px, py) in enumerate(centers):
                self.bulbs.append(
                    (name, (px, py), j, ((px * 43 + py * 19) % 97) * TAU / 97)
                )

    @staticmethod
    @lru_cache(maxsize=200)
    def glaze(kind, step):
        tree = kind == "tree"
        radius, sigma = (8, 1.9) if tree else (5, 1.1)
        yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        distance = (xx - 0.2) ** 2 + (yy + 0.25) ** 2
        core = np.exp(-distance / (2 * sigma * sigma))
        halo = np.exp(-distance / (2 * (sigma * 2.1) ** 2))
        strength = step / 64
        rgb = (61, 28, 13) if strength < 0 else (255, 213, 119)
        opacity = np.clip(
            255 * abs(strength) * (0.64 * core + 0.16 * halo), 0, 255
        ).astype("uint8")
        image = Image.new("RGBA", (radius * 2 + 1, radius * 2 + 1), rgb)
        image.putalpha(Image.fromarray(opacity))
        return image

    def paint(self, frame, t):
        phase = TAU * t / 60
        for kind, (x, y), i, individual in self.bulbs:
            if kind == "tree":
                pulse = (
                    0.50 * cos(9 * phase + (i % 3) * TAU / 3 + y * 0.017)
                    + 0.31 * cos(13 * phase + individual)
                    + 0.19 * cos(5 * phase - y * 0.024)
                )
                value = round(64 * (-0.31 + 0.60 * pulse))
            else:
                value = round(
                    64
                    * (
                        -0.25
                        + 0.44 * cos(10 * phase + (i % 4) * 0.76 + individual * 0.19)
                    )
                )
            if value:
                tile = self.glaze(kind, value)
                frame.paste(tile, (x - tile.width // 2, y - tile.height // 2), tile)


class FramePacket:
    """A local seekable render cache. Individual frames are lossless RGBA."""

    def __init__(self, path):
        self.stream = path.open("rb")
        if self.stream.read(8) != MAGIC:
            self.stream.close()
            raise ValueError(f"Unrecognized upper-park cache {path}")
        self.offsets = np.frombuffer(self.stream.read((CHUNK + 1) * 8), dtype="<u8")

    def read(self, index):
        start, end = map(int, self.offsets[index : index + 2])
        self.stream.seek(start)
        pixels = zlib.decompress(self.stream.read(end - start))
        return Image.frombytes("RGBA", SIZE, pixels)

    def close(self):
        self.stream.close()


class Layer:
    """prepare(frame) applies static repairs in place; draw(frame,t) composites one time."""

    def __init__(self):
        self.repair = Image.open(ASSETS / "paint-repair.webp").convert("RGBA")
        self.mask = self.repair.getchannel("A")
        self.lights = None
        self.source = None
        self.packets = {}
        self.cache = cache_dir()

    def prepare(self, frame):
        frame.paste(self.repair, (0, 0), self.mask)
        self.lights = Lights(frame)
        return frame

    def draw(self, frame, t):
        clock = t % 60
        if self.lights is None:
            self.lights = Lights(frame)
        self.lights.paint(frame, clock)
        sample = round(clock * FPS)
        exact = abs(clock * FPS - sample) < 1.0e-5
        chunk, n = divmod(sample % (60 * FPS), CHUNK)
        if exact and chunk not in self.packets:
            path = self.cache / f"upper-{chunk:02d}.rgba"
            if path.is_file():
                self.packets[chunk] = FramePacket(path)
        if exact and chunk in self.packets:
            art = self.packets[chunk].read(n)
        else:
            if self.source is None:
                from backpark_source import ActorStage

                self.source = ActorStage()
            art = self.source.render(clock)
        frame.paste(art, (0, 0), art)

    def close(self):
        for packet in self.packets.values():
            packet.close()
        self.packets.clear()
