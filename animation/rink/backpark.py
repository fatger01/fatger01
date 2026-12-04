"""Upper fairground. All geometry is registered to the selected 1158 × 1358 image."""

from functools import lru_cache
from math import cos, pi
from pathlib import Path
import os
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage
from world import Garland
from timing import SCENE_FPS, SCENE_SECONDS


ASSETS = Path(__file__).resolve().parent / "assets" / "backpark"
SIZE = (680, 548)
CHUNK = 5 * SCENE_FPS
TAU = 2 * pi
MAGIC = b"RINKUP03"

# Individual glass bulbs, following the coils around the fir. The large red
# baubles, bows, star and the remaining warm-white lights retain their paint.
TREE_GARLAND = [
    (220, 134, 1.75, "red"),
    (235, 157, 2.6, "green"),
    (255, 167, 2.2, "blue"),
    (215, 173, 1.75, "lilac"),
    (199, 198, 2.15, "blue"),
    (264, 201, 2.70, "red"),
    (235, 210, 2.30, "green"),
    (276, 222, 1.75, "lilac"),
    (219, 235, 1.70, "red"),
    (248, 244, 2.40, "blue"),
    (183, 248, 1.80, "green"),
    (276, 249, 2.30, "red"),
    (249, 263, 2.75, "lilac"),
    (197, 270, 2.10, "green"),
    (289, 271, 1.95, "blue"),
    (235, 276, 1.85, "red"),
    (246, 294, 2.10, "green"),
    (225, 300, 1.95, "blue"),
    (180, 318, 2.30, "red"),
    (296, 335, 2.65, "green"),
    (255, 342, 2.20, "red"),
    (199, 346, 2.65, "blue"),
    (284, 345, 1.80, "lilac"),
    (191, 386, 2.40, "green"),
    (274, 386, 2.20, "blue"),
    (316, 392, 2.10, "red"),
]


def cache_dir():
    override = os.environ.get("PENGUIN_UPPER_CACHE")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "renders" / "backpark-cache"


def packet_path(directory, chunk):
    return directory / f"upper-{SCENE_FPS}-{chunk:02d}.rgba"


class Lights:
    def __init__(self, base):
        self.tree = Garland(base, TREE_GARLAND, cycles=17, phase_offset=0.0)
        # Find the separate, tightly spaced warm bulbs of the carousel canopy.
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
        self.carousel = []
        for j, (px, py) in enumerate(sorted(ring, key=lambda q: (q[1], q[0]))):
            self.carousel.append((px, py, j, ((px * 43 + py * 19) % 97) * TAU / 97))

    @staticmethod
    @lru_cache(maxsize=100)
    def glaze(step):
        yy, xx = np.mgrid[-5:6, -5:6]
        distance = (xx - 0.2) ** 2 + (yy + 0.25) ** 2
        core = np.exp(-distance / (2 * 1.1**2))
        halo = np.exp(-distance / (2 * 2.31**2))
        strength = step / 64
        rgb = (61, 28, 13) if strength < 0 else (255, 213, 119)
        opacity = np.clip(
            255 * abs(strength) * (0.64 * core + 0.16 * halo), 0, 255
        ).astype("uint8")
        image = Image.new("RGBA", (11, 11), rgb)
        image.putalpha(Image.fromarray(opacity))
        return image

    def paint(self, frame, t):
        phase = TAU * t / SCENE_SECONDS
        self.tree.draw(frame, phase)
        for x, y, i, individual in self.carousel:
            value = round(
                64
                * (-0.25 + 0.44 * cos(10 * phase + (i % 4) * 0.76 + individual * 0.19))
            )
            if value:
                tile = self.glaze(value)
                frame.paste(tile, (x - 5, y - 5), tile)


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
        clock = t % SCENE_SECONDS
        if self.lights is None:
            self.lights = Lights(frame)
        self.lights.paint(frame, clock)
        sample = round(clock * SCENE_FPS)
        exact = abs(clock * SCENE_FPS - sample) < 1.0e-5
        chunk, n = divmod(sample % (SCENE_SECONDS * SCENE_FPS), CHUNK)
        if exact and chunk not in self.packets:
            path = packet_path(self.cache, chunk)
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
