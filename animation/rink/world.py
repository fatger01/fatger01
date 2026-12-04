"""The fixed-camera set, individually lit practicals, sky and three snow planes."""

from math import ceil, floor, hypot, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image


SIZE = (1158, 1358)
DURATION = 60
TAU = 2 * pi
ART = Path(__file__).resolve().parent / "assets" / "world"


def background():
    frame = Image.open(ART / "reference.webp").convert("RGB")
    with Image.open(ART / "ice-patch.webp") as ice:
        frame.paste(ice, (0, 510), ice.getchannel("A"))
    return frame


class Practical:
    """Relight the painted glass, with a softer reflection on the snow below."""

    def __init__(self, base, center, radius, number, ground=False):
        x, y = center
        left = max(0, x - radius * 2)
        top = max(0, y - radius)
        right = min(base.width, x + radius * 2 + 1)
        bottom = min(base.height, y + radius * (2 if ground else 1) + 1)
        self.origin = (left, top)
        self.phase = number * 2.39996
        self.frequencies = (3 + number % 6, 9 + number % 8)
        yy, xx = np.mgrid[top:bottom, left:right].astype("float32")
        dx = (xx - x) / radius
        dy = (yy - y) / radius
        glass = np.exp(-3.1 * (dx * dx + dy * dy))
        halo = np.exp(-1.7 * (dx * dx + dy * dy))
        warm = 0.81 * glass + 0.19 * halo
        if ground:
            warm += 0.34 * np.exp(-2.3 * ((dx / 1.5) ** 2 + ((dy - 1.01) / 0.45) ** 2))
        src = np.asarray(base.crop((left, top, right, bottom)), dtype="float32")
        self.mask = Image.fromarray(np.uint8(np.clip(warm * 260, 0, 255)))
        # Fixed RGB alternatives preserve each lamp's original detail, including
        # its frame. A smooth clock selects the glass exposure independently.
        pink = np.array([35, 24, 8], dtype="float32")
        shade = np.array([0.28, 0.31, 0.23], dtype="float32")
        self.levels = []
        for i in range(49):
            v = (i - 24) / 24
            target = (
                src + (pink + 0.08 * (255 - src)) * max(v, 0) + src * shade * min(v, 0)
            )
            self.levels.append(Image.fromarray(np.uint8(np.clip(target, 0, 255))))

    def draw(self, frame, phase):
        slow, quick = self.frequencies
        exposure = 0.67 * sin(slow * phase + self.phase) + 0.29 * sin(
            quick * phase - self.phase
        )
        frame.paste(self.levels[round(24 + 24 * exposure)], self.origin, self.mask)


# The garlands here are outside the hill/carousel unit. Positions are painted
# bulb centres, not a regular dotted overlay.
FAR_CORD = [
    (780, 210),
    (800, 202),
    (820, 195),
    (842, 166),
    (863, 170),
    (881, 170),
    (898, 173),
    (916, 174),
    (935, 171),
    (952, 165),
]
CHALET = [
    (925, 258),
    (945, 248),
    (966, 231),
    (982, 216),
    (1041, 239),
    (1063, 250),
    (1083, 257),
    (1109, 275),
    (1126, 280),
]
RINK_RAIL = [
    (793, 520),
    (827, 520),
    (862, 519),
    (894, 516),
    (1097, 508),
    (1121, 518),
    (1149, 527),
    (1006, 906),
    (1051, 887),
    (1085, 859),
    (1149, 839),
]
LANTERNS = [
    ((592, 522), 22),
    ((840, 307), 13),
    ((622, 377), 10),
    ((478, 358), 10),
    ((1090, 406), 11),
    ((53, 898), 28),
    ((1028, 1008), 19),
]


class Snow:
    def __init__(self):
        random = np.random.default_rng(49175)
        self.planes = []
        self.stamps = {}
        # Height limits resist snow appearing to float in front of the ground
        # for long. Speeds are whole wraps per minute, so every path closes.
        for depth, (count, bottom, wraps) in enumerate(
            ((105, 640, 2), (81, 1100, 2), (54, 1358, 3))
        ):
            particles = []
            for i in range(count):
                particles.append(
                    (
                        random.uniform(0, 1204),
                        random.uniform(0, bottom + 44),
                        random.uniform(0, TAU),
                        wraps + (i % 5 == 0),
                        [-1, 0, 0, 1][i % 4],
                        i % 4,
                        int(random.integers(0, 3)),
                    )
                )
            self.planes.append((bottom, particles))
        for depth in range(3):
            for tint in range(3):
                for dx in range(4):
                    for dy in range(4):
                        grid_y, grid_x = np.mgrid[-3:5, -3:5]
                        xx = grid_x - dx / 4
                        yy = grid_y - dy / 4
                        radius = (0.39, 0.62, 0.87)[depth] + 0.07 * tint
                        opacity = (56, 69, 91)[depth] + tint * 7
                        alpha = (
                            np.exp(
                                -0.5
                                * (
                                    ((xx + 0.13 * yy) / radius) ** 2
                                    + (yy / (radius * 1.31)) ** 2
                                )
                            )
                            * opacity
                        )
                        rgb = (239, 235, 252) if tint != 2 else (255, 237, 222)
                        rgba = Image.new("RGBA", (8, 8), rgb)
                        rgba.putalpha(Image.fromarray(alpha.astype("uint8")))
                        self.stamps[depth, tint, dx, dy] = rgba

    def draw(self, frame, t, depth):
        bottom, particles = self.planes[depth]
        phase = TAU * t / DURATION
        for start_x, start_y, seed, wraps, drift, wobble, tint in particles:
            y = (start_y + (bottom + 44) * wraps * t / DURATION) % (bottom + 44) - 22
            x = (
                start_x
                + 1204 * drift * t / DURATION
                + (7 + 3 * depth) * sin(phase * (2 + wobble) + seed)
                + 3 * sin(phase * 7 + seed)
            ) % 1204 - 22
            if not (-4 <= x < SIZE[0] + 4 and -4 <= y < bottom + 3):
                continue
            # Internal depth planes fade into the snowbank, never switch off
            # abruptly at a horizontal line across the picture.
            fade = min(1.0, max(0.0, (bottom - y) / 35)) if depth < 2 else 1.0
            qx, qy = round(x * 4), round(y * 4)
            stamp = self.stamps[depth, tint, qx % 4, qy % 4]
            point = (qx // 4 - 3, qy // 4 - 3)
            if fade < 1.0:
                frame.paste(
                    stamp, point, stamp.getchannel("A").point(lambda a: int(a * fade))
                )
            else:
                frame.paste(stamp, point, stamp)


def meteor(frame, t):
    for start, x, y, dx, dy in ((9.75, 465, 9, -127, 36), (41.13, 927, 3, -89, 32)):
        u = (t - start) / 1.05
        if not 0 < u < 1:
            continue
        shine = sin(pi * u) ** 0.72
        head_x, head_y = x + dx * u, y + dy * u
        tail_x, tail_y = head_x - dx * 0.19, head_y - dy * 0.19
        left, top = floor(min(head_x, tail_x)) - 3, floor(min(head_y, tail_y)) - 3
        right, bottom = ceil(max(head_x, tail_x)) + 4, ceil(max(head_y, tail_y)) + 4
        yy, xx = np.mgrid[top:bottom, left:right]
        rx, ry = xx - head_x, yy - head_y
        speed = hypot(dx, dy)
        along = -(rx * dx + ry * dy) / speed
        across = (rx * dy - ry * dx) / speed
        taper = np.clip(1 - along / (speed * 0.19), 0, 1) ** 1.5
        trail = 151 * taper * np.exp(-0.5 * (across / 0.62) ** 2) * (along >= 0)
        core = 213 * np.exp(-0.5 * (rx * rx + ry * ry) / 0.84**2)
        mask = Image.fromarray(np.uint8(np.maximum(core, trail) * shine))
        frame.paste((255, 241, 216), (left, top, right, bottom), mask)


class Weather:
    def __init__(self, prepared_base):
        self.snow = Snow()
        specs = [(point, 6, False) for point in FAR_CORD + CHALET]
        specs.extend((point, 8, False) for point in RINK_RAIL)
        specs.extend((point, radius, True) for point, radius in LANTERNS)
        self.lamps = [
            Practical(prepared_base, point, radius, i, ground)
            for i, (point, radius, ground) in enumerate(specs)
        ]

    def behind(self, frame, t):
        phase = TAU * t / DURATION
        for lamp in self.lamps:
            lamp.draw(frame, phase)
        meteor(frame, t)
        self.snow.draw(frame, t, 0)
