"""The fixed-camera set, individually lit practicals, sky and three snow planes."""

from math import ceil, floor, hypot, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image
from timing import SCENE_SECONDS as DURATION


SIZE = (1158, 1358)
TAU = 2 * pi
ART = Path(__file__).resolve().parent / "assets" / "world"


def background():
    frame = Image.open(ART / "reference.webp").convert("RGB")
    with Image.open(ART / "ice-patch.webp") as ice:
        frame.paste(ice, (0, 510), ice.getchannel("A"))
    return frame


class Practical:
    """A painted light with slow changes in exposure and reflected light."""

    def __init__(self, base, center, radius, number, ground=False):
        x, y = center
        self.center = center
        left = max(0, x - radius * 2)
        top = max(0, y - radius)
        right = min(base.width, x + radius * 2 + 1)
        bottom = min(base.height, y + radius * (2 if ground else 1) + 1)
        self.origin = left, top
        self.phase = number * 2.39996
        self.slow = 2 + number % 3
        self.secondary = 5 + number % 3
        yy, xx = np.mgrid[top:bottom, left:right].astype("float32")
        dx, dy = (xx - x) / radius, (yy - y) / radius
        src = np.asarray(base.crop((left, top, right, bottom)), dtype="float32")

        # The metal lattice stays dark. The little pool on the ground follows
        # the glass, extending down the snow and sideways along the bank.
        luma = src @ np.array([0.21, 0.72, 0.07], dtype="float32") / 255
        glass = np.exp(-2.4 * (dx * dx + dy * dy)) * (0.32 + 0.68 * luma)
        halo = 0.12 * np.exp(-1.2 * (dx * dx + dy * dy))
        if ground:
            halo += 0.31 * np.exp(-((dx / 1.30) ** 2 + ((dy - 1.01) / 0.38) ** 2))
        self.mask = Image.fromarray(np.uint8(np.clip(glass + halo, 0, 1) * 255))
        low = src * np.array([0.885, 0.87, 0.85], dtype="float32")
        high = src + (255 - src) * np.array([0.25, 0.16, 0.062], dtype="float32")
        self.low = Image.fromarray(np.uint8(np.clip(low, 0, 255)))
        self.high = Image.fromarray(np.uint8(np.clip(high, 0, 255)))

    def draw(self, frame, phase):
        # Blend directly at the current subframe, including while crossing the
        # neutral exposure. The glass and snow share exactly the same light.
        level = (
            0.55
            + 0.31 * sin(self.slow * phase + self.phase)
            + 0.105 * sin(self.secondary * phase - self.phase * 0.78)
            + 0.025 * sin(8 * phase + self.phase * 0.61)
        )
        frame.paste(Image.blend(self.low, self.high, level), self.origin, self.mask)


GLASS_COLORS = {
    "red": (255, 64, 76),
    "green": (61, 236, 140),
    "blue": (76, 166, 255),
    "lilac": (218, 111, 248),
}


class Garland:
    """Colored glass on the painted wire, with local spill on needles and snow."""

    def __init__(self, base, fixtures, cycles, phase_offset):
        self.cycles = cycles
        self.offset = phase_offset
        self.bulbs = []
        for index, (x, y, size, name) in enumerate(fixtures):
            # Include the luminous glass edge around the hot centre sampled
            # from the illustration. It remains legible at profile width.
            size *= 1.13
            radius = ceil(size * 4.4)
            origin = (x - radius, y - radius)
            box = (*origin, x + radius + 1, y + radius + 1)
            src = np.asarray(base.crop(box).convert("RGB"), dtype="float32")
            yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
            u, v = (xx - 0.13) / size, (yy + 0.08) / size
            radial = (u / 0.92) ** 2 + (v / 1.09) ** 2
            glass = np.exp(-0.42 * radial**2)
            filament = np.exp(-((u + 0.11) ** 2 + (v + 0.22) ** 2) / 0.40)
            reflection = np.exp(-((u + 0.30) ** 2 + (v + 0.47) ** 2) / 0.14)
            color = np.array(GLASS_COLORS[name], dtype="float32")
            off_glass = color * 0.40 + src * 0.105 + reflection[..., None] * 43
            on_glass = color + (255 - color) * (0.10 + 0.55 * filament[..., None])
            # Part of the colored spill goes down onto the nearest bough. Its
            # painted texture survives both the glowing and the dim phases.
            halo = 0.30 * np.exp(-0.5 * radial / 2.2**2)
            halo += 0.115 * np.exp(-(((u + 0.2) / 2.3) ** 2) - ((v - 1.75) / 0.95) ** 2)
            # Remove the small baked amber reflection that used to be cast
            # by this same bulb before adding the colored spill.
            brightness = src @ np.array([0.21, 0.72, 0.07], dtype="float32")
            neutral = src + (brightness[..., None] - src) * halo[..., None] * 0.58
            spill = neutral + (255 - neutral) * (color / 255) * halo[..., None]
            off = neutral + (off_glass - neutral) * (glass * 0.98)[..., None]
            on = spill + (on_glass - spill) * glass[..., None]
            # Feather the outer patch where spills of neighbouring bulbs meet.
            edge = np.clip((4.4 - np.sqrt(radial)) / 1.5, 0, 1)
            mask = Image.fromarray(np.uint8(255 * edge))
            dark = Image.fromarray(np.uint8(np.clip(off, 0, 255)))
            lit = Image.fromarray(np.uint8(np.clip(on, 0, 255)))
            circuit = (3 * index + index // 5) % 4
            stagger = ((x * 43 + y * 19) % 97) / 97
            self.bulbs.append((origin, dark, lit, mask, circuit, stagger))

    def draw(self, frame, phase):
        for origin, dark, lit, mask, circuit, stagger in self.bulbs:
            angle = self.cycles * phase + self.offset - circuit * TAU / 4
            pulse = 0.76 * sin(angle + (stagger - 0.5) * 0.61)
            pulse += 0.24 * sin(9 * phase + 3.2 * stagger + circuit)
            u = min(1.0, max(0.0, (pulse + 0.76) / 1.52))
            level = 0.045 + 0.935 * u * u * (3 - 2 * u)
            frame.paste(Image.blend(dark, lit, level), origin, mask)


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
    (925, 260),
    (947, 251),
    (968, 234),
    (1039, 238),
    (1058, 250),
    (1081, 259),
]
# These little glass beads run along the *evergreen trim*, above the larger
# amber lamps that illuminate the counter. The bow breaks the wire at its apex.
ROOF_GARLAND = [
    (904, 253, 1.85, "red"),
    (914, 247, 1.90, "green"),
    (929, 239, 2.05, "blue"),
    (943, 232, 1.90, "red"),
    (950, 224, 1.95, "lilac"),
    (968, 216, 1.90, "green"),
    (972, 210, 1.65, "red"),
    (1042, 221, 1.70, "blue"),
    (1049, 227, 1.85, "red"),
    (1059, 232, 1.85, "green"),
    (1070, 239, 1.85, "lilac"),
    (1082, 241, 1.95, "red"),
    (1091, 244, 1.70, "blue"),
    (1097, 249, 1.75, "green"),
    (1105, 251, 1.80, "red"),
    (1123, 257, 1.65, "blue"),
    (1133, 258, 1.75, "green"),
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
    ((212, 430), 12),
    ((72, 289), 9),
]
HANGING_LANTERNS = [((961, 282), 10), ((1114, 281), 11)]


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
        self.roof = Garland(prepared_base, ROOF_GARLAND, cycles=15, phase_offset=0.93)
        specs = [(point, 6, False) for point in FAR_CORD + CHALET]
        specs.extend((point, 8, False) for point in RINK_RAIL)
        specs.extend((point, radius, True) for point, radius in LANTERNS)
        specs.extend((point, radius, False) for point, radius in HANGING_LANTERNS)
        self.lamps = [
            Practical(prepared_base, point, radius, i, ground)
            for i, (point, radius, ground) in enumerate(specs)
        ]

    def behind(self, frame, t):
        phase = TAU * t / DURATION
        for lamp in self.lamps:
            lamp.draw(frame, phase)
        self.roof.draw(frame, phase)
        meteor(frame, t)
        self.snow.draw(frame, t, 0)
