"""The four gingerbread makers and customers on the near bank.

The artwork uses a local origin 926px below the top of the 1158×1358 painting.
Only the pixels vacated by a character or a movable prop are replaced at setup.
"""

from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, pi, sin, radians
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw

ASSETS = Path(__file__).resolve().parent / "assets" / "bakery"
Y_ORIGIN = 926
PERIOD = 60.0
TAU = 2.0 * pi
RESAMPLE = Image.Resampling.BICUBIC


def ease(value):
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def window(t, begin, end, slope):
    return ease((t - begin) / slope) * ease((end - t) / slope)


def wave(t, cycles, phase=0.0):
    return sin(TAU * cycles * t / PERIOD + phase)


def between(t, keys):
    for left, right in zip(keys, keys[1:]):
        if t <= right[0]:
            f = ease((t - left[0]) / (right[0] - left[0]))
            return tuple(a + (b - a) * f for a, b in zip(left[1:], right[1:]))
    return keys[-1][1:]


@dataclass(frozen=True)
class Pose:
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 0.0
    e: float = 1.0
    f: float = 0.0

    def point(self, x, y):
        return self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f

    def inverse(self):
        det = self.a * self.e - self.b * self.d
        a, b, d, e = self.e / det, -self.b / det, -self.d / det, self.a / det
        return Pose(a, b, -a * self.c - b * self.f, d, e, -d * self.c - e * self.f)

    def over(self, inside):
        p = inside
        return Pose(
            self.a * p.a + self.b * p.d,
            self.a * p.b + self.b * p.e,
            self.a * p.c + self.b * p.f + self.c,
            self.d * p.a + self.e * p.d,
            self.d * p.b + self.e * p.e,
            self.d * p.c + self.e * p.f + self.f,
        )


def transform(pivot, degrees=0.0, dx=0.0, dy=0.0, sx=1.0, sy=1.0):
    """Clockwise rotation in screen coordinates, preserving the named joint."""
    x, y = pivot
    r = radians(degrees)
    a, b, d, e = cos(r) * sx, -sin(r) * sy, sin(r) * sx, cos(r) * sy
    return Pose(a, b, x + dx - a * x - b * y, d, e, y + dy - d * x - e * y)


def reach_pose(shoulder, grip, moving_shoulder, moving_grip):
    """Fit a painted flipper between its shoulder and an independently placed prop."""
    vx, vy = grip[0] - shoulder[0], grip[1] - shoulder[1]
    dx, dy = moving_grip[0] - moving_shoulder[0], moving_grip[1] - moving_shoulder[1]
    axis = atan2(vy, vx) * 180 / pi
    goal = atan2(dy, dx) * 180 / pi
    turn = transform(
        shoulder,
        goal,
        dx=moving_shoulder[0] - shoulder[0],
        dy=moving_shoulder[1] - shoulder[1],
    )
    return turn.over(transform(shoulder, sx=hypot(dx, dy) / hypot(vx, vy))).over(
        transform(shoulder, -axis)
    )


class Cutout:
    def __init__(self, name, places):
        self.image = Image.open(ASSETS / (name + ".webp")).convert("RGBA")
        self.premult = self.image.convert("RGBa")
        self.x, self.y = places[name]
        self.width, self.height = self.image.size

    def fixed(self, frame):
        frame.paste(self.image, (self.x, self.y + Y_ORIGIN), self.image)

    def draw(self, frame, pose):
        x, y = self.x, self.y
        corners = [
            pose.point(i, j) for i in (x, x + self.width) for j in (y, y + self.height)
        ]
        x0 = floor(min(v[0] for v in corners)) - 1
        y0 = floor(min(v[1] for v in corners)) - 1
        x1 = ceil(max(v[0] for v in corners)) + 1
        y1 = ceil(max(v[1] for v in corners)) + 1
        inv = pose.inverse()
        cx, cy = inv.point(x0, y0)
        patch = self.premult.transform(
            (x1 - x0, y1 - y0),
            Image.Transform.AFFINE,
            (inv.a, inv.b, cx - x, inv.d, inv.e, cy - y),
            resample=RESAMPLE,
        ).convert("RGBA")
        frame.paste(patch, (x0, y0 + Y_ORIGIN), patch)


class Actor:
    """The head turns at the neck; the lower part remains planted behind the counter."""

    def __init__(self, body, eyelids, pivot, neck, events, pad=17, planted=None):
        self.body, self.pivot, self.neck, self.blinks = body, pivot, neck, events
        self.variants = [body.premult]
        eye = eyelids.image
        coverage = np.asarray(eye.getchannel("A"), dtype=np.float32) / 255.0
        row, col = np.mgrid[: eye.height, : eye.width]
        # A narrowing aperture moves over the iris before the painted closed lid settles.
        for step in range(1, 17):
            f = step / 16
            lid_y = (eye.height + 5) * f - 2
            cover = coverage * np.clip((lid_y - row + 0.75) / 1.5, 0, 1)
            patch = eye.copy()
            patch.putalpha(Image.fromarray(np.uint8(255 * cover)))
            im = body.image.copy()
            im.alpha_composite(patch, (eyelids.x - body.x, eyelids.y - body.y))
            self.variants.append(im.convert("RGBa"))
        self.x0, self.y0 = body.x - pad, body.y - pad
        self.width, self.height = body.width + 2 * pad, body.height + 2 * pad
        boxes = []
        points = []
        for top in range(0, self.height, 20):
            bottom = min(self.height, top + 20)
            for left in range(0, self.width, 20):
                right = min(self.width, left + 20)
                boxes.append((left, top, right, bottom))
                points.append(
                    [
                        (self.x0 + left, self.y0 + top),
                        (self.x0 + left, self.y0 + bottom),
                        (self.x0 + right, self.y0 + bottom),
                        (self.x0 + right, self.y0 + top),
                    ]
                )
        grid = np.asarray(points, dtype=np.float64)
        self.xx, self.yy = grid[..., 0], grid[..., 1]
        self.boxes = boxes
        self.mobility = 1.0
        if planted is not None:
            edge, slope = planted
            distance = edge + slope * (self.xx - pivot[0]) - self.yy
            f = np.clip(distance / 27, 0, 1)
            self.mobility = f * f * (3 - 2 * f)

    def blink_index(self, t):
        nearest = min(abs(t - moment) for moment in self.blinks)
        return round(16 * ease(1 - nearest / 0.14))

    def draw(self, frame, t, position, head_degrees):
        inv = position.inverse()
        x, y = inv.point(self.xx, self.yy)
        x = self.xx + (x - self.xx) * self.mobility
        y = self.yy + (y - self.yy) * self.mobility
        nx, ny = self.neck
        mix = np.clip((ny + 21 - y) / 39, 0.0, 1.0)
        mix = mix * mix * (3 - 2 * mix)
        # Angles are small and constant through the eye/hat region, so the face stays rigid.
        r = -radians(head_degrees)
        co, si = cos(r), sin(r)
        dx = x - nx
        dy = y - ny
        sx = x + mix * ((co - 1) * dx - si * dy) - self.body.x
        sy = y + mix * (si * dx + (co - 1) * dy) - self.body.y
        coords = np.stack((sx, sy), axis=-1).reshape(-1, 8).tolist()
        patch = (
            self.variants[self.blink_index(t)]
            .transform(
                (self.width, self.height),
                Image.Transform.MESH,
                list(zip(self.boxes, coords)),
                resample=RESAMPLE,
            )
            .convert("RGBA")
        )
        frame.paste(patch, (self.x0, self.y0 + Y_ORIGIN), patch)


# The bag returns above its starting point while the helper nudges the next biscuit.
# Each coordinate is the actual nozzle, in the same space as the painted star.
# Six spokes, with a branch on each. Between strokes the chef raises the
# nozzle into the air to turn the bag or look over at the red helper.
PIPING = (
    (0, 399, 236, 0),
    (1.2, 396, 229, 0),
    (2.7, 401, 251, 1),
    (4.3, 410, 237, 1),
    (5.3, 406, 245, 1),
    (6.5, 417, 241, 1),
    (7.5, 414, 230, 0),
    (8.9, 409, 212, 0),
    (10.1, 400, 220, 0),
    (11.2, 402, 252, 1),
    (13.0, 434, 248, 1),
    (14.0, 420, 250, 1),
    (15.4, 427, 256, 1),
    (16.4, 427, 238, 0),
    (17.9, 415, 211, 0),
    (19.2, 410, 221, 0),
    (20.4, 403, 252, 1),
    (22.8, 426, 268, 1),
    (24.1, 414, 260, 1),
    (25.4, 416, 270, 1),
    (26.5, 409, 247, 0),
    (28.2, 395, 215, 0),
    (30.0, 397, 206, 0),
    (31.9, 401, 220, 0),
    (33.4, 402, 252, 1),
    (36.0, 401, 272, 1),
    (37.4, 400, 260, 1),
    (38.7, 393, 268, 1),
    (39.8, 393, 242, 0),
    (41.2, 387, 216, 0),
    (42.6, 395, 224, 0),
    (43.8, 403, 252, 1),
    (46.3, 374, 262, 1),
    (47.7, 390, 256, 1),
    (48.9, 378, 252, 1),
    (50.0, 380, 238, 0),
    (51.5, 383, 212, 0),
    (53.0, 394, 223, 0),
    (54.1, 402, 252, 1),
    (56.7, 378, 242, 1),
    (57.6, 391, 247, 1),
    (58.5, 387, 239, 1),
    (59.2, 396, 231, 0),
    (60, 399, 236, 0),
)
SIFTING = ((1.6, 7.3), (13.6, 19.5), (27.8, 35.2), (43.8, 49.9), (53.3, 57.8))

# Contact, travel along/across the tray and rotation; the fingers reach the
# actual crust before the helper slides or lifts the small star.
HELPER = (
    (0, 0, 0, 0, 0),
    (3.3, 0, 0, 0, 0),
    (5.0, 1, 0, 0, 0),
    (5.6, 1, 0, 0, 0),
    (7.6, 1, -12, -2, -21),
    (8.8, 1, -10, -2, -12),
    (10.0, 0, -10, -2, -12),
    (14.0, 0, -10, -2, -12),
    (15.9, 1, -10, -2, -12),
    (16.4, 1, -10, -2, -12),
    (18.0, 1, -8, -13, -7),
    (19.8, 1, 0, -29, 24),
    (21.8, 1, 3, -31, 39),
    (23.2, 1, 0, -27, 19),
    (24.8, 1, 1, -8, 8),
    (26.0, 1, 2, -1, 7),
    (27.1, 0, 2, -1, 7),
    (31.2, 0, 2, -1, 7),
    (32.5, 1, 2, -1, 7),
    (34.7, 1, -6, -1, -20),
    (36.5, 1, 3, -1, 11),
    (38.2, 0, 3, -1, 11),
    (40.7, 0, 3, -1, 11),
    (42.2, 1, 3, -1, 11),
    (42.8, 1, 3, -1, 11),
    (44.5, 1, 10, -17, 35),
    (46.3, 1, 9, -25, 47),
    (48.3, 1, 4, -21, 21),
    (50.2, 1, 0, -4, 0),
    (51.1, 1, 0, 0, 0),
    (52.5, 0, 0, 0, 0),
    (55.4, 0, 0, 0, 0),
    (56.6, 1, 0, 0, 0),
    (57.9, 1, 2, -1, 8),
    (59.0, 1, 0, 0, 0),
    (60, 0, 0, 0, 0),
)
# The shopper reaches for the foot of the gingerbread figure, raises it clear
# of the shelf, then turns it in the light before replacing it.
PICKUP = (
    (0, 0.43, 0, 0),
    (1.7, 1, 0, 0),
    (2.35, 1, 0, 0),
    (4.2, 1, 0.68, 0),
    (6.3, 1, 1, 0.32),
    (8.5, 1, 0.94, 0.90),
    (10.4, 1, 0.88, -0.45),
    (11.7, 1, 0.96, -0.13),
    (13.4, 1, 0.39, 0.05),
    (14.9, 1, 0, 0),
    (15.7, 1, 0, 0),
    (17.5, 0, 0, 0),
    (20.2, 0.1, 0, 0),
    (22, 1, 0, 0),
    (22.7, 1, 0, 0),
    (24.8, 1, 0.84, -0.3),
    (26.9, 1, 1, -0.84),
    (28.5, 1, 1, -0.42),
    (30.3, 1, 0.93, 0.65),
    (32, 1, 0.72, 0.15),
    (34.2, 1, 0, 0),
    (35, 1, 0, 0),
    (36.8, 0, 0, 0),
    (38.7, 0.1, 0, 0),
    (40.8, 1, 0, 0),
    (41.6, 1, 0, 0),
    (44.4, 1, 1, 0.5),
    (46.1, 1, 1, 0.99),
    (47.9, 1, 0.87, -0.36),
    (49.6, 1, 0.92, -0.72),
    (51.5, 1, 0.97, 0.1),
    (53.3, 1, 0.53, 0.2),
    (55.5, 1, 0, 0),
    (56.3, 1, 0, 0),
    (57.9, 0.13, 0, 0),
    (60, 0.43, 0, 0),
)


def sift_motion(t):
    active = sum(window(t, a, b, 0.65) for a, b in SIFTING)
    shake = sin(TAU * (1.9 * t + 0.12 * sin(t * 2.5)))
    turn = wave(t, 6, 0.4)
    body = transform(
        (184, 260),
        0.95 * turn + active * (0.9 + 0.6 * shake),
        dy=-0.65 * wave(t, 13, 0.25),
        sy=1 + 0.0022 * wave(t, 13),
    )
    wing = transform(
        (174, 215),
        active * (4.1 * shake - 2.1) + 1.3 * turn,
        dx=active * (2.6 * shake + 0.9 * sin(t * 14)),
        dy=active * 0.85 * sin(t * 12.5),
    )
    return active, body, body.over(wing)


class Layer:
    def __init__(self):
        places = json.loads((ASSETS / "layers.json").read_text())
        self.parts = {name: Cutout(name, places) for name in places}
        settings = {
            "sifter": (
                (186, 261),
                (191, 192),
                (2.5, 8.96, 15.3, 22.9, 31.2, 39.72, 45.2, 57.9),
            ),
            "piper": (
                (362, 240),
                (385, 186),
                (1.4, 11.51, 20.8, 25.6, 32.5, 42.1, 52.1, 59.0),
            ),
            "helper": (
                (513, 273),
                (507, 222),
                (4.72, 11.8, 18.05, 25.9, 36.8, 43.1, 55.2),
            ),
            "buyer": (
                (850, 328),
                (852, 224),
                (1.1, 8.8, 16.8, 24.94, 31.0, 40.2, 49.5, 57.8),
            ),
        }
        support = {"helper": (261, 0.47), "piper": (238, -0.07), "buyer": (329, 0)}
        self.actors = {
            n: Actor(
                self.parts[n],
                self.parts["blink_" + n],
                *v,
                pad=17 if n == "sifter" else 36,
                planted=support.get(n),
            )
            for n, v in settings.items()
        }
        self._make_grains()
        self.wet_samples = [(i / 30, *between(i / 30, PIPING)) for i in range(1801)]
        self.wet_times = [p[0] for p in self.wet_samples]
        self.shadow_y, self.shadow_x = np.mgrid[-13:14, -30:31]

    def prepare(self, base):
        self.parts["clean"].fixed(base)
        return base

    def _make_grains(self):
        rng = np.random.default_rng(81673)
        self.grains = []
        for i in range(60 * 74):
            birth = (i + rng.random() * 0.7) / 74
            active, _, wing = sift_motion(birth)
            if active < 0.05 or rng.random() > active * 0.80:
                continue
            spread = rng.triangular(-16, 0, 16)
            x, y = wing.point(270 + spread, 207 - 0.16 * abs(spread))
            vx = rng.uniform(-9, 9) + 6 * sin(12.1 * birth)
            vy = rng.uniform(8, 21)
            g = rng.uniform(240, 350)
            landing = 248 - 0.14 * (x - 270) + rng.uniform(-1.8, 2.7)
            life = ((vy * vy + 2 * g * max(10, landing - y)) ** 0.5 - vy) / g
            self.grains.append(
                (
                    birth,
                    x,
                    y,
                    vx,
                    vy,
                    g,
                    life,
                    rng.uniform(0.32, 1.0),
                    int(rng.uniform(124, 238)),
                )
            )
        self.births = [g[0] for g in self.grains]

    def _sugar(self, frame, t):
        first = bisect_right(self.births, t - 0.8)
        last = bisect_right(self.births, t)
        if first == last:
            return
        origin = (237, 192)
        zoom = 3
        overlay = Image.new("RGBA", (80 * zoom, 73 * zoom))
        d = ImageDraw.Draw(overlay)
        for birth, x, y, vx, vy, g, life, r, opacity in self.grains[first:last]:
            age = t - birth
            if age >= life + 0.055:
                continue
            fall = min(age, life)
            px = (x + vx * fall - origin[0]) * zoom
            py = (y + vy * fall + 0.5 * g * fall * fall - origin[1]) * zoom
            alpha = round(opacity * (1 - ease((age - life) / 0.055)))
            rr = r * zoom
            d.ellipse(
                (px - rr, py - rr * 0.73, px + rr, py + rr * 0.73),
                fill=(255, 249, 239, alpha),
            )
        small = overlay.resize((80, 73), Image.Resampling.LANCZOS)
        frame.paste(small, (origin[0], origin[1] + Y_ORIGIN), small)

    def _wet_icing(self, frame, t):
        first = bisect_right(self.wet_times, t - 2.4)
        last = bisect_right(self.wet_times, t)
        pts = self.wet_samples[max(0, first - 1) : last] + [(t, *between(t, PIPING))]
        if len(pts) < 2:
            return
        z = 3
        x0, y0 = 367, 231
        overlay = Image.new("RGBA", (75 * z, 47 * z))
        d = ImageDraw.Draw(overlay)
        for a, b in zip(pts, pts[1:]):
            if min(a[3], b[3]) < 0.92:
                continue
            # Fresh raised icing has a briefly glossy edge, then settles into the painted pattern.
            opacity = round(208 * (1 - ease((t - b[0]) / 2.4)))
            x1, y1 = (a[1] - x0) * z, (a[2] - y0 + 1.2) * z
            x2, y2 = (b[1] - x0) * z, (b[2] - y0 + 1.2) * z
            d.line(
                (x1, y1 + 1.5, x2, y2 + 1.5),
                fill=(180, 122, 88, opacity // 2),
                width=5,
            )
            d.line((x1, y1, x2, y2), fill=(255, 252, 239, opacity), width=5)
        small = overlay.resize((75, 47), Image.Resampling.LANCZOS)
        frame.paste(small, (x0, y0 + Y_ORIGIN), small)

    def _shadow(self, frame, center, height):
        x, y = center
        spread = 1 + 0.48 * height
        sx = (self.shadow_x - x + round(x)) / (13.8 * spread)
        sy = (self.shadow_y - y + round(y)) / (2.8 * spread)
        alpha = np.uint8((72 - 54 * height) * np.exp(-0.5 * (sx * sx + sy * sy)))
        mask = Image.fromarray(alpha)
        x0, y0 = round(x) - 30, round(y) - 13 + Y_ORIGIN
        frame.paste((88, 49, 40), (x0, y0, x0 + 61, y0 + 27), mask)

    def draw(self, frame, t):
        t = t % PERIOD
        p = self.parts
        active, green, sieve = sift_motion(t)
        pipe_x, pipe_y, touch = between(t, PIPING)
        contact, star_x, star_y, star_angle = between(t, HELPER)
        reach, lift, show = between(t, PICKUP)
        # The piper leans over the icing, then stands back and looks toward
        # the small sample star the helper is about to present.
        exchange = window(t, 26.4, 32.6, 1.65) + 0.80 * window(t, 49.7, 53.7, 1.35)
        purple = transform(
            (367, 239),
            0.102 * (pipe_x - 400) + 2.4 * exchange + 0.9 * wave(t, 5, 0.3),
            dx=1.5 * exchange + 0.65 * wave(t, 3),
            dy=3.0 * touch - 2.0 * exchange - 0.7 * wave(t, 14),
        )
        red_lean = (
            0.82 * contact
            + 0.38 * window(t, 7.1, 11.8, 1.4)
            - 0.70 * window(t, 18.5, 23.8, 1.5)
        )
        red = transform(
            (524, 272),
            -5.3 * red_lean + 1.26 * wave(t, 4, 0.7),
            dx=-1.4 * contact,
            dy=1.0 * wave(t, 11) - 1.6 * (-star_y / 31),
        )
        yellow = transform(
            (850, 327),
            4.6 * reach - 9.5 * lift + 1.2 * show + 0.70 * wave(t, 3, 0.4),
            dx=0.8 * reach,
            dy=-0.8 * wave(t, 13, 0.85) - 1.5 * reach,
        )
        self.actors["sifter"].draw(frame, t, green, 2.8 * wave(t, 3) - 1.5 * active)
        self.actors["piper"].draw(
            frame,
            t,
            purple,
            -0.135 * (pipe_x - 401)
            + 4.8 * touch
            - 8.6 * exchange
            + 1.45 * wave(t, 4, 0.6),
        )
        self.actors["helper"].draw(
            frame,
            t,
            red,
            -4.4 * contact
            + 10.2 * (-star_y / 31)
            - 4.7 * exchange
            + 1.8 * wave(t, 3, 0.35),
        )
        self.actors["buyer"].draw(
            frame, t, yellow, -9.2 * lift + 4.2 * show + 2.8 * reach + 1.3 * wave(t, 4)
        )
        p["counter_edge"].fixed(frame)
        star = transform((474, 278), star_angle, dx=star_x, dy=star_y)
        star_height = min(1, max(0, -star_y / 31))
        self._shadow(
            frame,
            (474 + star_x * 0.64 - 1.6 * star_height, 282.6 + 0.65 * star_height),
            star_height,
        )
        p["crumb_star"].draw(frame, star)
        self._sugar(frame, t)
        self._wet_icing(frame, t)
        p["sieve"].draw(frame, sieve)
        p["green_arm"].draw(frame, sieve)
        # Move the grip and pastry cone as one rigid assembly. Most reach is a shoulder turn.
        pivot = (333, 204)
        origin = (399, 239)
        angle = (
            (
                atan2(pipe_y - pivot[1], pipe_x - pivot[0])
                - atan2(origin[1] - pivot[1], origin[0] - pivot[0])
            )
            * 180
            / pi
        )
        turn = transform(pivot, 0.54 * angle)
        tip_x, tip_y = turn.point(*origin)
        bag = Pose(c=pipe_x - tip_x, f=pipe_y - tip_y).over(turn)
        p["pipe_cone"].draw(frame, bag)
        # The shoulder stays on the body's side whilst the flipper reaches for the grip.
        root = (323, 207)
        grip = (363, 185)
        sx, sy = purple.point(*root)
        gx, gy = bag.point(*grip)
        forearm = reach_pose(root, grip, (sx, sy), (gx, gy))
        p["pipe_flipper"].draw(frame, forearm)
        point = window(t, 27.0, 32.7, 1.35) + 0.78 * window(t, 50, 54, 1.1)
        far = red.over(
            transform((462, 229), 28.0 * point - 5.6 * red_lean + 2.6 * wave(t, 4))
        )
        p["helper_far"].draw(frame, far)
        # A hand rides the same point on the small cookie from first contact
        # to release. Its shoulder follows the shifting weight of the helper.
        root, fingertip = (541, 244), (497, 270)
        sx, sy = red.point(*root)
        free = red.over(transform(root, 3.5 * wave(t, 5, 0.8) - 6 * point)).point(
            *fingertip
        )
        held = star.point(491, 280)
        target = tuple(a + (b - a) * contact for a, b in zip(free, held))
        p["helper_near"].draw(frame, reach_pose(root, fingertip, (sx, sy), target))

        # Raise the actual biscuit before it can move sideways off the shelf.
        # The outer corner at the shopper's fingertip is the rotation centre.
        grip = (916, 203)
        toe = (927, 201)
        raised = (
            toe[0] - 25 * lift + 6.8 * show,
            toe[1] - 32 * lift - 8.5 * sin(pi * lift) - 2.5 * show,
        )
        biscuit = transform(
            toe,
            -10.5 * lift + 24.0 * show,
            dx=raised[0] - toe[0],
            dy=raised[1] - toe[1],
        )
        waist = yellow.point(890 + 2 * wave(t, 5, 0.1), 229 + 1.8 * wave(t, 7))
        desired = tuple(a + (b - a) * reach for a, b in zip(waist, raised))
        root = (837, 257)
        arm = reach_pose(root, grip, yellow.point(*root), desired)
        self._shadow(frame, (923.3 - 8.3 * lift, 203.4 - 0.7 * lift), lift)
        p["buyer_arm"].draw(frame, arm)
        p["display_cookie"].draw(frame, biscuit)
