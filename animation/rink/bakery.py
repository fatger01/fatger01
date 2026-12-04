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

    def __init__(self, body, eyelids, pivot, neck, events):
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
        pad = 17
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

    def blink_index(self, t):
        nearest = min(abs(t - moment) for moment in self.blinks)
        return round(16 * ease(1 - nearest / 0.14))

    def draw(self, frame, t, position, head_degrees):
        inv = position.inverse()
        x, y = inv.point(self.xx, self.yy)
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
PIPING = (
    (0, 399, 238, 0),
    (1.7, 399, 238, 0),
    (3.2, 401, 251, 1),
    (6.2, 409, 238, 1),
    (7.6, 405, 246, 1),
    (9.1, 415, 243, 1),
    (10, 414, 234, 0),
    (12.1, 400, 240, 0),
    (13.2, 402, 252, 1),
    (16.8, 431, 250, 1),
    (18.4, 418, 252, 1),
    (19.8, 425, 257, 1),
    (21.1, 423, 245, 0),
    (23, 404, 240, 0),
    (24.1, 403, 253, 1),
    (27.9, 422, 266, 1),
    (29.1, 413, 260, 1),
    (30.7, 415, 268, 1),
    (32.1, 406, 242, 0),
    (34.4, 402, 252, 1),
    (37.9, 401, 271, 1),
    (39.3, 401, 263, 1),
    (40.6, 394, 266, 1),
    (41.9, 396, 239, 0),
    (43.8, 403, 252, 1),
    (47.4, 377, 261, 1),
    (48.7, 388, 256, 1),
    (50.3, 382, 253, 1),
    (51.6, 389, 239, 0),
    (53.2, 401, 251, 1),
    (56.6, 383, 243, 1),
    (57.9, 391, 247, 1),
    (59.1, 399, 238, 0),
    (60, 399, 238, 0),
)
SIFTING = ((1.6, 7.3), (13.6, 19.5), (27.8, 35.2), (43.8, 49.9), (53.3, 57.8))
SMALL_COOKIE = (
    (0, 0),
    (7.8, 0),
    (10.2, -1),
    (19.8, -1),
    (22.6, 0.27),
    (31.8, 0.27),
    (34, 0.74),
    (42, 0.74),
    (45.7, -0.45),
    (53.1, -0.45),
    (57.7, 0),
    (60, 0),
)
PICKUP = (
    (0, 0, 0),
    (3.8, 0, 0),
    (7.1, 0.95, 0.13),
    (10.4, 1, 0.9),
    (13.8, 0.88, -0.18),
    (17.7, 0, 0),
    (22.4, 0, 0),
    (25.5, 0.76, 0.1),
    (28.5, 0.92, -0.66),
    (32.4, 1, 0.2),
    (36.1, 0, 0),
    (41.5, 0, 0),
    (45.6, 1, 0.55),
    (49.7, 0.94, -0.35),
    (52.7, 1, 0.16),
    (56.9, 0, 0),
    (60, 0, 0),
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
        self.actors = {
            n: Actor(self.parts[n], self.parts["blink_" + n], *v)
            for n, v in settings.items()
        }
        self._make_grains()
        self.wet_samples = [(i / 18, *between(i / 18, PIPING)) for i in range(1081)]
        self.wet_times = [p[0] for p in self.wet_samples]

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
        pts = self.wet_samples[max(0, first - 1) : last]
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
            opacity = round(157 * (1 - ease((t - b[0]) / 2.4)))
            x1, y1 = (a[1] - x0) * z, (a[2] - y0 + 1.2) * z
            x2, y2 = (b[1] - x0) * z, (b[2] - y0 + 1.2) * z
            d.line(
                (x1, y1 + 1.5, x2, y2 + 1.5),
                fill=(201, 157, 104, opacity // 2),
                width=4,
            )
            d.line((x1, y1, x2, y2), fill=(255, 250, 226, opacity), width=4)
        small = overlay.resize((75, 47), Image.Resampling.LANCZOS)
        frame.paste(small, (x0, y0 + Y_ORIGIN), small)

    def draw(self, frame, t):
        t = t % PERIOD
        p = self.parts
        active, green, sieve = sift_motion(t)
        pipe_x, pipe_y, touch = between(t, PIPING)
        (nudge,) = between(t, SMALL_COOKIE)
        lift, show = between(t, PICKUP)
        purple = transform(
            (365, 241),
            -0.042 * (pipe_x - 399) + 0.75 * wave(t, 5, 0.3),
            dx=0.55 * wave(t, 3),
            dy=-0.38 * wave(t, 14),
            sy=1 + 0.002 * wave(t, 14, 0.4),
        )
        red_lean = (
            window(t, 7.5, 12.9, 1.2)
            + 0.7 * window(t, 19.0, 23.1, 1.25)
            + window(t, 43, 46.8, 1.5)
        )
        red = transform(
            (518, 273),
            -2.8 * red_lean + 1.05 * wave(t, 4, 0.7),
            dy=0.6 * wave(t, 11),
            sy=1 + 0.0022 * wave(t, 11),
        )
        yellow = transform(
            (847, 326),
            -2.25 * lift - 0.6 * show + 0.72 * wave(t, 3, 0.4),
            dx=0.85 * lift,
            dy=-0.52 * wave(t, 13, 0.85),
            sy=1 + 0.0025 * wave(t, 13),
        )
        self.actors["sifter"].draw(frame, t, green, 2.8 * wave(t, 3) - 1.5 * active)
        self.actors["piper"].draw(
            frame, t, purple, 2.2 * wave(t, 4, 0.6) + 0.082 * (pipe_x - 400)
        )
        self.actors["helper"].draw(
            frame, t, red, -2.6 * red_lean + 2.4 * wave(t, 3, 0.35)
        )
        self.actors["buyer"].draw(
            frame, t, yellow, -4.9 * lift + 1.8 * show + 1.5 * wave(t, 4)
        )
        p["counter_edge"].fixed(frame)
        # The red helper steadies the rim and nudges the small star beside its right flipper.
        star = transform((474, 278), 12 * nudge, dx=3.9 * nudge, dy=0.7 * nudge)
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
        rest_axis = atan2(grip[1] - root[1], grip[0] - root[0]) * 180 / pi
        new_axis = atan2(gy - sy, gx - sx) * 180 / pi
        reach = hypot(gx - sx, gy - sy) / hypot(grip[0] - root[0], grip[1] - root[1])
        joint = transform(root, new_axis, dx=sx - root[0], dy=sy - root[1])
        forearm = joint.over(transform(root, sx=reach)).over(
            transform(root, -rest_axis)
        )
        p["pipe_flipper"].draw(frame, forearm)
        far = red.over(transform((460, 229), 1.8 * wave(t, 4) - 3.3 * red_lean))
        p["helper_far"].draw(frame, far)
        near = red.over(
            transform(
                (540, 245),
                4.5 * nudge - 5.6 * red_lean,
                dx=1.8 * nudge - 1.7 * red_lean,
            )
        )
        p["helper_near"].draw(frame, near)
        # Foreshortening brings the raised flipper and biscuit in towards the buyer's face.
        pivot = (837, 256)
        axis = -33.4
        shorten = (
            transform(pivot, axis)
            .over(transform(pivot, sx=1 - 0.21 * lift))
            .over(transform(pivot, -axis))
        )
        arm = yellow.over(
            transform(pivot, -10.2 * lift - 3.7 * show + 0.7 * wave(t, 5) * (1 - lift))
        ).over(shorten)
        p["buyer_arm"].draw(frame, arm)
        hx, hy = arm.point(916, 205)
        grasp = ease(lift / 0.22)
        biscuit = transform(
            (916, 205),
            -8.2 * lift + 16.3 * show,
            dx=(hx - 916) * grasp,
            dy=(hy - 205) * grasp - 0.65 * lift,
        )
        p["display_cookie"].draw(frame, biscuit)
