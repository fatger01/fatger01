"""The skate-lacer and the near bank in front of the moving skaters."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import atan2, cos, hypot, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ASSETS = Path(__file__).resolve().parent / "assets" / "bench"
ORIGIN = (96, 737)
SIZE = (226, 297)
EYE_BOX = (194, 193, 319, 286)
FRONT_ORIGIN = (0, 654)
TAU = 2 * pi


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ease(x):
    x = max(0.0, min(1.0, x))
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def _phrase(t, start, peak, leave, finish):
    return _ease((t - start) / (peak - start)) * _ease((finish - t) / (finish - leave))


@dataclass
class Pose:
    breath: float
    thread: float
    pull: float
    blade: float
    glance: float
    swing: float
    bow: float
    reach: float
    blink: float


def _pose(t):
    t %= 60.0
    w = t * TAU / 60.0
    thread = (
        _phrase(t, 0.5, 2.0, 5.2, 7.1) * (0.48 + 0.52 * sin(1.8 * t - 2))
        + _phrase(t, 11.6, 13.4, 15.4, 17.0) * (0.56 + 0.44 * cos(1.55 * t))
        + _phrase(t, 42.3, 44.2, 47.6, 49.0) * (0.54 + 0.46 * sin(1.96 * t))
    )
    pull = (
        _phrase(t, 5.8, 8.2, 9.6, 12.0)
        + 0.78 * _phrase(t, 16.4, 18.3, 19.3, 21.8)
        + 0.93 * _phrase(t, 47.8, 50.0, 51.7, 54.0)
        + 0.40 * _phrase(t, 54.7, 55.8, 56.3, 58.0)
    )
    blade = _phrase(t, 21.5, 24.6, 27.8, 31.7) + 0.50 * _phrase(
        t, 51.8, 54.4, 56.0, 59.2
    )
    glance = _phrase(t, 12.7, 14.8, 15.4, 17.6) + _phrase(t, 31.5, 34.3, 39.1, 43.0)
    # Cross the laces in one direction, draw a loop, then pull the two loops apart.
    bow = (
        _phrase(t, 11.1, 12.5, 13.0, 15.2)
        - 0.85 * _phrase(t, 14.3, 15.5, 16.0, 17.6)
        + _phrase(t, 43.4, 44.9, 45.5, 47.2)
        - 0.95 * _phrase(t, 46.4, 47.5, 47.9, 49.3)
    )
    # A free hand rises toward the rink while the other steadies the boot.
    reach = _phrase(t, 31.6, 33.8, 36.4, 38.6)
    reach *= 0.78 + 0.22 * cos(2.9 * (t - 34))
    swing = 0.43 * sin(5 * w - 0.4) + 0.15 * sin(9 * w)
    swing += _phrase(t, 23.0, 26.2, 34.3, 38.4) * 0.68 * sin(1.75 * (t - 26.0))
    blink = 0.0
    for beat in (3.9, 10.6, 14.55, 20.8, 26.95, 33.1, 38.6, 45.3, 52.1, 57.2):
        if beat < t < beat + 0.25:
            blink = _phrase(t, beat, beat + 0.083, beat + 0.122, beat + 0.25)
            break
    return Pose(
        sin(7 * w - 0.25), thread, pull, blade, glance, swing, bow, reach, blink
    )


def _rotate(x, y, cx, cy, angle):
    co = cos(angle) - 1.0
    si = sin(angle)
    return (x - cx) * co - (y - cy) * si, (x - cx) * si + (y - cy) * co


def _displacement(x, y, p):
    head = 1.0 - _smooth((y - 136.0) / 34.0)
    torso = np.exp(-(((x - 100.0) / 51.0) ** 2) - ((y - 161.0) / 34.0) ** 2)
    # Keep the seat and belly planted while the head turns and the two flippers
    # work against opposite ends of the lace.
    ha = -0.30 * p.glance + 0.102 * p.thread - 0.080 * p.pull + 0.115 * p.blade
    hx, hy = _rotate(x, y, 108.0, 153.0, ha)
    dx = head * (hx + 3.6 * p.thread - 4.3 * p.pull - 2.6 * p.glance + 1.1 * p.bow)
    dy = head * (hy - 4.7 * p.glance + 3.8 * p.thread - p.breath - 2.3 * p.pull)
    dx += torso * (2.4 * p.thread - 2.8 * p.pull + 0.7 * p.breath)
    dy += torso * (2.2 * p.thread - 0.8 * p.breath - 1.4 * p.pull)
    boot = _smooth((x - 106.0) / 17.0) * _smooth((y - 179.0) / 17.0)
    bx, by = _rotate(x, y, 120.0, 212.0, -0.38 * p.blade - 0.05 * p.pull)
    dx += boot * (bx + 2.7 * p.blade)
    dy += boot * (by - 8.0 * p.blade - 2.1 * p.pull)
    fringe = np.exp(-(((x - 39.0) / 21.0) ** 2) - ((y - 168.0) / 31.0) ** 2)
    return dx + fringe * (0.6 * p.breath + 1.2 * p.glance), dy - fringe * 1.7 * p.glance


def _curve(a, b, c, d, samples=16):
    u = np.linspace(0.0, 1.0, samples)[:, None]
    return (
        (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u**2 * c + u**3 * d
    )


class Flipper:
    """Carry one painted flipper from its shoulder to the moving end of the lace."""

    def __init__(self, name, bounds, shoulder, fingertip):
        self.texture = Image.open(ASSETS / name).convert("RGBa")
        self.bounds = bounds
        self.shoulder, self.tip = np.array(shoulder), np.array(fingertip)

    def draw(self, frame, p, goal):
        sx, sy = self.shoulder
        dx, dy = _displacement(sx, sy, p)
        start = self.shoulder + (dx, dy)
        axis, final = self.tip - self.shoulder, goal - start
        rest, now = atan2(axis[1], axis[0]), atan2(final[1], final[0])
        length = hypot(*final) / hypot(*axis)
        # Align the real feathers along the upper arm. Foreshortening changes
        # the length only, preserving the original flipper width even in profile.
        sr, cr, sn, cn = sin(rest), cos(rest), sin(now), cos(now)
        inverse = (
            np.array(
                (
                    (cr * cn / length + sr * sn, cr * sn / length - sr * cn),
                    (sr * cn / length - cr * sn, sr * sn / length + cr * cn),
                )
            )
            * 2
        )
        # A fixed patch encloses the full reach, including the lifted far hand.
        output = np.array((49, 130))
        offset = self.shoulder * 2 + inverse @ (output - start) - self.bounds
        affine = (
            inverse[0, 0],
            inverse[0, 1],
            offset[0],
            inverse[1, 0],
            inverse[1, 1],
            offset[1],
        )
        part = self.texture.transform(
            (139, 83), Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC
        ).convert("RGBA")
        frame.paste(part, (ORIGIN[0] + 49, ORIGIN[1] + 130), part)


class Layer:
    """Apply prepare once to the clean world, then draw after the skaters."""

    def __init__(self):
        self.sprite = Image.open(ASSETS / "lacer.webp").convert("RGBA")
        self.lower_skate = Image.open(ASSETS / "dangling-skate.webp").convert("RGBa")
        self.lids = Image.open(ASSETS / "eye-lids.webp").convert("RGBA")
        self.near = Flipper("near-wing.webp", (112, 279), (69.0, 150.0), (128.0, 188.0))
        self.far = Flipper("far-wing.webp", (258, 288), (143.0, 151.0), (146.0, 188.0))
        self.base_eye = self.sprite.crop(EYE_BOX)
        self._build_gaze()
        self.texture = self.sprite.convert("RGBa")
        self.face_texture = lru_cache(maxsize=12)(self._face_texture)
        self.patch = Image.open(ASSETS / "empty-seat.webp").convert("RGBA")
        self.bank_mask = Image.open(ASSETS / "near-bank.png").convert("L")
        left, top = FRONT_ORIGIN
        self.bank_box = (
            left,
            top,
            left + self.bank_mask.width,
            top + self.bank_mask.height,
        )
        self.bank = None
        xs = np.asarray(
            [
                0,
                16,
                28,
                42,
                55,
                68,
                81,
                92,
                103,
                113,
                120,
                126,
                132,
                139,
                145,
                151,
                158,
                166,
                176,
                189,
                208,
                226,
            ]
        )
        ys = np.asarray(
            [
                0,
                12,
                24,
                46,
                70,
                93,
                112,
                130,
                140,
                149,
                156,
                164,
                171,
                177,
                183,
                189,
                195,
                202,
                209,
                217,
                225,
                232,
                240,
                250,
                260,
                273,
                284,
                297,
            ]
        )
        self.gx, self.gy = np.meshgrid(xs.astype(float), ys.astype(float))
        self.boxes = [
            (int(a), int(b), int(c), int(d))
            for b, d in pairwise(ys)
            for a, c in pairwise(xs)
        ]
        ey, ex = np.indices((93, 125), dtype=float)
        self.lid_depth = np.where(
            ex < 68, (ey - 19.0) / 42.0, (ey - 36.0 + 0.30 * (ex - 91.0)) / 32.0
        )
        self.lid_fade = np.asarray(self.lids.getchannel("A"), dtype=float) / 255.0

    def prepare(self, base):
        """Repair the original over-sized baked figure before the first frame."""
        base.paste(self.patch, (74, 676), self.patch)
        shadow = Image.new("RGBA", (119, 23))
        painter = ImageDraw.Draw(shadow)
        painter.ellipse((12, 7, 91, 16), fill=(69, 42, 52, 85))
        painter.ellipse((33, 9, 82, 14), fill=(67, 39, 43, 99))
        shadow = shadow.filter(ImageFilter.GaussianBlur(2.4))
        base.paste(shadow, (127, 944), shadow)
        self.capture_bank(base)
        return base

    def capture_bank(self, frame):
        """Remember the lit bank before skaters pass behind it in this frame."""
        self.bank = frame.crop(self.bank_box)

    def _build_gaze(self):
        # Shift only the dark iris. The original inked eye opening clips it at
        # every angle and the warm pink falloff stays fixed to the cheeks.
        src = np.array(self.base_eye, dtype=np.uint8)
        h, w = src.shape[:2]
        self.gaze_frames = [self.base_eye]
        openings = [
            (
                [
                    (32, 35),
                    (34, 30),
                    (39, 26),
                    (44, 25),
                    (49, 25),
                    (54, 27),
                    (58, 31),
                    (60, 37),
                    (58, 44),
                    (54, 49),
                    (48, 52),
                    (43, 51),
                    (38, 48),
                    (34, 43),
                ],
                (48.2, 46.0, 10.6, 9.2),
            ),
            (
                [
                    (83, 58),
                    (85, 53),
                    (88, 48),
                    (92, 44),
                    (96, 40),
                    (99, 39),
                    (102, 39),
                    (101, 45),
                    (98, 51),
                    (95, 56),
                    (91, 61),
                    (87, 64),
                    (84, 64),
                    (82, 62),
                ],
                (89.7, 59.0, 7.3, 8.5),
            ),
        ]
        yy, xx = np.indices((h, w), dtype=float)
        planes = []
        for outline, (cx, cy, rx, ry) in openings:
            shape = Image.new("L", (w, h))
            ImageDraw.Draw(shape).polygon(outline, fill=255)
            clip = (
                np.asarray(shape.filter(ImageFilter.GaussianBlur(0.65)), dtype=float)
                / 255
            )
            dark = src[:, :, :3].mean(axis=2)
            region = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) < 1.22
            pupil = (
                np.asarray(
                    Image.fromarray(np.uint8(255 * ((dark < 112) & region))).filter(
                        ImageFilter.GaussianBlur(0.45)
                    ),
                    dtype=float,
                )
                / 255
            )
            colour = np.zeros((h, w, 3), dtype=float)
            colour[:] = [241, 224, 223]
            colour -= (np.maximum(0, yy - cy) * 0.25)[:, :, None]
            planes.append((clip, pupil, colour))
        for step in range(1, 9):
            amount = step / 8
            rgb = src[:, :, :3].astype(float)
            for clip, pupil, colour in planes:
                vacant = clip * pupil
                under = rgb * (1 - vacant[:, :, None]) + colour * vacant[:, :, None]
                alpha = np.uint8(pupil * 255)
                iris = Image.fromarray(src)
                iris.putalpha(Image.fromarray(alpha))
                moved = iris.transform(
                    (w, h),
                    Image.Transform.AFFINE,
                    (1, 0, -3.1 * amount, 0, 1, 4.2 * amount),
                    Image.Resampling.BICUBIC,
                )
                mv = np.asarray(moved, dtype=float)
                mask = (mv[:, :, 3] / 255.0 * clip)[:, :, None]
                rgb = under * (1 - mask) + mv[:, :, :3] * mask
            out = src.copy()
            out[:, :, :3] = np.uint8(np.clip(rgb, 0, 255))
            self.gaze_frames.append(Image.fromarray(out))

    def _face_texture(self, gaze, closure):
        if not (gaze or closure):
            return self.texture
        eye = self.gaze_frames[gaze].copy()
        if closure:
            phase = closure / 12
            coverage = np.clip((phase * 1.32 - 0.09 - self.lid_depth) * 5 + 0.45, 0, 1)
            if closure == 12:
                coverage = np.ones_like(coverage)
            mask = Image.fromarray(np.uint8(255 * coverage * self.lid_fade))
            eye.paste(self.lids, (0, 0), mask)
        sprite = self.sprite.copy()
        sprite.paste(eye, EYE_BOX[:2])
        return sprite.convert("RGBa")

    def _mesh(self, p):
        x, y = self.gx, self.gy
        # Solve the inverse skin map at the mesh corners. Mapping backwards
        # preserves the anti-aliased silhouette without gaps between limbs.
        for _ in range(4):
            dx, dy = _displacement(x, y, p)
            x = 0.22 * x + 0.78 * (self.gx - dx)
            y = 0.22 * y + 0.78 * (self.gy - dy)
        xy = 2 * np.stack((x, y), axis=-1)
        quad = np.concatenate(
            (xy[:-1, :-1], xy[1:, :-1], xy[1:, 1:], xy[:-1, 1:]), axis=2
        ).reshape(-1, 8)
        return list(zip(self.boxes, quad.tolist()))

    def _laces(self, frame, p, left, right):
        rest = np.array(
            [(134, 198), (140, 196), (142, 224), (160, 223)],
            dtype=float,
        )
        mx, my = _displacement(rest[:, 0], rest[:, 1], p)
        a, b, g1, g2 = rest + np.stack((mx, my), axis=1)
        h1 = left + (0.5, -1)
        # Release the far end onto the boot while that flipper greets the rink.
        h2 = right * (1 - p.reach) + (b + (3.1, -5.8)) * p.reach
        slack = 1 - p.pull
        lines = [
            _curve(a, a + (-3.3, -8.5), h1 + (-2.2, -9.0 * slack - 0.9), h1),
            _curve(b, b + (3.8, -7), h2 + (5.4 * slack, -8.8 * slack - 0.6), h2),
        ]
        # Two shorter loose ends follow the pulling flippers under gravity.
        lines.extend(
            (
                _curve(
                    h1,
                    h1 + (-2, -1.8),
                    h1 + (-6.8, 3.5 + p.pull * 2.0),
                    h1 + (-4.0, 7.1),
                ),
                _curve(h2, h2 + (1.5, -1.2), h2 + (6.8, 3.4), h2 + (6.0, 6.6)),
            )
        )
        origin = np.array([94, 146])
        ss = 3
        canvas = Image.new("RGBA", (94 * ss, 90 * ss))
        dr = ImageDraw.Draw(canvas)
        for pts in lines:
            q = np.round((pts - origin) * ss).astype(int)
            dr.line(
                [tuple(z) for z in q + (0, 1)],
                fill=(109, 72, 56, 220),
                width=4,
                joint="curve",
            )
            dr.line(
                [tuple(z) for z in q], fill=(253, 231, 198, 245), width=3, joint="curve"
            )
        if p.blade > 0.35:
            k = (g1 * 0.62 + g2 * 0.38 - origin) * ss
            strength = round(175 * p.blade)
            dr.line(
                (int(k[0] - 6), int(k[1] + 1), int(k[0] + 6), int(k[1] - 1)),
                fill=(255, 249, 214, strength),
                width=3,
            )
        small = canvas.resize((94, 90), Image.Resampling.LANCZOS)
        frame.paste(small, (ORIGIN[0] + 94, ORIGIN[1] + 146), small)

    def _dangling_skate(self, frame, p):
        # Its ankle was behind the other blade in the painting. Drawing the
        # reconstructed lower boot first lets the raised skate reveal it.
        ca, sa = cos(-0.29 * p.swing), sin(-0.29 * p.swing)
        x, y = 18, 17  # The upper joint behind the seated belly.
        matrix = (
            2 * ca,
            2 * sa,
            2 * (x - ca * x - sa * y),
            -2 * sa,
            2 * ca,
            2 * (y + sa * x - ca * y),
        )
        patch = self.lower_skate.transform(
            (99, 98), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC
        ).convert("RGBA")
        frame.paste(patch, (ORIGIN[0] + 106, ORIGIN[1] + 191), patch)

    def draw(self, frame, t):
        if self.bank is not None:
            frame.paste(self.bank, FRONT_ORIGIN, self.bank_mask)
        p = _pose(float(t))
        self._dangling_skate(frame, p)
        texture = self.face_texture(round(8 * p.glance), round(12 * p.blink))
        actor = texture.transform(
            SIZE, Image.Transform.MESH, self._mesh(p), Image.Resampling.BILINEAR
        ).convert("RGBA")
        frame.paste(actor, ORIGIN, actor)
        left = self.near.tip + (
            -14.8 * p.pull + 8.3 * p.bow + 5.2 * p.thread - 3.8 * p.blade,
            -21.5 * p.pull - 7.8 * p.bow + 3.4 * p.thread - 12.3 * p.blade,
        )
        right = self.far.tip + (
            17.6 * p.pull
            - 6.4 * p.bow
            - 2.9 * p.thread
            - 2.7 * p.blade
            + 27.3 * p.reach,
            -10.7 * p.pull
            - 4.2 * p.bow
            - 4.0 * p.thread
            - 10.0 * p.blade
            - 20.5 * p.reach,
        )
        self._laces(frame, p, left, right)
        self.far.draw(frame, p, right)
        self.near.draw(frame, p, left)
