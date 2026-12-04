"""Cocoa counter, cheering spectators and the walking tray carrier in the 60-second park."""

from functools import lru_cache
from math import cos, sin, pi, radians, floor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TAU = 2 * pi
ART = Path(__file__).resolve().parent / "assets" / "hearth"
KIOSK = (688, 165)
WAITER_STREET = (550, 884)
BICUBIC = Image.Resampling.BICUBIC


def _ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3.0 - 2.0 * v)


def _cue(t, start, rise, hold, fall):
    u = (t - start) % 60.0
    return _ease(u / rise) * _ease((rise + hold + fall - u) / fall)


def _bump(t, intervals):
    return max(_cue(t, *cue) for cue in intervals)


def _k(x, y):
    return (KIOSK[0] + x * 0.5, KIOSK[1] + y * 0.5)


def _local(hx, hy, box):
    return (hx / 2 - box[0] / 2, hy / 2 - box[1] / 2)


def _at(frame, img, pos):
    frame.paste(img, (int(pos[0]), int(pos[1])), img)


def _mix(a, b, f):
    return a + (b - a) * f


def _map_point(point, pivot, angle, dx=0.0, dy=0.0):
    r = radians(angle)
    c = cos(r)
    s = sin(r)
    x = point[0] - pivot[0]
    y = point[1] - pivot[1]
    return (pivot[0] + dx + c * x - s * y, pivot[1] + dy + s * x + c * y)


def _pose(frame, image, origin, pivot, angle=0.0, dx=0.0, dy=0.0):
    """Subpixel rigid rotation about a painted joint, with no rounding during the turn."""
    a = radians(angle)
    c = cos(a)
    s = sin(a)
    ix = floor(origin[0] + dx) - 4
    iy = floor(origin[1] + dy) - 4
    # Cropping is exact for the small rotations used around the post; 15px safety for the longer wing.
    pad = 15 if abs(angle) > 3.5 else 5
    ix -= pad
    iy -= pad
    x0 = ix - origin[0] - dx - pivot[0]
    y0 = iy - origin[1] - dy - pivot[1]
    m = (c, s, c * x0 + s * y0 + pivot[0], -s, c, -s * x0 + c * y0 + pivot[1])
    out = image.transform(
        (image.width + 2 * pad + 12, image.height + 2 * pad + 12),
        Image.Transform.AFFINE,
        m,
        resample=BICUBIC,
    )
    _at(frame, out, (ix, iy))


@lru_cache(maxsize=1)
def _steam_tiles():
    width, height = 51, 64
    sheet = []
    for i in range(120):
        ph = TAU * i / 120
        canvas = Image.new("L", (2 * width, 2 * height))
        p = ImageDraw.Draw(canvas)
        for line in range(3):
            for j in range(110):
                q = j / 109
                y = 2 * (height - 3 - (51 - line * 2) * q)
                x = 2 * (
                    width / 2
                    + line * 0.8
                    + (1.3 + 4.2 * q) * sin(6.7 * q - ph + line * 0.65)
                    + (1.0 + 2.1 * q) * sin(10 * q - 2 * ph + line * 0.7)
                )
                rad = 1.7 + 2.4 * q
                val = int(
                    max(
                        0,
                        128
                        * (sin(pi * min(0.999, 0.09 + 0.91 * q)) ** 0.65)
                        * (1 - 0.83 * q)
                        * (0.67 + 0.28 * cos(ph - 9.4 * q + line)),
                    )
                )
                p.ellipse((x - rad, y - rad, x + rad, y + rad), fill=val)
        alpha = canvas.filter(ImageFilter.GaussianBlur(1.1)).resize(
            (width, height), Image.Resampling.LANCZOS
        )
        warm = Image.new("RGBA", (width, height), (255, 235, 212))
        warm.putalpha(alpha)
        sheet.append(warm)
    return sheet


@lru_cache(maxsize=12)
def _steam_atlas(size):
    return tuple(a.resize(size, Image.Resampling.LANCZOS) for a in _steam_tiles())


def _steam(frame, x, y, t, size, speed=8.0, phase=0.0):
    tiles = _steam_atlas(size)
    i = int((t * speed + phase) * 120 / 60) % 120
    sprite = tiles[i]
    _at(frame, sprite, (round(x - size[0] * 0.50), round(y - size[1] * 0.95)))


def _shadows():
    a = Image.new("L", (120, 30))
    p = ImageDraw.Draw(a)
    p.ellipse((14, 8, 111, 20), fill=58)
    p.ellipse((25, 11, 95, 19), fill=71)
    a = a.filter(ImageFilter.GaussianBlur(3))
    img = Image.new("RGBA", a.size, (56, 42, 92))
    img.putalpha(a)
    return img


def _ladle_atlas():
    """Only the metal utensil and thin stream are procedural. The shopkeeper is painted artwork."""
    imgs = []
    n = 300
    factor = 4
    w, h = 73, 41
    left, top = KIOSK[0] + 590 * 0.5, KIOSK[1] + 264 * 0.5

    def uv(pt):
        return (factor * (pt[0] - left), factor * (pt[1] - top))

    def sample(nodes, s):
        i = next(
            (i for i in range(len(nodes) - 1) if s < nodes[i + 1][0]), len(nodes) - 2
        )
        t0, x0, y0 = nodes[i]
        t1, x1, y1 = nodes[i + 1]
        p = _ease((s - t0) / (t1 - t0))
        return (_mix(x0, x1, p), _mix(y0, y1, p))

    keys = [
        (0, 609, 280),
        (0.13, 610, 282),
        (0.28, 619, 266),
        (0.50, 687, 279),
        (0.57, 694, 283),
        (0.74, 695, 284),
        (0.83, 684, 279),
        (0.97, 613, 275),
        (1, 609, 280),
    ]
    for i in range(n):
        s = i / (n - 1)
        opacity = _ease(s / 0.065) * _ease((1 - s) / 0.075)
        im = Image.new("RGBA", (w * factor, h * factor))
        pt = ImageDraw.Draw(im)

        def col(rgb, a=255):
            return (*rgb, round(a * opacity))

        def line(points, ink, thick=1):
            pt.line(
                [uv(a) for a in points],
                fill=ink,
                width=max(1, round(thick * factor)),
                joint="curve",
            )

        cup = sample(keys, s)
        bx, by = _k(*cup)
        tilt = _ease((s - 0.48) / 0.11) * _ease((0.80 - s) / 0.065)
        # The wing holds the far end of the slender brass handle, above the counter rim.
        hand = _k(689 - 18 * sin(pi * s), 303 - 9 * sin(pi * s))
        joint = _k(711, 309)
        mid = ((hand[0] + joint[0]) * 0.5, (hand[1] + joint[1]) * 0.5 + 2)
        line((joint, mid, hand), col((49, 33, 45)), 5.8)
        line(
            ((joint[0] - 1, joint[1] - 1), (mid[0], mid[1] - 1), hand),
            col((75, 54, 59)),
            2.9,
        )
        line((hand, (bx - 1, by + 0.8)), col((104, 55, 37)), 2.2)
        line(((hand[0], hand[1] - 0.35), (bx - 1, by + 0.05)), col((238, 173, 98)), 0.8)
        # Tilted copper bowl as curved polygons (a metal lip remains visible at pouring angle).
        rad = radians(12 + 35 * tilt)
        ca, sa = cos(rad), sin(rad)

        def metal(x, y):
            return (bx + x * ca - y * sa, by + x * sa + y * ca)

        clip = [
            metal(x, y)
            for x, y in [
                (-4.1, -0.6),
                (-2.8, -1.5),
                (1.2, -1.5),
                (4.3, -0.4),
                (3.7, 1.0),
                (2.5, 2.4),
                (0, 3.1),
                (-2.3, 2.6),
                (-3.6, 1.2),
            ]
        ]
        pt.polygon([uv(a) for a in clip], fill=col((176, 96, 52)))
        line(
            [metal(-3.3, 0), metal(-1.8, -0.7), metal(1, -0.8), metal(3.6, 0)],
            col((255, 202, 123)),
            0.7,
        )
        density = _ease((s - 0.553) / 0.025) * _ease((0.756 - s) / 0.029)
        if density > 0.01:
            sp = metal(3.65, 0.55)
            x1, y1 = _k(700, 318)
            reach = _ease((s - 0.553) / 0.036)
            en = (x1, _mix(sp[1], y1, reach))
            line(
                [sp, (_mix(sp[0], x1, 0.62), _mix(sp[1], en[1], 0.28)), en],
                col((109, 48, 31), int(247 * density)),
                1.05,
            )
            line(
                [sp, (en[0] + 0.12, en[1] - 0.25)],
                col((222, 137, 77), int(155 * density)),
                0.33,
            )
        imgs.append(im.resize((w, h), Image.Resampling.LANCZOS))
    return imgs, (int(left), int(top))


SPECTATORS = (
    (
        "rose",
        (40, 382, 214, 642),
        (111, 548),
        (
            (2, 1.1, 3.5, 1.2),
            (17, 1.3, 3.1, 1.6),
            (32, 1.05, 2.9, 1.25),
            (48, 1.55, 5, 1.5),
        ),
        9,
    ),
    (
        "gold",
        (194, 466, 320, 644),
        (234, 597),
        (
            (4, 1.2, 4.7, 1.3),
            (21, 1.1, 4.1, 1.5),
            (36, 1.4, 4.2, 1.4),
            (52, 1.1, 4, 1.3),
        ),
        11,
    ),
    (
        "pine",
        (314, 468, 450, 650),
        (345, 592),
        (
            (8, 1.5, 3.5, 1.45),
            (25, 1.25, 3.5, 1.4),
            (40, 1.35, 3.5, 1.5),
            (55, 1.1, 2.5, 1.25),
        ),
        8,
    ),
)


class Layer:
    """Coordinates are authored on the 1158 by 1358 source artwork; seconds wrap at one minute."""

    def __init__(self):
        def read(name):
            with Image.open(ART / (name + ".webp")) as src:
                return src.convert("RGBA")

        names = [
            "stall_plate",
            "stall_front",
            "waiter_plate",
            "customer_lilac",
            "sip_prop",
            "customer_olive",
            "olive_mug",
            "olive_arm",
            "vendor",
        ]
        for key, *_ in SPECTATORS:
            names.extend(["spectator_" + key, "spectator_" + key + "_wing"])
        self.art = {k: read(k) for k in names}
        self.waiter = []
        self.feet = []
        atlas = read("waiter_turn")
        ft = read("waiter_feet")
        self.shadow = _shadows()
        # Every cell reprojects one painted surface. Across 65 angles there is at
        # most 0.7px movement between adjacent features; mouths and mugs never dissolve.
        for i in range(65):
            row, col = divmod(i, 8)
            self.waiter.append(
                atlas.crop((col * 172, row * 202, (col + 1) * 172, (row + 1) * 202))
            )
            off = row * 54
            self.feet.append(
                tuple(
                    ft.crop(
                        (
                            col * 172,
                            off + leg * 27,
                            (col + 1) * 172,
                            off + (leg + 1) * 27,
                        )
                    )
                    for leg in range(2)
                )
            )
        self.ladles, self.ladle_origin = _ladle_atlas()
        t = np.arange(0.0, 60.026, 0.025)
        v = np.array([self._path_velocity(p)[0] for p in t])
        w = np.array([self._path_velocity(p)[1] for p in t])
        dist = np.sqrt(v * v + w * w)
        integral = np.r_[0.0, np.cumsum((dist[1:] + dist[:-1]) * 0.0125)]
        self.phase = np.interp(np.arange(2401) * 0.025, t, integral)
        self.phase *= TAU * 32 / self.phase[-1]

    def prepare(self, base):
        """Replace just the character footprints in a base plate, once before rendering."""
        _at(base, self.art["stall_plate"], KIOSK)
        _at(base, self.art["waiter_plate"], WAITER_STREET)
        return base

    @staticmethod
    def _route_clock(t):
        # The waiter pauses to offer the drinks at the kitchen, then gives a returning skater room.
        for lo, hi, start, end in (
            (0, 12, 0, 14),
            (12, 15, 14, 14),
            (15, 41, 14, 43),
            (41, 44, 43, 43),
            (44, 60, 43, 60),
        ):
            if t <= hi:
                f = (t - lo) / (hi - lo)
                return _mix(start, end, _ease(f)), (end - start) * 6 * f * (1 - f) / (
                    hi - lo
                )
        return 60.0, 0.0

    @classmethod
    def _path(cls, t):
        u, _ = cls._route_clock(t)
        q = u * TAU / 60
        return (
            680 - 83 * sin(q) + 7 * sin(2 * q),
            1069 + 30 * cos(q) - 16 * sin(q) + 6 * cos(2 * q),
        )

    @classmethod
    def _path_velocity(cls, t):
        u, du = cls._route_clock(t)
        q = u * TAU / 60
        return (
            (-83 * cos(q) + 14 * cos(2 * q)) * TAU / 60 * du,
            (-30 * sin(q) - 16 * cos(q) - 12 * sin(2 * q)) * TAU / 60 * du,
        )

    def draw_rear(self, frame, t):
        """Draw shop and spectators before the skaters. Each has a separate set of reactions."""
        t %= 60.0
        q = t * TAU / 60
        pour = (t - 6) % 60
        pour = (
            pour / 8.1
            if pour <= 8.1
            else (((t - 35) % 60) / 8.1 if ((t - 35) % 60) <= 8.1 else None)
        )
        work = sin(pi * pour) if pour is not None else 0.0
        vendor_angle = 0.8 * sin(4 * q + 0.2) - 2.4 * work
        _pose(
            frame,
            self.art["vendor"],
            _k(632, 196),
            (24, 66),
            vendor_angle,
            dx=-0.3 * work,
            dy=-0.55 * work,
        )
        _steam(frame, *_k(609, 269), t, (27, 59), 11, 3)
        if pour is not None and 0.63 < pour < 0.98:
            _steam(frame, *_k(700, 317), t, (12, 18), 9, 27)
        if pour is not None:
            im = self.ladles[
                min(len(self.ladles) - 1, round(pour * (len(self.ladles) - 1)))
            ]
            _at(frame, im, self.ladle_origin)
        _at(frame, self.art["stall_front"], _k(550, 302))
        olive = _bump(
            t,
            (
                (0, 1.2, 2.6, 1.6),
                (15.1, 1.15, 3.8, 1.4),
                (28, 1.4, 1.8, 1.2),
                (45.0, 1.25, 4, 1.45),
            ),
        )
        go = _k(378, 270)
        gp = (36.0, 89.0)
        ga = -0.5 * sin(3 * q + 0.6) - 1.35 * olive
        _pose(frame, self.art["customer_olive"], go, gp, ga)
        arm_origin = _k(439, 317)
        shoulder = _k(451, 374)
        shoulder_local = (shoulder[0] - arm_origin[0], shoulder[1] - arm_origin[1])
        aa = ga - 21.5 * olive + 1.75 * sin(5 * q)
        _pose(frame, self.art["olive_arm"], arm_origin, shoulder_local, aa)
        mug = _k(524, 330)
        moved = _map_point(mug, shoulder, aa)
        mp = (moved[0] - mug[0], moved[1] - mug[1])
        _pose(frame, self.art["olive_mug"], _k(506, 308), (8, 11), -5.5 * olive, *mp)
        _steam(frame, moved[0] + 1, moved[1] - 6, t, (13, 21), 13, 22)
        sip = _bump(
            t,
            (
                (6.5, 1.5, 2.2, 1.8),
                (24, 1.45, 2.6, 1.7),
                (40.5, 1.6, 2.0, 1.8),
                (54, 1.2, 1.75, 1.4),
            ),
        )
        vo = _k(594, 362)
        va = 1.0 * sin(3 * q + 0.8) + 0.75 * sip
        _pose(frame, self.art["customer_lilac"], vo, (45, 114), va)
        pvo = (vo[0], vo[1] + 50)
        _pose(
            frame,
            self.art["sip_prop"],
            pvo,
            (49, 24),
            9.2 * sip + va,
            -1.35 * sip,
            -5.4 * sip,
        )
        _steam(
            frame,
            _k(630, 469)[0] - 1.35 * sip,
            _k(630, 469)[1] - 8.2 * sip,
            t,
            (16, 25),
            10,
            42,
        )
        for i, (name, box, hinge, intervals, claps) in enumerate(SPECTATORS):
            reacting = _bump(t, intervals)
            osc = 0.5 - 0.5 * cos(claps * 4 * q + 0.6 * i)
            body_angle = 0.75 * sin((3 + i) * q + 1.2 * i) + reacting * (
                1.2 * sin(9 * q + i) - 1.25
            )
            origin = _k(box[0], box[1])
            b = self.art["spectator_" + name]
            pivot = (b.width * 0.5, b.height - 5)
            yd = -reacting * 0.9 * osc
            _pose(frame, b, origin, pivot, body_angle, 0, yd)
            wing = self.art["spectator_" + name + "_wing"]
            pp = _local(*hinge, box)
            updated = _map_point(pp, pivot, body_angle, 0, yd)
            _pose(
                frame,
                wing,
                origin,
                pp,
                body_angle + reacting * (16.5 * osc - 2.2),
                updated[0] - pp[0],
                updated[1] - pp[1],
            )

    def draw_waiter(self, frame, t):
        """Draw the foreground layered waiter after the ice. His flippers keep both cups level."""
        t %= 60.0
        x, y = self._path(t)
        vx, vy = self._path_velocity(t)
        speed = (vx * vx + vy * vy) ** 0.5
        facing = np.clip(vx / 5.2, -1.0, 1.0)
        facing = facing * (1.5 - 0.5 * facing * facing)
        view = 32 + 32 * facing
        n = min(63, int(view))
        frac = view - n
        distance = t * 40
        i = int(distance)
        phase = _mix(self.phase[i], self.phase[i + 1], distance - i)
        stride = _ease(speed / 4.8)
        lift = sin(phase)
        bob = (0.85 - abs(lift) * 1.2) * stride + 0.32 * sin(TAU * 6 * t / 60)
        advance = cos(phase)
        scale = 0.905 + (y - 1035) * 0.0008
        shadow = self.shadow.resize(
            (round(107 * scale), round(24 * scale)), Image.Resampling.BILINEAR
        )
        _at(
            frame,
            shadow,
            (round(x - shadow.width * 0.5 + 8), round(y - shadow.height * 0.53)),
        )
        center = (86.0, 195.0)
        ox = x - center[0] * scale
        oy = y - center[1] * scale
        local = Image.new("RGBA", (172, 205))
        im = (
            self.waiter[n]
            if frac < 0.035
            else (
                self.waiter[n + 1]
                if frac > 0.965
                else Image.blend(self.waiter[n], self.waiter[n + 1], frac)
            )
        )
        for leg in (1, 0):
            piece = (
                Image.blend(self.feet[n][leg], self.feet[n + 1][leg], frac)
                if 0.035 <= frac <= 0.965
                else self.feet[n + (frac > 0.965)][leg]
            )
            k = -1 if leg == 0 else 1
            dx = k * (1.0 + 3.1 * abs(facing)) * advance * stride
            dy = -max(0.0, k * lift) * 3.3 * stride + 0.5 * k * advance * stride
            # Attach the webbed feet under the down, then layer the torso over the joint.
            sample = piece.transform(
                (172, 33),
                Image.Transform.AFFINE,
                (1, 0, -dx, 0, 1, -dy + 2),
                resample=BICUBIC,
            )
            local.alpha_composite(sample, (0, 177))
        body = im.transform(
            (172, 202),
            Image.Transform.AFFINE,
            (1, 0, 0, 0, 1, -bob),
            resample=Image.Resampling.BILINEAR,
        )
        local.alpha_composite(body, (0, 0))
        pw = round(172 * scale)
        ph = round(205 * scale)
        pix = local.resize((pw, ph), Image.Resampling.LANCZOS)
        # Preserving subpixel origin keeps the slow approach free of one-pixel stair steps.
        ix = floor(ox)
        iy = floor(oy)
        fx = ox - ix
        fy = oy - iy
        pix = pix.transform(
            (pw + 2, ph + 2),
            Image.Transform.AFFINE,
            (1, 0, -fx, 0, 1, -fy),
            resample=BICUBIC,
        )
        _at(frame, pix, (ix, iy))
        for k, cup_center in enumerate((61.0, 95.0)):
            # Reproject both steaming rims with the tray; their elevation and cup spacing
            # use the same near-rigid geometry as the painted cocoa and snowflake emblems.
            cupx = (
                ox
                + (
                    81.0
                    + (cup_center - 81.0) * (1.0 - 0.06 * facing * facing)
                    + 19.0 * facing
                )
                * scale
            )
            cupy = oy + (95.0 + bob) * scale
            _steam(frame, cupx, cupy, t, (20, 33), 11 + k * 2, 8 + k * 45)

    def draw(self, frame, t):
        self.draw_rear(frame, t)
        self.draw_waiter(frame, t)
