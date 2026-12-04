"""Cocoa counter, cheering spectators and the walking tray carrier in the 60-second park."""

from functools import lru_cache
from math import cos, sin, pi, radians, floor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from waiter import TrayCarrier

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


def _cue_rate(t, start, rise, hold, fall):
    elapsed = (t - start) % 60.0
    if elapsed < rise:
        fraction = elapsed / rise
        return 6 * fraction * (1 - fraction) / rise
    if rise + hold < elapsed < rise + hold + fall:
        fraction = (elapsed - rise - hold) / fall
        return -6 * fraction * (1 - fraction) / fall
    return 0.0


def _k(x, y):
    return (KIOSK[0] + x * 0.5, KIOSK[1] + y * 0.5)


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


# Native coordinates for the crowd are measured on the same painting as the ice.
# Each character has two separate wings, a neck and a planted point behind the bank.
SPECTATORS = (
    ("rose", (40, 382), (45, 62), (36, 84), (67.5, 87)),
    ("gold", (194, 466), (34, 48), (20, 66), (46.7, 70.6)),
    ("pine", (314, 468), (36, 41), (15, 63), (50, 62)),
)


class _Portrait:
    """Reproject one painted head about the scarf while preserving the planted body."""

    padding = 8

    def __init__(self, picture, neck):
        pad = self.padding
        image = Image.new("RGBA", (picture.width + 2 * pad, picture.height + 2 * pad))
        image.paste(picture, (pad, pad))
        nx, ny = neck[0] + pad, neck[1] + pad
        self.samples = []
        ys = sorted(
            set([0, image.height] + [int(ny + dy) for dy in (-9, -4, 0, 4, 8, 12)])
        )
        for angle in range(-14, 15):

            def point(x, y):
                weight = _ease((ny + 12 - y) / 19)
                a = radians(-angle * weight)
                xx, yy = x - nx, y - ny
                return (nx + cos(a) * xx - sin(a) * yy, ny + sin(a) * xx + cos(a) * yy)

            mesh = []
            for y0, y1 in zip(ys, ys[1:]):
                w = image.width
                quad = (*point(0, y0), *point(0, y1), *point(w, y1), *point(w, y0))
                mesh.append(((0, y0, w, y1), quad))
            self.samples.append(
                image.transform(
                    image.size, Image.Transform.MESH, mesh, resample=BICUBIC
                )
            )

    def draw(self, frame, origin, pivot, look, angle, dx=0.0, dy=0.0):
        phase = min(28.0, max(0.0, look + 14.0))
        idx = min(27, int(phase))
        sprite = Image.blend(self.samples[idx], self.samples[idx + 1], phase - idx)
        pad = self.padding
        _pose(
            frame,
            sprite,
            (origin[0] - pad, origin[1] - pad),
            (pivot[0] + pad, pivot[1] + pad),
            angle,
            dx,
            dy,
        )


def _extremities(image, row, split):
    """Free the two small orange feet so weight shifts and short steps stay grounded."""
    data = np.asarray(image)
    y, x = np.indices(data.shape[:2])
    rgb = data[:, :, :3].astype(int)
    ink = (
        (y >= row)
        & (rgb[:, :, 0] > rgb[:, :, 2] + 40)
        & (rgb[:, :, 0] > rgb[:, :, 1] + 15)
    )
    alpha = data[:, :, 3]
    legs = []
    for side in (x < split, x >= split):
        sel = np.where(ink & side, alpha, 0).astype("uint8")
        foot = image.copy()
        foot.putalpha(Image.fromarray(sel))
        box = foot.getbbox()
        legs.append((foot.crop(box), (box[0], box[1])))
    body = image.copy()
    body.putalpha(Image.fromarray(np.where(ink, 0, alpha).astype("uint8")))
    return body, legs


def _wing_between(frame, image, shoulder, fingertip, start, finish):
    """Keep a painted flipper pinned to both shoulder and grip, including during handoff."""
    sx, sy = fingertip[0] - shoulder[0], fingertip[1] - shoulder[1]
    dx, dy = finish[0] - start[0], finish[1] - start[1]
    src_len, length = (sx * sx + sy * sy) ** 0.5, max(0.01, (dx * dx + dy * dy) ** 0.5)
    ux, uy = sx / src_len, sy / src_len
    vx, vy = dx / length, dy / length
    scale = length / src_len
    girth = max(0.80, min(1.08, 0.81 + 0.19 * scale))
    a = scale * vx * ux + girth * vy * uy
    b = scale * vx * uy - girth * vy * ux
    c = scale * vy * ux - girth * vx * uy
    d = scale * vy * uy + girth * vx * ux
    tx = start[0] - a * shoulder[0] - b * shoulder[1]
    ty = start[1] - c * shoulder[0] - d * shoulder[1]
    corners = [
        (a * x + b * y + tx, c * x + d * y + ty)
        for x, y in (
            (0, 0),
            (image.width, 0),
            (0, image.height),
            (image.width, image.height),
        )
    ]
    left = floor(min(x for x, _ in corners)) - 1
    top = floor(min(y for _, y in corners)) - 1
    w = int(max(x for x, _ in corners)) - left + 3
    h = int(max(y for _, y in corners)) - top + 3
    inv = 1 / (a * d - b * c)
    aa, bb, cc, dd = d * inv, -b * inv, -c * inv, a * inv
    im = image.transform(
        (w, h),
        Image.Transform.AFFINE,
        (
            aa,
            bb,
            aa * (left - tx) + bb * (top - ty),
            cc,
            dd,
            cc * (left - tx) + dd * (top - ty),
        ),
        resample=BICUBIC,
    )
    _at(frame, im, (left, top))


def _serve_phase(t):
    # Two visits to the counter. The olive customer brings the same empty cup back.
    return (t - 1.6) % 30


def _service_clock(s):
    approach = _cue(s, 0, 3.65, 11.05, 3.85)
    carried = _cue(s, 4.65, 2.45, 4.7, 2.45)
    serving = _cue(s, 2.3, 1.95, 10.1, 2.85)
    return approach, carried, serving


def _utensil_at(u):
    # Bowl, handle and the hot drink meet at the lip of the travelling cream mug.
    points = [
        (0, 992, 300, 1014, 320),
        (0.13, 991, 298, 1011, 318),
        (0.28, 990, 292, 1008, 316),
        (0.51, 999.5, 304.4, 1022, 316.5),
        (0.72, 1000.2, 305.2, 1021, 317.6),
        (0.85, 998, 299, 1017, 315),
        (1, 992, 300, 1013, 320),
    ]
    for lo, hi in zip(points, points[1:]):
        if u <= hi[0]:
            v = _ease((u - lo[0]) / (hi[0] - lo[0]))
            return tuple(_mix(a, b, v) for a, b in zip(lo[1:], hi[1:]))
    return points[-1][1:]


@lru_cache(maxsize=1)
def _ladle_atlas():
    left, top = 982, 283
    scale = 4
    size = (48, 43)
    imgs = []
    for i in range(541):
        u = i / 540
        bx, by, gx, gy = _utensil_at(u)
        opacity = _ease(u / 0.065) * _ease((1 - u) / 0.07)
        tilt = _cue(u, 0.45, 0.095, 0.22, 0.08)
        a = radians(3 + 38 * tilt)

        def pt(x, y):
            return ((x - left) * scale, (y - top) * scale)

        def bowl(x, y):
            return pt(bx + x * cos(a) - y * sin(a), by + x * sin(a) + y * cos(a))

        def ink(rgb, v=1):
            return (*rgb, round(255 * v * opacity))

        im = Image.new("RGBA", (size[0] * scale, size[1] * scale))
        pen = ImageDraw.Draw(im)
        pen.line([pt(gx, gy), pt(bx, by)], fill=ink((111, 56, 37)), width=8)
        pen.line(
            [pt(gx + 0.2, gy - 0.35), pt(bx, by - 0.5)],
            fill=ink((244, 184, 104)),
            width=3,
        )
        pen.polygon(
            [
                bowl(x, y)
                for x, y in (
                    (-4.5, -0.5),
                    (-3, -1.5),
                    (2, -1.5),
                    (4.6, -0.3),
                    (3.8, 1.9),
                    (1.6, 3.1),
                    (-1.1, 3),
                    (-3, 1.9),
                )
            ],
            fill=ink((179, 96, 48)),
        )
        pen.line(
            [bowl(-4, -0.2), bowl(-1.4, -0.85), bowl(2, -0.8), bowl(4.3, 0.1)],
            fill=ink((255, 203, 121)),
            width=3,
        )
        flow = _cue(u, 0.515, 0.036, 0.144, 0.05)
        if flow > 0:
            lip = bowl(3.8, 0.6)
            end = pt(1004.8, 319.0)
            extent = _ease((u - 0.515) / 0.04)
            bottom = (_mix(lip[0], end[0], extent), _mix(lip[1], end[1], extent))
            middle = (
                0.45 * lip[0] + 0.55 * bottom[0],
                0.62 * lip[1] + 0.38 * bottom[1],
            )
            pen.line([lip, middle, bottom], fill=ink((94, 43, 29), flow), width=6)
            pen.line(
                [lip, middle, (bottom[0] + 1, bottom[1])],
                fill=ink((220, 137, 76), flow * 0.79),
                width=2,
            )
        imgs.append(im.resize(size, Image.Resampling.LANCZOS))
    return imgs, (left, top)


def _cheer_motion(name, t, q):
    if name == "rose":
        wave = _bump(
            t, ((2.0, 1.2, 3.9, 1.5), (19.3, 1.0, 3.0, 1.1), (47, 0.95, 4.1, 1.6))
        )
        greet = _cue(t, 30.0, 1.7, 3.3, 1.8)
        sway = sin(4 * q + 0.8)
        angle = 1.8 * sway - 5.8 * wave + 4.2 * greet
        dx = 0.9 * sin(3 * q) - 2.1 * wave + 1.8 * greet
        dy = -2.9 * wave + 0.65 * cos(7 * q + 0.5)
        look = 4.1 * sin(5 * q) + 7.2 * greet - 5.1 * wave
        near = 3 * sin(5 * q + 0.3) + wave * (-47 + 12 * sin(47 * q + 0.5)) + 19 * greet
        far = 8 + 7 * sin(4 * q) + 26 * wave + 15 * greet
    elif name == "gold":
        applause = _bump(
            t,
            (
                (4.15, 0.85, 4.55, 1.25),
                (23.1, 0.9, 3.4, 1.2),
                (32.2, 1.1, 3.2, 1.1),
                (51.3, 0.85, 3.6, 1.25),
            ),
        )
        glance = _cue(t, 13.5, 1.4, 5.2, 1.6) + _cue(t, 40.5, 1.15, 3.65, 1.4)
        open_wings = 0.5 - 0.5 * cos(76 * q + 0.65)
        angle = 2.35 * sin(4 * q + 0.5) + 4.7 * glance - 2.6 * applause
        dx = 1.7 * sin(3 * q + 1) + 2.2 * glance
        dy = -applause * (1.4 + 2.6 * (1 - open_wings)) + 0.6 * cos(5 * q)
        look = -7.0 * glance + 4.8 * sin(5 * q + 0.7) + 3.2 * applause
        near = 4 + 8 * glance + applause * (-4 + 37 * open_wings)
        far = 4 + applause * (-4 + 48 * open_wings)
    else:
        point = _bump(
            t, ((8.2, 1.5, 4.0, 1.9), (25.4, 1.45, 3.75, 1.55), (43, 1.15, 4.0, 1.75))
        )
        hello = _cue(t, 53.1, 1.1, 3.25, 1.55) + _cue(t, 17.2, 1.0, 2.2, 1.25)
        angle = -2.2 * sin(4 * q + 0.25) + 6.7 * point - 3.3 * hello
        dx = 1.15 * sin(5 * q + 0.9) + 2.05 * point
        dy = -2.15 * point - 1.9 * hello + 0.55 * cos(6 * q)
        look = -7.6 * point + 8.4 * hello + 2.4 * sin(6 * q + 1)
        near = (
            4 * sin(4 * q)
            + point * (39 + 3.4 * sin(13 * q))
            - hello * (38 + 9 * sin(43 * q + 0.3))
        )
        far = 6 + 30 * point + 13 * hello
    return angle, dx, dy, look, near, far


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
            "vendor_flipper",
            "spectator_bank",
        ]
        for key, *_ in SPECTATORS:
            names.extend(
                [
                    "spectator_" + key,
                    "spectator_" + key + "_wing",
                    "spectator_" + key + "_far",
                ]
            )
        self.art = {k: read(k) for k in names}
        self.waiter = TrayCarrier(read("waiter"), _shadows())
        self._prepare_cast()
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

    def _prepare_cast(self):
        self.portraits = {}
        self.grounded = {}
        for name, _, neck, *_ in SPECTATORS:
            key = "spectator_" + name
            self.portraits[key] = _Portrait(self.art[key], neck)
        for key, neck, foot_row, split in (
            ("customer_olive", (39, 40), 83, 38),
            ("customer_lilac", (38, 58), 108, 47),
        ):
            body, self.grounded[key] = _extremities(self.art[key], foot_row, split)
            self.portraits[key] = _Portrait(body, neck)
        self.portraits["vendor"] = _Portrait(self.art["vendor"], (27, 47))

    def _customer(
        self, frame, key, origin, pivot, glance, angle, dx, dy, stride, weight
    ):
        for j, (leg, offset) in enumerate(self.grounded[key]):
            side = 1 if j else -1
            ox = offset[0] + side * 2.8 * cos(stride) * weight
            oy = offset[1] - max(0.0, side * sin(stride)) * 2.7 * weight
            # Independent footfalls leave one sole on the ground while the counter is approached.
            _pose(
                frame,
                leg,
                (origin[0] + ox, origin[1] + oy),
                (leg.width * 0.5, leg.height * 0.85),
                side * 4.5 * sin(stride) * weight,
                dx,
                dy * 0.14,
            )
        self.portraits[key].draw(frame, origin, pivot, glance, angle, dx, dy)

    def draw_rear(self, frame, t):
        """Serve a real travelling mug and stage three distinct rinkside reactions."""
        t %= 60.0
        q = t * TAU / 60
        self._serve_order(frame, t, q)
        self._drink(frame, t, q)
        self._crowd(frame, t, q)

    def _serve_order(self, frame, t, q):
        s = _serve_phase(t)
        approach, carried, serving = _service_clock(s)
        step_rate = _cue_rate(s, 0, 3.65, 11.05, 3.85)
        step_weight = _ease(abs(step_rate) * 3.7)
        stride = 9.7 * approach + (0.45 if s > 10 else 0.0)
        order = _cue(s, 2.35, 0.75, 1.0, 1.0)
        sip = _bump(
            t,
            (
                (20.6, 1.3, 2.05, 1.8),
                (25.3, 1.0, 0.75, 1.15),
                (49.8, 1.45, 2.2, 1.65),
                (55.3, 1.1, 1.25, 1.45),
            ),
        )
        v_origin = _k(632, 196)
        v_pivot = (27.0, 70.0)
        ladle = (s - 7.1) / 4.68
        work = 0 <= ladle <= 1
        stir = sin(pi * ladle) ** 2 if work else 0.0
        vendor_angle = -2.2 + 2.6 * sin(3 * q + 0.3) - 4.4 * serving + 2.6 * stir
        vendor_dx = -10.8 * serving + 5.3 * stir + 1.7 * sin(4 * q + 0.8)
        vendor_dy = -1.2 * stir + 1.05 * sin(5 * q + 0.7)
        nod = _cue(s, 2.65, 0.55, 0.28, 0.7) + _cue(s, 13.35, 0.48, 0.25, 0.66)
        self.portraits["vendor"].draw(
            frame,
            v_origin,
            v_pivot,
            5.7 * serving - 7.4 * stir + 5.3 * nod + 2.5 * sin(6 * q + 0.4),
            vendor_angle,
            vendor_dx,
            vendor_dy,
        )
        vendor_arm = _map_point(
            (29.5, 51.5), v_pivot, vendor_angle, vendor_dx, vendor_dy
        )
        vendor_arm = (vendor_arm[0] + v_origin[0], vendor_arm[1] + v_origin[1])

        origin = _k(378, 270)
        pivot = (38.0, 88.0)
        body_angle = 1.15 * sin(4 * q + 0.1) + 3.65 * approach - 4.4 * sip + 2.4 * order
        body_dx = (
            35.0 * approach + 1.05 * sin(4 * q) + 0.6 * sin(2 * stride) * step_weight
        )
        body_dy = -1.15 * abs(sin(stride)) * step_weight - 0.65 * sip + 0.4 * sin(6 * q)
        shoulder = _map_point((36.5, 50.5), pivot, body_angle, body_dx, body_dy)
        shoulder = (origin[0] + shoulder[0], origin[1] + shoulder[1])
        neutral = (950.5 + 35.0 * approach, 335.7 - 7.7 * approach)
        mouth = _map_point((57.9, 28.1), pivot, body_angle, body_dx, body_dy)
        sip_center = (origin[0] + mouth[0] + 1.0, origin[1] + mouth[1] + 6.1)
        held = (
            _mix(neutral[0], sip_center[0], sip),
            _mix(neutral[1], sip_center[1], sip),
        )
        cx, cy = _mix(held[0], 1004.8, carried), _mix(held[1], 327.6, carried)
        rim_angle = -10.3 * sip + 1.65 * sin(4 * q + 0.2) * (1 - approach)
        # Both hands meet at the very same ceramic handle on the counter. It is then
        # carried to the urn and returned, always as a single continuously drawn object.
        pickup = _cue(s, 2.8, 1.85, 9.35, 1.65)
        waiting = _cue(s, 4.67, 1.0, 7.15, 1.32)
        vendor_grip = (
            _mix(vendor_arm[0] - 12.0, cx + 4.15, pickup),
            _mix(vendor_arm[1] + 6.1, cy + 2.1, pickup),
        )
        if work:
            _, _, gx, gy = _utensil_at(ladle)
            hold = _ease(ladle / 0.15) * _ease((1 - ladle) / 0.14)
            vendor_grip = (
                _mix(vendor_grip[0], gx, hold),
                _mix(vendor_grip[1], gy, hold),
            )
        _wing_between(
            frame,
            self.art["vendor_flipper"],
            (36.0, 28.5),
            (4.0, 5.6),
            vendor_arm,
            vendor_grip,
        )
        self._cup_steam(frame, *_k(609, 269), t, (27, 59), 11, 3, 1.0)
        if work:
            im = self.ladles[round(ladle * (len(self.ladles) - 1))]
            _at(frame, im, self.ladle_origin)
        _at(frame, self.art["stall_front"], _k(550, 302))
        self._customer(
            frame,
            "customer_olive",
            origin,
            pivot,
            3.4 * sin(4 * q + 0.8) + 6.2 * order - 5.2 * sip,
            body_angle,
            body_dx,
            body_dy,
            stride,
            step_weight,
        )
        idle_hand = (shoulder[0] + 24.0 + 1.65 * sin(7 * q), shoulder[1] + 1.8)
        offered = (held[0] - 5.5, held[1] - 0.3)
        olive_grip = (
            _mix(offered[0], idle_hand[0], waiting),
            _mix(offered[1], idle_hand[1], waiting),
        )
        _wing_between(
            frame, self.art["olive_arm"], (6.0, 28.5), (38.5, 5.6), shoulder, olive_grip
        )
        _pose(
            frame, self.art["olive_mug"], (cx - 9.0, cy - 10.5), (9.0, 10.5), rim_angle
        )
        # The empty cup stops steaming during the order; the fresh cup gradually reheats.
        heat = 1.0 - _cue(s, 1.75, 1.2, 6.35, 1.85)
        if heat > 0.005:
            self._cup_steam(frame, cx, cy - 8.35, t, (16, 25), 13, 22, heat)

    def _drink(self, frame, t, q):
        drink = _bump(
            t,
            (
                (3.9, 1.45, 1.8, 1.55),
                (15.5, 1.4, 3.15, 1.65),
                (31.0, 1.65, 2.25, 1.85),
                (43.6, 1.2, 2.8, 1.55),
                (56.1, 1.25, 1.25, 1.1),
            ),
        )
        toast = _cue(t, 22.3, 1.55, 2.67, 1.8) + _cue(t, 49.3, 1.65, 1.75, 1.55)
        sidestep = _cue(t, 9.0, 2.35, 6.0, 2.45) + _cue(t, 36.2, 2.5, 7.0, 2.65)
        vstep = abs(
            _cue_rate(t, 9.0, 2.35, 6.0, 2.45) + _cue_rate(t, 36.2, 2.5, 7.0, 2.65)
        )
        vx = 11.4 * sidestep + 1.45 * sin(3 * q + 0.8)
        vy = 0.65 * sin(5 * q + 0.5) - 0.8 * drink
        va = 2.35 * sin(4 * q + 0.8) + 2.35 * drink - 3.7 * toast + 1.2 * sidestep
        vo = _k(594, 362)
        vp = (45.0, 116.0)
        self._customer(
            frame,
            "customer_lilac",
            vo,
            vp,
            2.4 * sin(5 * q + 0.7) - 6.0 * drink + 7.5 * toast,
            va,
            vx,
            vy,
            sidestep * 6.3,
            _ease(vstep * 2.35),
        )
        prop_origin = (vo[0], vo[1] + 50.0)
        joint = (53.0, 27.0)
        joint_on_body = (joint[0], joint[1] + 50.0)
        moved = _map_point(joint_on_body, vp, va, vx, vy)
        pdx = moved[0] - joint_on_body[0]
        pdy = moved[1] - joint_on_body[1]
        lift_angle = -9.0 + 33.0 * drink + 19.5 * toast + va + 2.0 * sin(5 * q + 0.25)
        _pose(frame, self.art["sip_prop"], prop_origin, joint, lift_angle, pdx, pdy)
        lip = _map_point((19.0, 3.0), joint, lift_angle, pdx, pdy)
        self._cup_steam(
            frame,
            prop_origin[0] + lip[0],
            prop_origin[1] + lip[1],
            t,
            (16, 25),
            10,
            42,
            1.0,
        )

    def _crowd(self, frame, t, q):
        for name, box, _, near, far in SPECTATORS:
            key = "spectator_" + name
            pose, dx, dy, look, front_angle, back_angle = _cheer_motion(name, t, q)
            origin = _k(*box)
            b = self.art[key]
            # Thirteen pixels of hidden lower plumage keep the belly behind the snow during a hop.
            pivot = (b.width * 0.5, b.height - 16.0)
            # The farther wing passes behind the chest. Both shoulders follow the body
            # while the nearer wing stays in front of the scarf and opens for each clap.
            r = _map_point(far, pivot, pose, dx, dy)
            _pose(
                frame,
                self.art[key + "_far"],
                origin,
                far,
                pose + back_angle,
                r[0] - far[0],
                r[1] - far[1],
            )
            self.portraits[key].draw(frame, origin, pivot, look, pose, dx, dy)
            l = _map_point(near, pivot, pose, dx, dy)
            _pose(
                frame,
                self.art[key + "_wing"],
                origin,
                near,
                pose + front_angle,
                l[0] - near[0],
                l[1] - near[1],
            )
        _at(frame, self.art["spectator_bank"], (690, 462))

    @staticmethod
    def _cup_steam(frame, x, y, t, size, speed, phase, intensity):
        tiles = _steam_atlas(size)
        tick = (t * speed + phase) * 2.0
        n = floor(tick)
        sprite = Image.blend(tiles[n % 120], tiles[(n + 1) % 120], tick - n)
        if intensity < 0.998:
            sprite.putalpha(
                sprite.getchannel("A").point(lambda v: round(v * intensity))
            )
        _pose(frame, sprite, (x - size[0] * 0.5, y - size[1] * 0.95), (0.0, 0.0))

    def draw_waiter(self, frame, t):
        """Carry both mugs on the snow path, after the ice and foreground bank."""
        t %= 60.0
        clock = t * 40
        i = int(clock)
        phase = _mix(self.phase[i], self.phase[i + 1], clock - i)
        cups = self.waiter.draw(frame, t, self._path(t), self._path_velocity(t), phase)
        for i, (x, y) in enumerate(cups):
            _steam(frame, x, y, t, (20, 33), 11 + i * 2, 8 + i * 45)

    def draw(self, frame, t):
        self.draw_rear(frame, t)
        self.draw_waiter(frame, t)
