"""Four continuously skated ice paths, drawn on the 1158 × 1358 park painting."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, ceil, cos, floor, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage
from scipy.interpolate import CubicSpline, PchipInterpolator
from walker import Walker


PERIOD = 60.0
TAU = 2 * pi
RATE = 180
N = int(PERIOD * RATE)
CAST = ("green", "pink", "red", "child")
ASSETS = Path(__file__).resolve().parent / "assets" / "rink"
SOURCE_YAW = np.deg2rad([58.0, -58.0, -58.0, 58.0])
# Coordinates of the handhold relative to each original supporting skate.
GRIP = ((78.7, -82.1), (-53.5, -83.1))


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def ramp(times, a, b):
    return ease((times - a) / (b - a))


def pulse(times, a, b, c, d):
    return ramp(times, a, b) * (1 - ramp(times, c, d))


def paced_curve(keys, time, sections, bend_length=22):
    """Redistribute travel by arc length, including depth foreshortening.

    The duet shares exact handhold times. On either side of a handhold the
    time correction eases to zero, so the partners join at their skating speed.
    """
    knots = np.asarray(keys, dtype=float)
    path = CubicSpline(knots[:, 0], knots[:, 1:], bc_type="periodic", axis=0)
    samples = np.arange(N + 1) / RATE
    projection = np.array((1, 1.18))
    lengths = np.linalg.norm(np.diff(path(samples), axis=0) * projection, axis=1)
    tangent = path(samples, 1) * projection
    change = path(samples, 2) * projection
    cross = tangent[:, 0] * change[:, 1] - tangent[:, 1] * change[:, 0]
    bend = np.abs(cross) / np.maximum(np.linalg.norm(tangent, axis=1), 1.0) ** 3
    # Spend modestly more time on a tight edge than on an open straight.
    cost = np.sqrt(1 + bend_length * np.minimum(bend, 0.11))
    arc = np.r_[0, np.cumsum(lengths * (cost[1:] + cost[:-1]) * 0.5)]
    clock = time.copy()
    for start, end, ease_time in sections:
        window = (time >= start) & (time <= end)
        local = time[window]
        a, b = np.interp([start, end], samples, arc)
        target = a + (b - a) * (local - start) / (end - start)
        uniform = np.interp(target, arc, samples)
        if ease_time:
            weight = ramp(local, start, start + ease_time) * (
                1 - ramp(local, end - ease_time, end)
            )
            clock[window] += (uniform - local) * weight
        else:
            clock[window] = uniform
    return path(clock)


def glide_heading(xy, time, source):
    """The shoulders anticipate the broad curve instead of snapping at its apex."""
    velocity = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) * (RATE / 2)
    heading = np.unwrap(np.arctan2(velocity[:, 0], 2.55 * velocity[:, 1]))
    winding = round((heading[-1] - heading[0]) / TAU) * TAU * time / PERIOD
    angle = winding + ndimage.gaussian_filter1d(
        heading - winding, 1.0 * RATE, mode="wrap"
    )
    near_start = np.minimum(time, PERIOD - time)
    original = np.angle(np.exp(1j * (source - angle[0])))
    return angle + original * (1 - ramp(near_start, 0, 5))


def pair_holds(time):
    original = 1 - ramp(time, 5.0, 8.0) + ramp(time, 53.2, 57.0)
    reverse = pulse(time, 22.8, 26.2, 33.0, 36.8)
    return original - reverse


def duet(time):
    # Two exchanges, on opposite ends of the rink. Each partner passes on a
    # different depth lane. In the middle they rejoin with the hands mirrored.
    keys = [
        (0, 330.8, 720.0, 463.0, 723.0),
        (3, 411, 718, 543, 721),
        (6, 497, 702, 629, 706),
        (10, 615, 662, 749, 735),
        (13, 705, 638, 822, 754),
        (16, 794, 630, 864, 734),
        (18.5, 850, 639, 844, 700),
        (21, 882, 668, 783, 700),
        (23.2, 853, 700, 724, 708),
        (26.2, 756, 729, 624, 732),
        (29, 679, 742, 547, 745),
        (33, 562, 751, 430, 754),
        (36.5, 467, 731, 325, 751),
        (39.5, 393, 688, 251, 743),
        (42.5, 317, 651, 201, 723),
        (45.3, 247, 630, 187, 699),
        (47.5, 202, 638, 224, 696),
        (49.5, 176, 661, 272, 702),
        (52, 183, 687, 316, 715),
        (55, 221, 704, 353, 714),
        (57, 259, 712, 391, 715),
        (60, 330.8, 720.0, 463.0, 723.0),
    ]
    points = np.asarray(keys)
    sections = [(6, 26.2, 2.0), (33, 57, 2.0)]
    positions = [paced_curve(points[:, (0, a, a + 1)], time, sections) for a in (1, 3)]
    hold = pair_holds(time)
    scale_rate = (0.00130, 0.00134)
    reference_y = (721.5, 722.3)
    # Reconstruct the two blade positions from one shared painted hand, with
    # each actor's own depth scale. This avoids a sliding fingertip at contact.
    a, b = positions
    grip_x = a[:, 0] + (b[:, 0] - a[:, 0]) * GRIP[0][0] / (GRIP[0][0] - GRIP[1][0])
    middle_y = (a[:, 1] + b[:, 1]) * 0.5
    grip_y = middle_y - 82.6 * (1 + (middle_y - 721.5) * 0.00132)
    for i, xy in enumerate(positions):
        hx, hy = GRIP[i]
        rate = scale_rate[i]
        level = reference_y[i]
        y = (grip_y - hy * (1 - rate * level)) / (1 + hy * rate)
        scale = 1 + (y - level) * rate
        x = grip_x - np.sign(hold) * hx * scale
        xy += np.abs(hold[:, None]) * (np.column_stack((x, y)) - xy)
    # When travelling backward the shoulders open toward the partner. Both
    # reach the mirrored source pose before taking the hand for the second duet.
    angles = [
        [
            (0, 58),
            (5.3, 58),
            (9, 88),
            (13, 107),
            (16, 82),
            (19, 48),
            (21, 4),
            (24, -44),
            (26.2, -58),
            (33, -58),
            (37, -94),
            (41, -129),
            (44.5, -115),
            (47.5, -70),
            (49.8, -25),
            (52.5, 20),
            (57, 58),
            (60, 58),
        ],
        [
            (0, -58),
            (5.3, -58),
            (9, -67),
            (12, -56),
            (15, -22),
            (18, 29),
            (21, 67),
            (23, 77),
            (26.2, 58),
            (33, 58),
            (37, 94),
            (41, 118),
            (44.3, 91),
            (47.4, 50),
            (51, 2),
            (54, -37),
            (57, -58),
            (60, -58),
        ],
    ]
    facing = []
    for i, knots in enumerate(angles):
        knots = np.asarray(knots)
        raw = PchipInterpolator(knots[:, 0], np.deg2rad(knots[:, 1]))(time)
        raw = ndimage.gaussian_filter1d(raw, 0.18 * RATE, mode="wrap")
        # Keep the original drawn hand rigid while actually held.
        target = np.sign(hold) * SOURCE_YAW[i]
        facing.append(raw + np.abs(hold) ** 4 * (target - raw))
    return positions, facing, hold


def solo_routes(time):
    # A long free edge is followed by a travelling rotation. Both passes
    # take the full oval; there is no checked pivot in one screen location.
    red_keys = [
        (0, 1001.5, 704.7),
        (3, 932, 726),
        (6, 877, 714),
        (9, 840, 681),
        (12, 844, 645),
        (15, 897, 620),
        (18, 978, 609),
        (21, 1037, 625),
        (24, 1061, 657),
        (27, 1034, 693),
        (30, 967, 718),
        (34, 845, 731),
        (38, 734, 705),
        (41, 668, 674),
        (44, 672, 634),
        (47, 744, 611),
        (50, 850, 602),
        (53, 962, 608),
        (56, 1031, 635),
        (58, 1044, 667),
        (60, 1001.5, 704.7),
    ]
    child_keys = [
        (0, 749, 862.4),
        (2.8, 790, 865),
        (5.5, 808, 850),
        (8.5, 795, 832),
        (12, 742, 818),
        (17, 639, 810),
        (23, 507, 814),
        (28, 414, 827),
        (32, 385, 844),
        (36, 407, 863),
        (40, 477, 878),
        (45, 573, 883),
        (50, 644, 870),
        (54, 677, 856),
        (57, 706, 853),
        (60, 749, 862.4),
    ]
    # Subtle pushes change the pace, but the blades keep advancing through
    # every part of the route, including the child's looks toward the crowd.
    red_clock = time - 0.43 * np.sin(TAU * 2 * time / PERIOD)
    child_clock = (
        time
        + 0.28 * np.sin(TAU * 3 * time / PERIOD)
        + 0.09 * np.sin(TAU * 6 * time / PERIOD)
    )
    red = paced_curve(red_keys, red_clock, [(0, PERIOD, 0)])
    child = paced_curve(child_keys, child_clock, [(0, PERIOD, 0)], bend_length=5)
    yaw = glide_heading(red, time, SOURCE_YAW[2])
    # Integrate a gradually engaged edge: the turn has a constant-speed
    # middle and an eased entry/exit, spread over a moving diagonal.
    rotation = pulse(time, 21.0, 24.4, 34.1, 37.5)
    progress = (np.cumsum(rotation) - 0.5 * rotation) / np.sum(rotation)
    yaw -= TAU * progress
    return [red, child], [yaw, glide_heading(child, time, SOURCE_YAW[3])]


class Tracks:
    """Continuous authored routes sampled twice per full-resolution film frame."""

    def __init__(self):
        t = np.arange(N) / RATE
        positions, facing, hold = duet(t)
        solo, yaw = solo_routes(t)
        self.sampled = []
        for i, (xy, yaw) in enumerate(zip(positions + solo, facing + yaw)):
            velocity = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) * (RATE / 2)
            speed = np.hypot(velocity[:, 0], velocity[:, 1])
            # Circular differences work on both sides of north and at the seam.
            ahead = np.roll(yaw, -1) - np.roll(yaw, 1)
            turn_rate = np.angle(np.exp(1j * ahead)) * (RATE / 2)
            arc = np.r_[0, np.cumsum((speed + np.roll(speed, 1))[1:] / (2 * RATE))]
            total = arc[-1] + (speed[-1] + speed[0]) / (2 * RATE)
            pitch = (72.0, 67.0, 78.0, 49.0)[i]
            phase = TAU * (
                arc / total * round(total / pitch) + (0.14, 0.60, 0.35, 0.81)[i]
            )
            push = np.tanh(speed / (31, 29, 36, 16)[i])
            edge = np.rad2deg(np.arctan(-0.072 * turn_rate)) * np.tanh(speed / 23)
            lean = edge + np.sin(phase) * push * (1.7, 1.5, 2.0, 0.8)[i]
            if i == 2:
                lean += 3.4 * pulse(t, 21, 24.3, 34, 37.5)
            if i == 3:
                lean *= 0.35
            depth = (
                1
                + (xy[:, 1] - (721.5, 722.3, 704.7, 862.4)[i])
                * (0.00130, 0.00134, 0.00152, 0.00115)[i]
            )
            gesture = (
                pulse(t, 11, 13.2, 14.2, 16.5) - 0.85 * pulse(t, 38, 40.2, 41.5, 44.5)
                if i == 3
                else np.zeros_like(t)
            )
            state = np.column_stack(
                (
                    xy,
                    velocity,
                    speed,
                    np.sin(yaw),
                    np.cos(yaw),
                    np.sin(phase),
                    np.cos(phase),
                    lean,
                    depth,
                    push,
                    hold if i < 2 else np.zeros_like(t),
                    gesture,
                )
            )
            self.sampled.append(np.vstack((state, state[0])))

    def state(self, who, seconds):
        f = (seconds % PERIOD) * RATE
        i = int(f)
        table = self.sampled[who]
        return table[i] + (table[i + 1] - table[i]) * (f - i)


TRACKS = Tracks()


def mesh_points(size, step):
    w, h = size
    xs = np.r_[np.arange(0, w, step), w]
    ys = np.r_[np.arange(0, h, step), h]
    xx, yy = np.meshgrid(xs, ys)
    return xx, yy


def pillow_mesh(x, y, qx, qy):
    box = (
        np.stack((x[:-1, :-1], y[:-1, :-1], x[1:, 1:], y[1:, 1:]), axis=-1)
        .reshape(-1, 4)
        .tolist()
    )
    quad = (
        np.stack(
            (
                qx[:-1, :-1],
                qy[:-1, :-1],
                qx[1:, :-1],
                qy[1:, :-1],
                qx[1:, 1:],
                qy[1:, 1:],
                qx[:-1, 1:],
                qy[:-1, 1:],
            ),
            axis=-1,
        )
        .reshape(-1, 8)
        .tolist()
    )
    return list(zip(box, quad))


ART_VIEWS = (
    (0, "front"),
    (22.5, "front_eighth"),
    (37, "quarter"),
    (58, "source"),
    (67.5, "near_profile"),
    (90, "right"),
    (112.5, "back_profile"),
    (138, "rear_quarter"),
    (157.5, "back_eighth"),
    (180, "back"),
)
ANGULAR_SAMPLES = 900


class PoseBank:
    """Transport each painted detail continuously between neighboring camera views."""

    def __init__(self, manifest, who):
        self.who = who
        records = manifest[CAST[who]]
        self.hold_hand = np.subtract(
            records["source"]["hand"], records["source"]["pivot"]
        )
        self.walker = None
        self.face_turns = {}
        bodies = None
        if who == 3:
            self.walker = Walker(Image.open(ASSETS / records["source"]["file"]))
            bodies = Image.open(ASSETS / "child-body.webp").convert("RGBA")
            # The child's far eye turns behind its bill at these two angles.
            # Follow the individually registered cheek and bill silhouettes.
            with np.load(ASSETS / "child-face-turns.npz") as turns:
                for slot, xy, paint in zip(
                    turns["slots"], turns["xy"], turns["patches"]
                ):
                    h, w = paint.shape[:2]
                    self.face_turns[int(slot)] = (
                        tuple(map(int, xy)),
                        Image.frombytes("RGBa", (w, h), paint.tobytes()),
                    )
        originals = {}
        for name, record in records.items():
            if not isinstance(record, dict) or "file" not in record:
                continue
            originals[name] = Image.open(ASSETS / record["file"]).convert("RGBA")
        # Use the very same contact-pivot canvas for the two mirror images.
        # The soloist's three-quarter lean has its weight above the outside
        # edge. Its travel pivots are registered to that side in the manifest.
        horizontal = (
            max(
                ceil(max(records[k]["pivot"][0], im.width - records[k]["pivot"][0]))
                for k, im in originals.items()
            )
            + 4
        )
        vertical = ceil(max(records[k]["pivot"][1] for k in originals)) + 4
        self.pivot = np.array((horizontal, vertical))
        self.size = (
            2 * horizontal,
            vertical
            + max(
                ceil(im.height - records[k]["pivot"][1]) for k, im in originals.items()
            )
            + 4,
        )
        self.poses = {}
        self.grips = {}
        names = [n for _, n in ART_VIEWS]
        for name in names:
            rec = records[name]
            source = originals[name]
            if bodies is not None:
                i = names.index(name)
                x, y = (i % 5) * 207, (i // 5) * 193
                source = bodies.crop((x, y, x + source.width, y + source.height))
            for side in (-1, 1):
                mirrored = (side < 0) != (rec.get("look") == "left")
                if name in ("front", "back"):
                    mirrored = False
                px, py = rec["pivot"]
                if mirrored:
                    px = source.width - px
                dx, dy = round(horizontal - px), round(vertical - py)
                plane = Image.new("RGBA", self.size)
                plane.paste(ImageOps.mirror(source) if mirrored else source, (dx, dy))
                self.poses[name, side] = plane.convert("RGBa")
                if bodies is not None:
                    grips = [
                        (source.width - x if mirrored else x, y)
                        for x, y in rec["frame_grips"]
                    ]
                    self.grips[name, side] = np.array(
                        sorted(grips), dtype=np.float32
                    ) + (dx, dy)
        self.nodes = [
            (degree, (name, -1 if degree < 0 else 1))
            for degree, name in [(-a, n) for a, n in ART_VIEWS[:0:-1]] + list(ART_VIEWS)
        ]
        with np.load(ASSETS / f"turn-{CAST[who]}.npz") as artwork:
            self.degrees = artwork["angles"]
            self.fields = np.cumsum(artwork["fields"], axis=2, dtype=np.int16)
            mx, my = mesh_points(self.size, int(artwork["spacing"]))
        if (
            not np.allclose(self.degrees, [a for a, _ in self.nodes])
            or tuple(self.fields.shape[3:5]) != mx.shape
        ):
            raise ValueError(
                "The turn register and the painted skater have different coordinates"
            )
        self.mx, self.my = mx, my
        self.positions = np.stack((mx, my), axis=-1).astype(np.float32)
        self.screen_y, self.screen_x = np.mgrid[: self.size[1], : self.size[0]].astype(
            np.float32
        )
        self.last_wood = None
        self.last_angle = None
        self.last_image = None
        self.angular_tiles = {}
        self.mapped_tiles = None
        self.mapped_masks = None
        cache = os.environ.get("PENGUIN_RINK_CACHE")
        if cache:
            location = Path(cache)
            path = location / f"{CAST[who]}.npy"
            wood_path = location / "wood.npy"
            if path.is_file() and (who != 3 or wood_path.is_file()):
                self.mapped_tiles = np.load(path, mmap_mode="r")
                if who == 3:
                    self.mapped_masks = np.load(wood_path, mmap_mode="r")
        if self.walker is not None:
            self.walker.pivot_y = self.pivot[1]

    def _transport(self, key, coordinates):
        mesh = pillow_mesh(self.mx, self.my, coordinates[..., 0], coordinates[..., 1])
        return self.poses[key].transform(
            self.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC
        )

    def _intermediate(self, actor_a, actor_b, fields, phase):
        count = fields.shape[1] - 1
        t = phase * count
        i = min(int(t), count - 1)
        fraction = t - i
        where = (
            self.positions
            + (
                fields[:, i].astype(np.float32) * (1 - fraction)
                + fields[:, i + 1].astype(np.float32) * fraction
            )
            / 16
        )
        a = np.asarray(self._transport(actor_a, where[0]), dtype=np.float32)
        b = np.asarray(self._transport(actor_b, where[1]), dtype=np.float32)
        # A turned-away cheek or a wing that overlaps the chest changes
        # visibility progressively across the silhouette. Both eyes and the
        # beak have already been registered to the same anatomical surface.
        difference = np.max(np.abs(a - b), axis=2)
        edge = np.clip((difference - 15) / 75, 0, 1)
        h = self.pivot[1] - 4
        x = (self.screen_x - self.pivot[0]) / h
        y = (self.screen_y - h * 0.37) / h
        stagger = np.clip(0.50 + 0.31 * x + 0.14 * y, 0.24, 0.79)
        regional = np.clip((phase - stagger + 0.22) / 0.44, 0, 1)
        regional = regional * regional * (3 - 2 * regional)
        uniform = phase * phase * (3 - 2 * phase)
        weight = uniform * (1 - edge) + regional * edge
        mixed = a + (b - a) * weight[..., None]
        # Interpolate the outline in distance space at disocclusions. A boot
        # changes position on an opaque blade instead of leaving a faint
        # second outsole on the ice.
        al, bl = a[..., 3], b[..., 3]
        conflicting = np.abs(al - bl) > 65
        if np.any(conflicting):

            def distance(alpha):
                solid = alpha > 127
                inside = ndimage.distance_transform_cdt(
                    solid, metric="chessboard"
                ).astype(np.float32)
                outside = ndimage.distance_transform_cdt(
                    ~solid, metric="chessboard"
                ).astype(np.float32)
                return inside - outside + (alpha / 255 - 0.5)

            sig = (1 - weight) * distance(al) + weight * distance(bl)
            matte = np.clip((sig + 0.7) / 1.4, 0, 1) * 255
            opacity = mixed[..., 3]
            override = np.clip(np.abs(al - bl) / 255, 0, 1) * (4 * phase * (1 - phase))
            corrected = opacity + (matte - opacity) * override
            mixed[..., :3] *= (corrected / np.maximum(1, opacity))[..., None]
            mixed[..., 3] = corrected
        return Image.frombytes(
            "RGBa", self.size, np.uint8(np.clip(mixed + 0.5, 0, 255)).tobytes()
        )

    def angular_sample(self, slot):
        """Draw a single high-resolution view at a fixed camera angle."""
        slot %= ANGULAR_SAMPLES
        angle = slot * (360 / ANGULAR_SAMPLES) - 180
        i = int(
            np.clip(
                np.searchsorted(self.degrees, angle, side="right") - 1,
                0,
                len(self.nodes) - 2,
            )
        )
        left, a = self.nodes[i]
        right, b = self.nodes[i + 1]
        t = (angle - left) / (right - left)
        if t <= 1e-7:
            image = self.poses[a]
        elif t >= 1 - 1e-7:
            image = self.poses[b]
        else:
            image = self._intermediate(a, b, self.fields[i], t)
        wood = None
        if self.walker is not None:
            grips = self.grips[a] * (1 - t) + self.grips[b] * t
            image, wood = self.walker.paint(self.size, np.deg2rad(angle), grips, image)
            wood = wood.filter(ImageFilter.MaxFilter(5))
            if slot in self.face_turns:
                xy, face = self.face_turns[slot]
                image.paste(face, xy)
        return image, wood

    def _sample(self, n):
        n %= ANGULAR_SAMPLES
        if self.mapped_tiles is not None:
            image = Image.frombuffer(
                "RGBa", self.size, self.mapped_tiles[n], "raw", "RGBa", 0, 1
            )
            wood = (
                Image.frombuffer("L", self.size, self.mapped_masks[n], "raw", "L", 0, 1)
                if self.mapped_masks is not None
                else None
            )
            return image, wood
        if n not in self.angular_tiles:
            self.angular_tiles[n] = self.angular_sample(n)
        return self.angular_tiles[n]

    def image(self, yaw):
        angle = (np.rad2deg(yaw) + 180) % 360
        if angle == self.last_angle:
            return self.last_image
        phase = angle * ANGULAR_SAMPLES / 360
        index = int(phase)
        t = phase - index
        a, wood_a = self._sample(index)
        if t < 1e-7:
            image = a
            wood = wood_a
        else:
            b, wood_b = self._sample(index + 1)
            # These two views are only 0.4 degrees apart. The fractional
            # coefficient is evaluated on every delivered frame.
            image = Image.blend(a, b, t)
            wood = Image.blend(wood_a, wood_b, t) if wood_a is not None else None
        self.last_wood = (
            np.asarray(wood, dtype=np.float32) / 255 if wood is not None else None
        )
        self.last_angle, self.last_image = angle, image
        return image

    def rigid_weight(self, yaw, x, y):
        if self.last_wood is None:
            return 0.0
        return ndimage.map_coordinates(
            self.last_wood, (y, x), order=1, mode="constant", cval=0, prefilter=False
        )


@dataclass
class Skater:
    who: int
    x: float
    y: float
    tile: Image.Image
    left: int
    top: int
    scale: float


def make_skater(bank, state):
    (
        x,
        y,
        vx,
        vy,
        speed,
        syaw,
        cyaw,
        stroke,
        edge,
        tilt,
        scale,
        pushing,
        hold,
        gesture,
    ) = state
    who = bank.who
    angle = atan2(syaw, cyaw)
    source = bank.image(angle)
    rad = 0.0 if who == 3 else tilt * pi / 180
    c, s = cos(rad), sin(rad)
    hand_side = -1 if hold < 0 else 1
    hold = abs(hold)
    if who < 2 and hold > 0.00001:
        # Both flipper tips stay on one point, including the facing-mirror
        # handhold after the partners have traded sides on the rink.
        hx, hy = bank.hold_hand
        hx *= hand_side
        dx = scale * (hx * c - hy * s)
        dy = scale * (hx * s + hy * c)
        x += hold * (GRIP[who][0] * hand_side * scale - dx)
        y += hold * (GRIP[who][1] * scale - dy)
    squash = 1 - (0.014 if who == 3 else 0.025) * pushing * stroke * stroke
    if who == 3:
        squash = 1.0
    sx = scale
    sy = scale * squash
    px, py = bank.pivot
    bbox = source.getchannel("a").getbbox()
    l, t, r, b = bbox
    h = b - t
    w = r - l
    # The per-actor crop follows the pose; all transforms operate at subpixel
    # precision even when the skater barely moves during a checked edge.
    corners = np.array(
        [(l - px, t - py), (r - px, t - py), (l - px, b - py), (r - px, b - py)]
    )
    world_x = x + sx * c * corners[:, 0] - sy * s * corners[:, 1]
    world_y = y + sx * s * corners[:, 0] + sy * c * corners[:, 1]
    left = floor(world_x.min()) - 8
    top = floor(world_y.min()) - 8
    width = ceil(world_x.max()) + 8 - left
    height = ceil(world_y.max()) + 8 - top
    xx, yy = mesh_points((width, height), 12)
    dx = xx + left - x
    dy = yy + top - y
    qx = px + (c * dx + s * dy) / sx
    qy = py + (-s * dx + c * dy) / sy
    u = (qx - l) / w
    v = (qy - t) / h
    low = np.clip((v - 0.67) / 0.23, 0, 1)
    legs = (
        np.exp(-(((u - 0.26) / 0.195) ** 2)) - np.exp(-(((u - 0.71) / 0.18) ** 2))
    ) * low
    arms = (
        np.exp(-(((u - 0.08) / 0.15) ** 2)) - np.exp(-(((u - 0.90) / 0.15) ** 2))
    ) * np.exp(-(((v - 0.55) / 0.13) ** 2))
    if who == 3:
        # The rear skate pushes the walker. The painted wooden runners and
        # handrail keep their shape; elbows stay at the level of the grip.
        side = np.clip(abs(syaw), 0, 1)
        rear = np.exp(-(((u - (0.16 if syaw >= 0 else 0.84)) / 0.18) ** 2)) * low * side
        dx = h * 0.048 * pushing * edge * rear
        dy = h * 0.035 * pushing * stroke * rear
        holding_frame = (v > 0.48) & (np.abs(u - 0.5) < 0.16)
        dx = np.where(holding_frame, 0, dx)
        dy = np.where(holding_frame, 0, dy)
        # The nod stays above the bar while the skates keep moving.
        face = np.exp(-(((u - (0.37 if syaw >= 0 else 0.63)) / 0.22) ** 2)) * np.clip(
            (0.51 - v) / 0.24, 0, 1
        )
        dy += h * 0.010 * face * pushing * (0.5 + 0.5 * stroke)
        dx += h * 0.020 * face * gesture
        dy += h * 0.018 * face * abs(gesture)
        wood = bank.rigid_weight(angle, qx, qy)
        dx *= 1 - wood
        dy *= 1 - wood
    else:
        dx = h * 0.047 * pushing * edge * legs
        dy = h * 0.033 * pushing * stroke * legs
        dy += h * 0.025 * pushing * edge * arms * (1 - hold)
        # The cloth and raised wing trail the turn, progressively away from
        # the torso, so the face and the gripping flipper stay registered.
        dx += h * 0.012 * arms * stroke * (1 - hold)
    mesh = pillow_mesh(xx, yy, qx - dx, qy - dy)
    tile = source.transform(
        (width, height), Image.Transform.MESH, mesh, Image.Resampling.BICUBIC
    ).convert("RGBA")
    return Skater(who, float(x), float(y), tile, left, top, scale)


def ice_mask():
    mask = Image.new("L", (1158, 1358))
    ImageDraw.Draw(mask).polygon(
        [
            (0, 647),
            (61, 623),
            (145, 609),
            (270, 593),
            (387, 582),
            (499, 586),
            (570, 587),
            (684, 577),
            (769, 565),
            (885, 568),
            (1012, 556),
            (1158, 565),
            (1158, 771),
            (1114, 796),
            (1092, 836),
            (1032, 860),
            (1013, 882),
            (961, 892),
            (925, 883),
            (901, 890),
            (851, 908),
            (796, 918),
            (695, 938),
            (622, 947),
            (516, 941),
            (435, 932),
            (363, 917),
            (298, 914),
            (234, 888),
            (189, 862),
            (105, 825),
            (67, 809),
            (0, 801),
        ],
        fill=255,
    )
    return mask.filter(ImageFilter.GaussianBlur(2))


@lru_cache(maxsize=400)
def reflection_fade(height):
    yy = np.arange(height)[:, None] / max(1, height - 1)
    # The lower blade has a clear contact; the hat reflection dissolves into
    # the milky blue ice along several horizontal polish striations.
    strength = (0.22 * np.exp(-3.3 * yy) + 0.045 * (1 - yy)) * (
        0.83 + 0.17 * np.cos(48 * yy) ** 2
    )
    return Image.fromarray(np.uint8(255 * strength))


@lru_cache(maxsize=60)
def shadow_image(width):
    h = ceil(width * 0.27)
    force = 34
    yy, xx = np.mgrid[:h, :width]
    d = ((xx - (width - 1) / 2) / (0.37 * width)) ** 2 + (
        (yy - (h - 1) / 2) / (0.23 * h)
    ) ** 2
    layer = Image.new("RGBA", (width, h), (32, 41, 80))
    layer.putalpha(Image.fromarray(np.uint8(force * np.exp(-d * 1.1))))
    return layer


def paste(frame, tile, x, y):
    frame.paste(tile, (x, y), tile.getchannel("A"))


class Layer:
    def __init__(self):
        data = json.loads((ASSETS / "manifest.json").read_text())
        self.banks = [PoseBank(data, i) for i in range(4)]
        self.ice = ice_mask()
        self.marks = self.make_spray()

    @staticmethod
    def make_spray():
        # A particle has a fixed birthplace, velocity and remaining life.
        # The same particles enter and leave on either side of the loop.
        rng = np.random.default_rng(372)
        result = []
        for who, table in enumerate(TRACKS.sampled):
            start = np.flatnonzero((table[:-1, 7] <= 0) & (table[1:, 7] > 0)) / RATE
            if who == 2:
                start = np.r_[start, 23.7, 26.4, 29.6, 32.4, 34.4]
            events = []
            for birth in start:
                st = TRACKS.state(who, birth)
                x, y, vx, vy, speed = st[:5]
                if speed < 10 and who != 2:
                    continue
                n = (3, 3, 7, 2)[who]
                ux = vx / max(speed, 1)
                uy = vy / max(speed, 1)
                particles = []
                for _ in range(n):
                    life = rng.uniform(0.26, 0.57)
                    side = rng.normal(0, 9 if who == 2 else 4)
                    back = rng.uniform(9, 36 if who == 2 else 19)
                    particles.append(
                        (
                            rng.uniform(-6, 4),
                            rng.uniform(-1, 2),
                            -ux * back - uy * side,
                            -uy * back + ux * side * 0.45 - rng.uniform(9, 27),
                            life,
                            rng.uniform(0.5, 1.25),
                            rng.uniform(60, 137),
                        )
                    )
                events.append((birth, x, y, particles))
            result.append(events)
        return result

    def reflect(self, frame, person):
        im = person.tile
        factor = 0.45 if person.who != 3 else 0.34
        width = im.width
        height = max(2, round(im.height * factor))
        refl = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize(
            (width, height), Image.Resampling.BILINEAR
        )
        # Align the mirror plane with the blade, not with transparent sprite padding.
        top = round(person.y - (person.top + im.height - person.y) * factor + 1)
        left = person.left
        alpha = refl.getchannel("A").filter(ImageFilter.GaussianBlur(1.0))
        fade = reflection_fade(height).resize((width, height), Image.Resampling.NEAREST)
        alpha = ImageChops.multiply(alpha, fade)
        alpha = ImageChops.multiply(
            alpha, self.ice.crop((left, top, left + width, top + height))
        )
        color = Image.blend(
            refl.convert("RGB").filter(ImageFilter.GaussianBlur(1.45)),
            Image.new("RGB", (width, height), (136, 149, 200)),
            0.35,
        )
        frame.paste(color, (left, top), alpha)
        size = round((84 if person.who == 3 else 59) * person.scale)
        sh = shadow_image(size)
        paste(frame, sh, round(person.x - size / 2), round(person.y - sh.height / 2))

    def tracks(self, frame, who, t):
        table = TRACKS.sampled[who]
        ages = np.linspace(2.32, 0.04, 16)
        samples = ((t - ages) % PERIOD) * RATE
        indices = samples.astype(int)
        fraction = (samples - indices)[:, None]
        trail = table[indices] + fraction * (table[indices + 1] - table[indices])
        speed = max(trail[-1, 4], 1)
        normal = np.stack((-trail[:, 3], trail[:, 2]), axis=1) / np.maximum(
            trail[:, 4, None], 2.2
        )
        offset = (6.5 if who == 3 else 3.2) * trail[:, 10]
        blades = trail[:, :2] + normal * offset[:, None] * [1, 0.38]
        points = blades.tolist()
        visible = []
        for birth, px, py, particles in self.marks[who]:
            age = (t - birth) % PERIOD
            if age > 0.57:
                continue
            for sx, sy, vx, vy, life, r, alpha in particles:
                if age >= life:
                    continue
                x = px + sx + vx * age
                y = py + sy + vy * age + 42 * age * age
                visible.append((x, y, r, round(alpha * sin(pi * age / life) ** 0.7)))
        bounds = points + [(x, y) for x, y, _, _ in visible]
        a = np.asarray(bounds)
        left, top = np.floor(a.min(axis=0) - 4).astype(int)
        right, bottom = np.ceil(a.max(axis=0) + 4).astype(int)
        z = 3
        sheet = Image.new("RGBA", ((right - left) * z, (bottom - top) * z))
        ink = ImageDraw.Draw(sheet)
        if speed > 1.1:
            for j, (first, last) in enumerate(zip(points, points[1:]), start=1):
                fade = (j / len(points)) ** 1.2
                line = [((x - left) * z, (y - top) * z) for x, y in (first, last)]
                ink.line(line, fill=(126, 138, 193, round(9 + 35 * fade)), width=3)
                ink.line(
                    [(x, y + z * 0.65) for x, y in line],
                    fill=(241, 236, 253, round(12 + 56 * fade)),
                    width=2,
                )
        for x, y, r, alpha in visible:
            x = (x - left) * z
            y = (y - top) * z
            r *= z
            ink.ellipse((x - r, y - r, x + r, y + r), fill=(250, 244, 255, alpha))
        small = sheet.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
        alpha = ImageChops.multiply(
            small.getchannel("A"), self.ice.crop((left, top, right, bottom))
        )
        frame.paste(small, (left, top), alpha)

    def draw(self, frame, t):
        """Composite fresh cuts, reflections and the four depth-sorted skaters."""
        t = float(t) % PERIOD
        cast = []
        for who, bank in enumerate(self.banks):
            skater = make_skater(bank, TRACKS.state(who, t))
            self.tracks(frame, who, t)
            cast.append(skater)
        cast.sort(key=lambda person: person.y)
        for skater in cast:
            self.reflect(frame, skater)
        for skater in cast:
            paste(frame, skater.tile, skater.left, skater.top)
