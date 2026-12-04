"""Four continuously skated ice paths, drawn on the 1158 × 1358 park painting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, ceil, cos, floor, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import Delaunay


PERIOD = 60.0
TAU = 2 * pi
RATE = 120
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


def closed_curve(keys, time):
    keys = np.asarray(keys, dtype=float)
    return CubicSpline(keys[:, 0], keys[:, 1:], bc_type="periodic", axis=0)(time)


def continuous_heading(xy):
    velocity = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) * (RATE / 2)
    # The depth axis projects to a shallower angle than a turn in real space.
    return np.unwrap(np.arctan2(velocity[:, 0], velocity[:, 1] * 2.55)), velocity


def pose_angle(heading, template):
    return template + TAU * round((heading - template) / TAU)


class Tracks:
    """Sampled at 120 Hz, including continuous velocities at the loop seam."""

    def __init__(self):
        t = np.arange(N) / RATE
        center = closed_curve(
            [
                (0, 409.5, 721.5),
                (5, 552, 710),
                (10, 682, 683),
                (15, 752, 674),
                (20, 771, 692),
                (24, 731, 718),
                (28, 631, 744),
                (32, 514, 753),
                (37, 391, 738),
                (41, 305, 712),
                (45, 262, 685),
                (49, 264, 668),
                (53, 297, 682),
                (56, 327, 703),
                (60, 409.5, 721.5),
            ],
            t,
        )
        first = pulse(t, 6.0, 10.6, 24.1, 29.0)
        second = pulse(t, 34.0, 38.0, 51.5, 55.5)
        free = first + second
        orbit = TAU * ramp(t, 35.0, 53.0)
        plane_scale = 1 + 0.00135 * (center[:, 1] - 721.5)
        positions = []
        for i, (hx, hy) in enumerate(GRIP):
            sign = (-1, 1)[i]
            x = center[:, 0] - hx * plane_scale * np.cos(orbit)
            y = center[:, 1] + sign * (1.5 + 43 * np.sin(orbit)) * plane_scale
            x += sign * (51 * first + 16 * second) * plane_scale
            y += sign * first * (31 + 7 * np.sin((t - 8) * 0.31))
            positions.append(np.column_stack((x, y)))

        # A broad travelling figure eight. Near the right-hand cusp the soloist
        # checks her arms and completes a turn on a single, slowly moving blade.
        red_keys = [
            (0, 1001.5, 704.7),
            (4, 1052, 656),
            (8, 989, 615),
            (12, 850, 605),
            (16, 735, 612),
            (20, 677, 638),
            (23, 711, 676),
            (26, 819, 710),
            (29, 913, 740),
            (30.5, 935, 741),
            (32, 947, 737),
            (33.6, 955, 733),
            (35, 974, 718),
            (38, 1034, 675),
            (41, 1037, 642),
            (45, 954, 609),
            (48, 838, 605),
            (51, 733, 624),
            (54, 704, 663),
            (57, 823, 707),
            (60, 1001.5, 704.7),
        ]
        positions.append(closed_curve(red_keys, (-t) % PERIOD))

        # Arc length advances monotonically. Equal progress values create an
        # actual rest by the rail, with zero approach/departure velocity.
        child_keys = [
            (0, 749, 862.4),
            (6, 833, 841),
            (12, 868, 815),
            (18, 826, 794),
            (25, 693, 787),
            (32, 559, 793),
            (39, 477, 809),
            (43, 467, 828),
            (48, 520, 848),
            (55, 648, 865),
            (60, 749, 862.4),
        ]
        secs = np.array([0, 7.5, 14.8, 18.8, 25, 32.5, 43, 47.2, 52.2, 60])
        phase = np.array([0, 7.6, 13.3, 13.3, 22, 30.8, 40.5, 40.5, 47.6, 60])
        distance = PchipInterpolator(
            np.r_[secs[:-1] - 60, secs, secs[1:] + 60],
            np.r_[phase[:-1] - 60, phase, phase[1:] + 60],
        )
        child_t = distance(t)
        child_xy = closed_curve(child_keys, child_t)
        child_xy[:, 1] += 25 * pulse(t, 21, 26, 36, 40)
        positions.append(child_xy)
        self.sampled = []
        for i, xy in enumerate(positions):
            yaw, velocity = continuous_heading(xy)
            speed = np.hypot(velocity[:, 0], velocity[:, 1])
            if i < 2:
                acted = np.full_like(t, SOURCE_YAW[i])
                for a, b, c, d in [(6.0, 10.6, 24.1, 29.0), (34.0, 38.0, 51.5, 55.5)]:
                    active = (t >= a) & (t <= d)
                    window = t[active]
                    travel = yaw[active].copy()
                    # Partners already facing one another sometimes skate back-
                    # wards for the first phrase before opening their shoulders.
                    if i == 1 and a == 6.0:
                        travel += pi
                    start = pose_angle(travel[0], SOURCE_YAW[i])
                    end = pose_angle(travel[-1], SOURCE_YAW[i])
                    acted[active] = (
                        (1 - ramp(window, a, b)) * start
                        + pulse(window, a, b, c, d) * travel
                        + ramp(window, c, d) * end
                    )
                yaw = np.unwrap(acted)
            elif i == 2:
                yaw += TAU * ramp(t, 25.2, 30.4)
            else:
                # Consult the path tangent, including during a resting hold.
                before = closed_curve(child_keys, (child_t - 0.008) % 60)
                after = closed_curve(child_keys, (child_t + 0.008) % 60)
                tangent = after - before
                yaw = np.unwrap(np.arctan2(tangent[:, 0], 2.55 * tangent[:, 1]))
            if i >= 2:
                # Both turn their attention toward the original photographer's
                # side of the rink as they glide through the reference pose.
                look = 1 - ramp(np.minimum(t, PERIOD - t), 0.25, 2.6)
                towards = np.arctan2(
                    np.sin(SOURCE_YAW[i] - yaw), np.cos(SOURCE_YAW[i] - yaw)
                )
                yaw += towards * look
            turn_rate = (
                (np.roll(np.unwrap(yaw), -1) - np.roll(np.unwrap(yaw), 1)) * RATE / 2
            )
            turn_rate[0] = turn_rate[1]
            turn_rate[-1] = turn_rate[-2]
            # Stroke timing follows actual distance covered. The final stride
            # ends at an integral phase so the moving feet also loop cleanly.
            arc = np.r_[0, np.cumsum((speed + np.roll(speed, 1))[1:] / (2 * RATE))]
            total = arc[-1] + (speed[-1] + speed[0]) / (2 * RATE)
            pitch = (69.0, 58.0, 78.0, 43.0)[i]
            phase = TAU * (
                arc / total * max(1, round(total / pitch)) + (0.14, 0.60, 0.35, 0.81)[i]
            )
            push = np.minimum(1, speed / (34, 31, 47, 17)[i])
            curve = np.clip(turn_rate, -1.3, 1.3)
            lean = np.rad2deg(np.arctan(-0.075 * curve)) * np.minimum(1, speed / 30)
            lean += np.sin(phase) * push * (1.9, 1.55, 2.3, 0.72)[i]
            if i == 2:
                lean += 4.8 * pulse(t, 24, 25.4, 29.5, 31)
            if i == 3:
                lean *= 0.35
            depth = (
                1
                + (xy[:, 1] - (721.5, 722.3, 704.7, 862.4)[i])
                * (0.00130, 0.00134, 0.00152, 0.00115)[i]
            )
            gesture = np.zeros_like(t)
            if i == 3:
                gesture = pulse(t, 15.0, 16.25, 17.0, 18.65) - 0.80 * pulse(
                    t, 43.3, 44.6, 45.45, 47.05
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
                    1 - free if i < 2 else np.zeros_like(t),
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


@dataclass
class PaintedPose:
    image: Image.Image
    features: dict
    boundary: np.ndarray
    rigid: np.ndarray | None
    body: Image.Image
    wood: Image.Image | None


def painted_pose(image, features, frame):
    """Measure homologous points in the actual paint, including the skate boots."""
    width, height = image.size
    al = np.asarray(image.getchannel(3))
    l, top, r, bottom = image.getchannel(3).getbbox()
    h = bottom - top
    axis = np.arange(height)
    solid = np.flatnonzero(al.sum(axis=1) > 30)
    lim = []
    for y in solid:
        weights = np.cumsum(al[y], dtype=float)
        lim.append(
            np.interp(
                [0.007 * weights[-1], 0.993 * weights[-1]], weights, np.arange(width)
            )
        )
    limits = np.array(lim)
    left, right = [np.interp(axis, solid, c) for c in limits.T]
    following = {}
    for name, coords in features.items():
        following[name] = np.asarray(coords, dtype=float)
    head = following["head"]
    pom = following["pom"]
    bill = following.get("beak")
    if bill is None:
        bill = np.array((head[0], head[1] + h * 0.053))
    # Padded side points and stable cross-sections register the envelope;
    # inner geometry is determined by the real anatomical and prop landmarks.
    yvalues = np.array(
        [
            top + 2,
            pom[1],
            (pom[1] + head[1]) * 0.5,
            head[1],
            bill[1],
            top + 0.58 * h,
            top + 0.73 * h,
            top + 0.86 * h,
            bottom - 2,
        ]
    )
    bounds = []
    for y in yvalues:
        a = np.interp(y, axis, left)
        b = np.interp(y, axis, right)
        bounds.extend(((a, y), (b, y)))
    rgba = np.asarray(image)
    xx, yy = np.meshgrid(np.arange(width), np.arange(height))
    rr, gg, bb = [rgba[:, :, i].astype(float) for i in range(3)]
    shoe = (
        (al > 145)
        & (yy > top + h * 0.72)
        & (rr > 82)
        & (gg > 72)
        & (bb > 78)
        & (np.abs(rr - bb) < 66)
    )
    if frame is not None:
        shoe &= np.asarray(frame) < 75
    shoe = ndimage.binary_opening(shoe)
    cc, count = ndimage.label(shoe)
    candidates = []
    for k in range(1, count + 1):
        ys, xs = np.nonzero(cc == k)
        if len(xs) >= 12:
            candidates.append((len(xs), np.array((xs.mean(), ys.mean()))))
    feet = []
    for _, q in sorted(candidates, key=lambda item: -item[0]):
        if all(np.linalg.norm(q - pt) > h * 0.105 for pt in feet):
            feet.append(q)
        if len(feet) == 2:
            break
    if len(feet) == 2:
        following["boot_left"], following["boot_right"] = sorted(
            feet, key=lambda v: v[0]
        )
    rigid = None
    body = image
    wood = None
    if frame is not None:
        rigid = (
            np.asarray(frame.filter(ImageFilter.MaxFilter(15)), dtype=np.float32) / 255
        )

        def masked(coverage):
            rgba = np.asarray(image, dtype=np.uint16)
            pixels = np.uint8(
                (rgba * np.asarray(coverage, dtype=np.uint16)[..., None] + 127) // 255
            )
            return Image.frombytes("RGBa", image.size, pixels.tobytes())

        # Remove the anti-aliased edge from the character layer as well. A
        # one-pixel wooden outline would otherwise follow a moving skate.
        body = masked(ImageOps.invert(frame.filter(ImageFilter.MaxFilter(5))))
        wood = masked(frame)
    return PaintedPose(image, following, np.asarray(bounds), rigid, body, wood)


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


def face_slant(features):
    if "eye_left" in features:
        dx, dy = features["eye_right"] - features["eye_left"]
        return np.clip(atan2(dy, dx), -0.40, 0.40)
    dx, dy = features["head_axis"] - features["pom"]
    return np.clip(-0.45 * atan2(dx, dy), -0.33, 0.33)


def rigid_face(dest, center, actual, angle):
    c, s = cos(angle), sin(angle)
    return (dest - center) @ np.array(((c, s), (-s, c))) + actual


def wood_affine(first, second, t, use_first):
    # The skating aid is a real rigid object. Move the selected drawing in one
    # affine plane, anchored at both grips and both skid ends. A piecewise
    # character deformation would kink the bars or draw a second runner.
    tags = ("grip_left", "grip_right", "runner_right", "runner_left")
    a = np.stack([first.features[k] for k in tags])
    b = np.stack([second.features[k] for k in tags])
    source = a if use_first else b
    dest = (1 - t) * a + t * b
    weights = np.array((1.4, 1.4, 1.0, 1.0))
    cs = np.average(source, weights=weights, axis=0)
    cd = np.average(dest, weights=weights, axis=0)
    damping = 7 * np.eye(2)
    design = np.vstack(((dest - cd) * weights[:, None], damping))
    goal = np.vstack(((source - cs) * weights[:, None], damping))
    linear = np.linalg.lstsq(design, goal, rcond=None)[0]
    u, k, v = np.linalg.svd(linear)
    linear = (u * np.clip(k, 0.67, 1.48)) @ v
    offset = cs - cd @ linear
    return linear, offset


def crisp_mix(a, b, weight):
    # Colour can blend on a matching surface. A scarf edge, a pupil or a wooden
    # rail must remain one opaque line even between two separately drawn poses.
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    diff = np.max(np.abs(aa - bb), axis=2)
    agree = np.clip((66 - diff) / 48, 0, 1)
    chosen = 0.0 if weight < 0.5 else 1.0
    blend = (chosen * (1 - agree) + weight * agree)[..., None]
    colors = np.uint8(np.clip(aa + (bb - aa) * blend, 0, 255))
    return Image.frombytes("RGBa", a.size, colors.tobytes())


class PoseBank:
    def __init__(self, manifest, who):
        self.who = who
        self.records = manifest[CAST[who]]
        records = self.records
        self.hold_hand = np.subtract(
            records["source"]["hand"], records["source"]["pivot"]
        )
        self.poses = {}
        art = {}
        landmarks = {}
        walker = {}
        for name, record in records.items():
            if not isinstance(record, dict) or "file" not in record:
                continue
            im = Image.open(ASSETS / record["file"]).convert("RGBA")
            frame = (
                Image.open(ASSETS / record["frame_mask"]).convert("L")
                if "frame_mask" in record
                else None
            )
            ax, ay = record["pivot"]
            flip_base = record.get("look") == "left"
            for direction in (-1, 1):
                flip = (direction < 0) != flip_base
                if name in ("front", "back"):
                    flip = False
                art[name, direction] = (
                    ImageOps.mirror(im) if flip else im,
                    im.width - ax if flip else ax,
                    ay,
                )

                def point(v):
                    x, y = v
                    return (im.width - x if flip else x, y)

                marker = landmarks[name, direction] = {}
                for feature in ("pom", "head", "head_axis", "beak"):
                    pt = record.get(feature)
                    if pt is not None:
                        marker[feature] = point(pt)
                eyes = sorted(
                    (point(pt) for pt in record.get("eyes", [])), key=lambda v: v[0]
                )
                if len(eyes) == 2:
                    marker["eye_left"], marker["eye_right"] = eyes
                for tag, pt in record.get("hands", {}).items():
                    side = {"left": "right", "right": "left"}[tag] if flip else tag
                    marker["flipper_" + side] = point(pt)
                if frame is not None:
                    walker[name, direction] = ImageOps.mirror(frame) if flip else frame
                    grips = sorted(
                        (point(pt) for pt in record["frame_grips"]), key=lambda v: v[0]
                    )
                    feet = sorted(
                        (point(pt) for pt in record["frame_feet"]), key=lambda v: v[0]
                    )
                    marker["grip_left"], marker["grip_right"] = grips[0], grips[-1]
                    marker["runner_left"], marker["runner_right"] = feet[0], feet[-1]
                    if len(feet) > 2:
                        marker["runner_middle"] = feet[1]
        self.pivot = np.array(
            (
                ceil(max(ax for im, ax, ay in art.values())) + 4,
                ceil(max(ay for im, ax, ay in art.values())) + 4,
            )
        )
        self.size = (
            int(
                self.pivot[0]
                + ceil(max(im.width - ax for im, ax, ay in art.values()))
                + 4
            ),
            int(
                self.pivot[1]
                + ceil(max(im.height - ay for im, ax, ay in art.values()))
                + 4
            ),
        )
        positive = [
            (0, "front"),
            (22.5, "front_eighth"),
            (37, "quarter"),
            (58, "source"),
            (67.5, "near_profile"),
            (79, "push"),
            (90, "right"),
            (112.5, "back_profile"),
            (138, "rear_quarter"),
            (157.5, "back_eighth"),
            (180, "back"),
        ]
        lookup = [(-a, n) for a, n in positive[:0:-1]] + positive
        nodes = []
        for degree, name in lookup:
            direction = 1 if degree >= 0 else -1
            key = (name, 1 if name in ("front", "back") else direction)
            if key not in art:
                continue
            if key not in self.poses:
                im, ax, ay = art[key]
                plane = Image.new("RGBA", self.size)
                dx, dy = round(self.pivot[0] - ax), round(self.pivot[1] - ay)
                plane.paste(im, (dx, dy))
                field = None
                if key in walker:
                    field = Image.new("L", self.size)
                    field.paste(walker[key], (dx, dy))
                anchors = {
                    tag: (x + dx, y + dy) for tag, (x, y) in landmarks[key].items()
                }
                self.poses[key] = painted_pose(plane.convert("RGBa"), anchors, field)
            nodes.append((degree, key))
        self.nodes = nodes
        self.degrees = np.array([a for a, k in nodes])
        self.xy_mesh = mesh_points(self.size, 5)
        self.pairs = {}
        self.grids = {}
        self.last_angle = None
        self.last_paint = None

    def cage(self, left, right):
        key = left, right
        if key in self.pairs:
            return self.pairs[key]
        first = self.poses[left]
        second = self.poses[right]
        w, h = self.size
        sa = []
        sb = []

        def add(a, b):
            a = np.array(a, dtype=float)
            b = np.array(b, dtype=float)
            middle = (a + b) * 0.5
            if any(
                np.linalg.norm((k + j) * 0.5 - middle) < 3.2 for k, j in zip(sa, sb)
            ):
                return
            sa.append(a)
            sb.append(b)

        for pt in ((-6, -6), (w + 6, -6), (w + 6, h + 6), (-6, h + 6)):
            add(pt, pt)
        for tag in (
            "pom",
            "beak",
            "eye_left",
            "eye_right",
            "head",
            "grip_left",
            "grip_right",
            "runner_left",
            "runner_right",
            "runner_middle",
            "flipper_left",
            "flipper_right",
            "boot_left",
            "boot_right",
            "head_axis",
        ):
            if tag in first.features and tag in second.features:
                add(first.features[tag], second.features[tag])
        for a, b in zip(first.boundary, second.boundary):
            add(a, b)
        self.pairs[key] = (np.array(sa), np.array(sb))
        return self.pairs[key]

    def geometry(self, left, right, t):
        xx, yy = self.xy_mesh
        a, b = self.cage(left, right)
        middle = a * (1 - t) + b * t
        tri = Delaunay(middle)
        dest = np.column_stack((xx.ravel(), yy.ravel()))
        which = tri.find_simplex(dest)
        mat = tri.transform[which]
        uv = np.einsum("nij,nj->ni", mat[:, :2], dest - mat[:, 2])
        bary = np.column_stack((uv, 1 - uv.sum(axis=1)))
        vertices = tri.simplices[which]
        qa = np.einsum("ni,nij->nj", bary, a[vertices])
        qb = np.einsum("ni,nij->nj", bary, b[vertices])
        pa = self.poses[left]
        pb = self.poses[right]
        fa = pa.features
        fb = pb.features
        head = fa["head"] * (1 - t) + fb["head"] * t
        angle_a = face_slant(fa)
        angle_b = face_slant(fb)
        middle_angle = angle_a * (1 - t) + angle_b * t
        height = self.pivot[1] - 4
        delta = dest - head
        distance = np.hypot(
            delta[:, 0] / (height * 0.22), delta[:, 1] / (height * 0.16)
        )
        face = 1 - ease((distance - 0.52) / 0.70)
        rigid_a = rigid_face(dest, head, fa["head"], angle_a - middle_angle)
        rigid_b = rigid_face(dest, head, fb["head"], angle_b - middle_angle)
        qa += (rigid_a - qa) * face[:, None]
        qb += (rigid_b - qb) * face[:, None]
        shape = (*xx.shape, 2)
        result = [
            qa.reshape(shape).astype("float32"),
            qb.reshape(shape).astype("float32"),
        ]
        return result

    def grid_key(self, left, right, tick):
        lookup = left, right, tick
        if lookup not in self.grids:
            self.grids[lookup] = self.geometry(left, right, tick / 10)
        return self.grids[lookup]

    def supported_turn(self, first, second, t):
        # The child and his wooden aid stay in one photographic layer. The
        # hands consequently obscure the same rails from every camera angle.
        # The cage is rigid along the whole frame, articulated above the wrists.
        use_first = t < 0.5
        pose = first if use_first else second
        linear, offset = wood_affine(first, second, t, use_first)
        xx, yy = self.xy_mesh
        dest = np.column_stack((xx.ravel(), yy.ravel()))
        base = dest @ linear + offset
        h1, h2 = first.features["head"], second.features["head"]
        head = h1 * (1 - t) + h2 * t
        angle1 = face_slant(first.features)
        angle2 = face_slant(second.features)
        current = angle1 * (1 - t) + angle2 * t
        upper = rigid_face(
            dest, head, pose.features["head"], face_slant(pose.features) - current
        )
        topgrip = min(
            first.features["grip_left"][1] * (1 - t)
            + second.features["grip_left"][1] * t,
            first.features["grip_right"][1] * (1 - t)
            + second.features["grip_right"][1] * t,
        )
        transition = ease((dest[:, 1] - head[1] - 2) / max(7.0, topgrip - head[1] - 6))
        q = upper * (1 - transition[:, None]) + base * transition[:, None]
        mesh = pillow_mesh(xx, yy, q[:, 0].reshape(xx.shape), q[:, 1].reshape(yy.shape))
        return pose.image.transform(
            self.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC
        )

    def image(self, yaw):
        # Interpolate the inverse deformation fields, not already-displaced
        # rasters. Even at slow speed this produces one sharply defined bill.
        angle = (np.rad2deg(yaw) + 180) % 360 - 180
        if self.last_angle is not None and abs(angle - self.last_angle) < 0.00016:
            return self.last_paint
        n = max(
            0,
            min(
                len(self.nodes) - 2,
                int(np.searchsorted(self.degrees, angle, side="right")) - 1,
            ),
        )
        a, k1 = self.nodes[n]
        b, k2 = self.nodes[n + 1]
        t = float(np.clip((angle - a) / (b - a), 0, 1))
        if t < 0.0002:
            return self.poses[k1].image
        if t > 0.9998:
            return self.poses[k2].image
        if self.who == 3:
            result = self.supported_turn(self.poses[k1], self.poses[k2], t)
            self.last_angle = angle
            self.last_paint = result
            return result
        phase = t * 10
        tick = min(int(phase), 9)
        fraction = phase - tick
        g0 = self.grid_key(k1, k2, tick)
        g1 = self.grid_key(k1, k2, tick + 1)
        xx, yy = self.xy_mesh

        def painted(key, index):
            q = g0[index] + (g1[index] - g0[index]) * fraction
            mesh = pillow_mesh(xx, yy, q[..., 0], q[..., 1])
            art = self.poses[key].body
            return art.transform(
                self.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC
            )

        if t <= 0.43:
            result = painted(k1, 0)
        elif t >= 0.57:
            result = painted(k2, 1)
        else:
            one = painted(k1, 0)
            two = painted(k2, 1)
            weight = float(ease((t - 0.43) / 0.14))
            result = crisp_mix(one, two, weight)
            # Both paintings are registered through the eyes. At the turn's
            # midpoint retain one set of pupils and one outline of the bill.
            head = (
                self.poses[k1].features["head"] * (1 - t)
                + self.poses[k2].features["head"] * t
            )
            w, h = result.size
            yyf, xxf = np.ogrid[:h, :w]
            radius = np.hypot(
                (xxf - head[0]) / (h * 0.18), (yyf - head[1]) / (h * 0.135)
            )
            face = Image.fromarray(np.uint8(255 * (1 - ease((radius - 0.59) / 0.40))))
            result.paste(one if weight < 0.5 else two, (0, 0), face)
        self.last_angle = angle
        self.last_paint = result
        return result

    def rigid_weight(self, yaw, x, y):
        if self.who != 3:
            return 0.0
        angle = (np.rad2deg(yaw) + 180) % 360 - 180
        n = max(
            0, min(len(self.nodes) - 2, int(np.searchsorted(self.degrees, angle)) - 1)
        )
        a, ka = self.nodes[n]
        b, kb = self.nodes[n + 1]
        weight = (angle - a) / (b - a)
        result = np.zeros_like(x)
        for k, frac in ((ka, 1 - weight), (kb, weight)):
            if self.poses[k].rigid is not None and frac > 1e-5:
                result += frac * ndimage.map_coordinates(
                    self.poses[k].rigid,
                    (y, x),
                    order=1,
                    mode="constant",
                    cval=0,
                    prefilter=False,
                )
        return np.clip(result * 1.35, 0, 1)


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
    if who < 2 and hold > 0.00001:
        # Anchor both painted flipper tips to one point during the duet. Bank
        # and breathing may differ while the tips remain in physical contact.
        hx, hy = bank.hold_hand
        dx = scale * (hx * c - hy * s)
        dy = scale * (hx * s + hy * c)
        grip_x = x + GRIP[who][0] * scale
        hand_dy = GRIP[who][1] + (1.5 if who == 0 else -1.5)
        grip_y = y + hand_dy * scale
        x += hold * (grip_x - x - dx)
        y += hold * (grip_y - y - dy)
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
        # A nod from the shoulders while the feet rest is visible above the bar.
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
        # The same particles enter and leave on either side of the minute.
        rng = np.random.default_rng(372)
        result = []
        for who, table in enumerate(TRACKS.sampled):
            start = np.flatnonzero((table[:-1, 7] <= 0) & (table[1:, 7] > 0)) / RATE
            if who == 2:
                start = np.r_[start, 25.5, 25.82, 26.37, 28.02, 29.67]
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
        indices = np.rint(((t - ages) % PERIOD) * RATE).astype(int) % N
        trail = table[indices]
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
