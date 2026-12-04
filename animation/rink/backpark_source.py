"""Reproject the original articulated actors into the expanded gingerbread park."""

import importlib.util
from math import ceil, cos, floor, pi, sin
from pathlib import Path
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from backpark import ASSETS, CHUNK, MAGIC, SIZE, packet_path
from timing import SCENE_FPS, SCENE_SECONDS


TAU = 2 * pi
LEGACY = None
HILL = (0.51135, 0.49274, 7.48, -0.95)
PLATFORM = (0.5255, 0.492, -20.2, 0.8)
STOP = 3.92
DWELL = 6.0


def rider_time(t):
    phase = TAU * t / SCENE_SECONDS
    return (7.5 + t + 0.53 * sin(phase) - 0.12 * sin(2 * phase)) % 30


def original_modules():
    """Load the existing renderer privately, including its older absolute imports."""
    global LEGACY
    if LEGACY is not None:
        return LEGACY
    studio = Path(__file__).resolve().parent
    locations = [studio.parent]
    if os.environ.get("PENGUIN_HILL_SOURCE"):
        locations.insert(0, Path(os.environ["PENGUIN_HILL_SOURCE"]))
    source = next((d for d in locations if (d / "base_art.py").is_file()), None)
    if source is None:
        raise FileNotFoundError(
            "Keep the rink folder beside the original animation sources."
        )
    names = ("base_art", "art", "effects", "motion", "cast", "carousel", "helpers")
    previous = {n: sys.modules.get(n) for n in names}
    modules = {}
    try:
        for name in names:
            private_name = "_penguin_profile_original_" + name
            spec = importlib.util.spec_from_file_location(
                private_name, source / (name + ".py")
            )
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[private_name] = loaded
            sys.modules[name] = loaded
            spec.loader.exec_module(loaded)
            modules[name] = loaded
    finally:
        for name, previous_module in previous.items():
            if previous_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_module
    LEGACY = modules
    return LEGACY


class Projection:
    """Original scene painter's alpha-composite interface in the new coordinates."""

    size = (1292, 1218)
    width, height = size

    def __init__(self, target, model):
        self.target = target
        self.sx, self.sy, self.dx, self.dy = model

    def alpha_composite(self, image, dest=(0, 0)):
        x, y = dest
        left = self.sx * x + self.dx
        top = self.sy * y + self.dy
        x0, y0 = floor(left), floor(top)
        x1, y1 = ceil(left + self.sx * image.width), ceil(top + self.sy * image.height)
        if x1 <= 0 or y1 <= 0 or x0 >= SIZE[0] or y0 >= SIZE[1]:
            return
        # Downsampling knitted yarn and one-pixel reins requires a real
        # low-pass filter. Pad the source so the partial outer pixel stays
        # registered when the actor advances by a fraction of a screen pixel.
        padding = 3
        padded = ImageOps.expand(image, border=padding, fill=(0, 0, 0, 0))
        uv = (
            padding + (x0 - left) / self.sx,
            padding + (y0 - top) / self.sy,
            padding + (x1 - left) / self.sx,
            padding + (y1 - top) / self.sy,
        )
        tile = padded.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS, box=uv)
        self.target.alpha_composite(tile, (x0, y0))


class ActorStage:
    def __init__(self):
        legacy = original_modules()
        self.cast = legacy["cast"]
        self.art = legacy["art"]
        self.carousel = legacy["carousel"]
        self.helpers = legacy["helpers"]
        self.physical = legacy["base_art"]
        self.motion = legacy["motion"]
        self.debris = legacy["effects"]
        branches = Image.open(ASSETS / "branch.png").convert("L")
        # The little snow-covered fir at the far left can hide a raised flipper.
        left = Image.open(ASSETS / "left-fir.png").convert("L")
        branches.paste(left, (0, 331), left)
        self.crown_box = branches.getbbox()
        self.crown = branches.crop(self.crown_box)
        self.post_box = (75, 181, 105, 249)
        column = Image.new("L", (30 * 3, 68 * 3))
        coords = [
            (5, 1),
            (26, 1),
            (25, 57),
            (28, 62),
            (27, 65),
            (2, 65),
            (2, 60),
            (5, 57),
        ]
        ImageDraw.Draw(column).polygon([(x * 3, y * 3) for x, y in coords], fill=255)
        self.column = column.resize((30, 68), Image.Resampling.LANCZOS)
        # Match the gentle blue-violet fill at this distance without reducing
        # silhouette opacity. Bright snow retains a warm white highlight.
        self.fill = [
            round(i * gain + lift)
            for gain, lift in ((0.973, 3.8), (0.962, 4.6), (0.959, 8.6))
            for i in range(256)
        ] + list(range(256))

    def machine(self, t):
        lap = floor((t - STOP) / 60)
        clock = (t - STOP) - lap * 60
        u = self.motion.travel_fraction((clock - DWELL) / (60 - DWELL), 0.067)
        # Five thirds of a revolution plus the rider's one third on foot during
        # the stop. Each passenger closes their own path after two turns.
        return (
            lap,
            clock,
            self.carousel.STATION + (lap + u) * (TAU + self.carousel.ROLL),
        )

    def draw_carousel(self, target, t):
        view = Projection(target, PLATFORM)
        lap, clock, angle = self.machine(t)
        order = []
        for p in range(3):
            mount = self.carousel.mount(angle + p * self.carousel.SEAT)
            order.append((mount.depth, 0, mount))
            depth, stage = self.carousel.seat_change(p + 1, lap, clock, angle, t + 7.5)
            order.append((depth, 2, (p + 1, stage)))
        order.append((-0.25, 1, None))
        for _, kind, item in sorted(order, key=lambda q: q[0]):
            if kind == 0:
                self.carousel.horse(view, item)
            elif kind == 1:
                # Only block the distant seats. The painted axle already exists
                # on the selected clean plate and must retain its own texture.
                target.paste((0, 0, 0, 0), self.post_box, self.column)
            else:
                self.carousel.rider(view, *item)
        phase = TAU * (t + 4.5) / 30
        x = 143 + 22 * sin(phase)
        y = 549 - 2 * cos(phase)
        stride = 0.80 * (t + 7.5)
        strength = 0.20 + 0.54 * abs(cos(phase))
        gesture = self.motion.between(clock, 0.35, 1.35) * (
            1 - self.motion.between(clock, 3.4, 4.5)
        )
        self.physical.shadow(view, x, y, 37, 8, 52)
        bird = self.art.gait((8, "right"), stride, strength)
        self.art.stamp(
            view,
            bird,
            x,
            y - 0.66 * strength * (1 - cos(2 * TAU * stride)),
            49,
            1.25 * sin(TAU * stride) + 4 * gesture,
        )

    def powder(self, target, old_time):
        sx, sy, ox, oy = HILL
        data = self.cast.POWDER.data
        age = (old_time - data[:, 0]) % 30
        picks = np.flatnonzero(age < data[:, 1])
        grains = Image.new("RGBA", SIZE)
        pen = ImageDraw.Draw(grains)
        mist_view = Projection(target, HILL)
        for i in picks:
            _, life, x, y, vx, vy, radius, opacity, mist, seed = data[i]
            t = age[i]
            progress = t / life
            lift = 42 if mist else 92
            px = x + vx * t * (1 - 0.20 * progress)
            py = y + vy * t + lift * t * t
            fade = min(1, t / 0.055) * (1 - progress) ** 1.35
            if mist:
                width = max(5, round(radius * (1.8 + 3 * progress)))
                height = max(4, round(radius * (0.73 + 1.32 * progress)))
                sprite = self.debris.puff_stamp(
                    width, height, round(opacity * fade / 2) * 2, int(seed)
                )
                mist_view.alpha_composite(
                    sprite, (round(px - width / 2), round(py - height / 2))
                )
            else:
                r = radius * (1 - 0.35 * progress)
                a = round(opacity * fade)
                if a > 13:
                    hx, hy = px * sx + ox, py * sy + oy
                    ex, ey = hx - vx * 0.018 * sx, hy - (vy + 2 * lift * t) * 0.018 * sy
                    if r > 1.65:
                        pen.line(
                            (ex, ey + 1, hx, hy + 1),
                            fill=(141, 139, 186, round(a * 0.32)),
                            width=1,
                        )
                    pen.line(
                        (ex, ey, hx, hy),
                        fill=(255, 244, 253, a),
                        width=max(1, round(2 * r * sx)),
                    )
        target.alpha_composite(grains)

    def tracks(self, target, positions, t):
        sx, sy, ox, oy = HILL
        im = Image.new("RGBA", SIZE)
        pen = ImageDraw.Draw(im)
        for actor, motion in positions:
            if not 0.9 < motion.clock < self.cast.HIDDEN_TURN + 0.65:
                continue
            path = []
            for age in np.linspace(0.83, 0.04, 10):
                # The original continuous path is used directly for the wake.
                raw = (t + actor.offset - age) % 30
                if 0.72 < raw < self.cast.HIDDEN_TURN:
                    xy, _arc, _clock = self.cast.position(actor, raw)
                    px, py = xy - np.array(motion.tangent) * 16
                    path.append((px * sx + ox, py * sy + oy))
            for k, (a, b) in enumerate(zip(path, path[1:])):
                alpha = round(9 + 20 * (k + 1) / len(path))
                pen.line((a, b), fill=(142, 145, 196, alpha), width=2)
                pen.line(
                    (a[0], a[1] + 1, b[0], b[1] + 1),
                    fill=(248, 237, 255, alpha),
                    width=1,
                )
        target.alpha_composite(im)

    def render(self, time):
        t = time % SCENE_SECONDS
        stage = Image.new("RGBA", SIZE)
        self.draw_carousel(stage, t)
        hill = Projection(stage, HILL)
        phase = TAU * t / SCENE_SECONDS
        # Two circuits close on the same route phase. The longer playback clock
        # eases their pace, with a small variation in speed across the two laps.
        hill_clock = rider_time(t)
        upper_clock = (7.5 + t + 1.18 * sin(phase)) % 30
        lower_clock = (7.5 + t - 0.91 * (1 - cos(phase))) % 30
        courier_clock = (7.5 + t + 0.52 * sin(phase)) % 30
        positions = sorted(
            ((a, self.cast.sample(a, hill_clock)) for a in self.physical.RIDERS),
            key=lambda q: q[1].y,
        )
        self.tracks(stage, positions, hill_clock)
        self.powder(stage, hill_clock)
        near = []
        for actor, motion in positions:
            if motion.clock < 12.83 or motion.clock >= 29.15:
                self.cast.draw_rider(hill, actor, motion)
            else:
                near.append((motion.y, 0, (actor, motion)))
        stage.paste((0, 0, 0, 0), self.crown_box, self.crown)
        near.extend(((764, 1, None), (921, 2, None)))
        for _, kind, item in sorted(near, key=lambda e: e[0]):
            if kind == 0:
                self.cast.draw_rider(hill, *item)
            elif kind == 1:
                self.helpers.upper(hill, upper_clock)
            else:
                self.helpers.lower(hill, lower_clock)
        self.helpers.courier(hill, courier_clock)
        return stage.point(self.fill)


def bake(directory, chunk, stage):
    """Write an optional random-access scratch cache. Each packet is one native frame."""
    import struct
    import zlib

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = packet_path(directory, chunk)
    temporary = final.with_suffix(f".rgba.part-{os.getpid()}")
    with temporary.open("wb") as writer:
        writer.write(MAGIC)
        writer.write(bytes((CHUNK + 1) * 8))
        offsets = []
        for local_frame in range(CHUNK):
            offsets.append(writer.tell())
            time = (chunk * CHUNK + local_frame) / SCENE_FPS
            frame = stage.render(time)
            writer.write(zlib.compress(frame.tobytes(), 1))
        offsets.append(writer.tell())
        writer.seek(len(MAGIC))
        writer.write(struct.pack("<" + str(len(offsets)) + "Q", *offsets))
    os.replace(temporary, final)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from backpark import cache_dir

    parser = ArgumentParser(
        description="Optionally cache the articulated upper-park layer."
    )
    parser.add_argument("--cache", type=Path, default=cache_dir())
    chunk_count = SCENE_SECONDS * SCENE_FPS // CHUNK
    parser.add_argument(
        "--chunks", type=int, nargs="+", default=list(range(chunk_count))
    )
    args = parser.parse_args()
    painter = ActorStage()
    for piece in args.chunks:
        if not 0 <= piece < chunk_count:
            parser.error(f"chunk must be from 0 to {chunk_count - 1}")
        bake(args.cache, piece, painter)
        print(f"Upper park: cached seconds {5 * piece}–{5 * (piece + 1)}", flush=True)
