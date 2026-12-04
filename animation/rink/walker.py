"""Texture-mapped rails for the child's rotating wooden skating support."""

from math import cos, sin
import numpy as np
from PIL import Image


class Walker:
    # x across the rink aid, z in the direction of travel, h above its skids.
    def __init__(self, source):
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32)
        # Sample long-grain wood down the front left spar of the chosen scene.
        v, u = np.mgrid[0:18, 0:96].astype(np.float32)
        s = (u + 0.5) / 96
        n = (v - 8.5) / 16
        xx = 97 - 23 * s + 5.3 * n
        yy = 99 + 76 * s + 1.5 * n
        self.grain = rgb[np.rint(yy).astype(int), np.rint(xx).astype(int)]
        # Snow on the edge of the near runner comes directly from the painted prop.
        v, u = np.mgrid[0:12, 0:96].astype(np.float32)
        s = (u + 0.5) / 96
        n = (v + 0.5) / 12
        xx = 75 + 62 * s
        yy = 176.9 + 9 * s + 3 * n
        self.snow = rgb[np.rint(yy).astype(int), np.rint(xx).astype(int)]
        self.parts = []
        for side in (-1, 1):
            # The top sockets are offset front-to-back by a few millimetres.
            top = (side * 34, side * 5, 80)
            for end in (-1, 1):
                self.parts.append((top, (side * 51, end * 32, 5), 5.0, "post"))
            self.parts.append(((side * 51, -40, 3), (side * 51, 42, 3), 6.4, "skid"))
        self.parts.extend(
            [
                ((-51, -25, 18), (51, -25, 18), 4.2, "brace"),
                ((-35, -5, 80), (35, 5, 80), 5.8, "grip"),
            ]
        )

    def paint(self, size, angle, grips, body):
        co, si = cos(angle), sin(angle)
        grips = np.asarray(grips)
        hcenter = np.mean(grips, axis=0)
        level = 0.18
        reach = grips[1] - grips[0]
        # Track each rounded gripping flipper. Perspective lets the two
        # posts pass one another under the bar at a side-on view.
        sign = np.tanh(3.4 * co + 0.48 * si)
        top0 = hcenter - reach * 0.51 * sign + [0, 3.3]
        top1 = hcenter + reach * 0.51 * sign + [0, 3.3]
        height = max(
            68,
            (self.pivot_y if hasattr(self, "pivot_y") else hcenter[1] + 89)
            - hcenter[1]
            - 7,
        )

        def point(v):
            x, z, h = v
            if h == 80:
                return top0 if x < 0 else top1
            return np.array(
                (
                    x * co + z * si + hcenter[0],
                    hcenter[1]
                    + 3.3
                    + height * (80 - h) / 80
                    + level * (-x * si + z * co),
                ),
                np.float32,
            )

        def depth(v):
            x, z, _ = v
            return -x * si + z * co

        back = Image.new("RGBA", size)
        front = Image.new("RGBA", size)
        for p, q, r, kind in sorted(
            self.parts, key=lambda item: depth(item[0]) + depth(item[1])
        ):
            x1, x2 = point(p), point(q)
            if kind == "grip":
                x1 = grips[0] + [-3.0, 3.3]
                x2 = grips[1] + [3.0, 3.3]
            self.beam(back, front, x1, x2, r, kind, depth(p), depth(q), co)
        base = body.convert("RGBA")
        out = back.copy()
        out.alpha_composite(base)
        out.alpha_composite(front)
        # The rounded ends of the wings rest on top of the grip. Their
        # feathered silhouette comes from the original cutout.
        for x, y in grips:
            l, t = int(x) - 14, int(y) - 11
            r, b = l + 29, t + 18
            local = base.crop((l, t, r, b))
            vals = np.asarray(local, dtype=float)
            yy, xx = np.mgrid[t:b, l:r]
            mask = np.clip(
                1.4 - ((xx - x) / 13.5) ** 2 - ((yy - y + 4.0) / 7.6) ** 2, 0, 1
            )
            dark = np.clip((155 - vals[..., 0]) / 25, 0, 1) * np.clip(
                (vals[..., 2] - vals[..., 1] + 17) / 14, 0, 1
            )
            alpha = np.uint8(vals[..., 3] * mask * dark)
            local.putalpha(Image.fromarray(alpha))
            out.alpha_composite(local, dest=(l, t))
        return out.convert("RGBa"), back.getchannel("A")

    def beam(self, sheet, front, p, q, r, kind, dep0, dep1, co):
        depth = 0.5 * (dep0 + dep1)
        delta = q - p
        length = max(float(np.hypot(*delta)), 0.0001)
        axis = delta / length
        # Keep the highlight on the upper/lit side, even near a head-on view.
        perp = np.array((-axis[1], axis[0]))
        if (abs(perp[1]) > 0.55 and perp[1] < 0) or (
            abs(perp[1]) <= 0.55 and perp[0] < 0
        ):
            perp = -perp
        edge = r + 2
        w, h = sheet.size
        l = max(0, int(np.floor(min(p[0], q[0]) - edge)))
        t = max(0, int(np.floor(min(p[1], q[1]) - edge)))
        right = min(w, int(np.ceil(max(p[0], q[0]) + edge)))
        bottom = min(h, int(np.ceil(max(p[1], q[1]) + edge)))
        if l >= right or t >= bottom:
            return
        yy, xx = np.mgrid[t:bottom, l:right].astype(np.float32)
        dx = xx - p[0]
        dy = yy - p[1]
        s = np.clip((axis[0] * dx + axis[1] * dy) / length, 0, 1)
        rx = dx - s * delta[0]
        ry = dy - s * delta[1]
        n = np.clip((rx * perp[0] + ry * perp[1]) / r, -1, 1)
        line = np.hypot(rx, ry)
        cap = np.clip(r + 0.50 - line, 0, 1)
        row = np.clip(np.rint(8.5 + 7.4 * n), 0, 17).astype(int)
        u = s * 88 + 3 + 4 * np.sin(s * 2.5)
        col = np.clip(np.rint(u), 0, 95).astype(int)
        wood = self.grain[row, col]
        # Roundness contributes across the fibres, keeping a distinct narrow
        # line of reflected light along the lower varnished edge.
        bright = 0.80 + 0.25 * np.sqrt(1 - n * n) - 0.135 * n
        bright *= np.clip(1 + depth * 0.0013, 0.88, 1.10)
        color = wood * bright[..., None]
        if kind != "post":
            heavy = {"grip": 0.59, "skid": 0.73, "brace": 0.44}[kind]
            # Snow lies on the top surface, with small flecks broken along
            # an uneven edge. The snow texture already contains reflected blue.
            uneven = 0.065 * np.sin(39 * s + 0.7 * depth) + 0.055 * np.sin(75 * s + 1.3)
            mix = np.clip((-n - (1 - heavy * 1.8 + uneven)) * 4 + 0.4, 0, 1)
            snow = self.snow[np.clip(((-n) * 10).astype(int), 0, 11), col]
            snow = np.clip(snow * 0.28 + np.array([251, 225, 232]) * 0.72, 0, 255)
            color += (snow - color) * mix[..., None]
        packed = np.empty((*s.shape, 4), np.uint8)
        packed[:, :, :3] = np.clip(color + 0.5, 0, 255)
        packed[:, :, 3] = (255 * cap + 0.5).astype(np.uint8)
        sheet.alpha_composite(Image.fromarray(packed), dest=(l, t))
        # As a wooden piece crosses the body, only its actually visible part
        # moves to the foreground. Whole beams never change layer in a frame.
        relative = dep0 + (dep1 - dep0) * s + 34 * co - 4
        amount = np.clip((relative + 4) / 8, 0, 1)
        if kind == "grip":
            amount = np.maximum(amount, np.clip((co + 0.06) * 2.5, 0, 1))
        packed[:, :, 3] = np.uint8(255 * cap * amount + 0.5)
        front.alpha_composite(Image.fromarray(packed), dest=(l, t))
