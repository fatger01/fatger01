"""The cocoa carrier. His painted head tilts at the neck while the tray stays level."""

from math import ceil, cos, floor, hypot, pi, radians, sin, tanh

from PIL import Image


def cue(t, start, peak, release, end):
    def ease(value):
        value = min(1.0, max(0.0, value))
        return value * value * (3.0 - 2.0 * value)

    return ease((t - start) / (peak - start)) * ease((end - t) / (end - release))


def stamp(frame, art, hinge, target, scale, angle=0.0):
    """Sample the original pixels once, with uniform scale about the joint."""
    rad = radians(angle)
    c, s = scale * cos(rad), scale * sin(rad)
    dx = target[0] - c * hinge[0] + s * hinge[1]
    dy = target[1] - s * hinge[0] - c * hinge[1]
    w, h = art.size
    corners = ((0, 0), (w, 0), (0, h), (w, h))
    xs = [dx + c * x - s * y for x, y in corners]
    ys = [dy + s * x + c * y for x, y in corners]
    left, top = floor(min(xs)) - 1, floor(min(ys)) - 1
    width, height = ceil(max(xs)) + 1 - left, ceil(max(ys)) + 1 - top
    a, b = c / scale**2, s / scale**2
    px, py = left - dx, top - dy
    params = (a, b, a * px + b * py, -b, a, -b * px + a * py)
    sample = art.transform(
        (width, height), Image.Transform.AFFINE, params, Image.Resampling.BICUBIC
    )
    if frame.mode == "RGBA":
        frame.alpha_composite(sample, (left, top))
    else:
        frame.paste(sample, (left, top), sample)


class TrayCarrier:
    def __init__(self, atlas, shadow):
        self.head = atlas.crop((0, 0, 98, 87))
        self.body = atlas.crop((0, 88, 178, 204))
        self.cup_rim = atlas.crop((105, 0, 141, 14))
        self.feet = (
            atlas.crop((106, 20, 134, 39)),
            atlas.crop((140, 20, 171, 39)),
        )
        self.shadow = shadow

    def draw(self, frame, t, position, velocity, step_phase):
        x, y = position
        vx, vy = velocity
        speed = hypot(vx, vy)
        toward = tanh(vx / 6.2)
        stride = min(1.0, speed / 4.4)
        stride = stride * stride * (3.0 - 2.0 * stride)
        step, swing = sin(step_phase), cos(step_phase)
        q = 2 * pi * t / 60
        scale = 0.959 + (y - 1035) * 0.00065

        def point(px, py):
            # The measured original contact point is midway between the two heels.
            return x + (px - 105) * scale, y + (py - 201) * scale

        offer = cue(t, 9.5, 12.4, 14.4, 16.3)
        look = cue(t, 39.0, 41.6, 43.7, 45.6)
        balance = 0.98 * step * stride
        bob = (0.48 - 1.22 * step * step) * stride + 0.35 * sin(5 * q)
        body_x = balance + 0.45 * toward - 0.45 * offer
        body_y = bob - 0.7 * offer

        stamp(frame, self.shadow, (58, 15), point(106, 200.5), scale * 0.82)

        direction_x = vx / max(1.5, speed)
        direction_y = vy / max(1.5, speed)
        for i, (leg, heel) in enumerate(zip(self.feet, ((96, 194.8), (114, 195.7)))):
            side = -1 if i == 0 else 1
            lifted = 0.5 * (1 + side * step)
            flight = lifted * lifted * stride
            dx = side * swing * (1.1 + 3.3 * direction_x) * stride
            dy = side * swing * direction_y * 2.7 * stride - 4.8 * flight
            roll = ((-3.2 if i == 0 else 1.0) + 8 * flight * direction_x) * -1
            stamp(
                frame,
                leg,
                (leg.width / 2, 10.0),
                point(heel[0] + dx, heel[1] + dy),
                scale,
                roll,
            )

        # Lean the head into an offer, then glance up at the crowd during the second
        # pause. Both eyes, the cheeks, beak, hat and pom are one piece of source art.
        # The untouched hat fibres and mouth keep their proportions at every bearing.
        tilt = (
            1.5 * toward
            + 1.1 * sin(3 * q - 0.4)
            + 0.85 * swing * stride
            - 5.0 * offer
            + 4.5 * look
        )
        neck = point(
            108.8 + body_x + 0.65 * toward - 0.6 * offer,
            94.5 + body_y + 0.55 * offer - 0.38 * look + 0.18 * sin(5 * q + 0.6),
        )
        # The collar rises just behind the chin. The near mug rim passes in front of it.
        stamp(frame, self.body, (0, 0), point(4 + body_x, 79 + body_y), scale)
        stamp(frame, self.head, (108.8 - 63, 94.5 - 14), neck, scale, tilt)
        stamp(frame, self.cup_rim, (0, 0), point(57 + body_x, 91 + body_y), scale)
        return (
            point(36.5 + body_x, 92.0 + body_y),
            point(74.7 + body_x, 94.1 + body_y),
        )
