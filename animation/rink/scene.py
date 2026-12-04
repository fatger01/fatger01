"""Compose the Christmas rink at its native 1158 × 1358 resolution."""

from PIL import Image

import backpark
import bakery
import bench
import hearth
import rink
from world import DURATION, SIZE, Weather, background


class Scene:
    def __init__(self):
        self.base = background()
        self.hill = backpark.Layer()
        self.rink = rink.Layer()
        self.cafe = hearth.Layer()
        self.bench = bench.Layer()
        self.bakery = bakery.Layer()
        for layer in (self.hill, self.rink, self.cafe, self.bench, self.bakery):
            prepare = getattr(layer, "prepare", None)
            if prepare is not None:
                prepared = prepare(self.base)
                if isinstance(prepared, Image.Image):
                    self.base = prepared
        if self.base.size != SIZE or self.base.mode != "RGB":
            raise ValueError("Scene background must be RGB at the reference resolution")
        self.weather = Weather(self.base)

    def render(self, seconds):
        time = seconds % DURATION
        frame = self.base.copy()
        self.weather.behind(frame, time)
        self.hill.draw(frame, time)
        self.cafe.draw_rear(frame, time)
        self.weather.snow.draw(frame, time, 1)
        self.bench.capture_bank(frame)
        self.rink.draw(frame, time)
        self.bench.draw(frame, time)
        self.cafe.draw_waiter(frame, time)
        self.bakery.draw(frame, time)
        self.weather.snow.draw(frame, time, 2)
        return frame
