"""Check the actual loop boundary, exported timing, dimensions and uniqueness."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from world import DURATION, SIZE


def check_seam():
    from scene import Scene

    film = Scene()
    times = (-2 / 60, -1 / 60, 0, 1 / 60, 2 / 60)
    frames = [np.asarray(film.render(t), dtype=np.int16) for t in times]
    assert np.array_equal(frames[2], np.asarray(film.render(DURATION)))
    regions = {
        "hill": (0, 35, 670, 505),
        "cocoa": (683, 222, 1158, 490),
        "ice": (205, 526, 1130, 896),
        "bench": (83, 710, 305, 1055),
        "bakery": (75, 967, 1120, 1324),
    }
    for label, (x, y, X, Y) in regions.items():
        changes = [
            np.abs(b[y:Y, x:X] - a[y:Y, x:X]).mean() for a, b in zip(frames, frames[1:])
        ]
        normal = np.median((changes[0], changes[2], changes[3]))
        if changes[1] > 3 * normal + 0.3:
            raise ValueError(f"Unexpected seam in {label}: {changes}")
        print(label, [round(float(d), 3) for d in changes])


def video_info(path):
    data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
    )
    streams = json.loads(data)["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    return max(videos, key=lambda s: int(s.get("nb_frames", "0")))


def verify_video(path, scan=False):
    stream = video_info(path)
    assert (stream["width"], stream["height"]) == SIZE
    assert int(stream["nb_frames"]) == DURATION * 60
    assert (
        stream["avg_frame_rate"] == "60/1"
        and abs(float(stream["duration"]) - DURATION) < 0.0001
    )
    if scan:
        # A decoded-pixel checksum, even on a small image, detects hold frames
        # introduced by an encoder, timing conversion or accidental duplication.
        result = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "3",
                "-i",
                str(path),
                "-map",
                f"0:{stream['index']}",
                "-an",
                "-filter_threads",
                "1",
                "-vf",
                "scale=174:204:flags=area,format=rgb24",
                "-threads",
                "1",
                "-fps_mode",
                "passthrough",
                "-f",
                "framemd5",
                "-",
            ],
            text=True,
        )
        hashes = [
            line.split(",")[-1].strip()
            for line in result.splitlines()
            if not line.startswith("#")
        ]
        assert len(hashes) == DURATION * 60 and len(set(hashes)) == len(hashes)
    print(
        f"{path.name}  {SIZE[0]} × {SIZE[1]}, 3600 frames, 60 fps, 60 seconds",
        flush=True,
    )


def verify_exports(directory, scan):
    for ext in ("avif", "mp4"):
        verify_video(directory / f"penguin-christmas.{ext}", scan)
    with Image.open(directory / "penguin-christmas.gif") as gif:
        assert gif.n_frames == 24 * DURATION and gif.info.get("loop") == 0
        assert gif.size == (640, round(640 * SIZE[1] / SIZE[0] / 2) * 2)
        delays = []
        for i in range(gif.n_frames):
            gif.seek(i)
            delays.append(gif.info["duration"])
        assert sum(delays) == DURATION * 1000
        print(
            f"GIF fallback  {gif.size}, {gif.n_frames} frames, 60 seconds, infinite loop"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seam", action="store_true")
    cli.add_argument("--exports", type=Path)
    cli.add_argument(
        "--scan", action="store_true", help="Decode and hash every video frame"
    )
    args = cli.parse_args()
    if args.seam:
        check_seam()
    if args.exports:
        verify_exports(args.exports, args.scan)
