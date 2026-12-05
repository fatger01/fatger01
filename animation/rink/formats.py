"""Export the infinitely looping profile picture, its fallback and the full video."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

from timing import DURATION, FPS, GIF_FPS, TIMESCALE
from world import SIZE

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from gif import encode as write_gif


def transcode(source, options, dest):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            *options,
            str(dest),
        ],
        check=True,
    )


def exports(source, directory, target):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"penguin-christmas.{target}"
    color = [
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "iec61966-2-1",
        "-color_range",
        "tv",
    ]
    matrix = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd,format="
    tags = ",setparams=range=tv:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709"
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        temp = Path(staging) / destination.name
        if target == "avif":
            transcode(
                source,
                [
                    "-vf",
                    matrix + "yuv420p10le" + tags,
                    "-c:v",
                    "libsvtav1",
                    "-preset",
                    "8",
                    "-crf",
                    "34",
                    "-g",
                    str(12 * FPS),
                    "-threads",
                    "3",
                    "-svtav1-params",
                    "tune=0:fast-decode=2",
                    *color,
                    "-movie_timescale",
                    str(TIMESCALE),
                    "-loop",
                    "0",
                    "-f",
                    "avif",
                ],
                temp,
            )
        elif target == "mp4":
            transcode(
                source,
                [
                    "-vf",
                    matrix + "yuv420p" + tags,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-threads",
                    "3",
                    "-crf",
                    "17",
                    "-maxrate",
                    "4500k",
                    "-bufsize",
                    "6000k",
                    "-g",
                    str(3 * FPS),
                    *color,
                    "-video_track_timescale",
                    str(TIMESCALE),
                    "-movflags",
                    "+faststart",
                ],
                temp,
            )
        else:
            width = 640
            palette = Path(staging) / "palette.png"
            transcode(
                source,
                [
                    "-vf",
                    f"fps=2,scale={width}:-2:flags=lanczos,palettegen=stats_mode=full:reserve_transparent=1",
                    "-frames:v",
                    "1",
                    "-threads",
                    "1",
                ],
                palette,
            )
            write_gif(
                width,
                GIF_FPS,
                24,
                source,
                palette,
                temp,
                canvas=SIZE,
                duration=DURATION,
            )
        temp.replace(destination)
    print(f"{destination.name}: {destination.stat().st_size:,} bytes", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT / "renders")
    cli.add_argument("--only", choices=("mp4", "avif", "gif"))
    args = cli.parse_args()
    names = [args.only] if args.only else ["avif", "mp4", "gif"]
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        jobs = [pool.submit(exports, args.source, args.output, name) for name in names]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
