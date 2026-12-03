"""Encode the profile picture, its GIF fallback and the downloadable video."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from gif import encode as write_gif


def ffmpeg(source, options, target):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "2",
         "-i", str(source), "-an", *options, str(target)],
        check=True,
    )


def profile_image(source, output):
    ffmpeg(
        source,
        ["-c:v", "libsvtav1", "-preset", "7", "-crf", "28", "-g", "240",
         "-threads", "3", "-svtav1-params", "level-of-parallelism=3:tune=0",
         "-pix_fmt", "yuv420p", "-loop", "0", "-f", "avif"],
        output / "penguin-christmas.avif",
    )


def movie(source, output):
    ffmpeg(
        source,
        ["-c:v", "libx264", "-threads", "3", "-preset", "medium", "-crf", "17",
         "-maxrate", "2940k", "-bufsize", "1800k", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart"],
        output / "penguin-christmas.mp4",
    )


def fallback(source, output):
    palette = output / "palette.png"
    ffmpeg(
        source,
        ["-vf", "fps=2,scale=736:-2:flags=lanczos,palettegen=stats_mode=full:reserve_transparent=1",
         "-frames:v", "1", "-threads", "1"],
        palette,
    )
    write_gif(736, 20, 28, source, palette, output / "penguin-christmas.gif")


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "renders"
    parser = ArgumentParser()
    parser.add_argument("--source", type=Path, default=directory / "master.mp4")
    parser.add_argument("--output", type=Path, default=directory)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(task, args.source, args.output) for task in (profile_image, movie, fallback)]
        for job in jobs:
            job.result()
