"""Render a still or a lossless master; each frame is evaluated at its own time."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import tempfile

from scene import Scene
from timing import DURATION, FPS, TIMESCALE, scene_time
from world import SIZE


ROOT = Path(__file__).resolve().parent
_scene = None


def renderer():
    global _scene
    if _scene is None:
        _scene = Scene()
    return _scene


def segment(task):
    folder, first, end, fps = task
    target = folder / f"part-{first:05d}.mp4"
    partial = target.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE[0]}x{SIZE[1]}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264rgb",
        "-threads",
        "1",
        "-preset",
        "ultrafast",
        "-qp",
        "0",
        "-video_track_timescale",
        str(TIMESCALE),
        str(partial),
    ]
    film = renderer()
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        try:
            for i in range(first, end):
                enc.stdin.write(film.render(scene_time(i / fps)).tobytes())
        finally:
            enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"Lossless encoder failed at frame {first}")
    partial.replace(target)
    return first, end


def source_key(fps, duration):
    h = hashlib.sha256(f"{fps}/{duration}".encode())
    parent = ROOT.parent
    # The retained mountain choreography lives one directory above the rink.
    sources = sorted(ROOT.glob("*.py")) + sorted((ROOT / "assets").rglob("*"))
    if (parent / "cast.py").exists():
        sources += sorted(parent.glob("*.py")) + sorted((parent / "art").glob("*"))
    for path in sources:
        if path.is_file():
            h.update(path.relative_to(parent).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def encode_master(output, fps, jobs, duration, cache):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = cache.resolve() / source_key(fps, duration)
    folder.mkdir(parents=True, exist_ok=True)
    frame_count = round(duration * fps)
    block = 5 * fps
    tasks = [
        (folder, n, min(n + block, frame_count), fps)
        for n in range(0, frame_count, block)
    ]
    pending = [
        job for job in tasks if not (folder / f"part-{job[1]:05d}.mp4").is_file()
    ]
    if pending:
        methods = mp.get_all_start_methods()
        method = "fork" if "fork" in methods else "spawn"
        if method == "fork":
            renderer()  # share the immutable layers among workers
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=mp.get_context(method)
        ) as pool:
            futures = [pool.submit(segment, job) for job in pending]
            for future in as_completed(futures):
                first, end = future.result()
                print(f"Rendered {first / fps:05.1f}–{end / fps:05.1f} s", flush=True)
    manifest = folder / "sequence.txt"
    manifest.write_text(
        "".join(f"file 'part-{n:05d}.mp4'\n" for _, n, _, _ in tasks), encoding="utf-8"
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / "master.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-an",
                "-c",
                "copy",
                "-video_track_timescale",
                str(TIMESCALE),
                "-movflags",
                "+faststart",
                str(temp),
            ],
            check=True,
        )
        os.replace(temp, output)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--at", type=float, help="Write one still at this playback time")
    cli.add_argument("--fps", type=int, default=FPS)
    cli.add_argument("--duration", type=float, default=DURATION)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--cache", type=Path, default=ROOT / "renders" / "parts")
    args = cli.parse_args()
    if args.at is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        renderer().render(scene_time(args.at)).save(args.output)
        return
    if args.fps < 1 or not (0 < args.duration <= DURATION) or args.jobs < 1:
        cli.error(
            "Frames per second, render duration and worker count must be positive"
        )
    encode_master(args.output, args.fps, args.jobs, args.duration, args.cache)


if __name__ == "__main__":
    main()
