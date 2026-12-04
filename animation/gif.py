from pathlib import Path
import subprocess

import numpy as np
from PIL import GifImagePlugin, Image


HERE = Path(__file__).resolve().parent
DURATION = 30


def encode(width, fps, threshold, video, palette_path, output_path, *, canvas=(1292, 1218), duration=DURATION):
    height = round(width*canvas[1]/canvas[0]/2)*2
    palette_file = Image.open(palette_path).convert("RGB")
    colors = list(palette_file.tobytes()[:255*3])
    colors.extend(colors[:3])
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)
    command = [
        "ffmpeg", "-v", "error", "-i", str(video), "-an",
        "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-threads", "1", "pipe:1",
    ]
    spacing = np.array([
        [-3, 1, -2, 2], [3, -1, 4, 0], [-2, 2, -3, 1], [4, 0, 3, -1],
    ], dtype="int16")
    dither = np.tile(spacing, (height//4+1, width//4+1))[:height,:width,None]
    frame_index = 0
    last = None
    with subprocess.Popen(command, stdout=subprocess.PIPE) as source, output_path.open("wb") as output:
        while data := source.stdout.read(width*height*3):
            rgb = np.frombuffer(data, "uint8").reshape(height, width, 3)
            channel_data = rgb.astype("int16")
            posterized = np.clip(channel_data+dither, 0, 255).astype("uint8")
            index = np.asarray(Image.fromarray(posterized, "RGB").quantize(
                palette=palette, dither=Image.Dither.NONE,
            )).copy()
            index[index == 255] = 0
            delay = (round((frame_index+1)*100/fps) - round(frame_index*100/fps)) * 10
            if last is None:
                full = Image.fromarray(index)
                full.putpalette(colors)
                header, _ = GifImagePlugin.getheader(full, info={"loop":0})
                output.writelines(header)
                output.writelines(GifImagePlugin.getdata(full, duration=delay, disposal=1))
                last = rgb.copy()
                previous = index.copy()
            else:
                different = np.any(np.abs(channel_data-last) > threshold, axis=2)
                change = different & (previous != index)
                y, x = np.nonzero(change)
                if not len(x):
                    left = top = 0
                    frame = Image.new("P", (1, 1), 255)
                else:
                    left, right = int(x.min()), int(x.max())+1
                    top, bottom = int(y.min()), int(y.max())+1
                    mask = change[top:bottom, left:right]
                    frame_index_values = np.where(mask, index[top:bottom,left:right], 255).astype("uint8")
                    frame = Image.fromarray(frame_index_values)
                frame.putpalette(colors)
                output.writelines(GifImagePlugin.getdata(frame, offset=(left,top), duration=delay,
                                                         transparency=255, disposal=1))
                last[change] = rgb[change]
                previous[change] = index[change]
            frame_index += 1
            if frame_index % (10*fps) == 0:
                print(f"Encoded {frame_index/fps:g}/{duration}s", flush=True)
        output.write(b";")
        if source.wait() != 0:
            raise RuntimeError("Failed to decode the MP4")
    with Image.open(output_path) as gif:
        assert gif.n_frames == frame_index == duration*fps and gif.info["loop"] == 0
        delays = []
        for i in range(gif.n_frames):
            gif.seek(i)
            delays.append(gif.info["duration"])
        assert sum(delays) == duration*1000
    print(f"{(width, height)}, {frame_index} frames, {sum(delays)/1000:g}s, {output_path.stat().st_size:,} bytes")


