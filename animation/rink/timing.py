"""Playback delivers the 60-second choreography on a longer, denser clock."""

SCENE_SECONDS = 60
DURATION = 72
FPS = 75
GIF_FPS = 50
TIMESCALE = 60000
SCENE_FPS = FPS * DURATION // SCENE_SECONDS


def scene_time(playback_seconds):
    return playback_seconds * SCENE_SECONDS / DURATION
