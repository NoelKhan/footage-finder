"""ffprobe metadata, shot detection with ffmpeg's scene filter, keyframe grabs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Tuple

from .timecode import parse_timecode

VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".mxf", ".mkv", ".avi", ".mts", ".m2ts", ".webm", ".braw", ".r3d"}


class MediaError(Exception):
    pass


def _tool(name: str) -> str:
    env = os.environ.get("FF_%s" % name.upper())
    if env:
        return env
    found = shutil.which(name) or ("/usr/local/bin/%s" % name if Path("/usr/local/bin/%s" % name).exists() else None)
    if not found:
        raise MediaError("%s not found on PATH; install ffmpeg" % name)
    return found


def ffmpeg_bin() -> str:
    return _tool("ffmpeg")


def ffprobe_bin() -> str:
    return _tool("ffprobe")


def content_hash(path: Path, chunk: int = 4 << 20) -> str:
    """Size plus the first and last 4 MiB: fast on multi-GB camera files, and changes when they do."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > 2 * chunk:
            f.seek(-chunk, os.SEEK_END)
            h.update(f.read(chunk))
    return h.hexdigest()[:20]


@dataclass
class Probe:
    duration: float
    fps_num: int
    fps_den: int
    width: int
    height: int
    tc_start: int  # start timecode in frames (0 when the file carries none)
    has_audio: bool
    audio_rate: int = 48000
    audio_channels: int = 2

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den

    def to_dict(self) -> dict:
        return asdict(self)


def probe(path: Path) -> Probe:
    out = subprocess.run(
        [ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise MediaError("ffprobe failed on %s: %s" % (path, out.stderr.strip()[:200]))
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams", [])
    video = next(
        (s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise MediaError("%s has no video stream" % path)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    rate = Fraction(video.get("r_frame_rate") or video.get("avg_frame_rate") or "24/1")
    if rate <= 0:
        rate = Fraction(24)
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    tc = None
    for tags in [video.get("tags", {}), data.get("format", {}).get("tags", {})] + [s.get("tags", {}) for s in streams]:
        tc = tc or tags.get("timecode")
    tc_frames = parse_timecode(tc, rate) if tc else 0
    return Probe(
        duration=duration,
        fps_num=rate.numerator,
        fps_den=rate.denominator,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        tc_start=tc_frames,
        has_audio=audio is not None,
        audio_rate=int(audio.get("sample_rate", 48000)) if audio else 48000,
        audio_channels=int(audio.get("channels", 2)) if audio else 2,
    )


FRAME = re.compile(r"pts_time:([0-9.]+)\s*\n\S*lavfi\.scene_score=([0-9.]+)")


def scene_scores(path: Path) -> List[Tuple[float, float]]:
    """(time, scene-change score) for every frame, scaled down first so it is fast."""
    vf = "scale=320:-2,select='gte(scene,0)',metadata=print:key=lavfi.scene_score:file=-"
    out = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-nostats", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", vf,
         "-f", "null", "-"],
        capture_output=True,
        text=True,
    )  # fmt: skip
    if out.returncode != 0:
        raise MediaError("scene detection failed on %s: %s" % (path, out.stderr.strip()[-200:]))
    return [(float(t), float(v)) for t, v in FRAME.findall(out.stdout)]


def pick_cuts(
    scores: List[Tuple[float, float]], threshold: float = 0.3, floor: float = 0.08, ratio: float = 3.0, window: int = 12
) -> List[float]:
    """A cut is a score above `threshold`, or above `floor` and `ratio` times its neighbours' mean.

    The relative test (like PySceneDetect's adaptive detector) catches soft cuts between similar
    set-ups without firing on rain, handheld drift or flicker inside a shot.
    """
    vals = [v for _, v in scores]
    cuts = []
    for i, (t, v) in enumerate(scores):
        if i == 0 or v < floor:
            continue
        near = vals[max(0, i - window) : i] + vals[i + 1 : i + 1 + window]
        mean = sum(near) / len(near) if near else 0.0
        if v >= threshold or v >= ratio * mean + 1e-3:
            cuts.append(t)
    return cuts


def detect_cuts(path: Path, threshold: float = 0.3) -> List[float]:
    return pick_cuts(scene_scores(path), threshold)


def shots_from_cuts(cuts: List[float], duration: float, min_len: float = 0.5, max_len: float = 20.0) -> List[dict]:
    """Shot spans from cut times; drop cuts closer than min_len, split takes longer than max_len."""
    edges = [0.0]
    for c in cuts:
        if c - edges[-1] >= min_len and duration - c >= min_len:
            edges.append(c)
    edges.append(duration)
    spans = []
    for a, b in zip(edges, edges[1:]):
        parts = max(1, math.ceil((b - a) / max_len - 1e-9))
        step = (b - a) / parts
        for k in range(parts):
            spans.append((a + k * step, a + (k + 1) * step))
    return [{"idx": i, "start": round(a, 3), "end": round(b, 3)} for i, (a, b) in enumerate(spans)]


def grab_frame(path: Path, t: float, out: Path, width: int = 480) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [ffmpeg_bin(), "-y", "-v", "error", "-ss", "%.3f" % max(0.0, t), "-i", str(path),
         "-frames:v", "1", "-vf", "scale=%d:-2" % width, "-q:v", "4", str(out)],
        capture_output=True,
        text=True,
    )  # fmt: skip
    if res.returncode != 0 or not out.exists():
        raise MediaError("could not grab a frame at %.2fs from %s: %s" % (t, path, res.stderr.strip()[:200]))
    return out


def find_videos(root: Path) -> List[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for f in sorted(filenames):
            if not f.startswith(".") and Path(f).suffix.lower() in VIDEO_EXTS:
                found.append(Path(dirpath) / f)
    return found


def keyframe_time(start: float, end: float) -> Optional[float]:
    """Middle of the shot, nudged off the cut so the grab never lands on the previous shot."""
    if end <= start:
        return None
    return start + (end - start) / 2
