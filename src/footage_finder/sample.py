"""Render the synthetic sample library in samples/library.yaml.

Every frame is drawn with OpenCV (this Mac's ffmpeg has no drawtext), speech comes from macOS
`say` when it exists and from speech-like tones otherwise, and ffmpeg muxes the result. All
randomness is seeded from the clip and shot names, so a re-render draws the same pictures.
Nothing here is real footage and no real person appears.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

from .media import ffmpeg_bin

W, H, FPS, RATE = 640, 360, 24, 48000
LIBRARY = Path(__file__).resolve().parents[2] / "samples" / "library.yaml"

SKY = {"day": (235, 190, 120), "night": (60, 25, 15), "sunset": (90, 120, 245)}  # BGR
FACES = [  # (skin, hair) in BGR
    ((150, 175, 215), (30, 35, 50)),
    ((110, 140, 185), (20, 20, 25)),
    ((170, 195, 230), (40, 110, 170)),
]


def seed(*parts: str) -> int:
    return int(hashlib.sha256("/".join(parts).encode()).hexdigest()[:8], 16)


def gradient(top, bottom, h=H) -> np.ndarray:
    t = np.linspace(0, 1, h)[:, None, None]
    col = (1 - t) * np.array(top, float) + t * np.array(bottom, float)
    return np.repeat(col, W, axis=1).astype(np.uint8)


def draw_scene(scene: str, tod: str, rng: np.random.Generator) -> np.ndarray:  # noqa: C901 - one branch per set
    night = tod == "night"
    sky = SKY.get(tod, SKY["day"])
    img = np.zeros((H, W, 3), np.uint8)
    if scene == "beach":
        img[:] = gradient(sky, (240, 220, 200) if not night else (80, 40, 20))
        cv2.rectangle(img, (0, 170), (W, 250), (170, 120, 30) if tod != "sunset" else (120, 90, 70), -1)
        cv2.rectangle(img, (0, 250), (W, H), (150, 200, 230), -1)
        sun = (60, 210, 255) if tod != "sunset" else (40, 90, 255)
        cv2.circle(img, (480, 90 if tod != "sunset" else 165), 38, sun, -1)
        for x in range(0, W, 40):
            cv2.ellipse(img, (x + 20, 200), (18, 4), 0, 180, 360, (230, 210, 200), 2)
    elif scene in ("street", "rooftop"):
        base = 260 if scene == "street" else 300
        img[:] = gradient(sky, (40, 30, 30) if night else (200, 200, 210))
        x = 0
        while x < W:
            bw, bh = int(rng.integers(50, 110)), int(rng.integers(100, 230))
            shade = int(rng.integers(40, 90)) if night else int(rng.integers(110, 170))
            cv2.rectangle(img, (x, base - bh), (x + bw - 4, base), (shade, shade, shade + 10), -1)
            for wy in range(base - bh + 12, base - 10, 22):
                for wx in range(x + 8, x + bw - 14, 18):
                    lit = night and rng.random() < 0.6
                    cv2.rectangle(img, (wx, wy), (wx + 8, wy + 10), (80, 210, 250) if lit else (90, 80, 70), -1)
            x += bw
        ground = (50, 50, 55) if night else (120, 120, 125)
        cv2.rectangle(img, (0, base), (W, H), ground, -1)
        if scene == "street":
            for lx in range(20, W, 120):
                cv2.rectangle(img, (lx, base + 40), (lx + 60, base + 46), (200, 230, 240), -1)
        else:
            cv2.rectangle(img, (0, base), (W, base + 8), (90, 90, 100), -1)
        if night:
            cv2.circle(img, (560, 60), 26, (220, 235, 245), -1)
    elif scene == "office":
        img[:] = (190, 195, 200) if not night else (90, 95, 100)
        cv2.rectangle(img, (420, 50), (600, 180), (235, 215, 170), -1)  # window
        cv2.line(img, (510, 50), (510, 180), (150, 150, 150), 4)
        cv2.rectangle(img, (60, 230), (560, 260), (40, 70, 110), -1)  # desk
        cv2.rectangle(img, (90, 260), (110, H), (30, 55, 90), -1)
        cv2.rectangle(img, (510, 260), (530, H), (30, 55, 90), -1)
        cv2.rectangle(img, (200, 140), (330, 225), (30, 30, 30), -1)  # monitor
        cv2.rectangle(img, (208, 148), (322, 217), (200, 150, 80), -1)
        cv2.rectangle(img, (255, 225), (275, 232), (30, 30, 30), -1)
    elif scene == "kitchen":
        wall = (170, 210, 235) if not night else (60, 80, 110)
        img[:] = wall
        for ty in range(0, 200, 25):
            cv2.line(img, (0, ty), (W, ty), tuple(int(c * 0.9) for c in wall), 1)
        cv2.rectangle(img, (0, 220), (W, H), (60, 90, 140) if not night else (30, 45, 70), -1)  # counter
        cv2.rectangle(img, (0, 210), (W, 225), (200, 200, 200), -1)
        cv2.circle(img, (180, 185), 30, (60, 60, 70), -1)  # pot
        cv2.rectangle(img, (150, 180), (210, 210), (60, 60, 70), -1)
        cv2.rectangle(img, (380, 140), (460, 210), (240, 240, 240), -1)  # kettle
        lamp = (120, 220, 255) if night else (230, 230, 230)
        cv2.circle(img, (W // 2, 20), 18, lamp, -1)
    elif scene == "forest":
        img[:] = gradient(sky, (40, 90, 40) if not night else (10, 25, 10))
        cv2.rectangle(img, (0, 270), (W, H), (40, 110, 60) if not night else (15, 35, 20), -1)
        for _ in range(14):
            x = int(rng.integers(0, W))
            h = int(rng.integers(120, 220))
            g = (40, int(rng.integers(110, 160)), 40) if not night else (15, 45, 15)
            pts = np.array([[x, 270 - h], [x - 45, 270], [x + 45, 270]], np.int32)
            cv2.rectangle(img, (x - 6, 260), (x + 6, 290), (30, 60, 90), -1)
            cv2.fillPoly(img, [pts], g)
        if night:
            cv2.circle(img, (90, 50), 20, (220, 235, 245), -1)
    elif scene == "car":
        outside = SKY.get(tod, SKY["day"])
        img[:] = (30, 30, 35) if night else (70, 70, 80)
        cv2.rectangle(img, (40, 30), (600, 170), outside, -1)  # windscreen
        cv2.rectangle(img, (0, 170), (W, H), (25, 25, 30) if night else (55, 55, 60), -1)  # dashboard
        cv2.circle(img, (220, 280), 85, (15, 15, 15), 16)  # steering wheel
        cv2.line(img, (140, 280), (300, 280), (15, 15, 15), 12)
        for dx in (420, 470, 520):
            col = (60, 200, 255) if night else (120, 120, 120)
            cv2.circle(img, (dx, 220), 14, col, 3)
        if night:
            for _ in range(6):
                cv2.circle(img, (int(rng.integers(60, 580)), int(rng.integers(120, 165))), 5, (80, 200, 255), -1)
    elif scene == "cabin":
        img[:] = gradient(
            (200, 190, 180) if not night else (50, 20, 10), (230, 230, 230) if not night else (90, 70, 60)
        )
        cv2.rectangle(img, (0, 250), (W, H), (245, 245, 245) if not night else (170, 160, 160), -1)  # snow
        cv2.rectangle(img, (230, 160), (410, 255), (40, 70, 110), -1)  # cabin
        cv2.fillPoly(img, [np.array([[215, 165], [320, 100], [425, 165]], np.int32)], (250, 250, 250))
        cv2.rectangle(img, (300, 200), (340, 255), (20, 40, 70), -1)
        cv2.rectangle(img, (250, 180), (285, 210), (80, 200, 250) if night else (200, 180, 150), -1)
        if night:
            for _ in range(60):
                cv2.circle(img, (int(rng.integers(0, W)), int(rng.integers(0, 140))), 1, (255, 255, 255), -1)
    elif scene == "stage":
        img[:] = (10, 10, 10)
        cv2.rectangle(img, (0, 0), (110, H), (30, 20, 150), -1)  # curtains
        cv2.rectangle(img, (W - 110, 0), (W, H), (30, 20, 150), -1)
        for cx in range(10, 110, 25):
            cv2.line(img, (cx, 0), (cx, H), (20, 10, 110), 3)
            cv2.line(img, (W - cx, 0), (W - cx, H), (20, 10, 110), 3)
        cone = np.array([[300, 0], [340, 0], [450, 330], [190, 330]], np.int32)
        cv2.fillPoly(img, [cone], (120, 190, 220))
        cv2.ellipse(img, (320, 330), (140, 22), 0, 0, 360, (150, 220, 245), -1)
        cv2.rectangle(img, (0, 330), (W, H), (40, 60, 90), -1)
    elif scene == "slate":
        img[:] = (25, 25, 25)
        cv2.rectangle(img, (120, 110), (520, 320), (20, 20, 20), -1)
        cv2.rectangle(img, (120, 110), (520, 320), (230, 230, 230), 3)
        for i in range(8):  # clapper stripes
            x0 = 120 + i * 50
            pts = np.array([[x0, 60], [x0 + 25, 60], [x0 + 50, 105], [x0 + 25, 105]], np.int32)
            cv2.fillPoly(img, [pts], (240, 240, 240) if i % 2 == 0 else (20, 20, 20))
        cv2.rectangle(img, (120, 60), (520, 105), (230, 230, 230), 2)
    else:
        raise ValueError("unknown scene %r" % scene)
    return img


def draw_face(img: np.ndarray, cx: int, cy: int, s: int, which: int) -> None:
    skin, hair = FACES[which % len(FACES)]
    cv2.ellipse(img, (cx, cy + int(s * 0.95)), (int(s * 0.9), int(s * 0.45)), 0, 180, 360, (70, 50, 40), -1)
    cv2.ellipse(img, (cx, cy - int(s * 0.3)), (int(s * 0.47), int(s * 0.32)), 0, 180, 360, hair, -1)
    cv2.ellipse(img, (cx, cy), (int(s * 0.42), int(s * 0.55)), 0, 0, 360, skin, -1)
    for dx in (-1, 1):
        ex, ey = cx + int(dx * s * 0.17), cy - int(s * 0.1)
        cv2.ellipse(img, (ex, ey), (int(s * 0.08), int(s * 0.045)), 0, 0, 360, (250, 250, 250), -1)
        cv2.circle(img, (ex, ey), int(s * 0.03), (40, 30, 30), -1)
    cv2.ellipse(img, (cx, cy + int(s * 0.28)), (int(s * 0.13), int(s * 0.035)), 0, 0, 360, (90, 70, 160), -1)


def draw_figure(img: np.ndarray, x: int, base: int, h: int) -> None:
    col = (40, 40, 40)
    cv2.circle(img, (x, base - h + h // 8), h // 8, col, -1)
    cv2.line(img, (x, base - h + h // 4), (x, base - h // 3), col, max(3, h // 18))
    cv2.line(img, (x, base - h // 3), (x - h // 6, base), col, max(3, h // 20))
    cv2.line(img, (x, base - h // 3), (x + h // 6, base), col, max(3, h // 20))
    cv2.line(img, (x, base - h + h // 3), (x - h // 5, base - h // 2), col, max(3, h // 22))
    cv2.line(img, (x, base - h + h // 3), (x + h // 5, base - h // 2), col, max(3, h // 22))


def put_card(img: np.ndarray, text: str, slate: bool) -> None:
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 1.3 if slate else 1.0
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    if slate:
        org = ((W - tw) // 2, 225)
    else:
        org = ((W - tw) // 2, H - 30)
        cv2.rectangle(img, (org[0] - 14, org[1] - th - 14), (org[0] + tw + 14, org[1] + 14), (0, 0, 0), -1)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), 2, cv2.LINE_AA)


def shot_frames(clip: str, idx: int, shot: dict, n: int):
    """Yield n BGR frames for one shot, with slow drift and animated weather."""
    rng = np.random.default_rng(seed(clip, str(idx)))
    tod = shot.get("tod", "day")
    scene = shot["scene"]
    base = draw_scene(scene, tod, np.random.default_rng(seed(scene, tod)))
    size = shot.get("size", "wide")
    extra = shot.get("extra")
    if size == "closeup":
        who = int(shot.get("face", 0))
        base = cv2.GaussianBlur(base, (31, 31), 0)
        if who:  # reverse angle: the set seen from the other side, subject framed the other way
            base = np.ascontiguousarray(base[:, ::-1])
        draw_face(base, int(W * (0.58 if who else 0.42)), 175, 230, who)
    elif extra == "figure":
        # a tighter framing of the same set, so the cut from the empty wide reads as a new shot
        crop = base[60:300, 80:507]
        base = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
        draw_figure(base, int(W * 0.45), 330, 230)
    if extra == "fire":
        fx = W // 2 if size != "closeup" else 120
        cv2.ellipse(base, (fx, 320), (60, 14), 0, 0, 360, (20, 40, 60), -1)
    if shot.get("card"):
        put_card(base, shot["card"], scene == "slate")
    drops = rng.integers(0, [W, H], size=(160, 2)) if extra in ("rain", "snow") else None
    if extra == "rain":
        base = (base * 0.7).astype(np.uint8)
    for f in range(n):
        img = base.copy()
        if drops is not None:
            step = 14 if extra == "rain" else 3
            for x, y in drops:
                yy = int((y + f * step) % H)
                if extra == "rain":
                    cv2.line(img, (int(x), yy), (int(x) - 3, yy + 12), (210, 200, 190), 1)
                else:
                    cv2.circle(img, (int((x + 6 * np.sin((f + y) / 9)) % W), yy), 2, (255, 255, 255), -1)
        if extra == "fire":
            fx = W // 2 if size != "closeup" else 120
            flick = 1 + 0.15 * np.sin(f * 1.7 + idx)
            pts = np.array(
                [[fx - 40, 320], [fx, int(320 - 90 * flick)], [fx + 40, 320]],
                np.int32,
            )
            cv2.fillPoly(img, [pts], (30, 140, 255))
            cv2.fillPoly(
                img, [np.array([[fx - 18, 320], [fx, int(320 - 45 * flick)], [fx + 18, 320]], np.int32)], (80, 230, 255)
            )
        yield img


# ---- audio


def say_wav(text: str, voice: str, tmp: Path) -> Optional[np.ndarray]:
    """Speech from macOS `say` as float32 mono at RATE, or None when `say` is unavailable."""
    if not shutil.which("say"):
        return None
    aiff, wav_path = tmp / "say.aiff", tmp / "say.wav"
    try:
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True, capture_output=True, timeout=60)
        subprocess.run(
            [ffmpeg_bin(), "-y", "-v", "error", "-i", str(aiff), "-ac", "1", "-ar", str(RATE), str(wav_path)],
            check=True,
            capture_output=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    pcm = read_wav(wav_path)
    if pcm.size == 0 or float(np.abs(pcm).max()) < 1e-4:  # `say` writes silence in some sandboxes
        return None
    return pcm


def tone_speech(text: str, rng: np.random.Generator) -> np.ndarray:
    """Syllable-modulated voiced tone roughly as long as the line would take to say."""
    seconds = max(1.0, 0.33 * len(text.split()) + 0.4)
    t = np.arange(int(seconds * RATE)) / RATE
    f0 = 130 + 20 * rng.random() + 10 * np.sin(2 * np.pi * 0.8 * t)
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    voiced = sum(np.sin(k * phase) / k for k in range(1, 8))
    syll = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t)) ** 1.5
    return (0.12 * voiced * syll * np.hanning(t.size) ** 0.1).astype(np.float32)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return data.astype(np.float32) / 32768.0


def write_wav(path: Path, pcm: np.ndarray) -> None:
    data = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())


# ---- render


def load_library(path: Path = LIBRARY) -> List[dict]:
    return yaml.safe_load(Path(path).read_text())["clips"]


def render_clip(clip: dict, out_dir: Path, tmp: Path) -> dict:
    name = clip["name"]
    audio: List[np.ndarray] = []
    plan = []
    used_say = False
    for i, shot in enumerate(clip["shots"]):
        rng = np.random.default_rng(seed(name, str(i), "audio"))
        speech = None
        if shot.get("line"):
            speech = say_wav(shot["line"], shot.get("voice", "Daniel"), tmp)
            used_say = used_say or speech is not None
            if speech is None:
                speech = tone_speech(shot["line"], rng)
        seconds = 3.0 if speech is None else max(3.0, speech.size / RATE + 1.0)
        frames = int(round(seconds * FPS))
        pcm = (rng.standard_normal(int(frames / FPS * RATE)) * 0.002).astype(np.float32)  # room tone
        if speech is not None:
            start = int(0.4 * RATE)
            pcm[start : start + speech.size] += speech[: max(0, pcm.size - start)]
        audio.append(pcm)
        plan.append((i, shot, frames))
    wav_path = tmp / ("%s.wav" % name)
    write_wav(wav_path, np.concatenate(audio))
    out = out_dir / ("%s.mp4" % name)
    cmd = [
        ffmpeg_bin(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-g", str(FPS * 2),
        "-threads", "1", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    shots = []
    t = 0
    for i, shot, frames in plan:
        for img in shot_frames(name, i, shot, frames):
            proc.stdin.write(img.tobytes())
        shots.append({"idx": i, "start_frame": t, "frames": frames, "tags": shot.get("tags", [])})
        t += frames
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed rendering %s" % name)
    return {"name": name, "file": out.name, "fps": FPS, "frames": t, "say": used_say, "shots": shots}


def render(out_dir: Path, library: Path = LIBRARY, only: Optional[List[str]] = None) -> Dict[str, dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.json"
    manifest = json.loads(mpath.read_text()) if only and mpath.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        for clip in load_library(library):
            if only and clip["name"] not in only:
                continue
            manifest[clip["name"]] = render_clip(clip, out_dir, Path(tmp))
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m footage_finder.sample OUT_DIR [clip ...]", file=sys.stderr)
        return 64
    m = render(Path(args[0]), only=args[1:] or None)
    print(
        "rendered %d clips into %s (speech: %s)"
        % (len(m), args[0], "say" if any(c["say"] for c in m.values()) else "tones")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
