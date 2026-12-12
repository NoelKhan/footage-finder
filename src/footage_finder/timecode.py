"""SMPTE timecode for display and FCPXML rational times. Non-drop-frame only in v1."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Union

Rate = Union[Fraction, float, int]
TC = re.compile(r"^(\d{1,2})[:;](\d{2})[:;](\d{2})[:;.](\d{2,3})$")


def nominal(rate: Rate) -> int:
    """Frames per timecode second: 24 for 23.976, 30 for 29.97."""
    return int(math.ceil(float(rate) - 1e-6))


def parse_timecode(tc: str, rate: Rate) -> int:
    m = TC.match(tc.strip())
    if not m:
        raise ValueError("not a timecode: %r" % tc)
    h, mi, s, f = (int(x) for x in m.groups())
    fps = nominal(rate)
    if f >= fps:
        raise ValueError("frame %d out of range for %s fps in %r" % (f, fps, tc))
    return ((h * 60 + mi) * 60 + s) * fps + f


def format_timecode(frames: int, rate: Rate) -> str:
    fps = nominal(rate)
    frames = max(0, int(frames))
    f = frames % fps
    s = frames // fps
    return "%02d:%02d:%02d:%02d" % (s // 3600, (s // 60) % 60, s % 60, f)


def to_frames(seconds: float, rate: Rate) -> int:
    return int(round(seconds * float(rate)))


def parse_point(value, rate: Rate) -> int:
    """A picks.yaml in/out point: timecode string, seconds (number or '12.5s') or frames ('300f')."""
    if isinstance(value, (int, float)):
        return to_frames(float(value), rate)
    text = str(value).strip()
    if text.endswith("f") and text[:-1].isdigit():
        return int(text[:-1])
    if text.endswith("s"):
        return to_frames(float(text[:-1]), rate)
    if TC.match(text):
        return parse_timecode(text, rate)
    return to_frames(float(text), rate)


def rational(frames: int, rate: Fraction) -> str:
    """FCPXML time for a frame count: frames * frameDuration, reduced, e.g. '1001/30000s' or '5s'."""
    t = Fraction(frames) / Fraction(rate)
    return "%ds" % t.numerator if t.denominator == 1 else "%d/%ds" % (t.numerator, t.denominator)
