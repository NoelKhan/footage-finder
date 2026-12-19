"""SMPTE timecode for display and FCPXML rational times, drop-frame included.

Everything is a frame number; timecode is only a label. Labels count at the nominal rate (24 for
23.976, 30 for 29.97, 60 for 59.94). Drop-frame (29.97 and 59.94 only) skips label numbers, never
frames: the first 2 (or 4 at 59.94) labels of every minute except each tenth minute do not exist.
The rules follow dailies-room/api/src/timecode.ts, including rejecting dropped labels.

This module is shared: tcbridge vendors a byte-identical copy (tcbridge/src/tcbridge/timecode.py)
and its CI fails when the two drift. Change it here, then copy it across.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Optional, Union

Rate = Union[Fraction, float, int]
TC = re.compile(r"^(\d{1,2})[:;](\d{2})[:;](\d{2})([:;.,])(\d{2,3})$")

# Rates as written in the wild, mapped to their exact rationals.
_NAMED = {
    "23.976": Fraction(24000, 1001),
    "23.98": Fraction(24000, 1001),
    "29.97": Fraction(30000, 1001),
    "47.952": Fraction(48000, 1001),
    "59.94": Fraction(60000, 1001),
    "119.88": Fraction(120000, 1001),
}


def parse_rate(text: Union[str, Rate]) -> Fraction:
    """'23.976', '29.97', '25', '24000/1001' or a number -> an exact rational frame rate."""
    if isinstance(text, Fraction):
        rate = text
    elif isinstance(text, int):
        rate = Fraction(text)
    elif isinstance(text, float):
        rate = parse_rate(repr(text))
    else:
        s = str(text).strip().lower().replace("fps", "").strip()
        if s in _NAMED:
            rate = _NAMED[s]
        elif "/" in s:
            a, b = s.split("/", 1)
            rate = Fraction(int(a), int(b))
        else:
            f = Fraction(s)
            near = round(float(f))
            # 29.970029... or 59.94005994 style decimals of an NTSC rate
            if f.denominator != 1 and near and abs(float(f) - near * 1000 / 1001) < 0.002:
                rate = Fraction(near * 1000, 1001)
            else:
                rate = f
    if rate <= 0:
        raise ValueError("bad frame rate: %r" % (text,))
    return rate


def nominal(rate: Rate) -> int:
    """Frames per timecode second: 24 for 23.976, 30 for 29.97."""
    return int(math.ceil(float(rate) - 1e-6))


def supports_drop_frame(rate: Rate) -> bool:
    """Drop-frame exists only for 29.97 and 59.94 (NTSC 30 and 60)."""
    r = parse_rate(rate)
    return r.denominator == 1001 and nominal(r) in (30, 60)


def _drop_per_minute(rate: Rate) -> int:
    return 4 if nominal(rate) == 60 else 2


def _check_drop(rate: Rate, drop: bool) -> None:
    if drop and not supports_drop_frame(rate):
        raise ValueError("drop-frame timecode needs 29.97 or 59.94 fps, not %s" % float(rate))


def parse_timecode(tc: str, rate: Rate, drop: Optional[bool] = None) -> int:
    """A timecode label -> frame number. drop=None means drop-frame when the label uses ';' before
    the frames and the rate supports it (the usual DF convention); True/False forces it."""
    m = TC.match(tc.strip())
    if not m:
        raise ValueError("not a timecode: %r" % tc)
    h, mi, s, sep, f = m.groups()
    h, mi, s, f = int(h), int(mi), int(s), int(f)
    if drop is None:
        drop = sep in ";," and supports_drop_frame(rate)
    _check_drop(rate, drop)
    fps = nominal(rate)
    if mi > 59 or s > 59:
        raise ValueError("minutes or seconds out of range in %r" % tc)
    if f >= fps:
        raise ValueError("frame %d out of range for %s fps in %r" % (f, fps, tc))
    total_min = h * 60 + mi
    frames = (total_min * 60 + s) * fps + f
    if drop:
        d = _drop_per_minute(rate)
        if s == 0 and f < d and mi % 10 != 0:
            raise ValueError("timecode %s is a dropped label" % tc)
        frames -= d * (total_min - total_min // 10)
    return frames


def format_timecode(frames: int, rate: Rate, drop: bool = False) -> str:
    """Frame number -> label. Drop-frame labels use ';' before the frames. Wraps at 24 h."""
    _check_drop(rate, drop)
    fps = nominal(rate)
    frames = max(0, int(frames))
    label = frames
    if drop:
        d = _drop_per_minute(rate)
        per10 = fps * 600 - d * 9
        per_min = fps * 60 - d
        tens, rem = divmod(frames, per10)
        label = frames + d * 9 * tens + (d * ((rem - d) // per_min) if rem > d else 0)
    label %= fps * 86400
    f = label % fps
    s = label // fps
    sep = ";" if drop else ":"
    return "%02d:%02d:%02d%s%02d" % (s // 3600, (s // 60) % 60, s % 60, sep, f)


def to_frames(seconds: float, rate: Rate) -> int:
    return int(round(seconds * float(rate)))


def frame_seconds(frames: int, rate: Rate) -> Fraction:
    """Exact time of the start of a frame, in seconds."""
    return Fraction(frames) / Fraction(rate)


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


def parse_rational(text: str) -> Fraction:
    """FCPXML time '1001/30000s', '5s' or '0s' -> seconds as an exact Fraction."""
    s = text.strip()
    if not s.endswith("s"):
        raise ValueError("not an FCPXML time: %r" % text)
    return Fraction(s[:-1])
