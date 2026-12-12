"""picks.yaml -> FCPXML 1.9 timeline that DaVinci Resolve (and Final Cut Pro) can import.

picks.yaml:

    name: Showreel picks          # timeline name (optional)
    picks:
      - shot: kitchen_argument#1   # a shot key from `ff search`
      - shot: beach_morning#2
        handles: 12f               # extend both ends (frames, seconds or timecode)
      - clip: market_day           # or a clip name with explicit points
        in: 00:00:01:00
        out: 4.5s

Each pick becomes an asset-clip on one spine, back to back. In/out points are snapped to whole
frames of the source clip; the sequence uses the first pick's frame rate and size. Clips at a
different rate keep their own format resource (Resolve conforms them on import).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import List

import yaml

from .store import Store
from .timecode import parse_point, rational, to_frames


class PicksError(Exception):
    pass


@dataclass
class Pick:
    name: str  # clip name
    label: str
    path: str
    rate: Fraction
    width: int
    height: int
    duration_frames: int
    tc_start: int
    has_audio: bool
    audio_rate: int
    audio_channels: int
    in_f: int  # frames from the start of the file
    out_f: int


def load_picks(path: Path, store: Store) -> tuple:
    doc = yaml.safe_load(Path(path).read_text()) or {}
    entries = doc.get("picks") if isinstance(doc, dict) else doc
    if not entries:
        raise PicksError("%s has no picks" % path)
    out: List[Pick] = []
    for n, e in enumerate(entries, 1):
        if isinstance(e, str):
            e = {"shot": e}
        if "shot" in e:
            shot = store.shot_by_key(str(e["shot"]))
            if shot is None:
                raise PicksError("pick %d: no shot %r in the index" % (n, e["shot"]))
            clip_name, start, end, label = shot.name, shot.start, shot.end, shot.key
        elif "clip" in e:
            clip_name, start, end, label = str(e["clip"]), None, None, str(e["clip"])
        else:
            raise PicksError("pick %d needs shot: or clip:" % n)
        row = store.clip_row(clip_name)
        if row is None:
            raise PicksError("pick %d: clip %r is not indexed" % (n, clip_name))
        rate = Fraction(row["fps_num"], row["fps_den"])
        total = to_frames(row["duration"], rate)
        a = to_frames(start, rate) if start is not None else 0
        b = to_frames(end, rate) if end is not None else total
        if "in" in e:
            a = parse_point(e["in"], rate) - (row["tc_start"] if ":" in str(e["in"]) and row["tc_start"] else 0)
        if "out" in e:
            b = parse_point(e["out"], rate) - (row["tc_start"] if ":" in str(e["out"]) and row["tc_start"] else 0)
        if "handles" in e:
            hnd = parse_point(e["handles"], rate)
            a, b = a - hnd, b + hnd
        a, b = max(0, a), min(total, b)
        if b <= a:
            raise PicksError("pick %d (%s): out point is not after in point" % (n, label))
        out.append(
            Pick(
                clip_name, label, row["path"], rate, row["width"], row["height"], total, row["tc_start"] or 0,
                bool(row["has_audio"]), row["audio_rate"] or 48000, row["audio_channels"] or 2, a, b,
            )
        )  # fmt: skip
    name = doc.get("name", "footage-finder picks") if isinstance(doc, dict) else "footage-finder picks"
    return str(name), out


def build(name: str, picks: List[Pick]) -> ET.ElementTree:
    root = ET.Element("fcpxml", version="1.9")
    res = ET.SubElement(root, "resources")
    formats = {}
    assets = {}
    next_id = [1]

    def rid() -> str:
        r = "r%d" % next_id[0]
        next_id[0] += 1
        return r

    for p in picks:
        fkey = (p.rate, p.width, p.height)
        if fkey not in formats:
            formats[fkey] = rid()
            ET.SubElement(
                res,
                "format",
                id=formats[fkey],
                frameDuration=rational(1, p.rate),
                width=str(p.width),
                height=str(p.height),
            )
    for p in picks:
        if p.path in assets:
            continue
        assets[p.path] = rid()
        attrs = dict(
            id=assets[p.path],
            name=p.name,
            start=rational(p.tc_start, p.rate),
            duration=rational(p.duration_frames, p.rate),
            hasVideo="1",
            format=formats[(p.rate, p.width, p.height)],
        )
        if p.has_audio:
            attrs.update(
                hasAudio="1", audioSources="1", audioChannels=str(p.audio_channels), audioRate=str(p.audio_rate)
            )
        asset = ET.SubElement(res, "asset", **attrs)
        ET.SubElement(asset, "media-rep", kind="original-media", src=Path(p.path).resolve().as_uri())

    seq_rate = picks[0].rate
    seq_fmt = formats[(picks[0].rate, picks[0].width, picks[0].height)]
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=name)
    project = ET.SubElement(event, "project", name=name)
    seq_frames = 0
    clips = []
    for p in picks:
        # place each pick on the sequence's frame grid
        dur_seq = to_frames((p.out_f - p.in_f) / float(p.rate), seq_rate)
        clips.append((p, seq_frames, dur_seq))
        seq_frames += dur_seq
    seq = ET.SubElement(
        project, "sequence", format=seq_fmt, duration=rational(seq_frames, seq_rate), tcStart="0s", tcFormat="NDF",
        audioLayout="stereo", audioRate="48k",
    )  # fmt: skip
    spine = ET.SubElement(seq, "spine")
    for p, offset, dur_seq in clips:
        ET.SubElement(
            spine, "asset-clip", ref=assets[p.path], name=p.label, offset=rational(offset, seq_rate),
            start=rational(p.tc_start + p.in_f, p.rate), duration=rational(dur_seq, seq_rate),
            format=formats[(p.rate, p.width, p.height)], tcFormat="NDF",
        )  # fmt: skip
    ET.indent(root)
    return ET.ElementTree(root)


def write(name: str, picks: List[Pick], out: Path) -> Path:
    tree = build(name, picks)
    with open(out, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n')
        tree.write(f, encoding="utf-8", xml_declaration=False)
        f.write(b"\n")
    return Path(out)
