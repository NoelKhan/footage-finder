"""A static, self-contained HTML grid of search results (thumbnails inlined as data URIs)."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import List

from .search import Hit
from .timecode import format_timecode, to_frames
from fractions import Fraction

CSS = """
body{font:14px/1.4 system-ui,sans-serif;margin:24px;background:#111;color:#eee}
h1{font-size:18px;font-weight:600}.meta{color:#999;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}
.card{background:#1c1c1c;border-radius:8px;overflow:hidden}
.card img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover;background:#000}
.body{padding:8px 10px}.key{font-family:ui-monospace,monospace;font-size:12px;color:#8cf}
.tc{font-family:ui-monospace,monospace;font-size:12px;color:#bbb}
.cap{margin-top:4px}.tr{margin-top:4px;color:#cda;font-style:italic}
.path{color:#777;font-size:11px;word-break:break-all;margin-top:4px}
"""


def shot_timecodes(hit: Hit) -> str:
    s = hit.shot
    rate = Fraction(s.fps_num, s.fps_den)
    a = s.tc_start + to_frames(s.start, rate)
    b = s.tc_start + to_frames(s.end, rate)
    return "%s - %s" % (format_timecode(a, rate), format_timecode(b, rate))


def _thumb(store_root: Path, rel: str) -> str:
    p = Path(store_root) / rel
    if not rel or not p.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()


def render(query: str, mode: str, hits: List[Hit], store_root: Path) -> str:
    cards = []
    for rank, h in enumerate(hits, 1):
        s = h.shot
        tr = '<div class="tr">"%s"</div>' % html.escape(s.transcript) if s.transcript else ""
        cards.append(
            '<div class="card"><img alt="" src="%s"><div class="body">'
            '<div class="key">%d. %s</div><div class="tc">%s</div>'
            '<div class="cap">%s</div>%s<div class="path">%s</div></div></div>'
            % (
                _thumb(store_root, s.keyframe),
                rank,
                html.escape(s.key),
                shot_timecodes(h),
                html.escape(s.caption or "(no caption)"),
                tr,
                html.escape(s.path),
            )
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>footage-finder: %s</title><style>%s</style></head><body>"
        '<h1>%s</h1><div class="meta">%d shot(s), %s ranking. Add a shot\'s key to picks.yaml to export it.</div>'
        '<div class="grid">%s</div></body></html>\n'
        % (html.escape(query), CSS, html.escape(query), len(hits), mode, "".join(cards))
    )
