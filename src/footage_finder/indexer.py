"""`ff index DIR`: shots, keyframes, transcripts and captions per clip, cached by content hash.

Each stage writes its result under <store>/cache/<hash>/ as soon as it finishes (captions after
every shot), so an interrupted run picks up where it stopped and an unchanged clip costs one
hash and one database lookup. A clip is written to the index in one transaction, only when all
of its stages are done.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from . import media
from .store import Store

Log = Callable[[str], None]


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@dataclass
class IndexConfig:
    threshold: float = 0.3
    max_shot: float = 20.0
    thumb_width: int = 480
    prune: bool = True
    limit: Optional[int] = None


@dataclass
class IndexResult:
    indexed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    pruned: int = 0
    embedded: int = 0
    seconds: float = 0.0


def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)


def assign_transcript(shots: List[dict], segments: List[dict]) -> List[str]:
    """Each segment goes to the shot holding its midpoint."""
    texts: List[List[str]] = [[] for _ in shots]
    for seg in segments:
        mid = (float(seg["start"]) + float(seg["end"])) / 2
        for i, s in enumerate(shots):
            last = i == len(shots) - 1
            if s["start"] <= mid < s["end"] or (last and mid >= s["start"]):
                texts[i].append(seg["text"].strip())
                break
    return [" ".join(t) for t in texts]


class Indexer:
    def __init__(self, store: Store, transcriber=None, captioner=None, embedder=None, config=None, log: Log = _stderr):
        self.store = store
        self.transcriber, self.captioner, self.embedder = transcriber, captioner, embedder
        self.config = config or IndexConfig()
        self.log = log

    @property
    def providers(self) -> str:
        names = [getattr(p, "name", "none") if p else "none" for p in (self.transcriber, self.captioner)]
        return "transcribe=%s caption=%s" % tuple(names)

    def run(self, root: Path) -> IndexResult:
        t0 = time.time()
        res = IndexResult()
        root = Path(root).resolve()
        videos = media.find_videos(root)
        if self.config.limit:
            videos = videos[: self.config.limit]
        self.log("found %d video file(s) under %s" % (len(videos), root))
        for n, path in enumerate(videos, 1):
            label = "[%d/%d] %s" % (n, len(videos), path.name)
            try:
                if self.index_clip(path, label):
                    res.indexed.append(str(path))
                else:
                    res.skipped.append(str(path))
            except KeyboardInterrupt:
                self.log("interrupted: finished stages are cached; run the same command to resume")
                raise
            except Exception as e:  # one bad file must not stop an overnight run
                self.log("%s: FAILED %s" % (label, e))
                res.failed.append(str(path))
                self.store.mark_error(str(path), path.stem, "", str(e)[:500])
        if self.config.prune and root.is_dir() and not self.config.limit:
            res.pruned = self.store.prune(root, [str(v) for v in videos])
        if self.embedder is not None:
            res.embedded = self.embed_missing()
        res.seconds = round(time.time() - t0, 1)
        return res

    def index_clip(self, path: Path, label: str) -> bool:  # noqa: C901 - one cached stage after another
        path = path.resolve()
        h = media.content_hash(path)
        row = self.store.clip_by_path(str(path))
        if row is not None and row["hash"] == h and row["status"] == "done" and row["providers"] == self.providers:
            return False
        cache = self.store.root / "cache" / h
        cache.mkdir(parents=True, exist_ok=True)
        name = self.store.unique_name(path.stem, str(path), h)

        probe = _read(cache / "probe.json")
        if probe is None:
            probe = media.probe(path).to_dict()
            _write(cache / "probe.json", probe)

        shots_doc = _read(cache / "shots.json")
        cfg = {"threshold": self.config.threshold, "max_shot": self.config.max_shot}
        if shots_doc is None or shots_doc.get("config") != cfg:
            cuts = media.detect_cuts(path, self.config.threshold)
            shots_doc = {
                "config": cfg,
                "shots": media.shots_from_cuts(cuts, probe["duration"], max_len=self.config.max_shot),
            }
            _write(cache / "shots.json", shots_doc)
        shots = shots_doc["shots"]
        self.log("%s: %d shot(s), %.1fs" % (label, len(shots), probe["duration"]))

        for s in shots:
            thumb = self.store.root / "thumbs" / ("%s_%03d.jpg" % (h, s["idx"]))
            if not thumb.exists():
                media.grab_frame(path, media.keyframe_time(s["start"], s["end"]) or 0.0, thumb, self.config.thumb_width)
            s["keyframe"] = "thumbs/" + thumb.name

        texts = [""] * len(shots)
        if self.transcriber is not None and probe["has_audio"]:
            tdoc = _read(cache / "transcript.json")
            if tdoc is None or tdoc.get("model") != self.transcriber.name:
                segs = self.transcriber.transcribe(path, key=path.stem)
                tdoc = {"model": self.transcriber.name, "segments": segs}
                _write(cache / "transcript.json", tdoc)
            texts = assign_transcript(shots, tdoc["segments"])

        captions = [""] * len(shots)
        if self.captioner is not None:
            cdoc = _read(cache / "captions.json")
            if cdoc is None or cdoc.get("model") != self.captioner.name:
                cdoc = {"model": self.captioner.name, "captions": {}}
            for s in shots:
                k = str(s["idx"])
                if k not in cdoc["captions"]:
                    cdoc["captions"][k] = self.captioner.caption(
                        self.store.root / s["keyframe"], key="%s#%d" % (path.stem, s["idx"])
                    )
                    _write(cache / "captions.json", cdoc)
            captions = [cdoc["captions"][str(s["idx"])] for s in shots]

        for s, tr, cap in zip(shots, texts, captions):
            s["transcript"], s["caption"] = tr, cap
        self.store.save_clip(str(path), name, h, probe, self.providers, shots)
        return True

    def embed_missing(self, batch: int = 64) -> int:
        todo = self.store.missing_vectors(self.embedder.name)
        for i in range(0, len(todo), batch):
            part = todo[i : i + batch]
            vecs = self.embedder.embed([t for _, t in part], "document")
            self.store.save_vectors(self.embedder.name, [(sid, t, v) for (sid, t), v in zip(part, vecs)])
            self.log("embedded %d/%d shot(s)" % (min(i + batch, len(todo)), len(todo)))
        return len(todo)
