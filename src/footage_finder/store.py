"""The index: one SQLite file with clips, shots, an FTS5 table for BM25 and float32 vectors."""

from __future__ import annotations

import sqlite3
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  hash TEXT NOT NULL,
  duration REAL, fps_num INTEGER, fps_den INTEGER, width INTEGER, height INTEGER,
  tc_start INTEGER DEFAULT 0, has_audio INTEGER, audio_rate INTEGER, audio_channels INTEGER,
  providers TEXT, status TEXT, error TEXT, indexed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS shots (
  id INTEGER PRIMARY KEY,
  clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  start REAL NOT NULL, "end" REAL NOT NULL,
  keyframe TEXT, caption TEXT DEFAULT '', transcript TEXT DEFAULT '',
  UNIQUE (clip_id, idx)
);
CREATE VIRTUAL TABLE IF NOT EXISTS shots_fts USING fts5(caption, transcript, name, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS vectors (
  shot_id INTEGER PRIMARY KEY REFERENCES shots(id) ON DELETE CASCADE,
  model TEXT NOT NULL, text TEXT NOT NULL, vec BLOB NOT NULL
);
"""


@dataclass
class Shot:
    id: int
    clip_id: int
    idx: int
    start: float
    end: float
    keyframe: str
    caption: str
    transcript: str
    name: str
    path: str
    fps_num: int
    fps_den: int
    tc_start: int

    @property
    def key(self) -> str:
        return "%s#%d" % (self.name, self.idx)


SHOT_COLUMNS = (
    's.id, s.clip_id, s.idx, s.start, s."end", s.keyframe, s.caption, s.transcript, '
    "c.name, c.path, c.fps_num, c.fps_den, c.tc_start"
)


def shot_text(caption: str, transcript: str) -> str:
    text = caption.strip()
    if transcript.strip():
        text += ' Dialogue: "%s"' % transcript.strip()
    return text


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "thumbs").mkdir(exist_ok=True)
        (self.root / "cache").mkdir(exist_ok=True)
        self.db = sqlite3.connect(str(self.root / "index.db"))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # clips

    def clip_by_path(self, path: str) -> Optional[sqlite3.Row]:
        return self.db.execute("SELECT * FROM clips WHERE path = ?", (path,)).fetchone()

    def unique_name(self, stem: str, path: str, h: str) -> str:
        row = self.db.execute("SELECT path FROM clips WHERE name = ? AND path != ?", (stem, path)).fetchone()
        return stem if row is None else "%s~%s" % (stem, h[:6])

    def save_clip(self, path: str, name: str, h: str, probe: dict, providers: str, shots: List[dict]) -> int:
        """Replace a clip and its shots in one transaction."""
        with self.db:
            old = self.clip_by_path(path)
            if old is not None:
                self._delete_clip(old["id"])
            cur = self.db.execute(
                "INSERT INTO clips (path, name, hash, duration, fps_num, fps_den, width, height, tc_start, "
                "has_audio, audio_rate, audio_channels, providers, status) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?, 'done')",
                (
                    path, name, h, probe["duration"], probe["fps_num"], probe["fps_den"], probe["width"],
                    probe["height"], probe["tc_start"], int(probe["has_audio"]), probe["audio_rate"],
                    probe["audio_channels"], providers,
                ),
            )  # fmt: skip
            clip_id = int(cur.lastrowid or 0)
            for s in shots:
                cur = self.db.execute(
                    'INSERT INTO shots (clip_id, idx, start, "end", keyframe, caption, transcript) VALUES (?,?,?,?,?,?,?)',
                    (clip_id, s["idx"], s["start"], s["end"], s["keyframe"], s["caption"], s["transcript"]),
                )
                self.db.execute(
                    "INSERT INTO shots_fts (rowid, caption, transcript, name) VALUES (?,?,?,?)",
                    (cur.lastrowid, s["caption"], s["transcript"], name.replace("_", " ")),
                )
        return clip_id

    def mark_error(self, path: str, name: str, h: str, error: str) -> None:
        with self.db:
            old = self.clip_by_path(path)
            if old is not None and old["status"] == "done":
                return  # keep the last good index of a clip that now fails
            if old is not None:
                self._delete_clip(old["id"])
            self.db.execute(
                "INSERT INTO clips (path, name, hash, status, error) VALUES (?,?,?, 'error', ?)", (path, name, h, error)
            )

    def _delete_clip(self, clip_id: int) -> None:
        ids = [r[0] for r in self.db.execute("SELECT id FROM shots WHERE clip_id = ?", (clip_id,))]
        self.db.executemany("DELETE FROM shots_fts WHERE rowid = ?", [(i,) for i in ids])
        self.db.execute("DELETE FROM clips WHERE id = ?", (clip_id,))

    def prune(self, root: Path, keep: Iterable[str]) -> int:
        keep = set(keep)
        prefix = str(Path(root).resolve())
        gone = [
            r["id"]
            for r in self.db.execute("SELECT id, path FROM clips")
            if (r["path"] == prefix or r["path"].startswith(prefix + "/")) and r["path"] not in keep
        ]
        with self.db:
            for cid in gone:
                self._delete_clip(cid)
        return len(gone)

    # shots

    def shots(self, ids: Optional[List[int]] = None) -> List[Shot]:
        sql = "SELECT %s FROM shots s JOIN clips c ON c.id = s.clip_id" % SHOT_COLUMNS
        if ids is None:
            rows = self.db.execute(sql + " ORDER BY c.name, s.idx").fetchall()
            return [Shot(*r) for r in rows]
        if not ids:
            return []
        rows = self.db.execute(sql + " WHERE s.id IN (%s)" % ",".join("?" * len(ids)), ids).fetchall()
        by_id = {r[0]: Shot(*r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def shot_by_key(self, key: str) -> Optional[Shot]:
        name, _, idx = key.rpartition("#")
        if not name or not idx.isdigit():
            return None
        row = self.db.execute(
            "SELECT %s FROM shots s JOIN clips c ON c.id = s.clip_id WHERE c.name = ? AND s.idx = ?" % SHOT_COLUMNS,
            (name, int(idx)),
        ).fetchone()
        return Shot(*row) if row else None

    def clip_row(self, name: str) -> Optional[sqlite3.Row]:
        return self.db.execute("SELECT * FROM clips WHERE name = ? AND status = 'done'", (name,)).fetchone()

    def bm25(self, match: str, limit: int) -> List[Tuple[int, float]]:
        """FTS5 BM25, best first; captions weigh a little more than dialogue, clip names least."""
        if not match:
            return []
        rows = self.db.execute(
            "SELECT rowid, bm25(shots_fts, 1.2, 1.0, 0.5) AS score FROM shots_fts WHERE shots_fts MATCH ? "
            "ORDER BY score LIMIT ?",
            (match, limit),
        ).fetchall()
        return [(int(r[0]), -float(r[1])) for r in rows]

    # vectors

    def missing_vectors(self, model: str) -> List[Tuple[int, str]]:
        rows = self.db.execute(
            "SELECT s.id, s.caption, s.transcript, v.model, v.text FROM shots s LEFT JOIN vectors v ON v.shot_id = s.id"
        ).fetchall()
        out = []
        for sid, cap, tr, vmodel, vtext in rows:
            text = shot_text(cap or "", tr or "")
            if text and (vmodel != model or vtext != text):
                out.append((int(sid), text))
        return out

    def save_vectors(self, model: str, items: List[Tuple[int, str, List[float]]]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO vectors (shot_id, model, text, vec) VALUES (?,?,?,?)",
                [(sid, model, text, array("f", vec).tobytes()) for sid, text, vec in items],
            )

    def vectors(self, model: str) -> Dict[int, array]:
        out = {}
        for sid, blob in self.db.execute("SELECT shot_id, vec FROM vectors WHERE model = ?", (model,)):
            a = array("f")
            a.frombytes(blob)
            out[int(sid)] = a
        return out

    def vector_models(self) -> List[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT model FROM vectors")]

    def stats(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "clips": one("SELECT COUNT(*) FROM clips WHERE status = 'done'"),
            "errors": one("SELECT COUNT(*) FROM clips WHERE status = 'error'"),
            "shots": one("SELECT COUNT(*) FROM shots"),
            "vectors": one("SELECT COUNT(*) FROM vectors"),
            "hours": round((one("SELECT COALESCE(SUM(duration), 0) FROM clips") or 0) / 3600, 2),
        }
