"""Unit tests: no ffmpeg, no network, no models. Media calls are stubbed where needed."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from footage_finder import evaluate, fcpxml, media
from footage_finder.indexer import IndexConfig, Indexer, assign_transcript
from footage_finder.search import Searcher, fts_query, fuse
from footage_finder.store import Store, shot_text
from footage_finder.timecode import (
    format_timecode,
    nominal,
    parse_point,
    parse_rate,
    parse_timecode,
    rational,
    supports_drop_frame,
    to_frames,
)

PROJECT = Path(__file__).resolve().parents[1]
NTSC = Fraction(24000, 1001)

# ---- timecode


def test_nominal_rates():
    assert nominal(NTSC) == 24
    assert nominal(Fraction(30000, 1001)) == 30
    assert nominal(25) == 25


def test_parse_and_format_round_trip():
    assert parse_timecode("01:00:00:00", 24) == 86400
    assert parse_timecode("00:00:01;12", Fraction(30000, 1001)) == 42
    for frames in (0, 1, 23, 24, 86399, 86400 + 17):
        assert parse_timecode(format_timecode(frames, NTSC), NTSC) == frames


@pytest.mark.parametrize("bad", ["1:2:3", "00:00:00:24", "nope"])
def test_parse_timecode_rejects(bad):
    with pytest.raises(ValueError):
        parse_timecode(bad, 24)


DF30 = Fraction(30000, 1001)
DF60 = Fraction(60000, 1001)


def test_drop_frame_labels():
    # 29.97 DF: labels ;00 and ;01 vanish each minute except every tenth.
    assert format_timecode(1799, DF30, drop=True) == "00:00:59;29"
    assert format_timecode(1800, DF30, drop=True) == "00:01:00;02"
    assert format_timecode(17982, DF30, drop=True) == "00:10:00;00"
    assert format_timecode(107892, DF30, drop=True) == "01:00:00;00"
    assert parse_timecode("01:00:00;00", DF30) == 107892  # ';' means drop-frame
    assert parse_timecode("01:00:00:00", DF30) == 108000  # ':' means non-drop
    # 59.94 DF drops 4 labels a minute.
    assert format_timecode(3600, DF60, drop=True) == "00:01:00;04"
    assert parse_timecode("01:00:00;00", DF60) == 215784


def test_drop_frame_rejects_dropped_labels_and_wrong_rates():
    with pytest.raises(ValueError, match="dropped label"):
        parse_timecode("00:01:00;01", DF30)
    with pytest.raises(ValueError, match="dropped label"):
        parse_timecode("00:02:00;03", DF60)
    with pytest.raises(ValueError, match="29.97 or 59.94"):
        format_timecode(10, 25, drop=True)
    assert parse_timecode("00:00:01;12", NTSC) == 36  # ';' at 23.976 is just a separator


@pytest.mark.parametrize("rate", [DF30, DF60])
def test_drop_frame_round_trip_every_frame_of_eleven_minutes(rate):
    for frames in range(0, int(rate * 660) + 10):
        assert parse_timecode(format_timecode(frames, rate, drop=True), rate) == frames


def test_parse_rate_names():
    assert parse_rate("23.976") == NTSC
    assert parse_rate("29.97") == DF30
    assert parse_rate("59.94") == DF60
    assert parse_rate("25") == 25
    assert parse_rate(29.97) == DF30
    assert parse_rate("24000/1001") == NTSC
    assert supports_drop_frame(29.97) and not supports_drop_frame(NTSC) and not supports_drop_frame(30)


def test_parse_point_forms():
    assert parse_point(2, 24) == 48
    assert parse_point("1.5s", 24) == 36
    assert parse_point("30f", 24) == 30
    assert parse_point("00:00:01:00", 24) == 24
    assert parse_point("0.5", 24) == 12


def test_rational_times():
    assert rational(1, NTSC) == "1001/24000s"
    assert rational(48, Fraction(24)) == "2s"
    assert rational(0, Fraction(25)) == "0s"
    assert to_frames(1.0, NTSC) == 24


# ---- shot detection maths


def test_shots_from_cuts_drops_close_cuts_and_splits_long_takes():
    shots = media.shots_from_cuts([0.2, 3.0, 3.3, 9.8], 10.0, min_len=0.5, max_len=4.0)
    edges = [(s["start"], s["end"]) for s in shots]
    assert edges[0] == (0.0, 3.0)  # 0.2 is too close to the start, 3.3 to 3.0, 9.8 to the end
    assert [s["idx"] for s in shots] == list(range(len(shots)))
    assert shots[-1]["end"] == 10.0
    assert all(b - a <= 4.0 + 1e-6 for a, b in edges)
    assert len(shots) == 3  # 0-3, then 3-10 split into two halves


def test_shots_from_cuts_no_cuts():
    assert media.shots_from_cuts([], 5.0) == [{"idx": 0, "start": 0.0, "end": 5.0}]


def _scores(n, base=0.02, spikes=()):
    s = [(i / 24, base) for i in range(n)]
    for i, v in spikes:
        s[i] = (i / 24, v)
    return s


def test_pick_cuts_absolute_and_relative():
    scores = _scores(100, spikes=[(30, 0.5), (60, 0.12)])
    assert media.pick_cuts(scores) == [30 / 24, 60 / 24]


def test_pick_cuts_ignores_noise_and_first_frame():
    noisy = [(i / 24, 0.1 + 0.02 * (i % 3)) for i in range(100)]  # rain: high but flat
    noisy[0] = (0.0, 1.0)
    assert media.pick_cuts(noisy) == []


def test_keyframe_time_is_mid_shot():
    assert media.keyframe_time(2.0, 4.0) == 3.0
    assert media.keyframe_time(4.0, 4.0) is None


# ---- search pieces


def test_fts_query_quotes_and_drops_stopwords():
    assert fts_query('Show me the "beach" at sunset, beach!') == '"beach" OR "sunset"'
    assert fts_query("the of a") == ""
    assert fts_query("AND OR NOT near(") == '"not" OR "near"'


def test_fuse_rrf():
    fused = fuse([[1, 2, 3], [3, 1]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == 1 and set(ids) == {1, 2, 3}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_assign_transcript_by_midpoint():
    shots = [{"start": 0.0, "end": 3.0}, {"start": 3.0, "end": 6.0}]
    segs = [
        {"start": 0.5, "end": 1.5, "text": " hello "},
        {"start": 2.5, "end": 4.0, "text": "across"},  # midpoint 3.25 -> second shot
        {"start": 5.5, "end": 7.0, "text": "tail"},  # past the end -> last shot
    ]
    assert assign_transcript(shots, segs) == ["hello", "across tail"]


def test_shot_text():
    assert shot_text("A beach.", "") == "A beach."
    assert shot_text("A car.", " Turn left. ") == 'A car. Dialogue: "Turn left."'


# ---- store

PROBE = dict(
    duration=6.0, fps_num=24, fps_den=1, width=640, height=360, tc_start=0, has_audio=True, audio_rate=48000,
    audio_channels=2,
)  # fmt: skip


def _shots(*caps):
    return [
        {"idx": i, "start": 3.0 * i, "end": 3.0 * (i + 1), "keyframe": "", "caption": c, "transcript": ""}
        for i, c in enumerate(caps)
    ]


def test_store_save_replace_prune(tmp_path):
    st = Store(tmp_path / "ix")
    root = tmp_path / "drive"
    a, b = str(root / "a.mp4"), str(root / "b.mp4")
    st.save_clip(a, "a", "h1", PROBE, "p", _shots("a red car", "a blue boat"))
    st.save_clip(b, "b", "h2", PROBE, "p", _shots("a green field"))
    assert st.stats()["shots"] == 3
    st.save_clip(a, "a", "h3", PROBE, "p", _shots("a yellow taxi"))  # replace, not append
    assert st.stats()["shots"] == 2
    assert st.bm25('"car"', 10) == []
    assert len(st.bm25('"taxi"', 10)) == 1
    assert st.shot_by_key("a#0").caption == "a yellow taxi"
    assert st.shot_by_key("a#9") is None and st.shot_by_key("nohash") is None
    assert st.prune(root, [a]) == 1
    assert st.stats()["clips"] == 1 and st.bm25('"field"', 10) == []


def test_store_unique_name_and_errors(tmp_path):
    st = Store(tmp_path / "ix")
    st.save_clip("/d1/take.mov", "take", "abcdef12", PROBE, "p", _shots("x"))
    assert st.unique_name("take", "/d2/take.mov", "99887766") == "take~998877"
    assert st.unique_name("take", "/d1/take.mov", "abcdef12") == "take"
    st.mark_error("/d1/take.mov", "take", "", "boom")  # keeps the last good index
    assert st.stats() == dict(clips=1, errors=0, shots=1, vectors=0, hours=0.0)
    st.mark_error("/d3/bad.mov", "bad", "", "boom")
    assert st.stats()["errors"] == 1


class FakeEmbedder:
    name = "fake"

    def embed(self, texts, kind="document"):
        vocab = ["car", "boat", "field", "night"]
        return [[float(w in t.lower()) + 0.01 for w in vocab] for t in texts]


def test_searcher_modes_and_fallback(tmp_path):
    st = Store(tmp_path / "ix")
    st.save_clip("/d/a.mp4", "a", "h", PROBE, "p", _shots("a car at night", "a boat", "a field"))
    emb = FakeEmbedder()
    st.save_vectors(emb.name, [(sid, t, v) for (sid, t), v in zip(st.missing_vectors("fake"), emb.embed(
        [t for _, t in st.missing_vectors("fake")]))])  # fmt: skip
    assert st.missing_vectors("fake") == []
    s = Searcher(st, emb)
    assert s.search("boat", mode="bm25")[0].shot.key == "a#1"
    assert s.search("boat", mode="embed")[0].shot.key == "a#1"
    top = s.search("car night", mode="hybrid")[0]
    assert top.shot.key == "a#0" and top.bm25_rank == 1 and top.embed_rank == 1
    assert Searcher(st, None).search("boat")[0].bm25_rank == 1  # no embedder: BM25
    with pytest.raises(ValueError):
        Searcher(st, None).search("boat", mode="embed")
    with pytest.raises(ValueError):
        s.search("boat", mode="nope")


# ---- indexer resumability with counting stub providers


class Counter:
    def __init__(self, name="stub"):
        self.name = name
        self.calls = 0


class StubTranscriber(Counter):
    def transcribe(self, path, key=""):
        self.calls += 1
        return [{"start": 0.5, "end": 1.0, "text": "line from %s" % key}]


class StubCaptioner(Counter):
    def caption(self, image, key=""):
        self.calls += 1
        return "caption for %s" % key


@pytest.fixture
def fake_media(monkeypatch):
    calls = {"probe": 0, "cuts": 0, "grab": 0}

    def probe(path):
        calls["probe"] += 1
        return media.Probe(**PROBE)

    def detect_cuts(path, threshold=0.3):
        calls["cuts"] += 1
        return [3.0]

    def grab_frame(path, t, out, width=480):
        calls["grab"] += 1
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"jpg")
        return out

    monkeypatch.setattr(media, "probe", probe)
    monkeypatch.setattr(media, "detect_cuts", detect_cuts)
    monkeypatch.setattr(media, "grab_frame", grab_frame)
    return calls


def _drive(tmp_path, n=2):
    d = tmp_path / "drive"
    (d / ".hidden").mkdir(parents=True)
    for i in range(n):
        (d / ("take%d.mov" % i)).write_bytes(b"video %d" % i)
    (d / "notes.txt").write_text("not a video")
    (d / ".hidden" / "x.mov").write_bytes(b"skip")
    return d


def test_indexer_resumes_and_skips_unchanged(tmp_path, fake_media):
    d = _drive(tmp_path)
    st = Store(tmp_path / "ix")
    tr, cap = StubTranscriber(), StubCaptioner()
    res = Indexer(st, tr, cap, FakeEmbedder(), IndexConfig(), log=lambda m: None).run(d)
    assert len(res.indexed) == 2 and res.embedded == 4
    assert (tr.calls, cap.calls, fake_media["cuts"]) == (2, 4, 2)
    assert st.shot_by_key("take1#0").transcript == "line from take1"
    assert st.shot_by_key("take0#1").caption == "caption for take0#1"

    res = Indexer(st, tr, cap, FakeEmbedder(), IndexConfig(), log=lambda m: None).run(d)
    assert res.indexed == [] and len(res.skipped) == 2 and res.embedded == 0
    assert (tr.calls, cap.calls, fake_media["cuts"], fake_media["probe"]) == (2, 4, 2, 2)


def test_indexer_reruns_only_changed_stages(tmp_path, fake_media):
    d = _drive(tmp_path)
    st = Store(tmp_path / "ix")
    quiet = dict(log=lambda m: None)
    Indexer(st, StubTranscriber(), StubCaptioner(), None, **quiet).run(d)
    tr, cap = StubTranscriber(), StubCaptioner("other-captioner")
    res = Indexer(st, tr, cap, None, **quiet).run(d)
    assert len(res.indexed) == 2
    assert tr.calls == 0 and cap.calls == 4  # transcripts cached, captions re-run for the new model
    assert fake_media["cuts"] == 2  # shots cached too
    (d / "take0.mov").write_bytes(b"edited video")  # new content -> new hash -> everything re-runs
    tr2 = StubTranscriber()
    res = Indexer(st, tr2, cap, None, **quiet).run(d)
    assert res.indexed == [str((d / "take0.mov").resolve())] and tr2.calls == 1


def test_indexer_resumes_partial_captions(tmp_path, fake_media):
    d = _drive(tmp_path, n=1)
    st = Store(tmp_path / "ix")

    class Flaky(StubCaptioner):
        def caption(self, image, key=""):
            if key.endswith("#1"):
                raise RuntimeError("model crashed")
            return super().caption(image, key)

    flaky = Flaky()
    res = Indexer(st, None, flaky, None, log=lambda m: None).run(d)
    assert res.failed and flaky.calls == 1 and st.stats()["errors"] == 1
    good = StubCaptioner()
    res = Indexer(st, None, good, None, log=lambda m: None).run(d)
    assert len(res.indexed) == 1 and good.calls == 1  # shot 0's caption came from the cache
    assert st.stats() == dict(clips=1, errors=0, shots=2, vectors=0, hours=0.0)


def test_indexer_prunes_deleted_files(tmp_path, fake_media):
    d = _drive(tmp_path)
    st = Store(tmp_path / "ix")
    Indexer(st, None, None, None, log=lambda m: None).run(d)
    (d / "take1.mov").unlink()
    res = Indexer(st, None, None, None, log=lambda m: None).run(d)
    assert res.pruned == 1 and st.stats()["clips"] == 1


# ---- fcpxml


def _pick(name="a", rate=Fraction(24), in_f=0, out_f=48, tc=0, total=240, audio=True, path="/footage/a.mov"):
    return fcpxml.Pick(name, name + "#0", path, rate, 1920, 1080, total, tc, audio, 48000, 2, in_f, out_f)


def _times(value: str) -> Fraction:
    return Fraction(value[:-1])


def test_fcpxml_structure():
    picks = [
        _pick("a", in_f=24, out_f=72, tc=86400),
        _pick("b", rate=NTSC, in_f=10, out_f=58, path="/footage/b clip.mov", audio=False),
        _pick("a", in_f=100, out_f=124, tc=86400),
    ]
    root = fcpxml.build("Reel", picks).getroot()
    assert root.tag == "fcpxml" and root.get("version") == "1.9"
    formats = root.findall("resources/format")
    assert {f.get("frameDuration") for f in formats} == {"1/24s", "1001/24000s"}
    assets = root.findall("resources/asset")
    assert len(assets) == 2  # one asset per source file
    src = {a.get("name"): a.find("media-rep").get("src") for a in assets}
    assert src["b"] == "file:///footage/b%20clip.mov"
    assert assets[0].get("start") == "3600s" and assets[0].get("hasAudio") == "1"
    assert assets[1].get("hasAudio") is None
    clips = root.findall("library/event/project/sequence/spine/asset-clip")
    assert [c.get("name") for c in clips] == ["a#0", "b#0", "a#0"]
    offset = Fraction(0)
    for c in clips:  # back to back on the 24 fps sequence grid
        assert _times(c.get("offset")) == offset
        assert (_times(c.get("duration")) * 24).denominator == 1
        offset += _times(c.get("duration"))
    seq = root.find("library/event/project/sequence")
    assert _times(seq.get("duration")) == offset
    assert clips[0].get("start") == rational(86400 + 24, Fraction(24))  # tc_start honoured


def _store_with_clip(tmp_path, tc_start=0):
    st = Store(tmp_path / "ix")
    probe = dict(PROBE, duration=10.0, tc_start=tc_start)
    st.save_clip(str(tmp_path / "beach.mov"), "beach", "h", probe, "p", _shots("sea", "sand", "sun"))
    return st


def test_load_picks_handles_and_clamp(tmp_path):
    st = _store_with_clip(tmp_path, tc_start=24 * 3600)
    p = tmp_path / "picks.yaml"
    p.write_text(
        "name: Reel\npicks:\n"
        "  - shot: beach#0\n    handles: 12f\n"  # clamps at 0
        "  - beach#2\n"
        "  - clip: beach\n    in: 01:00:01:00\n    out: 4.5s\n"
    )
    name, picks = fcpxml.load_picks(p, st)
    assert name == "Reel"
    assert (picks[0].in_f, picks[0].out_f) == (0, 72 + 12)
    assert (picks[1].in_f, picks[1].out_f) == (144, 216)
    assert (picks[2].in_f, picks[2].out_f) == (24, 108)  # timecode in is relative to the clip's start TC
    out = fcpxml.write(name, picks, tmp_path / "reel.fcpxml")
    text = out.read_text()
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>')
    ET.fromstring(text.split("\n", 2)[2])


@pytest.mark.parametrize(
    "body, msg",
    [
        ("picks: []\n", "no picks"),
        ("picks:\n  - shot: nope#0\n", "no shot"),
        ("picks:\n  - clip: nope\n", "not indexed"),
        ("picks:\n  - {foo: 1}\n", "needs shot"),
        ("picks:\n  - {clip: beach, in: 5s, out: 2s}\n", "not after"),
    ],
)
def test_picks_errors(tmp_path, body, msg):
    st = _store_with_clip(tmp_path)
    p = tmp_path / "picks.yaml"
    p.write_text(body)
    with pytest.raises(fcpxml.PicksError, match=msg):
        fcpxml.load_picks(p, st)


# ---- eval set


def test_load_queries_from_the_real_eval_set():
    qs = evaluate.load_queries(PROJECT / "evals" / "queries.yaml", PROJECT / "samples" / "library.yaml")
    assert len(qs) == 30
    assert all(q.relevant for q in qs)
    beach = next(q for q in qs if q.q == "beach at sunset")
    assert all(k.startswith("beach") or k.startswith("sunset") for k in beach.relevant)


def test_load_queries_rejects_bad_labels(tmp_path):
    lib = tmp_path / "lib.yaml"
    lib.write_text("clips:\n  - name: a\n    shots:\n      - {tags: [x]}\n")
    q = tmp_path / "q.yaml"
    q.write_text("queries:\n  - {q: y, need: [y]}\n")
    with pytest.raises(ValueError, match="matches no shot"):
        evaluate.load_queries(q, lib)
    q.write_text("queries:\n  - {q: x, need: [x], relevant: ['b#0']}\n")
    with pytest.raises(ValueError, match="unknown shots"):
        evaluate.load_queries(q, lib)


def test_eval_metrics(tmp_path):
    st = Store(tmp_path / "ix")
    st.save_clip("/d/a.mp4", "a", "h", PROBE, "p", _shots("a car", "a boat", "a car and a boat"))
    qs = [evaluate.Query("car", ["a#0", "a#2"]), evaluate.Query("boat", ["a#1"]), evaluate.Query("plane", ["a#0"])]
    res = evaluate.run(qs, Searcher(st, None), ["bm25"], k=10)["bm25"]
    assert res["recall@10"] == pytest.approx(round(2 / 3, 3))
    assert res["hit@10"] == pytest.approx(round(2 / 3, 3))
    assert "| bm25 |" in evaluate.report({"bm25": res})
