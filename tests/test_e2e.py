"""End to end on the synthetic sample: needs ffmpeg, no network and no models (fixtures replay
the recorded captions, transcripts and embeddings).

Set FF_SAMPLE_DIR to reuse an already rendered sample (ci/run.sh renders it once per run).
"""

from __future__ import annotations

import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from footage_finder import cli, media, sample

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT / "fixtures"

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or Path("/usr/local/bin/ffmpeg").exists()), reason="ffmpeg not installed"
)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    given = os.environ.get("FF_SAMPLE_DIR")
    if given and (Path(given) / "manifest.json").exists():
        return Path(given)
    out = tmp_path_factory.mktemp("sample")
    sample.render(out)
    return out


@pytest.fixture(scope="module")
def store(library, tmp_path_factory):
    st = tmp_path_factory.mktemp("store")
    assert cli.main(["index", str(library), "--store", str(st), "--fixtures", str(FIXTURES)]) == 0
    return st


def test_cut_detection_matches_ground_truth(library):
    manifest = json.loads((library / "manifest.json").read_text())
    assert len(manifest) == 20
    misses = []
    for name, clip in sorted(manifest.items()):
        truth = [s["start_frame"] for s in clip["shots"][1:]]
        got = [round(t * clip["fps"]) for t in media.detect_cuts(library / clip["file"])]
        if len(got) != len(truth) or any(abs(a - b) > 1 for a, b in zip(got, truth)):
            misses.append((name, truth, got))
    assert misses == []
    assert sum(len(c["shots"]) for c in manifest.values()) == 49


def test_index_is_complete_and_resumable(library, store, capsys):
    stats = json.loads(_run(capsys, ["stats", "--store", str(store)]))
    assert stats["clips"] == 20 and stats["shots"] == 49 and stats["vectors"] == 49 and stats["errors"] == 0
    assert cli.main(["index", str(library), "--store", str(store), "--fixtures", str(FIXTURES)]) == 0
    assert "indexed 0, unchanged 20" in capsys.readouterr().err


def test_eval_gate(store, tmp_path, capsys):
    out = tmp_path / "eval.md"
    args = ["eval", "--store", str(store), "--fixtures", str(FIXTURES), "--out", str(out)]
    assert cli.main(args + ["--min-recall", "hybrid=0.8", "--min-recall", "bm25=0.75"]) == 0
    results = json.loads(out.with_suffix(".json").read_text())
    assert set(results) == {"bm25", "embed", "hybrid"}
    assert results["hybrid"]["recall@10"] >= results["bm25"]["recall@10"]
    capsys.readouterr()
    assert cli.main(args + ["--min-recall", "hybrid=0.99"]) == 1


def test_search_json_and_html(store, tmp_path, capsys):
    page = tmp_path / "grid.html"
    hits = json.loads(
        _run(capsys, ["search", "beach at sunset", "--store", str(store), "--fixtures", str(FIXTURES), "--json",
                      "--html", str(page)])  # fmt: skip
    )
    assert hits and all(h["key"].count("#") == 1 for h in hits)
    assert any(h["key"].startswith("beach") for h in hits[:3])
    assert all(Path(h["keyframe"]).exists() for h in hits)
    text = page.read_text()
    assert text.count("data:image/jpeg;base64,") == len(hits)
    bm25 = _run(capsys, ["search", "campfire", "--store", str(store), "--mode", "bm25"])
    assert bm25.startswith(" 1. ")


def test_export_fcpxml(store, library, tmp_path, capsys):
    hits = json.loads(_run(capsys, ["search", "kitchen", "--store", str(store), "--mode", "bm25", "--json", "-k", "3"]))
    picks = tmp_path / "picks.yaml"
    picks.write_text(
        "name: Kitchen picks\npicks:\n"
        + "".join("  - shot: %s\n    handles: 6f\n" % h["key"] for h in hits)
        + "  - clip: beach_morning\n    in: 1s\n    out: 2.5s\n"
    )
    assert cli.main(["export", str(picks), "--store", str(store)]) == 0
    root = ET.fromstring(picks.with_suffix(".fcpxml").read_text().split("\n", 2)[2])
    clips = root.findall("library/event/project/sequence/spine/asset-clip")
    assert len(clips) == len(hits) + 1
    for a in root.findall("resources/asset"):
        src = a.find("media-rep").get("src")
        assert src.startswith("file://") and Path(src[len("file://") :]).exists()
    bad = tmp_path / "bad.yaml"
    bad.write_text("picks:\n  - shot: nope#3\n")
    assert cli.main(["export", str(bad), "--store", str(store)]) == 2


def _run(capsys, argv) -> str:
    capsys.readouterr()
    assert cli.main(argv) == 0
    return capsys.readouterr().out
