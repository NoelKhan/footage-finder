"""ff: index a footage drive, search it, export picks to FCPXML, measure retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__, evaluate, fcpxml, html, providers
from .indexer import IndexConfig, Indexer
from .search import MODES, Searcher
from .store import Store, shot_text

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_QUERIES = PROJECT / "evals" / "queries.yaml"
DEFAULT_LIBRARY = PROJECT / "samples" / "library.yaml"


def eprint(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def fixture_providers(d: Path):
    d = Path(d)
    return (
        providers.FixtureTranscriber(d / "transcripts.json"),
        providers.FixtureCaptioner(d / "captions.json"),
        providers.FixtureEmbedder(d / "embeddings.json"),
    )


def live_embedder(a, store: Optional[Store] = None):
    if getattr(a, "fixtures", None):
        return providers.FixtureEmbedder(Path(a.fixtures) / "embeddings.json")
    client = providers.Ollama(a.ollama)
    model = a.embed_model
    if store is not None and not model:
        stored = store.vector_models()
        model = stored[0] if stored else None
    if not model or not client.available():
        return None
    return providers.OllamaEmbedder(model, client)


def cmd_index(a) -> int:
    store = Store(Path(a.store))
    if a.fixtures:
        tr, cap, emb = fixture_providers(Path(a.fixtures))
    else:
        client = providers.Ollama(a.ollama)
        need_ollama = not (a.no_caption and a.no_embed)
        if need_ollama and not client.available():
            eprint("Ollama is not reachable at %s. Start it, or pass --no-caption --no-embed." % a.ollama)
            return 2
        for flag, model in (("no_caption", a.caption_model), ("no_embed", a.embed_model or "nomic-embed-text")):
            if not getattr(a, flag) and not client.has_model(model):
                eprint("Ollama has no %s model: ollama pull %s (or pass --%s)" % (model, model, flag.replace("_", "-")))
                return 2
        tr = None if a.no_transcribe else providers.WhisperTranscriber(a.whisper, a.models_dir, a.language)
        cap = None if a.no_caption else providers.OllamaCaptioner(a.caption_model, client)
        emb = None if a.no_embed else providers.OllamaEmbedder(a.embed_model or "nomic-embed-text", client)
    if a.no_transcribe:
        tr = None
    if a.no_caption:
        cap = None
    if a.no_embed:
        emb = None
    cfg = IndexConfig(threshold=a.threshold, max_shot=a.max_shot, limit=a.limit)
    res = Indexer(store, tr, cap, emb, cfg).run(Path(a.dir))
    st = store.stats()
    eprint(
        "indexed %d, unchanged %d, failed %d, pruned %d, embedded %d in %.1fs; index holds %d clips, %d shots"
        % (
            len(res.indexed),
            len(res.skipped),
            len(res.failed),
            res.pruned,
            res.embedded,
            res.seconds,
            st["clips"],
            st["shots"],
        )
    )
    return 1 if res.failed else 0


def cmd_search(a) -> int:
    store = Store(Path(a.store))
    emb = None if a.mode == "bm25" else live_embedder(a, store)
    s = Searcher(store, emb)
    mode = a.mode
    if mode != "bm25" and not s.can_embed():
        if mode == "embed":
            eprint("no usable embeddings (is Ollama running and the index embedded?)")
            return 2
        eprint("note: embeddings unavailable, ranking with BM25 only")
        mode = "bm25"
    try:
        hits = s.search(a.query, k=a.k, mode=mode)
    except providers.ProviderError as e:
        eprint("embedding the query failed (%s); falling back to BM25" % e)
        mode = "bm25"
        hits = s.search(a.query, k=a.k, mode=mode)
    if a.json:
        print(
            json.dumps(
                [
                    {
                        "key": h.shot.key, "path": h.shot.path, "start": h.shot.start, "end": h.shot.end,
                        "timecode": html.shot_timecodes(h), "caption": h.shot.caption, "transcript": h.shot.transcript,
                        "score": h.score, "bm25_rank": h.bm25_rank, "embed_rank": h.embed_rank,
                        "keyframe": str(Path(a.store) / h.shot.keyframe),
                    }
                    for h in hits
                ],
                indent=1,
            )
        )  # fmt: skip
    else:
        for i, h in enumerate(hits, 1):
            print("%2d. %-28s %s  %s" % (i, h.shot.key, html.shot_timecodes(h), (h.shot.caption or "")[:70]))
            if h.shot.transcript:
                print('    "%s"' % h.shot.transcript[:90])
        if not hits:
            print("no matches")
    if a.html:
        Path(a.html).write_text(html.render(a.query, mode, hits, Path(a.store)))
        eprint("wrote %s" % a.html)
    return 0


def cmd_export(a) -> int:
    store = Store(Path(a.store))
    try:
        name, picks = fcpxml.load_picks(Path(a.picks), store)
    except fcpxml.PicksError as e:
        eprint("error: %s" % e)
        return 2
    out = Path(a.out or Path(a.picks).with_suffix(".fcpxml"))
    fcpxml.write(a.name or name, picks, out)
    eprint("wrote %s (%d pick(s)); in Resolve: File > Import > Timeline" % (out, len(picks)))
    return 0


def cmd_eval(a) -> int:
    store = Store(Path(a.store))
    queries = evaluate.load_queries(Path(a.queries), Path(a.library))
    emb = live_embedder(a, store)
    s = Searcher(store, emb)
    modes = ["bm25", "embed", "hybrid"] if s.can_embed() else ["bm25"]
    if len(modes) == 1:
        eprint("note: no embeddings available, reporting BM25 only")
    results = evaluate.run(queries, s, modes, k=a.k)
    text = evaluate.report(results, k=a.k)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
        Path(a.out).with_suffix(".json").write_text(json.dumps(results, indent=1) + "\n")
    rc = 0
    for gate in a.min_recall or []:
        mode, _, value = gate.partition("=")
        got = results.get(mode, {}).get("recall@%d" % a.k)
        if got is None or got < float(value):
            eprint("FAIL: %s recall@%d %s < %s" % (mode, a.k, got, value))
            rc = 1
    return rc


def cmd_fixtures(a) -> int:
    """Record captions, transcripts and embeddings from a live index of the sample library."""
    store = Store(Path(a.store))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    captions, transcripts = {}, {}
    for row in store.db.execute("SELECT id, path, name, hash FROM clips WHERE status = 'done' ORDER BY name"):
        stem = Path(row["path"]).stem
        tdoc = store.root / "cache" / row["hash"] / "transcript.json"
        transcripts[stem] = json.loads(tdoc.read_text())["segments"] if tdoc.exists() else []
        for s in store.db.execute("SELECT idx, caption FROM shots WHERE clip_id = ? ORDER BY idx", (row["id"],)):
            captions["%s#%d" % (stem, s["idx"])] = s["caption"]
    (out / "captions.json").write_text(json.dumps(captions, indent=1, sort_keys=True) + "\n")
    (out / "transcripts.json").write_text(json.dumps(transcripts, indent=1, sort_keys=True) + "\n")
    emb = live_embedder(a, store)
    if emb is None:
        eprint("no live embedder; wrote captions and transcripts only")
        return 1
    rec = providers.RecordingEmbedder(emb)
    docs = sorted({shot_text(s.caption, s.transcript) for s in store.shots()} - {""})
    rec.embed(docs, "document")
    qs = [q.q for q in evaluate.load_queries(Path(a.queries), Path(a.library))] + list(a.extra_query or [])
    rec.embed(qs, "query")
    rec.dump(out / "embeddings.json", merge=False)
    eprint(
        "wrote %d captions, %d transcripts, %d doc + %d query vectors to %s"
        % (len(captions), len(transcripts), len(docs), len(qs), out)
    )
    return 0


def cmd_sample(a) -> int:
    from . import sample

    return sample.main([a.out] + list(a.clips))


def cmd_stats(a) -> int:
    print(json.dumps(Store(Path(a.store)).stats(), indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ff", description=__doc__)
    p.add_argument("--version", action="version", version="footage-finder %s" % __version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, embed=True):
        sp.add_argument("--store", default=".ff", help="index folder (default ./.ff)")
        sp.add_argument("--fixtures", help="replay recorded captions/transcripts/embeddings from this folder")
        sp.add_argument("--ollama", default=providers.DEFAULT_OLLAMA, help="Ollama URL")
        if embed:
            sp.add_argument("--embed-model", default=None, help="embedding model (default: what the index used)")

    sp = sub.add_parser("index", help="index every video under DIR (resumable)")
    sp.add_argument("dir")
    common(sp)
    sp.add_argument("--whisper", default="base", help="faster-whisper model (tiny, base, small, ...)")
    sp.add_argument("--language", default=None, help="force the transcript language, e.g. en")
    sp.add_argument("--models-dir", default=None, help="where Whisper weights are downloaded")
    sp.add_argument("--caption-model", default="moondream", help="Ollama vision model (default moondream)")
    sp.add_argument("--no-transcribe", action="store_true")
    sp.add_argument("--no-caption", action="store_true")
    sp.add_argument("--no-embed", action="store_true")
    sp.add_argument("--threshold", type=float, default=0.3, help="ffmpeg scene-change threshold (default 0.3)")
    sp.add_argument("--max-shot", type=float, default=20.0, help="split shots longer than this many seconds")
    sp.add_argument("--limit", type=int, help="index only the first N files (no pruning)")
    sp.set_defaults(fn=cmd_index)

    sp = sub.add_parser("search", help="find shots")
    sp.add_argument("query")
    common(sp)
    sp.add_argument("-k", type=int, default=10)
    sp.add_argument("--mode", choices=MODES, default="hybrid")
    sp.add_argument("--html", help="also write a thumbnail grid to this HTML file")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("export", help="picks.yaml -> FCPXML for Resolve")
    sp.add_argument("picks")
    sp.add_argument("--store", default=".ff")
    sp.add_argument("-o", "--out")
    sp.add_argument("--name", help="timeline name (default: picks.yaml name)")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("eval", help="recall@k for bm25, embed and hybrid ranking")
    common(sp)
    sp.add_argument("--queries", default=str(DEFAULT_QUERIES))
    sp.add_argument("--library", default=str(DEFAULT_LIBRARY))
    sp.add_argument("-k", type=int, default=10)
    sp.add_argument("--out", help="write the markdown report (and a .json beside it)")
    sp.add_argument("--min-recall", action="append", metavar="MODE=VALUE", help="fail below this recall")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("fixtures", help="record CI fixtures from a live index of the sample")
    common(sp)
    sp.add_argument("--out", default=str(PROJECT / "fixtures"))
    sp.add_argument("--queries", default=str(DEFAULT_QUERIES))
    sp.add_argument("--library", default=str(DEFAULT_LIBRARY))
    sp.add_argument("--extra-query", action="append", help="also record this query's vector")
    sp.set_defaults(fn=cmd_fixtures)

    sp = sub.add_parser("sample", help="render the synthetic sample library")
    sp.add_argument("out")
    sp.add_argument("clips", nargs="*")
    sp.set_defaults(fn=cmd_sample)

    sp = sub.add_parser("stats", help="index counts")
    sp.add_argument("--store", default=".ff")
    sp.set_defaults(fn=cmd_stats)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (providers.ProviderError, ValueError, OSError) as e:
        eprint("error: %s" % e)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
