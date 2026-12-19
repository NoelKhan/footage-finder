# Roadmap

## Now (v1)

- `ff index DIR`: resumable, content-hash cache per stage, adaptive scene-cut detection with
  ffmpeg, one keyframe per shot, faster-whisper transcripts, moondream captions, nomic
  embeddings, all local (Ollama).
- `ff search`: SQLite FTS5 BM25 + embedding cosine merged by reciprocal rank fusion; terminal,
  JSON and a self-contained HTML thumbnail grid.
- `ff export picks.yaml`: FCPXML 1.9 timeline for DaVinci Resolve (and Final Cut Pro), with
  handles and source timecode.
- `ff eval`: recall@10 / hit@10 / MRR for bm25, embed and hybrid on 30 labelled queries over a
  synthetic sample library; recorded fixtures so CI needs no models.

## Next

1. Image embeddings (CLIP / SigLIP) next to the caption text, once torch wheels exist for the
   Python here; searches like "golden hour" and "establishing shot" fail today because
   captions never say so.
2. A better caption model (e.g. qwen2.5vl) and a prompt that names shot size and time of day.
3. sqlite-vec instead of brute-force numpy once an index passes a few hundred thousand shots.
4. Drop-frame timecode (29.97 / 59.94 DF) in display and FCPXML. The timecode module now parses
   and formats DF (shared with tcbridge, which vendors a byte-identical copy); the HTML grid and
   the FCPXML writer still label and write non-drop.
5. Proxy rendering for camera-raw formats ffmpeg cannot decode (BRAW, R3D). Moved to card-drop v2,
   so proxies are built once, at offload, for every tool downstream.

## Later

- Opt-in face clustering, for your own face only ("every take where I'm in frame").
- Watch mode: index new cards as they are copied to the drive. Moved to card-drop v2: card-drop
  watches for cards and will call `ff index` after each verified offload.
- A small local web UI over `ff search` with picks collected by clicking.
