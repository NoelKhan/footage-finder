# footage-finder

Search a drive of footage by what is in the shot and what is said in it, on your own machine.

`ff index` walks a folder of camera files, splits every clip into shots, grabs one keyframe per
shot, transcribes the dialogue with Whisper and captions each keyframe with a small local vision
model. `ff search "close-up, night, dialogue"` then ranks shots with BM25 and embeddings
together and shows a thumbnail grid with timecodes. Pick the shots you want, list them in a
`picks.yaml`, and `ff export` writes an FCPXML timeline that DaVinci Resolve imports with the
in and out points already set.

Nothing leaves the machine: ffmpeg, faster-whisper and Ollama (moondream for captions,
nomic-embed-text for embeddings) all run locally.

## Why

After a shoot, or a few years of self-tapes and short films, the footage is a folder of
`A001_C003_0412.mov` files. Finding "the wide of the kitchen at night" or "the take where she
says the line about the tide" means scrubbing. Edit-suite search only knows file names and
whatever metadata someone typed in. footage-finder writes that metadata for you, per shot,
and measures how well its search works instead of guessing.

## Quick start

Needs Python 3.10+, ffmpeg/ffprobe, and for live indexing [Ollama](https://ollama.com).

```bash
make setup                        # .venv with numpy, opencv-python-headless, pyyaml
make live                         # + faster-whisper (Whisper weights download on first use)
ollama pull moondream             # 1.7 GB caption model
ollama pull nomic-embed-text      # 270 MB embedding model
```

Try it on the synthetic sample (20 clips, 49 shots, drawn with OpenCV; no real footage):

```bash
bin/ff sample .data/sample
bin/ff index .data/sample --store .data/ix --language en
bin/ff search "beach at sunset" --store .data/ix --html results.html
bin/ff eval --store .data/ix
```

No models? Replay the recorded ones: add `--fixtures fixtures` to `index`, `search` and `eval`.

### On your own drive

```bash
bin/ff index /Volumes/Footage --store ~/footage-index --language en
bin/ff search "wide shot, rain, street" --store ~/footage-index --html picks.html
bin/ff search "the line about the contract" --store ~/footage-index -k 20
```

- The store holds `index.db`, thumbnails and a per-clip cache. Put it on your internal disk.
- Indexing is resumable. Stop it with Ctrl-C (or unplug the drive) and run the same command:
  finished stages are cached by content hash, so unchanged clips cost one hash and one lookup.
  A moved file reuses its cached stages; deleted files are pruned from the index.
- Speed: the 2.6-minute sample (49 shots) indexes in about a minute on this Mac with Whisper
  `base` and moondream, most of it captioning. Shot count matters more than running time. `--no-caption` or `--no-transcribe` skip stages; `--whisper small` is more
  accurate and slower; `--limit N` tries the first N files.
- One bad file is logged and skipped; the run carries on.

### Export to Resolve

```yaml
# picks.yaml
name: Kitchen scene selects
picks:
  - shot: kitchen_argument#1 # a key from ff search
    handles: 12f # extend both ends: frames, seconds or timecode
  - shot: beach_sunset#0
  - clip: A001_C003_0412 # or a clip with explicit points
    in: 01:00:04:12
    out: 01:00:09:00
```

```bash
bin/ff export picks.yaml --store ~/footage-index    # writes picks.fcpxml
```

In Resolve: File > Import > Timeline, choose `picks.fcpxml`. Clips link to the original files
by path, so the drive must be mounted where it was when you indexed it.

## Architecture

```
ff index DIR
  media.py     ffprobe (rate, size, start timecode) -> ffmpeg scene scores -> pick_cuts -> shots
               one keyframe per shot (mid-shot JPEG)
  providers.py faster-whisper (audio decoded by ffmpeg) | Ollama moondream | Ollama nomic-embed-text
               Fixture* replays of the same, for CI
  indexer.py   per-stage cache in <store>/cache/<hash>/ (probe, shots, transcript, captions)
  store.py     SQLite: clips, shots, FTS5 (porter) over caption + transcript + clip name, vectors

ff search QUERY
  search.py    FTS5 BM25 (any-term, quoted) + numpy cosine on embeddings -> reciprocal rank fusion
  html.py      self-contained grid, thumbnails inlined

ff export picks.yaml   fcpxml.py   FCPXML 1.9, rational times on each clip's frame grid
ff eval                evaluate.py recall@10, hit@10, MRR for bm25 / embed / hybrid
```

Cut detection uses ffmpeg's scene score with a relative test on top (a cut is above 0.3, or
above 0.08 and three times the mean of the 12 frames either side), so soft cuts between similar
set-ups are found without firing on rain or handheld drift. Captions and transcripts are joined
per shot (a transcript segment belongs to the shot holding its midpoint) and embedded as one
text.

## How well it works

`evals/queries.yaml` has 30 queries over the synthetic sample. A shot is relevant when it carries
every tag the query names; the tags were written by hand for each shot in
`samples/library.yaml`, so the answer key comes from what is drawn, never from what a model said.
All 49 cuts are detected at the right frame. recall@10 with moondream captions, Whisper `base`
transcripts and nomic-embed-text:

| mode   | recall@10 | hit@10 | MRR   |
| ------ | --------- | ------ | ----- |
| bm25   | 0.837     | 0.900  | 0.644 |
| embed  | 0.814     | 0.933  | 0.814 |
| hybrid | 0.873     | 0.933  | 0.767 |

Hybrid finds the most relevant shots; embeddings alone put the first good shot highest.

## Honest limits

- **Search is text only.** Shots are found through their caption and dialogue, not the pixels.
  "golden hour" and "establishing shots" score zero for every mode because moondream never uses
  those words. Image embeddings (CLIP) are on the roadmap; they need torch, which has no wheel
  for the Python on the machine this was built on.
- **Captions are short and generic.** moondream answers "Describe this image." well and longer
  structured prompts badly (empty strings or boxes). It rarely names shot size or time of day.
- **The eval is synthetic.** 20 drawn clips with clear cuts, clean speech (macOS `say`) and
  names like `kitchen_argument`. Some BM25 wins come from those clip names. Real camera rolls
  have dissolves, whip pans, overlapping dialogue and names like `C0042.MP4`; expect lower
  numbers and measure your own with a queries file of your own.
- **Non-drop-frame timecode only.** 29.97 DF sources show NDF timecode, and exports use NDF.
- **ffmpeg must decode the file.** BRAW and R3D are found but most ffmpeg builds can't read
  them; they are logged as failed. Make proxies first.
- **Brute-force vector search.** Fine to a few hundred thousand shots; sqlite-vec is v2.
- **Paths are absolute.** Move the drive's mount point and exports point at the old path
  (re-index, which reuses every cached stage, to fix it).
- The CI workflow runs on Ubuntu, where the sample speaks in tones instead of `say`; transcripts
  come from the fixtures there, keyed by clip, so the same 49 shots and eval numbers apply.

## Development

```bash
make test               # unit + e2e (renders the sample; needs ffmpeg)
bash ci/run.sh --fast   # preflight, static, unit, e2e, fixture eval (gate: hybrid recall@10 >= 0.8)
bash ci/run.sh          # + live stage, skipped cleanly without Ollama models or faster-whisper
bin/ff fixtures --store .data/live   # re-record fixtures from a live index of the sample
```

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). [ROADMAP.md](ROADMAP.md) lists what is planned next.

## Licence

MIT. See [LICENSE](LICENSE).
