# Contributing to footage-finder

Thanks for your interest! footage-finder makes a drive of footage searchable on your own
machine. Issues, ideas and pull requests are welcome.

## Getting started

You need Python 3.10+ (with SQLite FTS5, which every python.org and distro build has) and
ffmpeg/ffprobe.

```bash
make setup      # .venv with numpy, opencv-python-headless, pyyaml, pytest
make test       # unit and end-to-end tests; the sample library is rendered, nothing is downloaded
make ci         # ci/run.sh: the fast stages, plus a live stage when Ollama and faster-whisper are there
```

## Ground rules

- Tests run without network or models. Live providers are replayed from `fixtures/`, recorded
  from a live index of the synthetic sample with `bin/ff fixtures --store .data/live`.
- No real footage in the repository, and no real people in the sample library.
- If you change ranking, run `bin/ff eval` and put the before/after table in the PR. The CI gate
  is hybrid recall@10 >= 0.8 on the fixtures.
- Keep functions small (flake8 max complexity 12) and format with black (line length 120).

## Where changes land

This project is developed inside a larger private monorepo and published as a copy. Pull
requests here are reviewed and applied upstream, then synced back, so the commit that lands may
look different from yours. You are credited as co-author.
