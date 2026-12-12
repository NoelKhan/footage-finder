#!/usr/bin/env bash
# shellcheck disable=SC2329  # stage_* functions are called indirectly
# footage-finder local CI. Usage: ci/run.sh [--fast]   (STAGES=a,b to pick stages)
#   fast : preflight, static, unit, e2e, eval; no network, no models (fixtures replay them)
#   full : fast + live (faster-whisper + Ollama moondream/nomic-embed-text; skips when missing)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
FAST=0
for a in "$@"; do
  case "$a" in
    --fast) FAST=1 ;;
    -h|--help) sed -n 3,5p "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 64 ;;
  esac
done
if [ -n "${STAGES:-}" ]; then
  IFS=',' read -r -a RUN_STAGES <<<"$STAGES"
elif [ "$FAST" = 1 ]; then
  RUN_STAGES=(preflight static unit e2e eval)
else
  RUN_STAGES=(preflight static unit e2e eval live)
fi

RUN_ID="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/.data/ci/$RUN_ID"
mkdir -p "$OUT"
PY="${FF_PYTHON:-$ROOT/.venv/bin/python}"
BASE_PY="${FF_BASE_PYTHON:-}"
if [ -z "$BASE_PY" ]; then
  if [ -x /usr/local/bin/python3.13 ]; then BASE_PY=/usr/local/bin/python3.13; else BASE_PY=python3; fi
fi
OLLAMA="${FF_OLLAMA:-http://127.0.0.1:11434}"
export PYTHONPYCACHEPREFIX="$ROOT/.data/pycache"
export PIP_CACHE_DIR="$ROOT/.data/pip-cache"
export FF_SAMPLE_DIR="$OUT/sample"
RESULTS=()
FAILED=0

have_ffmpeg() { command -v ffmpeg >/dev/null || [ -x /usr/local/bin/ffmpeg ]; }

render_sample() {
  [ -s "$FF_SAMPLE_DIR/manifest.json" ] && return 0
  "$PY" -m footage_finder.cli sample "$FF_SAMPLE_DIR"
}

stage_preflight() {
  if [ ! -x "$PY" ]; then
    echo "creating .venv from $BASE_PY"
    "$BASE_PY" -m venv "$ROOT/.venv" || return 1
    PY="$ROOT/.venv/bin/python"
  fi
  "$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version; print(sys.version)' || return 1
  "$PY" -c 'import sqlite3; c = sqlite3.connect(":memory:"); c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")' \
    || { echo "this Python's sqlite3 has no FTS5"; return 1; }
  if ! "$PY" -c 'import cv2, numpy, yaml, pytest, pyflakes' 2>/dev/null; then
    "$PY" -m pip install -q -r requirements.txt || return 1
  fi
  "$PY" -c 'import cv2, numpy; print("opencv", cv2.__version__, "numpy", numpy.__version__)'
  if have_ffmpeg; then ffmpeg -hide_banner -version | head -1; else echo "ffmpeg missing: e2e and eval will skip"; fi
}

stage_static() {
  "$PY" -m compileall -q src tests || return 1
  "$PY" -m pyflakes src tests || return 1
  if command -v shellcheck >/dev/null; then shellcheck ci/*.sh bin/ff; else echo "shellcheck not installed; skipped"; fi
}

stage_unit() {
  "$PY" -m pytest -q -p no:cacheprovider tests/test_units.py
}

stage_e2e() {
  if ! have_ffmpeg; then echo "SKIP: ffmpeg not installed"; return 0; fi
  render_sample || return 1
  "$PY" -m pytest -q -p no:cacheprovider tests/test_e2e.py
}

stage_eval() {
  if ! have_ffmpeg; then echo "SKIP: ffmpeg not installed"; return 0; fi
  render_sample || return 1
  local store="$OUT/store-fixtures"
  "$PY" -m footage_finder.cli index "$FF_SAMPLE_DIR" --store "$store" --fixtures fixtures || return 1
  "$PY" -m footage_finder.cli eval --store "$store" --fixtures fixtures --out "$OUT/eval-fixtures.md" \
    --min-recall hybrid=0.8 >/dev/null || return 1
  sed -n 3,7p "$OUT/eval-fixtures.md"
}

stage_live() {
  if ! have_ffmpeg; then echo "SKIP: ffmpeg not installed"; return 0; fi
  local tags
  if ! tags="$(curl -fsS --max-time 3 "$OLLAMA/api/tags" 2>/dev/null)"; then
    echo "SKIP: Ollama not reachable at $OLLAMA"; return 0
  fi
  for m in moondream nomic-embed-text; do
    if ! grep -q "\"$m" <<<"$tags"; then echo "SKIP: Ollama has no $m (ollama pull $m)"; return 0; fi
  done
  if ! "$PY" -c 'import faster_whisper' 2>/dev/null; then
    "$PY" -m pip install -q -r requirements-live.txt >/dev/null 2>&1 \
      || { echo "SKIP: faster-whisper not installed and pip could not install it (offline?)"; return 0; }
  fi
  render_sample || return 1
  export HF_HOME="$ROOT/.data/hf" HF_HUB_DISABLE_XET=1
  local store="$OUT/store-live"
  "$PY" -m footage_finder.cli index "$FF_SAMPLE_DIR" --store "$store" --models-dir "$ROOT/.data/models" \
    --language en --ollama "$OLLAMA" || return 1
  # Live captions differ run to run, so the gate is looser than the fixture gate.
  "$PY" -m footage_finder.cli eval --store "$store" --ollama "$OLLAMA" --out "$OUT/eval-live.md" \
    --min-recall hybrid=0.7 >/dev/null || return 1
  sed -n 3,7p "$OUT/eval-live.md"
}

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
for s in "${RUN_STAGES[@]}"; do
  if ! declare -F "stage_$s" >/dev/null; then echo "unknown stage: $s" >&2; exit 64; fi
  printf '== %s\n' "$s"
  start=$(date +%s)
  stage_"$s" >"$OUT/$s.log" 2>&1
  rc=$?
  dur=$(( $(date +%s) - start ))
  status=pass
  if [ $rc -eq 0 ] && grep -q '^SKIP:' "$OUT/$s.log"; then status=skip; fi
  if [ $rc -ne 0 ]; then status=fail; FAILED=1; fi
  tail -n 5 "$OUT/$s.log" | sed 's/^/   /'
  printf '   -> %s (%ss)\n' "$status" "$dur"
  RESULTS+=("$s|$status|$dur")
  [ $rc -ne 0 ] && break
done
rm -rf "$FF_SAMPLE_DIR" "$OUT"/store-*

{
  echo "# footage-finder CI $RUN_ID"
  echo
  echo "| stage | result | seconds |"
  echo "|---|---|---|"
  for r in "${RESULTS[@]}"; do IFS='|' read -r n st d <<<"$r"; echo "| $n | $st | $d |"; done
  for f in eval-fixtures eval-live; do
    if [ -s "$OUT/$f.md" ]; then echo; echo "## $f"; echo; sed -n 3,7p "$OUT/$f.md"; fi
  done
} >"$OUT/report.md"
{
  printf '{"run":"%s","ok":%s,"stages":[' "$RUN_ID" "$([ $FAILED = 0 ] && echo true || echo false)"
  sep=""
  for r in "${RESULTS[@]}"; do IFS='|' read -r n st d <<<"$r"; printf '%s{"name":"%s","result":"%s","seconds":%s}' "$sep" "$n" "$st" "$d"; sep=","; done
  printf ']}\n'
} >"$OUT/report.json"
echo "report: $OUT/report.md"
exit $FAILED
