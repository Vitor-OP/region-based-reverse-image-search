#!/usr/bin/env bash
# SERIAL build+experiment queue - one heavy job at a time (RAM safety: the
# crash of 2026-11-25 was caused by three memory-heavy jobs overlapping;
# peak per stage is bounded to ~4.5 GB this way).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D1="--data-root data"
log() { echo "[queue $(date +%H:%M:%S)] $*"; }

log "1/4 rparis6k_dist features (GPU, resumable shards)"
$PY src/scripts/extract_features.py --dataset rparis6k --distractors \
    --reuse-from data/cache/rparis6k $D1 >> logs_feat_rparis_dist.txt 2>&1 || exit 1

log "2/4 hubness + idf artifacts (all caches, skip-if-exists)"
for ds in roxford5k rparis6k; do
  $PY src/scripts/build_hubness.py --dataset $ds $D1               >> logs_builders.txt 2>&1 || exit 1
  $PY src/scripts/build_hubness.py --dataset $ds --distractors $D1 >> logs_builders.txt 2>&1 || exit 1
  $PY src/scripts/build_idf.py     --dataset $ds --distractors $D1 >> logs_builders.txt 2>&1 || exit 1
done

log "3/4 experiment matrix (stages 2-5 of run_all; builders skipped)"
SKIP_MAST3R=1 bash src/scripts/run_all.sh >> logs_matrix.txt 2>&1

log "4/4 MASt3R micro-benchmark (GPU)"
$PY src/scripts/run_mast3r_micro.py --n-queries 10 $D1 >> logs_mast3r.txt 2>&1 || \
  log "WARN mast3r failed (see logs_mast3r.txt)"

log "queue complete; regenerating tables/figures"
$PY src/scripts/make_tables.py >> logs_matrix.txt 2>&1
$PY src/scripts/make_figures.py >> logs_matrix.txt 2>&1
log "done"
