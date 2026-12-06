#!/usr/bin/env bash
# Full experiment matrix for the report. Assumes datasets are downloaded
# (src/scripts/download_data.py) and cache stores are built:
#   build_regions.py + extract_features.py for
#   {roxford5k, rparis6k} (no distractors, reused by the _dist stores) and
#   {roxford5k, rparis6k} --distractors.
# Every stage is idempotent-ish and skips finished artifacts.
set -uo pipefail
PY=.venv/bin/python
D1="--data-root data"

cd "$(dirname "$0")/../.."

echo "=== 1. aggregation-support artifacts (hubness, idf codebooks) ==="
for ds in roxford5k rparis6k; do
  $PY src/scripts/build_hubness.py --dataset $ds $D1
  $PY src/scripts/build_hubness.py --dataset $ds --distractors $D1
  $PY src/scripts/build_idf.py   --dataset $ds --distractors $D1
done

echo "=== 2. no-distractor runs (scale point) ==="
for ds in roxford5k rparis6k; do
  $PY src/scripts/run_baseline.py --dataset $ds --index flat --aggregation max \
      --run-id base_exact_${ds}n5k $D1
  $PY src/scripts/run_baseline.py --dataset $ds --index flat --aggregation csls \
      --csls-lam 0.5 --run-id csls_exact_${ds}n5k $D1
done

echo "=== 3. main benchmark (with distractors) ==="
for ds in roxford5k rparis6k; do
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index flat \
      --aggregation max  --run-id base_exact_${ds} --dump-topk 10 $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index flat \
      --aggregation csls --csls-lam 0.5 --run-id csls_exact_${ds} --dump-topk 10 $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index flat \
      --aggregation idf --beta 0.5 --run-id idf_exact_${ds} $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index flat \
      --aggregation support --support-topk 2 --run-id support2_exact_${ds} $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index flat \
      --aggregation max --whole-image --run-id wholeimg_exact_${ds} $D1
done

echo "=== 4. ANN rows (LSH and HNSW), same protocol ==="
for ds in roxford5k rparis6k; do
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index lsh \
      --nbits 512 --ann-topk 3000 --aggregation max \
      --run-id lsh512_base_${ds} $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index lsh \
      --nbits 512 --ann-topk 3000 --aggregation csls --csls-lam 0.5 \
      --run-id lsh512_csls_${ds} $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index hnsw \
      --probe 256 --ann-topk 3000 --aggregation max \
      --run-id hnsw_base_${ds} $D1
  $PY src/scripts/run_baseline.py --dataset $ds --distractors --index hnsw \
      --probe 256 --ann-topk 3000 --aggregation csls --csls-lam 0.5 \
      --run-id hnsw_csls_${ds} $D1
done
echo "--- LSH nbits ablation (roxford only) ---"
for nb in 128 1024; do
  $PY src/scripts/run_baseline.py --dataset roxford5k --distractors \
      --index lsh --nbits $nb --ann-topk 3000 \
      --run-id lsh${nb}_base_roxford5k $D1
done

echo "=== 5. incremental daily-addition simulation ==="
$PY src/scripts/run_incremental.py --dataset roxford5k --distractors \
    --index lsh --nbits 512 --aggregation max \
    --run-id inc_lsh_base_roxford5k $D1
$PY src/scripts/run_incremental.py --dataset roxford5k --distractors \
    --index lsh --nbits 512 --aggregation csls --csls-lam 0.5 \
    --run-id inc_lsh_csls_roxford5k $D1

echo "=== 6. MASt3R pair-inference micro-benchmark (optional) ==="
if [ "${SKIP_MAST3R:-0}" != "1" ]; then
  MAST3R_REPO=${MAST3R_REPO:-/home/patog/mast3r_repo} \
    $PY src/scripts/run_mast3r_micro.py --n-queries 10 $D1 || \
    echo "WARN: mast3r micro-benchmark failed (weights/VRAM); see docs"
fi

echo "=== 7. tables and figures ==="
$PY src/scripts/make_tables.py
$PY src/scripts/make_figures.py
$PY src/scripts/make_qualitative_figure.py \
    --queries all_souls_000013,ashmolean_000269,balliol_000187
$PY src/scripts/make_tuning_figure.py

echo "=== done ==="
