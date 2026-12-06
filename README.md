# Region-Based Reverse Image Search

Partial-matching reverse image search by regions: a state-of-the-art study
(MAST3R-SFM and alternatives) plus a working proof-of-concept pipeline with
incremental region-based indexing (Selective Search + frozen ResNet50 +
FAISS LSH/ANN), evaluated on the revisited Oxford/Paris benchmark under the
official region-crop query protocol. No model retraining at any point.

- Project brief and constraints: `PROJECT_CONTEXT.md` (authoritative,
  untouched)
- Design decision log: `DECISIONS.md`
- State-of-the-art study (MAST3R-SFM vs the five constraints):
  `docs/sota_study.md`
- Measured results: `results/tables/`, `results/figures/`,
  per-run configs and raw metrics under `results/runs/`

## Architecture (summary)

```
database image ─► Selective Search (≤30 boxes + full image)
                      │
                      ▼
        frozen ResNet50 (ImageNet) 2048-d descriptor per region crop
                      │
                      ▼
        FAISS index over regions (LSH primary / HNSW / exact reference)
                      ▲
query region crop ────┘ (same frozen extractor)
                      │
                      ▼
        region hits ─► per-image aggregation ─► ranked images
        baseline: max ; improvement: rarity (IDF)-weighted max
```

Constraints (brief §2): regions give partial matching (C1); everything is 2D
(C2); images are added to the index incrementally, per simulated day (C3);
the CNN extractor is frozen (C4); ANN indexing keeps query latency and ingest
cost low at scale (C5).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # pinned versions, CUDA-12.8 wheels
```

ResNet50 ImageNet weights are downloaded automatically by torchvision on
first use (not committed).

## Data

Datasets are downloaded by script (never committed):

```bash
# ROxford5k / RParis6k (revisited protocol) complete + 10k distractor subset
python src/scripts/download_data.py --data-root data \
    --datasets roxford5k rparis6k --distractor-chunks 1
```

- `roxford5k/`, `rparis6k/`: full image sets + official revisited ground
  truth (`gnd_*.pkl` from the `revisitop` project layout).
- `revisitop1m/`: **documented subset** — chunks 1-8 of the distractor set
  (24,099 images; the chunking is uneven by construction), of which the
  benchmark uses the **first 10,000 entries of the sorted listing**
  (`subset10k.txt`, deterministic). Full R1M was out of budget for this
  environment; environment constraints and exact subsampling are recorded in
  `DECISIONS.md` (D1/D2). Final database sizes: 14,993 (ROxford+distr.) and
  16,322 (RParis+distr.) images, 464,733 / 505,978 region descriptors.

## Results (headline numbers)

mAP Medium / Easy / Hard, exact search over the full region stores
(`results/tables/T1_benchmark_metrics.csv` regenerates everything):

| database | baseline (max) | improvement (CSLS λ=0.5) | whole-image ablation |
|---|---|---|---|
| ROxford5k + 10k distractors | 29.5 / 41.6 / 7.5 | **31.4 / 46.2 / 6.6** | 17.9 / 25.2 / 4.2 |
| RParis6k + 10k distractors | 64.1 / 81.5 / 34.5 | 64.1 / 82.1 / 35.6 | 57.2 / 74.0 / 29.9 |

- Region indexing vs whole-image-only on crop queries: **+11 to +17 mAP**
  (constraint C1 evidence).
- ANN (HNSW, efSearch 256, top-3000): 2.5 ms/query vs 41 ms exact, at −0.6
  mAP Medium (ROxford+distr.) — near-exact quality at interactive latency
  (constraint C5). LSH (512-bit) loses heavily at this scale/dimensionality
  (5.8 mAP) — honest negative result for the brief's named method.
- Incremental 30-day simulation (constraint C3): LSH index add 0.1-0.2 s per
  day at day 29; mAP curves over days and rebuild-vs-incremental costs in
  `results/tables/T3/T4` and `results/figures/F3_F4`. The day-adaptive CSLS
  aggregation improves mAP at every simulated day (e.g. day 0: 10.2 → 10.8
  Medium; day 29: 29.5 → 31.4).
- MASt3R pair inference (ViT-Large, this GPU): ~0.6-0.7 s per pair, perfect
  positive/distractor separation (64 vs 0 high-confidence matches) —
  validates it as an offline precision verifier, not a retrieval index
  (`results/tables/T5_mast3r_local.csv`, `docs/sota_study.md`).

## Pipeline stages and how to run

All scripts assume the repo root as working directory. Every run writes its
full config + metrics under `results/runs/<run-id>/`; all report tables and
figures regenerate from those outputs.

```bash
# 1. Region proposals + incremental day split (parallel SS, ~30 min wall)
python src/scripts/build_regions.py --dataset roxford5k --distractors
python src/scripts/build_regions.py --dataset rparis6k --distractors

# 2. Features (frozen ResNet50, GPU) for regions and query crops
python src/scripts/extract_features.py --dataset roxford5k --distractors
python src/scripts/extract_features.py --dataset rparis6k --distractors

# 3. Baseline retrieval + evaluation (exact reference and LSH/HNSW)
python src/scripts/run_baseline.py --dataset roxford5k --distractors \
    --index flat --aggregation max --run-id base_exact_roxford5k
python src/scripts/run_baseline.py --dataset roxford5k --distractors \
    --index lsh --nbits 512 --ann-topk 3000 --run-id lsh512_base_roxford5k

# whole-image-only ablation (why region indexing matters: C1)
python src/scripts/run_baseline.py --dataset roxford5k --distractors \
    --index flat --aggregation max --whole-image --run-id wholeimg_exact_roxford5k

# 4. Improvement artifacts + run (hubness-corrected aggregation)
python src/scripts/build_hubness.py --dataset roxford5k --distractors
python src/scripts/run_baseline.py --dataset roxford5k --distractors \
    --index flat --aggregation csls --csls-lam 0.5 --run-id csls_exact_roxford5k

# 5. Incremental daily-additions simulation (constraint C3 evidence)
python src/scripts/run_incremental.py --dataset roxford5k --distractors \
    --index lsh --nbits 512 --aggregation max --run-id inc_lsh_base_roxford5k
python src/scripts/run_incremental.py --dataset roxford5k --distractors \
    --index lsh --nbits 512 --aggregation csls --csls-lam 0.5 \
    --run-id inc_lsh_csls_roxford5k

# 6. MASt3R pair-inference micro-benchmark (optional; needs the mast3r repo,
#    see docs/sota_study.md §5 and the setup note below)
MAST3R_REPO=/path/to/mast3r python src/scripts/run_mast3r_micro.py --n-queries 10

# 7. Regenerate all report tables/figures
python src/scripts/make_tables.py
python src/scripts/make_figures.py
```

`src/scripts/run_all.sh` executes the full experiment matrix of the report
(stages 3-7 in one command). `results/RUN_MANIFEST.md` maps every table and
figure to the runs that produce it.

## Evaluation protocol

Region-crop queries (official revisited crops, bbox from the ground truth),
database includes distractors; queries removed from the database. Metrics:
revisited mAP for Easy/Medium/Hard (official `compute_map` replicated
bit-for-bit), mean precision@1/5/10, and recall@5/10/100 over easy+hard
positives. Baseline and improvement are compared under the *identical*
protocol, features and index; only the ranking aggregation changes.

## Reproducibility

- Pinned dependencies: `requirements.txt` (exact wheel versions),
  including the CUDA-12.8 PyTorch build used for the reported numbers.
- Seeds: global seed 13 everywhere (day splits are a pure function of the
  seed); Selective Search is deterministic; frozen weights pinned by
  torchvision version. LSH projections are deterministic given the code length.
- Subsampling is deterministic and documented (`DECISIONS.md`).
- Each run directory stores the exact CLI config used. Rerun any step; the
  reported tables/figures are pure functions of `results/runs/`.

## Optional: MASt3R micro-benchmark setup

```bash
git clone --depth 1 --recursive https://github.com/naver/mast3r.git /path/to/mast3r
# pure-python deps are already pinned in requirements.txt (roma, einops,
# huggingface-hub, safetensors); weights (~2.6 GB, CC BY-NC-SA 4.0) are
# downloaded from the HuggingFace hub on first run.
MAST3R_REPO=/path/to/mast3r python src/scripts/run_mast3r_micro.py --n-queries 10
```

Note: with the current huggingface-hub mixin the checkpoint needs explicit
construction (the script does this automatically and logs the fallback);
RoPE2D runs without its CUDA kernel on this setup, which the measured
per-pair times already include (see docs/sota_study.md §5).

## Interactive demo (rectangle-selection region search)

A small web UI that runs the *actual evaluated system* interactively: load an
image (upload any photo, or the "Random database image" button), **drag with
the mouse to draw one selection rectangle** over the region of interest
(drawing again replaces the previous rectangle - exactly one selection at
all times), and search that region against the indexed database. Results show
three rankings side by side - the CSLS improvement, the max-aggregation
baseline, and the whole-image-only ablation - so the project's core claim is
visible live: region indexing finds partial matches whole-image search
cannot.

```bash
.venv/bin/python src/scripts/demo_app.py --dataset roxford5k --distractors
# then open http://localhost:7860 in a browser
```

The first start loads the region store into RAM (~8 s warm, ~1 min cold);
each search takes ~0.1-0.5 s (exact search over 465k region descriptors).
Queries from a random-sampled database image exclude that image from the
results (it would trivially rank first) and report it as the source instead.

## Repository layout

```
PROJECT_CONTEXT.md        brief (source of truth, unchanged)
DECISIONS.md              decision log with constraint justifications
docs/sota_study.md        MAST3R-SFM analysis + SOTA study
src/rris/                 package: datasets / regions / features / index /
                          query / eval, seed & utils
src/scripts/              every pipeline stage as a CLI script
results/                  tables, figures, run outputs (committed: tables +
                          figures + run metrics; raw caches are not)
data/                     datasets and caches (never committed)
```

## License / usage notes

The revisitop ground truth and dataset archives follow the original
ROxford/RParis dataset licenses (research use). MAST3R weights are CC
BY-NC-SA 4.0 (non-commercial) — see docs/sota_study.md.
