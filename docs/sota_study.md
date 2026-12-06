# State-of-the-art study: MAST3R-SFM and alternatives for region-based reverse image search

Companion document to the project brief (`PROJECT_CONTEXT.md` §5): this is
the argued analysis behind the implemented architecture. Constraints referred
to below (C1–C5) are the five hard constraints of the brief.

- **C1** partial / region-level matching, **C2** 2D-only database,
  **C3** daily additions, **C4** no model retraining, **C5** efficiency.

---

## 1. Task definition (what "retrieval" needs vs what "matching" gives)

Retrieval over a large, growing database requires (a) an *indexable* fixed-size
representation per unit of retrieval (image or region), (b) sub-linear query
time over millions of units, and (c) O(new data) ingest cost. Two-view
*matching* methods (sparse or dense, 2D or 3D-grounded) produce a similarity
signal for a *pair* at the cost of a forward pass per pair; they do not define
an index and scale O(N) pairs per query. This asymmetry is the organizing
principle of this study: excellent pair-matching ≠ a retrieval system.

## 2. MAST3R-SFM: what it is and measured/published evidence

**Method family.** MASt3R (Leroy, Cabon, Revaud — *Grounding Image Matching in
3D with MASt3R*, ECCV 2024, arXiv:2406.09756) augments the DUSt3R
pointmap-regression architecture with a dense local-feature head trained with
an explicit matching loss, and a fast reciprocal matching scheme that
mitigates the quadratic cost of dense matching. MASt3R-*SfM* is the
SfM-reconstruction pipeline built on those pairs (naver/mast3r).

**Published strengths (numbers).**

- Map-free localization: **+30 points absolute VCRE AUC** over the previous
  best published method (>93% AUC), i.e. state-of-the-art robustness under
  extreme viewpoint change.
- Robustness for extreme viewpoint / illumination pairs is the standout
  quality; geometry-awareness (pointmaps in a common frame) is what buys
  robustness in textureless / repetitive scenes.
- Published pair cost baseline: **~198 ms per image pair** on a high-end GPU
  (report of Speedy MASt3R, arXiv:2503.10017, which optimizes this to ~91 ms).
  Our own small-scale measurement on the project GPU (RTX 5060 Laptop 8 GB)
  is in `results/tables/T5_mast3r_local.csv` (see §5 below).

**Constraint-by-constraint analysis.**

| # | Constraint | MAST3R-SFM fit | Verdict |
|---|---|---|---|
| C1 | Partial/region matching | Pair matcher by design; no native notion of "region of an image is the match target". A crop can be fed as one view, but every query crop must then be matched against *some candidate set*. Region-level recall requires candidate generation anyway. | partial fit |
| C2 | 2D-only DB | Architecture predicts pointmaps (3D) and is *trained on multi-view 3D data*; its advantage is grounded in cross-view 3D consistency. With a single 2D photo per object and no multi-view redundancy, the 3D machinery cannot be validated/verified — predictions are uncheckable per-pair. | weak fit |
| C3 | Daily additions | No incremental index exists: new DB images require re-running pair inference per query at retrieval time (O(N) forwards per query) or an external prefilter. The SfM pipeline itself is a batch reconstruction, by construction incompatible with streaming ingest. | weak fit |
| C4 | No retraining | Inference-only use is possible; the published backbones are frozen. | fit |
| C5 | Efficiency | ≥198 ms/pair on a top-tier GPU (≈1–2 orders slower on our laptop GPU: measured, §5) × thousands of candidates per query → not viable as a database-wide scan. Usable only as a *post-ranker* over few candidates. | weak fit |

Additional, non-technical but decisive for the industry use case: MAST3R is
released under **CC BY-NC-SA 4.0** (non-commercial). A counterfeit-screening
product cannot ship it without a separate license.

**Conclusion (for the report):** MAST3R-SFM is the best-in-class *pair
verifier*, and a legitimate optional **precision re-rank stage** on top of a
candidate set produced by a scalable retrieval index. As the *retrieval
architecture* it violates C2, C3, C5; hence the benchmark baseline below.

## 3. The other methods examined in the prior study (summary)

- **GIM3D ("Grounding Image Matching in 3D")**: same profile as MAST3R —
  excellent with multi-view/3D data; 3D-dependent and expensive at scale;
  rejected on the same grounds (C2/C3/C5). Useful inspiration: the *filter →
  expand → verify* paradigm it popularizes is exactly how MAST3R can be
  integrated without breaking C5.
- **Learned global descriptors (GeM / DELG / R101-DELG / SALAD etc.)**:
  strong whole-image retrieval (published reference: GeM CNN R-[37]-GeM on the
  revisited protocol: ROxford mAP E 84.8 / M 64.7 without re-training is *not*
  reachable — those numbers are fine-tuned; frozen ImageNet CNN descriptors
  score far lower, which motivates our use of frozen descriptors + regions
  and honest reporting). Whole-image descriptors alone cannot answer region
  crop queries of arbitrary sub-regions (C1) — but a crop query *is* close to a
  small image, which is why we evaluate a whole-image-only ablation and show
  region indexing is what carries partial matching.
- **Patch/feature pooling retrieval (R-MAC, CroW, αQE...)**: aggregates
  convolutional feature maps into several region descriptors per image — the
  "no-proposals" cousin of our baseline. Requires dense map + pooling tuned
  per architecture; SS + frozen CNN crops achieves the same constraint
  profile with a cleaner implementation surface; both satisfy C1–C5.
- **Binary/LSH and graph ANN indexes**: FAISS LSH / HNSW, Annoy — the
  indexability layer; incremental adds, no retraining, sub-ms-to-ms query
  latency; chosen per the brief (FAISS: LSH primary, HNSW comparison).

## 4. The implemented benchmark baseline (per the brief's recommendation)

```
Selective Search (region proposals + whole image)
  -> frozen ResNet50 (ImageNet) 2048-d descriptor per region
  -> FAISS index over region descriptors (LSH primary; HNSW, exact reference)
  -> query: region crop -> ANN region search
  -> region hits -> per-image max aggregation -> ranked images
  -> revisited protocol mAP / mP@k / recall@k
```

Every component is frozen and incremental; every constraint is satisfied by
construction; measured results in `results/tables/T1*`.
Comparison against the published revisited reference point (GeM
fine-tuned, whole-image) contextualizes the numbers in the report: our
pipeline is *not* competing with fine-tuned whole-image retrieval on
whole-image queries — it is evaluated on crop queries, where whole-image
descriptors structurally lose the partial-match signal (see the whole-image
ablation in T1).

## 5. Small local MAST3R run (subsampled, per brief risk guidance)

Rationale for scale: pair-inference is O(1) per pair; a *sample* is sufficient
to measure the per-pair cost on the project hardware and to confirm the
robustness claims qualitatively on true-positive vs distractor pairs; no SfM
reconstruction is run (batch pipeline incompatible with the constraints — the
timing ratio is what matters). Setup: `src/scripts/run_mast3r_micro.py`
(10 revisited queries -> 10 positive pairs + 10 random-distractor pairs),
MASt3R ViT-Large (512px) on the project GPU (RTX 5060 Laptop 8 GB, fp32,
without the CUDA-compiled RoPE2D kernel — noted as an integration cost).

Measured (results/tables/T5_mast3r_local.csv):

- pair forward time: **mean 0.71 s (median 0.62) for positive pairs, 0.59 s
  (median 0.60) for distractor pairs** — roughly 3x the published reference
  of ~198 ms/pair on a high-end desktop GPU, consistent with the hardware
  gap plus the missing CUDA RoPE kernel.
- qualitative correctness: reciprocal matches with confidence > 1.01
  (16-px grid): **mean 64.1 per positive pair (up to 120) vs exactly 0 for
  every distractor pair** — MASt3R separates true building matches from
  random interference perfectly, at a per-pair price.

Comparison point for the report: our region pipeline answers a crop query
against 465k indexed regions of 15k images in **~2.5 ms (HNSW) to ~41 ms
(exact numpy scan)**; MASt3R verifies ONE candidate pair in ~600-700 ms. A
database-wide MASt3R scan for one query would cost ~2.8-3.3 hours on this
GPU (15k images), versus milliseconds for the retrieval index — the
quantitative core of the filter-expand-verify recommendation (§6).

## 6. Where MAST3R *could* fit in the final architecture (recommendation)

In the POC architecture the retrieval engine (regions + ANN + aggregation)
produces candidates; a heavyweight verifier (MASt3R class) can re-rank the
top-K candidates for precision-critical decisions (legal takedown requests),
at a bounded, predictable cost of ~0.2s × K per case file — offline, not on
the query path. This integrates the study's conclusion into the design rather
than discarding it, and keeps C1–C5 satisfied for the system as a whole.
