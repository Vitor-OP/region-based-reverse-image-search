# RUN_MANIFEST — which run produces which table/figure

All runs store their exact configuration and raw metrics in
`results/runs/<run-id>/` (config.json, metrics.csv, run.log). Tables/figures
are regenerated from those directories by `src/scripts/make_tables.py` and
`src/scripts/make_figures.py`. Baseline = max aggregation, exact (FlatIP)
search unless stated.

| table / figure | run ids | comment |
| --- | --- | --- |
| `tables/T1_benchmark_metrics.csv` | all `*_exact_*` / `*_lsh*` / `*_hnsw_*` runs | main table: mAP/mP@k/recall@k per protocol, db sizes, latency |
| `tables/T2_medium_protocol_comparison.csv` | subset of T1 (Medium protocol) | baseline vs improvement vs negative variants |
| `tables/T3_incremental_cost.csv`, `T3_incremental_eval.csv` | `inc_lsh_base_roxford5k`, `inc_lsh_csls_roxford5k` | 30 simulated days; ANN add time, ANN query latency at probe days, mAP over days |
| `tables/T4_rebuild_vs_incremental.csv` | same runs | total incremental add time vs from-scratch rebuild |
| `tables/T5_mast3r_local.csv` | (script output, results/mast3r/) | MASt3R pair-inference timing + match counts on this GPU |
| `figures/F1_mAP_baseline_vs_improvement.png` | `base_exact_*`, `csls_exact_*`, `wholeimg_exact_*`, `idf_exact_*`, `support2_exact_*` | Medium mAP per dataset |
| `figures/F2_ann_ablation.png` | `lsh{128,512,1024}*`, `hnsw_*` | ANN quality vs exact, per dataset |
| `figures/F3_incremental.png` | `inc_*` runs | mAP and add-time over simulated days |
| `figures/F4_rebuild_vs_incremental.png` | `inc_*` runs | cost comparison bars |
| `figures/F5_qualitative_retrieval.png` | `retrievals.csv` in `base_exact_roxford5k`, `csls_exact_roxford5k` | query crop, top-3 retrievals, baseline vs improvement, GT tags (src/scripts/make_qualitative_figure.py) |
| `figures/F6_csls_lambda_tuning.png` | `tune_*` runs | λ selection on the tuning halves (queries 0-34), both datasets |
| `figures/F7_demo_search.png` | prebuilt caches only (`cache/roxford5k_dist`) | one demo interaction rendered headlessly: selection crop, top-4 per configuration, winner boxes (src/scripts/make_demo_figure.py) |

Run naming convention:
`<method>_<index>[_<params>]_<dataset>` — e.g. `csls_exact_roxford5k`
(hubness-corrected aggregation, exact search, ROxford5k + distractors).
`*n5k` suffix = the no-distractor (5k/6k-only) database variant.

Reproduce everything: `bash src/scripts/run_all.sh` (after the data/cache
build steps from README §Pipeline stages).
