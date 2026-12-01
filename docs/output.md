# Outputs

## Where everything is (since 0.7.4)

`<outdir>/index.html` is the map of the results: pick a slide (or the cohort) and an analysis to see the question it answers, the figures in reading order, the tables with one line each on what they hold, and the reason when a step was not computed (`bin/tp_index.py`, written when a run ends; `python3 bin/tp_index.py <outdir>` writes it again, also for results of earlier versions). The folders:

```
<outdir>/
├── index.html                      the map of everything
├── <sample>/mpp<scale>/
│   ├── 1_prepare/                  image, tissue mask, tiles (Process 1)
│   ├── 2_features/                 stain channels, LBP, UNI2-h (Processes 1b, 2a, 2b)
│   ├── 3_expression/               expression per tile (Process 3)
│   ├── 4_clustering/               clusters, agreement, F1, stability, domain markers (--cluster, --markers)
│   ├── 5_redundancy/               --redundancy
│   ├── 6_relevance/                --relevance
│   ├── 7_cca/                      --cca
│   ├── 8_patch_sweep/              --patch_sweep (Visium HD)
│   ├── 9_texture_genes/            --texture_genes
│   └── galleries/                  typical tiles of every cluster
│   (4_, 5_, 6_, 9_: the tile set 'extended', a sensitivity check, in a sensitivity/ folder inside)
├── cohort/mpp<scale>/              report.html, key numbers, long table, groups at the top;
│   ├── 4_clustering/ ... 9_texture_genes/   the cohort figures and tables of every analysis
├── qc/mpp<scale>/, export/mpp<scale>/, pipeline_info/
```

Until 0.7.3 the slide folders were `prepare/`, `channels/`, `lbp/`, `uni2h/`, `st/`, `cluster/` (clustering, redundancy, relevance, markers and texture genes together), `gallery/`, `cca/` and `patch_sweep/`, and the cohort folder was flat; the file names are the same. The sections below name the folders of 0.7.4.

`<id>` is `<sample>_mpp<scale>`, e.g. `A_P1_CRC_mpp0.5000`. Every step also writes `<id>.<step>.lineage.json` (command, parameters, software, checksums of inputs and outputs, and the records of every step upstream; see [structure.md](structure.md#lineage-where-every-output-comes-from)). Every PNG figure has a caption underneath that says what it shows, how to read it, its caveats and where it comes from.

## `<sample>/mpp<scale>/1_prepare/` — Output1

| file | content |
|---|---|
| `<id>.tiles.tsv.gz` | one row per candidate tile (any tissue): `tile_id`, `unit_type` (grid/spot), `row`, `col`, `barcode` (spot tiles), `x0_px`, `y0_px` (top-left corner in the resampled image), centre in resampled px (`cx_px`, `cy_px`), full-resolution px (`cx_fullres`, `cy_fullres`) and µm (`cx_um`, `cy_um`), `tissue_fraction` (share of the tile under the tissue mask), `st_coverage` (share of the tile's area covered by bins or spots), `n_st_units` (in-tissue units with a share in the tile), `st_units_equiv` (Visium grid: spots' worth of area in the tile, the sum of their shares; otherwise = `n_st_units`), QC metrics (`lapvar`, `pen_fraction`, `dark_fraction`) and flags, `extract` (features and counts computed), `keep` (default analysis set), `qc_fail` (reasons a tile is not kept), sample metadata |
| `<id>.assignment.tsv.gz` | `barcode`, `tile_id`, `weight`: every in-tissue Visium HD bin / Visium spot and the share of it in each candidate tile (1 for bins and spot-centred tiles; the area share for Visium spots on the grid) |
| `<id>.thumbnail.png`, `<id>.mask.png` | thumbnail at `--mask_mpp` and the tissue mask used |
| `<id>.overlay.png` | thumbnail with spatial units (blue tint) and tiles (green kept, orange dropped although they have enough tissue) |
| `<id>.tissue_thresholds.png` | the tiles each tissue threshold of `--qc_tissue_thresholds` would keep, with counts |
| `<id>.mask_compare.png`, `.tsv` | with `--mask_compare`: the mask used next to the other methods and finer resolutions; per mask: Otsu threshold, tissue share, Dice overlap with the mask used, tiles gained and lost, agreement with Space Ranger's tissue call |
| `<id>.prepare.json` | every pixel-size candidate and the value used (`native`), scale factor, image sizes, thumbnail scale factors (`fullres_to_thumbnail`), mask method and threshold, spatial-unit checks, tile counts (`n_extract`, `n_keep`) and drop reasons, all parameters; `"status": "skipped"` when a scale would need upsampling |

## `<sample>/mpp<scale>/2_features/` — the input images of both extractors (Process 1b)

* `<id>.channels.json`: the input sets that need bands in the channels image (`uni2h_inputs`; `lbp_sets`: `rgb` and `rgb_he` only — H and E are always written, so `he`, `h` and `e` change nothing here; the sets fastLBP computed are in `lbp.h5`), the bands of the channels image, the stain vectors (`stain_vectors`: method `slide` or `standard`, H, E and R = H × E in optical density, the angle between H and E and to the standard vectors, the number of stained pixels used, the share of their squared optical density in the H–E plane, and a `note` when the standard vectors had to be used or H and E are poorly separated), the H/E mapping and the share of pixels above it, and the `rgb_he` summary (median, 90th-percentile and largest share of optical density removed per tile; median change of R, G, B).
* `<id>.rgb_he_qc.png`: the slide next to its version rebuilt from H and E only, how much each pixel changed (white = unchanged, darkest = 40 levels or more), and the tiles with the median, 90th-percentile and largest change.
* `<id>.rgb_he_qc.tsv`: per extracted tile, `residual_share` (share of its optical density that `rgb_he` removes), `mean_abs_change` (mean change of R, G and B, in levels of 255) and `changed_fraction` (share of pixels where R, G or B moves by more than 10 levels).
* `<id>.channels.tif` (with `--publish_images`): the channels image, 8 bits per band, bands in the order listed in `channels.json` (H, E; R, G, B for fastLBP's `rgb`; R_he, G_he, B_he = `rgb_he`).

## `<sample>/mpp<scale>/2_features/` — Output2a (UNI2-h)

`<id>.uni2h.h5`: `/tile_id` (n) and one block per input set, `/blocks/UNI2H_RGB/X` and `/blocks/UNI2H_RGB_HE/X` (n × 1536, float32; columns `uni2h_rgb_0000`… and `uni2h_rgb_he_0000`…); attributes record the model source, weights checksum, precision, normalisation, the input set and, for `rgb_he`, the stain vectors.

## `<sample>/mpp<scale>/2_features/` — Output2b (LBP)

* `<id>.lbp.h5`: `/tile_id` and one block per channel, `/blocks/LBP_<channel>/X` (n × 1145 raw counts with the default radii; channels R, G, B, R_HE, G_HE, B_HE, H, E as requested by `--lbp_channels`, each computed once; columns named `<channel>_r<R>_p<P>_u<code>`), with `--lbp_center` also `/blocks/LBP_CENTER_<channel>/X` (mean code vector of the central 2 × 2 pixels), and `/blocks/INTENSITY_HE/X` (n × 10). The file attribute `channel_sets` lists the input sets computed (JSON text, e.g. `["rgb", "rgb_he", "he", "h", "e"]`).
* The exports, the QC page and the clustering build one **view** per input set from these blocks:

  | view | input set | blocks, in this order | columns (default radii) |
  |---|---|---|---|
  | `LBP_RGB` | `rgb` | R, G, B of the slide | 3 × 1145 = 3435 |
  | `LBP_RGB_HE` | `rgb_he` | R_he, G_he, B_he: R, G, B of the slide rebuilt from H and E only | 3435 |
  | `LBP_HE` | `he` | H, then E (the stain amounts) | 2 × 1145 = 2290 |
  | `LBP_H` | `h` | H (haematoxylin) alone | 1145 |
  | `LBP_E` | `e` | E (eosin) alone | 1145 |

  `LBP_HE`, `LBP_H` and `LBP_E` share the same H and E blocks: `LBP_HE` is `LBP_H` and `LBP_E` side by side. With `--lbp_center`, `LBP_CENTER_RGB`, … follow the same sets. Files written by tileparity 0.4.0 or earlier give the same views as before (`h` and `e` did not exist yet).
* `<id>.lbp_qc.png`, `.tsv`: the share of each tile's pixels with an irregular pattern, per channel and radius (mean, 10th, 50th and 90th percentile over the extracted tiles).

## `<sample>/mpp<scale>/3_expression/` — Output3

`<id>.counts.h5` (10x-style CSC matrix, genes × tiles; `/matrix/barcodes` holds tile ids; integer counts, or float with `--visium_split fraction`, as the attribute `integer_counts` says), `<id>.counts_summary.tsv` (`n_units_summed`, `units_equiv`, `total_counts`, `n_genes_detected` per tile), `<id>.aggregate.json` (split method and seed, the share of the assigned units' molecules that landed in extracted tiles).

## `<sample>/mpp<scale>/4_clustering/` — clustering of every view (with `--cluster`)

The figures and tables of the tile set `extended` (`*_extended.png`) are in `4_clustering/sensitivity/`; those of `--redundancy`, `--relevance` and `--texture_genes`, written by the same step, in `5_redundancy/`, `6_relevance/` and `9_texture_genes/` (with their own `sensitivity/`).

* `<id>.clusters.tsv.gz`: one row per extracted tile: `tile_id`, `in_keep`, `in_extended` (the two tile sets) and the cluster of the tile in every clustering, in columns `<set>_<view>_<method>_k<k>` (e.g. `keep_UNI2H_RGB_leiden_k8`; empty for tiles outside the set). Clusters are numbered from 0, the largest, separately for every view and slide.
* `<id>.cluster_agreement.tsv`: one row per pair of views, tile set, method and k: `set`, `method`, `k`, `view_a`, `view_b`, `n_tiles`, `k_a` and `k_b` (clusters actually reached), `ari`, `nmi`, `null_moves`, `null_ari_mean`, `null_ari_p05`, `null_ari_p50`, `null_ari_p95` and `p_null` (the spatial null; `NA` without a tile grid) and `ari_corrected` = (ARI − `null_ari_mean`) / (1 − `null_ari_mean`), the share of the way from the agreement of two unrelated maps with the same patchiness (0) to identical partitions (1). Rows with `method` = `leiden_vs_kmeans` compare the two methods on the same view.
* `<id>.cluster_summary.tsv`: one row per set, method and pair of views: `n_k` (values of k reached by both), `ari_mean_k` and `ari_corrected_mean_k` (averages over k), `k_show` (the k of the figures), `ari_k_show`, `ari_corrected_k_show`, `null_ari_p95_k_show` and `above_null_k_show`.
* `<id>.cluster_f1.tsv`: one row per set, method, k, view and domain (cluster of the reference view): `n_domain`, `matched_cluster` (the view's cluster matched one-to-one to it), `n_cluster`, `n_both`, `precision`, `recall`, `f1`. Macro-F1 = the mean of `f1` over the domains.
* `<id>.cluster_stability.tsv`: per subsample (`rep`), set `keep`, method, k and view: `n_tiles`, `k_reached`, `ari_with_reference` (with the reference view clustered on the same subsample) and `ari_with_full` (with the view's own clustering of all tiles).
* `<id>.cluster_representatives.tsv`: the tiles of the galleries: per view, method and the k shown, the `rank`-th tile closest to the centre of every cluster (`kind` = `cluster`, `group` = cluster, `colour` = the reference cluster it is matched to, `value` = distance), and for PCs 1–3 the tiles with the highest and lowest scores (`pc_high`, `pc_low`).
* `<id>.cluster.json`: the parameters, `view_descriptions` (what each view is: `"LBP_H": "LBP histograms of the H (haematoxylin) amount alone"`, …), and per tile set its definition, size, the values of k used, the k shown per method (`k_show`, with `k_choice`: the score of every k, and `k_show_rule`), the reference view and, per view, the features, principal components, Leiden resolution and clusters reached for every k; the reason when a set or view was not clustered.
* `<id>.cluster_agreement_<set>.png`: ARI of every pair of views at the k shown (per method; the grey diagonal compares the two methods on one view; `<= null` marks values that do not exceed the 95th percentile of their spatial null), the ARI averaged over k with the corrected ARI, and the ARI of every view with the reference view for every k, with the spatial null and the k shown marked.
* `<id>.cluster_f1_<set>.png`: F1 of every reference domain for every view at the k shown, and macro-F1 by k.
* `<id>.cluster_stability_keep.png`: the ARI with the reference view on subsamples (mean ± standard deviation) and the ARI of every view's subsample clustering with its clustering of all tiles, by k.
* `<id>.cluster_maps_<set>.png`: the clusters of every view on the slide, coloured after the matching clusters of the reference view (`EXPRESSION`, or `UNI2H_RGB` for slides without expression).
* `<id>.cluster_contingency_keep.png`: for every view, where the tiles of each of its clusters fall among the reference view's clusters.

The caption of every clustering figure ends with the list of the views it shows and what each one is (`Views: UNI2H_RGB = UNI2-h embedding of the slide (1536 values per tile); …`), so a figure can be read without this page.

With `--cluster_lbp_recipes hellinger,scanpy,zscore` (a diagnostic), every LBP view is also prepared like expression and like UNI2-h and clustered as views `<view>.scanpy` and `<view>.zscore` (e.g. `LBP_RGB.scanpy`): their labels are in `clusters.tsv.gz` (`keep_LBP_RGB.scanpy_leiden_k8`, after the default views) and their agreement with every other view in `cluster_agreement.tsv`; `cluster.json` lists them per set in `recipe_views_clustered` and describes the recipes in `lbp_recipes`. The heatmaps, maps and contingency tables keep to the default views, and one more figure compares the preparations:

* `<id>.cluster_lbp_recipes_<set>.png`: for every LBP view, its ARI with the reference view by k, one line per preparation (`hellinger`, the default; `scanpy`; `zscore`), Leiden and k-means.

In `5_redundancy/`, with `--redundancy` (set `keep`; method in [design.md](design.md#optional-redundancy-between-views---redundancy)):

* `<id>.redundancy.tsv`: one row per ordered pair of views: `set`, `predictor`, `target`, `n_tiles`, `n_folds`, `block_um`, `n_pcs_predictor`, `n_pcs_target`, `target_pc_variance` (the share of the target's variance its principal components keep), `r2` (the share of the target's component variance that the predictor predicts, out of sample), `r2_pc1` (of its first component), `r2_pcs1_5` (of its first five, weighted by variance) and `alpha_median` (the ridge penalty).
* `<id>.redundancy_pcs.tsv.gz`: the R² of every principal component of every target (`pc`, its `variance_share`, `r2`).
* `<id>.redundancy_tiles.tsv.gz`: per tile, its cross-validation `fold` and, for UNI2-h and LBP on the same pixels both ways, `unexplained_<target>_from_<predictor>`: the part of the target that the predictor does not predict, relative to the target's average variation (mean over the tiles = 1 − R²).
* `<id>.redundancy_keep.png`: the matrix of R² (rows predict columns) and the R² of each component for UNI2-h and LBP on the same pixels.
* `<id>.redundancy_maps_keep.png`: the H&E thumbnail and the per-tile unexplained part on the slide.
* `<id>.cluster.json`: `redundancy` records the views, the folds and their sizes, the block size, the null and the bootstrap.

Since 0.6.0 `redundancy.tsv` also has `r2_fold_min`, `r2_fold_max`, `r2_fold_sd` (R² of each fold's tiles), `r2_ci_low` and `r2_ci_high` (95 % block-bootstrap interval), `null_moves`, `r2_null_mean`, `r2_null_p95` and `p_null` (the spatial null: the predictor's map moved over the tile grid; since 0.7.1 every null map is a mosaic of a few moves covering almost every tile, fitted on the same tiles as the real map).

In `6_relevance/`, with `--relevance` (set `keep`; method in [design.md](design.md#optional-relevance-what-the-image-predicts-of-the-expression---relevance)):

* `<id>.relevance.tsv`: one row per predictor (`kind` = `view`, or `joint` for two views side by side, named `<a>+<b>`): `r2` of the expression's principal components, `r2_pc1` … `r2_pc5` (each component on its own), `r2_ci_low`, `r2_ci_high`, `r2_fold_sd`, for single views the spatial null (`r2_null_mean`, `r2_null_p95`, `p_null`), and the split-half noise ceiling: `r2_half` (half B's components from the view), `r2_ceiling` (since 0.7.1: the share of half B's variance that the two halves share, i.e. that is not sampling noise; until 0.7.0 the R² of half B from half A) and `fraction` = `r2_half` / `r2_ceiling`, the share of the reachable.
* `<id>.relevance_partition.tsv`: per pair of views A, B: `r2_a`, `r2_b`, `r2_joint` (one regression on the components of both views), `only_a` (= `r2_joint` − `r2_b`), `only_b` (= `r2_joint` − `r2_a`), `shared` (= `r2_a` + `r2_b` − `r2_joint`), `not_explained` (= 1 − `r2_joint`). Until 0.7.0: `r2_ab`, `unique_a`, `unique_b`.
* `<id>.relevance_genes.tsv.gz`: per gene (`gene_id`, `gene_name`): `split_half_r` and `reliability` (Spearman–Brown, roughly the largest R² its sampling noise allows); `r2_<view>` for every gene view, its null (`r2_null_mean_<view>`, `r2_null_sd_<view>`, `r2_null_p95_<view>`), `z_<view>` (for ranking), `p_<view>` (empirical, one-sided: (1 + moves reaching the real R²) / (1 + moves)) and `q_<view>` (Benjamini–Hochberg); `r2_<a>+<b>` and `adds_<b>_to_<a>` for UNI2-h + LBP and INTENSITY_HE + LBP.
* `<id>.relevance_gene_partition.tsv.gz`: per gene and pair (UNI2H_RGB + LBP_RGB, INTENSITY_HE + LBP_RGB): `r2_a`, `r2_b`, `r2_joint`, `only_a`, `only_b`, `shared`, `not_explained`, the q-values of both views, `split_half_r` and `reliability` (`r2_ab` until 0.7.0).
* `<id>.relevance_keep.png`, `<id>.relevance_genes_keep.png` (genes coloured by which views beat the null: both, only LBP, only UNI2-h, neither), `<id>.relevance_gene_partition_keep.png`: the figures.

In `4_clustering/`, with `--markers` (set `keep`):

* `<id>.markers.tsv.gz`: per method, k and expression domain, its best `--markers_top` genes: `auroc`, `log2fc`, `pct_in`, `pct_out`, `mean_in`, `mean_out` (counts per 10 000), the domain's size (`n_in`) and `rank`.
* `<id>.markers_domains.tsv`: per method, k and domain, its size and the F1 of every image view (`f1_<view>`).
* `<id>.cluster_markers_keep.png`: at the k shown, one row per domain with the F1 of every view and its best markers.

In `9_texture_genes/`, with `--texture_genes` (set `keep`):

* `<id>.texture_genes.tsv.gz`: per texture feature (`feature` = `<type>_r<radius>`, `type`, `radius_px`) and gene: `rho` (partial Spearman, depth removed), `n_tiles`, `n_eff` (effective number of tiles of the modified t-test), `p`, `q`.
* `<id>.texture_genes_summary.tsv`: per feature, the genes with q < 0.05 (positive, negative) and the strongest gene.
* `<id>.texture_genes_keep.png`: the figure.

With `--expression_thin_to`, `cluster.json` records the thinning (`expression_thinning`: target, probability, median depth before and after), and every figure's caption says so.

## `<sample>/mpp<scale>/galleries/` — typical tiles (with `--cluster`, `--cluster_gallery`)

* `<id>.gallery_<view>.png`: for every view, the most typical tiles of every cluster at the k shown (Leiden when computed) and the tiles at both ends of principal components 1–3, cut from Process 1's image.

## `<sample>/mpp<scale>/7_cca/` — canonical correlation (with `--cca`)

Method: [design.md](design.md#optional-canonical-correlation-of-uni2-h-lbp-and-expression---cca). Analyses (`analysis` column): `uni_lbp` (UNI2-h against LBP), `uni_expression`, `lbp_expression` (each view against the expression), `uni_expression_beyond_lbp`, `lbp_expression_beyond_uni` (partial CCA: the view against the expression, both cleared of the other view).

* `<id>.cca.tsv`: one row per analysis and axis: `rho_in_sample`, `rho_cv` (cross-validated), `rho_null_mean`, `rho_null_p95`, `p_null`, `null_n` (spatial null); `r2_a_axis`, `r2_a_cumulative` (the expression predicted from the first table's variate k, alone and with the axes before it; for the partial analyses, the share of the expression's whole variation the axis adds beyond the other view) and, for `uni_lbp`, `r2_b_axis`, `r2_b_cumulative` (from LBP's variates).
* `<id>.cca_parts.tsv`: the parts of the R² partition: `only` UNI2-h (given LBP), `only` LBP (given UNI2-h), `shared`, and each view `alone`; `by_subtraction` (R² differences, as `--relevance`), `by_residuals` (fitted directly on residuals), both with ridge and cross-validated; `cv_least_squares` (0.7.4: least squares throughout, cross-validated; both routes give exactly this value, so a gap between the two ridge routes comes from the penalty); `in_sample_subtraction` and `in_sample_residuals` (least squares on all tiles; equal by the Frisch–Waugh–Lovell theorem, a check of the computation).
* `<id>.cca_genes.tsv`: for the first 3 shared axes (UNI2-h side) and the first 3 'UNI2-h beyond LBP' axes (expression side), the genes most positively (`sign` +) and most negatively (−) correlated with the axis (`--cca_genes_top` per sign).
* `<id>.cca_tiles.tsv.gz`: per keep tile: expression components 1-5 and their cross-validated predictions from each view, the first 3 shared axes (both sides) and the first 3 'UNI2-h beyond LBP' axes (image and expression sides), to map or plot elsewhere.
* `<id>.cca.json`: parameters, status, axes above chance per analysis, R² of each view, the 'only' parts both ways.
* `<id>.cca.png` (canonical correlations, expression per axis, partial CCA, the partition two ways, tiles on axis 1 coloured by expression PC1), `<id>.cca_maps.png` (the axes on the tissue, with their genes) and `<id>.cca_pc_maps.png` (expression components 1-4 measured and predicted from each view).

## `cohort/mpp<scale>/7_cca/` — the canonical correlation of every slide (with `--cca`; with or without `--cluster`)

* `cohort_mpp<scale>.cca.tsv`, `cohort_mpp<scale>.cca_parts.tsv`: every slide's tables with the samplesheet metadata.
* `cohort_mpp<scale>.cca_genes.tsv`: genes among the top positive genes of the 'UNI2-h beyond LBP' axes, with the number of slides, the axes and the mean correlation.
* `cohort_mpp<scale>.cca.png` and `cohort_mpp<scale>.cca_cohort.json`.

## `<sample>/mpp<scale>/8_patch_sweep/` — patch size, LBP radius and image context (with `--patch_sweep`, Visium HD)

Descriptors (`descriptor` column): `lbp_small`, `lbp_medium`, `lbp_large` (LBP of the patch, one radius band), `lbp_all` (LBP of the patch, every radius), `lbp_tile` (LBP of the tile or tiles holding the patch), `lbp_all_tile` (both), `uni_tokens` (UNI2-h patch tokens of the patch), `uni_tile` (UNI2-h class token of the tile), `uni_tokens_tile` (both), `joint` (LBP and UNI2-h together). Method: [design.md](design.md#optional-patch-size-lbp-radius-and-image-context---patch_sweep).

* `<id>.patch_sweep.tsv`: one row per patch size and descriptor: `size_um`, `descriptor`, `extractor`, `context` (patch, tile or both), `radii_px`, `image_um` (side of the image square that LBP of the patch uses: the patch plus the largest radius on every side, µm), `cells_per_side`, `patch_px`, `n_patches`, `n_predictors`, `molecules_median` (molecules per patch), `r2_full` (the expression's components) with `r2_full_ci_low`/`_high`, `r2_half` (half B), `r2_ceiling` (the share of half B's variance the two halves share), `fraction` (= `r2_half` / `r2_ceiling`, the share of the reachable) and `fraction_se`, `n_folds`, `n_genes`, `r2_genes_mean`, `ceiling_genes_mean`, `fraction_genes` (the genes followed one by one: sum of their R² / sum of their ceilings), `ari_k<k>` (single descriptors).
* `<id>.patch_sweep_radius.tsv`: LBP of the patch with one radius at a time: `size_um`, `radius_px`, `radius_um`, `r2_half`, `r2_ceiling`, `fraction`.
* `<id>.patch_sweep_partition.tsv`: per size, LBP (`lbp_all_tile`) against UNI2-h (`uni_tokens_tile`): `r2_lbp`, `r2_uni2h`, `r2_joint`, `only_lbp`, `shared`, `only_uni2h` (R² of half B) and the same divided by the ceiling (`share_*`); `genes_compared` (ceiling ≥ 0.1), `genes_lbp_at_least_uni2h`, `genes_lbp_adds` (R² of both − R² of UNI2-h ≥ 5 % of the gene's ceiling).
* `<id>.patch_sweep_genes.tsv.gz`: per size, descriptor and gene of the fixed list: `r2_half`, `ceiling` (the gene's correlation between the halves) and `fraction` (only where the ceiling is at least 0.1).
* `<id>.patch_sweep_genes_lbp_vs_uni.tsv.gz`: per size and gene: `ceiling`, `r2_lbp`, `r2_uni2h`, `r2_joint`, `only_lbp`, `shared`, `only_uni2h`, `share_lbp`, `share_uni2h`, `share_only_lbp`.
* `<id>.patch_sweep_genes_small_vs_large.tsv`: per descriptor and gene measured at every small size: `fraction_small` (mean over sizes up to 32 µm), `fraction_large` (from 176 µm), `difference` (positive: relatively better with small patches), `ceiling_small`.
* `<id>.patch_sweep.json`: parameters, status, the radii and bands (px and µm), whether UNI2-h was used, the genes followed, the sweet spot of every descriptor, the best LBP descriptor per size, the partition per size and the R² at the tile size (to compare with the main analysis); `<id>.patch_sweep.png` (descriptors, radius bands, every radius, partition, genes, clusters) and `<id>.patch_sweep_genes.png` (genes one by one: LBP against UNI2-h at small sizes and at the tile size, small against large patches).
* Canonical correlation at every size (0.7.4, `--patch_sweep_cca`; method in [design.md](design.md#canonical-correlation-at-every-size-074)): `<id>.patch_sweep_cca.tsv`, one row per size, analysis (as `cca.tsv`: `uni_lbp`, `uni_expression`, `lbp_expression`, `uni_expression_beyond_lbp`, `lbp_expression_beyond_uni`) and axis: `n_patches`, `dims_a`, `dims_b`, `dims_removed` (columns of the two tables and of the view cleared away), `rho_in_sample`, `rho_cv`, `rho_null_mean`, `rho_null_p95`, `p_null`, `null_n`, `r2_a_axis`, `r2_a_cumulative`, `r2_b_axis`, `r2_b_cumulative` (R² of half B's components from the axis' variate, alone and with the axes before it; for the partial analyses, beyond the other view), `r2_ceiling` and the same R² divided by it (`share_*`, share of the reachable); `<id>.patch_sweep_cca_parts.tsv`, per size and view, what `uni_tokens_tile` and `lbp_all_tile` predict beyond each other: `by_subtraction` (= the sweep's partition), `by_residuals`, `cv_least_squares`, the in-sample check and the shares; `<id>.patch_sweep_cca.png`; `patch_sweep.json` (`cca`: per size its status, the axes above chance of every analysis, ρ1, the null and what was skipped).
* `<id>.uni2h_cells.lineage.json`: provenance of the UNI2-h tokens per cell (`UNI2H_CELLS`). The tokens themselves (`uni2h_cells.h5`, about 1.6 GB per slide: cells × 1536 in half precision, and the class token of every kept tile) stay in Nextflow's work folder.

## `cohort/mpp<scale>/8_patch_sweep/` — the patch sweep of every Visium HD slide (with `--patch_sweep`; with or without `--cluster`)

* `cohort_mpp<scale>.patch_sweep.tsv`: every slide's `patch_sweep.tsv`, with the samplesheet metadata.
* `cohort_mpp<scale>.patch_sweep_mean.tsv`: per descriptor and size, the mean, standard deviation, lowest and highest over the slides of `fraction`, `fraction_genes`, `r2_full`, `r2_half` and `r2_ceiling`, and the number of slides.
* `cohort_mpp<scale>.patch_sweep_radius.tsv`: per radius and size, the mean share of the reachable.
* `cohort_mpp<scale>.patch_sweep_partition.tsv`: every slide's partition, with the metadata.
* `cohort_mpp<scale>.patch_sweep_genes_lbp_vs_uni.tsv`: per gene and size, the slides where it is measured, where LBP is at least as good as UNI2-h and where LBP adds to UNI2-h, and the mean shares.
* `cohort_mpp<scale>.patch_sweep_genes_small_vs_large.tsv`: per descriptor and gene, on how many slides it is predicted relatively better with small patches.
* `cohort_mpp<scale>.patch_sweep.png` and `cohort_mpp<scale>.patch_sweep_cohort.json` (sweet spots of the mean, mean partition, the genes for which LBP adds to UNI2-h or does at least as well on every slide; `cca`: the axes above chance of every slide, size and analysis).
* `cohort_mpp<scale>.patch_sweep_cca.tsv`, `cohort_mpp<scale>.patch_sweep_cca_parts.tsv` (every slide's tables, with the metadata) and `cohort_mpp<scale>.patch_sweep_cca.png` (means over the slides).

## `cohort/mpp<scale>/` — every slide together (with `--cluster`, `--cohort_summary`)

The report, `long.tsv.gz`, `key.tsv`, `groups.*` and the lineage at the top of the folder; agreement, ARI by k, F1, stability and domains in `4_clustering/`; redundancy in `5_redundancy/`; relevance, partition, gene partition and genes in `6_relevance/`; texture genes in `9_texture_genes/`.

* `cohort_mpp<scale>.long.tsv.gz`: one row per slide, analysis (`agreement`, `f1`, `stability`, `redundancy`, `relevance`, `relevance_partition`), set, method, k, views `a` and `b`, `metric` and `value`, with the samplesheet metadata.
* `cohort_mpp<scale>.key.tsv`: one row per slide and image view: ARI and corrected ARI averaged over k and at the k shown (k-means and Leiden), macro-F1 averaged over k, stability, relevance R², and the metadata.
* `cohort_mpp<scale>.groups.tsv`: with a grouping column (`--cohort_group`): every key number per group (patients averaged), the test used (paired Wilcoxon, Mann–Whitney or Kruskal–Wallis) and its p-value.
* `cohort_mpp<scale>.ari_by_k.tsv`: per method, view and k, the raw and corrected ARI with EXPRESSION over the slides (mean, median, lowest, highest, slides) and `best_k` (largest median corrected ARI).
* `cohort_mpp<scale>.genes.tsv.gz`: every gene's R² from each view, mean over the slides, the number of slides, in how many it beats the null from each view (q < 0.05) and its mean reliability.
* `cohort_mpp<scale>.partition.tsv` (0.7.1): per slide and pair of views, the partition of the expression's components (as each slide's `relevance_partition.tsv`).
* `cohort_mpp<scale>.gene_partition.tsv`: per slide, pair of views and group of genes (`all`, `well_measured`: reliability ≥ 0.5), the mean over the genes of `only_a`, `shared`, `only_b`, `r2_joint`, `not_explained` and `reliability` (since 0.7.1; until 0.7.0 sums over the genes that beat the null and their shares).
* `cohort_mpp<scale>.domains.tsv` (with `--markers`): per slide and method, the expression domains at the k shown with the F1 of every view and their best markers, to name the domains across slides.
* `cohort_mpp<scale>.texture_genes.tsv.gz` (with `--texture_genes`): per feature and gene, the slides tested, the median rho and the slides with q < 0.05 of each sign.
* figures (`agreement`, `ari_by_k`, `ari_by_k_corrected`, `stability`, `f1`, `redundancy`, `relevance`, `partition`, `gene_partition`, `texture_genes`, `groups`) and `cohort_mpp<scale>.report.html`, one page with every figure, the key table, the expression domains and links to every slide's figures.

## `export/mpp<scale>/`

* `spe/<id>.rds` and `spe/combined_mpp<scale>.rds` — SpatialExperiment: `assay(spe, "counts")`, `colData(spe)` (tile table of the extracted tiles; with `--cluster` also the Leiden labels of the set `keep`, `cluster_<view>_leiden_k<k>`, text, `NA` outside the set), `spatialCoords(spe)` (tile centres, full-resolution px), `reducedDims(spe)` (`UNI2H_RGB`, `UNI2H_RGB_HE`, `LBP_RGB`, `LBP_RGB_HE`, `LBP_HE`, `LBP_H`, `LBP_E`, `LBP_CENTER_*`, `INTENSITY_HE`, those computed; the LBP views are in the table above), `imgData(spe)` (thumbnail), `metadata(spe)$tileparity` (provenance — including `channels`, the content of `channels.json` with the stain vectors — and `lineage`, JSON text).
* `anndata/<id>.h5ad` and `anndata/combined_mpp<scale>.h5ad` — AnnData: `X` (tiles × genes counts, int32 or float32), `obs` (tile table; with `--cluster` also `cluster_<view>_leiden_k<k>`, text, empty outside the set `keep`), `obsm` (`X_uni2h_rgb`, `X_uni2h_rgb_he`, `X_lbp_rgb`, `X_lbp_rgb_he`, `X_lbp_he`, `X_lbp_h`, `X_lbp_e`, `X_lbp_center_*`, `X_intensity_he`, `spatial`), `uns["spatial"]` (thumbnail and scale factor, compatible with `scanpy.pl.spatial`), `uns["tileparity"]` (column names, provenance, `lineage`).
* `*.lineage.json` — the lineage of each object, including the checksum of the object file.

Both formats hold the same content. To write only one, add `--skip_anndata` or `--skip_spe`; [anndataR](https://bioconductor.org/packages/release/bioc/html/anndataR.html) converts between them (e.g. read an `.h5ad` in R as a SpatialExperiment), which may be the lighter option for large datasets.

```r
spe <- readRDS("results/export/mpp0.5000/spe/combined_mpp0.5000.rds")
spe <- spe[, spe$keep]                     # the default analysis set
uni <- reducedDim(spe, "UNI2H_RGB")        # tiles x 1536, UNI2-h on the slide
uni_he <- reducedDim(spe, "UNI2H_RGB_HE")  # tiles x 1536, UNI2-h on the slide rebuilt from H and E only
lbp <- reducedDim(spe, "LBP_RGB") / 50176  # LBP frequencies (224 x 224 px tiles), R then G then B
lbp_h <- reducedDim(spe, "LBP_H") / 50176  # with --lbp_channels ...,h: LBP of the H amount alone
```

## `qc/mpp<scale>/`

With `--qc_umap`: `combined_mpp<scale>.qc_umap.html` (interactive 3-D UMAP of every view, the LBP views of the table above included; works offline), `combined_mpp<scale>.qc_umap.tsv.gz` (the coordinates: `tile_id`, `view`, `umap1`–`umap3`) and its lineage.

## `pipeline_info/`

`software_versions.yml` (versions used by every process), Nextflow execution report, timeline, trace and DAG.
