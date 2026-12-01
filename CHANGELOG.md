# Changelog

## 0.7.4 (2026-12-01)

Results in one folder per analysis with a map of everything (`index.html`), and the canonical correlation at every size of the patch sweep. The methods and every number of the earlier analyses are unchanged (checked: the patch sweep's tables of 0.7.3 and 0.7.4 are byte-identical on the same slide); the canonical correlation gains one reference column.

**Results by analysis, and their map**

* Every slide and scale has one folder per analysis, numbered in reading order: `1_prepare`, `2_features` (stain channels, LBP, UNI2-h), `3_expression`, `4_clustering` (clusters, agreement, F1, stability, domain markers), `5_redundancy`, `6_relevance`, `7_cca`, `8_patch_sweep`, `9_texture_genes` and `galleries` (until 0.7.3: `prepare/`, `channels/`, `lbp/`, `uni2h/`, `st/`, `cluster/`, `gallery/`, `cca/`, `patch_sweep/`). The figures and tables of the tile set `extended` (a sensitivity check) go to a `sensitivity/` folder inside their analysis. `cohort/mpp<scale>/` has the same numbered folders, with the report, key numbers, long table and group comparisons at its top. File names are unchanged.
* `index.html` at the top of `--outdir` (`bin/tp_index.py`, written when a run ends; `--results_map`, on): pick a slide (or the cohort) and an analysis; for each, the question it answers, the reason when a step was not computed, the figures in reading order (each with its own explanation underneath), the sensitivity checks folded away, every table with one line on what it holds, and the lineage files. The first page shows which analysis exists for which slide, the cohort reports and key numbers, and the run's reports. Standard library only, so it also runs by hand on the results of earlier versions (`python3 bin/tp_index.py results_v070`) and on the machine that runs Nextflow; `--check` verifies that every file is where the publishing rules put it.
* `bin/tileparity_lib/layout.py` holds the folder of every file; the cohort report links to every slide's figures through it, and a test checks it against the rules of `conf/modules.config`.

**Patch sweep: canonical correlation at every size (`--patch_sweep_cca`, on with `--patch_sweep`)**

* At every patch size, on the sweep's own patches, folds and half B of the expression: UNI2-h (patch tokens and tile class token) against LBP (patch and tile), each against the expression, and partial CCA (each view against the expression, both cleared of the other view), as `--cca` does with tiles. Canonical correlations in sample, cross-validated and under the spatial null of the patch grid; the expression every axis carries, as a share of the reachable.
* The same number of columns at every size (`--patch_sweep_cca_pcs`, 10 per block: 20 per view and 20 expression components), so that sizes compare: in simulations with about 600 patches (the 224 µm patches of one slide), unrelated smooth tables gave a cross-validated ρ1 of 0.22 with 20 columns and 0.47 with 100, and a true correlation of 0.8 was measured as 0.75 and 0.58. An analysis runs only with at least 10 patches per column of its tables.
* The null at sizes with more patches than `--patch_sweep_max_patches` (a random subset is used): the moves are drawn on the full patch grid and a moved patch that was not picked is replaced by the nearest picked one (at most 3 patches away); with every patch picked it is exactly the null of `--cca` and `--relevance` (tested). In simulations of unrelated smooth maps it gave p < 0.05 about as often with a 15 % subset as with every patch (8.8 % and 8.2 % of 600 runs each). Both are above the nominal 4.8 % (1/21): the mosaic null, the same as that of `--cca`, `--redundancy` and `--relevance`, is somewhat lenient for smooth maps, so a single borderline axis deserves caution (docs/design.md).
* What each view's whole descriptor predicts beyond the other, by subtraction (identical to the sweep's partition), directly on residuals and with least squares (below), where there are at least 10 patches per column of both descriptors.
* `patch_sweep_cca.tsv`, `patch_sweep_cca_parts.tsv`, `patch_sweep_cca.png`, `patch_sweep.json` (`cca`, per size); in the cohort, both tables of every slide, axes above chance per slide (`patch_sweep_cohort.json`) and `patch_sweep_cca.png`. `--patch_sweep_cca_null_shifts` (20).

**Canonical correlation (`--cca`): the 'only' parts with least squares**

* `cca_parts.tsv` gains `cv_least_squares`: what a view predicts beyond the other with least squares throughout, cross-validated. With least squares the subtraction and the residual route are one number out of sample too (in every fold the joint fit predicts the held-out tiles exactly as the fit on residuals, Frisch–Waugh–Lovell; tested to 1e-10), so the two ridge routes can only differ through the penalty. On a synthetic slide the ridge subtraction gave 0.556 of the reachable, least squares 0.539 and the residual route 0.644: the residual route mixes least squares (to clear the other view) and ridge, and its baseline is weaker out of sample. `cca.png` e shows the three values and its caption says how to read a gap; the cohort caption too. `by_subtraction` and `by_residuals` are unchanged.

**Smaller fixes**

* Figures and lineage records named tileparity 0.7.1 as their version since 0.7.2 (the library's version string was not updated); it now follows the pipeline (`0.7.4`), as does `pyproject.toml`.
* The documentation said that 19 null realizations let p reach 0.05: p < 0.05 needs at least 20 (p ≥ 1 / (1 + realizations)).
* The cohort patch sweep figure: 8 µm on the size axis, radii in µm.

## 0.7.3 (2026-11-30)

Canonical correlation analysis, to take the relevance R² apart axis by axis and to check its partition by a second route; the patch sweep in micrometres from one 8 µm bin. Other analyses and their outputs unchanged.

**Canonical correlation (`--cca`, new; `TILEPARITY_CANONICAL`, independent of `--cluster`)**

* CCA (Hotelling 1936) of `--cca_views` (UNI2-h and LBP by default) and the expression, set keep, with the clustering's 50 components per view: canonical correlations in sample, cross-validated (same spatial blocks as the relevance) and against the spatial null (`--cca_null_shifts`, 20).
* UNI2-h against LBP axis by axis, and the expression each axis carries (cross-validated, per axis and cumulative): the R² of each view taken apart without subtracting R² values.
* Each view against the expression, and partial CCA (each view against the expression after both are cleared of the other view): the testable form of 'only UNI2-h' and 'only LBP', with the share of the expression each partial axis adds.
* The 'only' and 'shared' parts of the relevance partition computed two ways, by subtraction and directly from residuals (equal in sample by the Frisch-Waugh-Lovell theorem; checked out of sample).
* Genes and maps of the axes (the first shared axes and the first 'UNI2-h beyond LBP' axes), maps of the expression components measured and predicted from each view, per-tile values (`cca_tiles.tsv.gz`).
* Cohort summary per scale (`TILEPARITY_CANONICAL_COHORT`): curves of all slides, the partition two ways per slide, genes of the 'UNI2-h beyond LBP' axes that recur on several slides.

**Patch sweep**

* Radii and their bands in micrometres: `--patch_sweep_radius_bands_um` (`4,10`: up to a nucleus' radius, up to a cell's, beyond) and `--patch_sweep_max_radius_um` replace `--patch_sweep_radius_bands` and `--patch_sweep_max_radius` (pixels); figures and tables give radii in µm first.
* Patches from one cell: `--patch_sweep_sizes_um` `8:224:8` (8 µm, one Visium HD bin, about one cell). The small-against-large gene comparison now needs a gene measured at half of the small sizes (not all).

## 0.7.2 (2026-11-30)

The patch sweep becomes a comparison of fastLBP and UNI2-h over the settings LBP has and UNI2-h does not. Until 0.7.1 the sweep changed only the patch size: the LBP radii were capped at 8 px (and at a quarter of the patch) at every size, so a larger patch counted more pixels but never larger patterns, and UNI2-h was not in it. Other analyses and their outputs unchanged.

**Patch sweep (`--patch_sweep`)**

* Every radius at every patch size: by default the radii of the main LBP (1–45 px; `--patch_sweep_max_radius` for others). The quarter-of-the-patch rule is gone: codes are computed with the real neighbourhood, so a small patch can be described by patterns that reach beyond it (`image_um` = the patch plus the largest radius on every side).
* Descriptors of a patch, each with 50 components: LBP of the patch by radius band (`--patch_sweep_radius_bands`, `8,19` px) and with every radius; LBP of the tile(s) holding the patch (its surroundings) and both; UNI2-h patch tokens averaged over the patch, UNI2-h class token of the tile and both; LBP and UNI2-h together.
* UNI2-h at the scale of the sweep (`UNI2H_CELLS`, GPU, `--patch_sweep_uni2h`, on): the 14 px patch tokens of every kept tile pooled onto the 8 µm cells (area-weighted), and the tile's class token (identical to Process 2a's). No resizing: UNI2-h stays at its native scale.
* LBP against UNI2-h at every size: only LBP, shared, only UNI2-h, on half B and as shares of the reachable (`patch_sweep_partition.tsv`); per gene (`patch_sweep_genes_lbp_vs_uni.tsv.gz`): whether LBP alone does at least as well as UNI2-h and whether it adds at least 5 % of the gene's ceiling.
* Every radius alone: all 13 radii at every size (until 0.7.1 the radii up to 8 px).
* `patch_sweep.tsv` has one row per size and descriptor (new columns `descriptor`, `extractor`, `context`, `radii_px`, `image_um`, `n_predictors`; `n_radii` and `max_radius_px` replaced by `radii_px`). The expression uses the clustering's number of most variable genes (`--cluster_n_hvg`, 2 000; the sweep used 1 000), so at 112 µm `lbp_all` and `uni_tile` can be compared with the main analysis' R² (`patch_sweep.json`, `at_tile_size`).
* New figure `patch_sweep_genes.png` (genes one by one: LBP against UNI2-h at small sizes and at the tile size; small against large patches).
* Own cohort summary (`TILEPARITY_PATCH_SWEEP_COHORT`), independent of `--cluster`: a run with `--patch_sweep` alone and `-resume` computes only `UNI2H_CELLS`, the sweep and this summary (docs/usage.md). The sweep left the clustering's cohort summary.
* Resources: the sweep asks for 10 CPUs and 36 GB, so that three slides run side by side in a 32-CPU job.

**Figures**

* Line charts can draw dashed series (the tile-only descriptors).

## 0.7.1 (2026-11-25)

Fixes found in the first real run of 0.7.0 (colorectal folder), each checked against simulations with a known truth (`tests/python/test_analyses_070.py`), and the patch sweep gene by gene.

**Statistics**

* Noise ceiling (relevance and patch sweep): the ceiling is now the share of half B's variance that the two random halves share (their covariance along half B's component axes over half B's variance), i.e. the share that is not sampling noise. Until 0.7.0 it was the R² of half B predicted from half A, which counts half A's noise against the ceiling (about r² instead of r) and inflated the share of the reachable where molecules are few (above 1 for the colorectal slides thinned to 1 000 molecules per tile; in the patch sweep, most in the smallest patches). In simulation the new ceiling matches the oracle at every depth and the share of the reachable no longer depends on the depth.
* Spatial null of R² (redundancy, relevance, per-gene relevance): every null realization is now a mosaic of a few moves that gives (almost) every tile a partner, fitted on the same tiles and folds as the real map. A single move keeps only part of the tiles, and an out-of-sample R² on fewer tiles is lower even by chance. In simulations the single-move null exceeded its level when moves kept few tiles (10.5 % of noise genes with p < 0.05 at 34 % overlap); the mosaic null keeps it at every overlap (3 %) and has more power. On the colorectal slides the moves keep 64–83 % of the tiles, where the single-move null was nearly calibrated.
* Corrected ARI: unchanged (its single-move null is conservative when moves keep few tiles, and nearly exact above 60 %; mosaics would err the other way). `cluster.json` now records the moves' `overlap_median`.

**Patch sweep**

* Genes one by one: a fixed list of genes (`--patch_sweep_genes`, 500, the most variable at `--patch_sweep_gene_size_um`, 112 µm) followed at every size, each with its own ceiling: `fraction_genes` per size, `patch_sweep_genes.tsv.gz` per gene and size, `patch_sweep_genes_small_vs_large.tsv` (is a gene predicted relatively better with small patches?), a new panel in the figure, and in the cohort `patch_sweep_genes.tsv` (on how many slides).

**Figures and tables**

* Partition (joint model, shared, only A, only B): columns renamed to say what they are (`r2_joint`, `only_a`, `only_b`, `shared`, `not_explained`; until 0.7.0 `r2_ab`, `unique_a`, `unique_b`), and every figure draws the whole variance from 0 to 1 with the part neither view predicts, instead of shares that summed to 1. The per-gene figure averages over all genes and over the well-measured ones (reliability ≥ 0.5) with the reliability as a tick; the cohort has the partition of the expression's components (`partition.png`, `partition.tsv`) and of the genes (`gene_partition.png`).
* Cohort texture figure: the columns are ordered by type and radius (they followed the table's order).
* Captions explain q (Benjamini–Hochberg) and the colour scale of the texture heatmaps (saturated at the 98th percentile of |rho| shown; rho ranges from −1 to 1).

## 0.7.0 (2026-11-24)

The analyses agreed after the 0.6.0 results: correct p-values for the genes, a noise ceiling for the expression, what UNI2-h sees beyond LBP texture gene by gene, the expression domains named by their markers, and named texture features against genes. Core outputs and defaults unchanged; one default of `--relevance` changed (`--relevance_gene_null_shifts` 20 → 199).

**Relevance (`--relevance`)**

* Fix: the per-gene spatial null now fits every moved map with exactly the rule of the real fit (one ridge penalty per gene, chosen by generalised cross-validation), and the p-value is empirical, (1 + moves reaching the real R²) / (1 + moves), instead of a normal approximation. With the 0.6 null the q-values were too optimistic. Default moves 20 → 199; the ridge per gene goes through the SVD of the predictors, so 199 moves cost minutes.
* Split-half noise ceiling: `r2_half`, `r2_ceiling` and `fraction` (the share of the reachable) in `relevance.tsv`; R² of each of PCs 1–5 (`r2_pc1` … `r2_pc5`); per gene, `split_half_r` and `reliability` (Spearman–Brown).
* Per gene, the R² of UNI2-h and LBP together split into only UNI2-h, shared and only LBP (also INTENSITY_HE with LBP): `relevance_gene_partition.tsv.gz`, `relevance_gene_partition_keep.png`.
* `relevance_genes_keep.png` has four colours (both views beat the null, only LBP, only UNI2-h, neither) with counts; `relevance_keep.png` shows the share of the reachable and the R² per component.

**New optional analyses (with `--cluster`)**

* `--markers`: marker genes of every expression domain (AUROC, log2 fold change, detection), every method and k: `markers.tsv.gz`, `markers_domains.tsv` (with the F1 of every view), `cluster_markers_keep.png`.
* `--texture_genes`: 52 named LBP texture features (bright spot, dark spot or flat, edge, irregular × 13 radii) against the most variable genes, partial Spearman with depth removed, modified t-test for spatial autocorrelation (Clifford et al. 1989; Dutilleul 1993), Benjamini–Hochberg: `texture_genes.tsv.gz`, `texture_genes_summary.tsv`, `texture_genes_keep.png`.
* `--expression_thin_to`: thin the counts to a median depth before the clustering step's analyses (sensitivity to depth).

**Cohort summary**

* New figures: agreement by k corrected for the spatial null (`ari_by_k_corrected.png`, with the best k), stability over the slides (`stability.png`), gene partition per slide (`gene_partition.png`), replicated texture–gene associations (`texture_genes.png`); `relevance.png` adds the share of the reachable.
* New tables: `ari_by_k.tsv`, `gene_partition.tsv`, `domains.tsv`, `texture_genes.tsv.gz`; `genes.tsv.gz` counts the slides where each gene beats the null. `patch_sweep.tsv` is now published (it was written but not declared as an output).

**Other**

* Container images unchanged (no new dependency); library version 0.7.0.

## 0.6.1 (2026-11-14)

* Fix: the combined AnnData export failed for HEST samples whose genes are named by symbol only (a few symbols occur twice, and AnnData cannot combine objects with a repeated gene index). Gene names are now made unique (`-1`, `-2`, ... appended to repeats, as AnnData's `var_names_make_unique`) and the original id is kept in `var["gene_id"]`. Found on the skin cohort; the colorectal slides were not affected.

## 0.6.0 (2026-11-13)

What the 0.5.0 run on real slides asked for, and the analyses agreed after it: how much to trust a clustering and an R², which tissues each view finds, what the image predicts of the expression, the patch size of fastLBP, and every slide in one summary. Core outputs unchanged; one default of the clustering figures changed (`--cluster_k_ref auto`).

**Correction: sample A_P1_CRC**

* `assets/cohort_a_10x_urls.tsv` pointed A_P1_CRC to 10x Genomics' unsuffixed dataset `Visium_HD_Human_Colon_Cancer`, which is patient P2's section processed a second time. It now points to `Visium_HD_Human_Colon_Cancer_P1`. Results labelled P1 in the 0.3.0–0.5.0 runs are P2's section; the two processings served as a technical replicate (`docs/decisions.md`).

**Clustering (`--cluster`)**

* Corrected ARI, (ARI − spatial null mean) / (1 − null mean), in `cluster_agreement.tsv`; `cluster_summary.tsv` with the ARI and corrected ARI averaged over k and the values at the k shown.
* The k of the heatmaps, maps and contingency tables is chosen per method: the k at which the image views agree best with EXPRESSION (`--cluster_k_ref auto`, the new default; a number fixes it as before). The agreement figure adds the ARI averaged over k (with the corrected ARI) and marks the k shown; values not above their null are marked `<= null`.
* F1 per expression domain (one-to-one matching on F1) and macro-F1: `cluster_f1.tsv`, `cluster_f1_<set>.png`.
* Stability: every clustering repeated on 5 subsamples of 90 % of the tiles (`--cluster_stability_reps`, `--cluster_stability_fraction`): `cluster_stability.tsv`, `cluster_stability_keep.png`.
* Tile galleries (`TILEPARITY_GALLERY`, on with `--cluster`, `--cluster_gallery`): for every view, the most typical tiles of every cluster and the tiles at both ends of PCs 1–3 (`gallery/<id>.gallery_<view>.png`, `cluster_representatives.tsv`).
* Cohort summary (`TILEPARITY_COHORT`, on with `--cluster`, `--cohort_summary`): per scale, a long table of every measured value with the samplesheet metadata, key numbers per slide and view, comparisons between the groups of `--cohort_group` with patients (`--cohort_pair`) as the unit, cohort figures and `report.html` (`cohort/mpp<scale>/`).

**Redundancy (`--redundancy`)**

* R² with a 95 % block-bootstrap interval (`--redundancy_bootstrap`), its spread between folds, and a spatial null (the predicting map moved over the tile grid, `--redundancy_null_shifts`) with `p_null`. The heatmap shows the interval under every value.

**New optional analyses**

* `--relevance` (with `--cluster`): R² of the expression's principal components from every image view, variance partitioning between pairs of views (UNI2-h and LBP, LBP and INTENSITY_HE, UNI2-h and INTENSITY_HE), and every one of the 2 000 most variable genes predicted from UNI2H_RGB, LBP_RGB and INTENSITY_HE with a per-gene spatial null (z, p, Benjamini–Hochberg q): `relevance.tsv`, `relevance_partition.tsv`, `relevance_genes.tsv.gz`, two figures.
* `--patch_sweep` (Visium HD slides; `TILEPARITY_PATCH_SWEEP`): LBP codes counted once per 8 µm cell and summed into patches of 16 to 224 µm; expression from the 8 µm bins summed the same way; R² of the expression from LBP per size and per radius, a split-half noise ceiling, the share of the reachable and a sweet spot (`patch_sweep/`).

**Data**

* `assets/cohort_c_skin_hest.tsv`: the inflammatory skin cohort of HEST-1k (Schäbitz et al. 2022; psoriasis, atopic dermatitis, lichen planus; lesional and non-lesional skin; patient, disease, lesion and replicate per section). `scripts/hest_download.py --from-tsv` downloads a table of samples and writes their metadata into the samplesheet (leaving out sections with two patients' biopsies and sections coarser than `--max-mpp`).

**Other**

* `docs/rolandgarros.md` sections 13 (colorectal Visium HD with the real P1) and 14 (the skin cohort); `docs/decisions.md` rows 8 (hellinger kept, with the evidence) and 12–15; FAQ entries on the determinism of the ARI, R² without p-values and what UNI2-h's numbers mean.
* Container images and the library version 0.6.0 (the Python environment is unchanged).

## 0.5.0 (2026-11-11)

Two questions from the meeting with Mark Robinson and Samuel Gunz: what one image view knows that the other does not (redundancy), and whether the preparation of the LBP histograms is arbitrary (alternative preparations). Defaults unchanged.

**Redundancy between the image views (`--redundancy`, with `--cluster`)**

* For every ordered pair of image views of a slide (UNI2-h, LBP and the intensity statistics on each input set; set `keep`), the principal components of one view are predicted from those of the other with ridge regression, in a spatial cross-validation (square blocks of tissue of `--redundancy_block_um`, 1 mm, in `--redundancy_folds`, 5, folds). R² is the share of a view's variance that the other predicts; it is not symmetric, and the asymmetry tells which view contains the other's information. Also the R² of each component, and per tile the part that is not predicted.
* Outputs in `cluster/`: `redundancy.tsv` (every pair), `redundancy_pcs.tsv.gz` (every component), `redundancy_tiles.tsv.gz` (per tile), `redundancy_keep.png` (the R² matrix and the curves per component for UNI2-h and LBP on the same pixels), `redundancy_maps_keep.png` (where each of the two has what the other does not predict), `cluster.json` → `redundancy`. `--redundancy_views` (default `images`) chooses the views.
* The clustering keeps the principal components of every view for it, so both analyses describe the same thing.

**Three preparations of the LBP histograms (`--cluster_lbp_recipes`, a diagnostic)**

* `hellinger,scanpy,zscore`: besides the default preparation (proportions, square root, the same weight per channel and radius), every LBP view is prepared like expression (`scanpy`: counts per 10 000, log1p, the `--cluster_lbp_hvf` share of most variable bins with Scanpy's 'seurat' method, z-scores clipped at 10) and like UNI2-h (`zscore`), and clustered as views `<view>.scanpy` and `<view>.zscore`. Their labels and agreements are in `clusters.tsv.gz` and `cluster_agreement.tsv`; `cluster_lbp_recipes_<set>.png` compares the three against the reference view by k; the heatmaps, maps and contingency tables keep to the default views. `cluster.json` lists them (`recipe_views_clustered`, `lbp_recipes`), and `view_descriptions` describes them.

**Organisation: three levels of parameters**

* `nextflow.config`, the README and `docs/usage.md` group the parameters into the core run (on by default), optional analyses (`--qc_umap`, `--cluster`, `--redundancy`) and diagnostics (`--mask_compare`, `--lbp_center`, `--cluster_lbp_recipes`). No default changed.
* New `docs/decisions.md`: every design decision, the alternatives kept, the diagnostic that re-checks it and the evidence so far.
* `docs/rolandgarros.md` section 12: the run with four samples (the Visium HD slides of patients P2 and P5 added); `assets/cohort_a_10x_urls.tsv` has the download links of P1, P2 and P5. `docs/faq.md`: why the diagonal of the agreement heatmaps is not 1 (it compares Leiden and k-means on one view), and what agreement with expression does and does not say.

**Other changes**

* The colour bars of the figures take a label and a range.
* Environments unchanged (no re-creation with `-profile conda`); container images 0.5.0; 106 unit tests.

## 0.4.1 (2026-11-10)

LBP on the stain amounts themselves. UNI2-h needs three channels, so fastLBP has read the same three-channel images (`rgb`, `rgb_he`); LBP reads one channel at a time and can read the amounts of H and E directly. The new input sets measure how much fastLBP loses by reading the images made for UNI2-h.

**Input sets `h` and `e` (fastLBP only)**

* `--lbp_channels` takes `h` (the H amount alone, view `LBP_H`, 1145 columns) and `e` (the E amount alone, `LBP_E`), besides `he` (H and E side by side, `LBP_HE`, 2290 columns). The LBP of H and of E is computed once, whichever of the three are asked for. Default unchanged (`rgb,rgb_he`); the test profile uses `rgb,rgb_he,he,h,e`.
* The views follow the input sets recorded in `lbp.h5` (attribute `channel_sets`): `he` alone gives `LBP_HE` only, `h` alone `LBP_H` only. The exports (`reducedDims(spe)`: `LBP_H`, `LBP_E`, `LBP_CENTER_H`, `LBP_CENTER_E`; `adata.obsm`: `X_lbp_h`, `X_lbp_e`, …), the 3-D UMAP and the clustering (`--cluster_views` accepts `LBP_H`, `LBP_E`) include them. Files of earlier versions give the same views as before.
* Process 1b receives only the input sets that add bands to the channels image (`rgb`, `rgb_he`): H and E are always written, so `he`, `h` and `e` change neither the channels image nor its task. A finished run can therefore add them with `-resume`, and only fastLBP, the clustering, the exports and the QC page run again; Process 1, Process 1b, UNI2-h and the expression are reused (checked with Nextflow 26.10.3 on the test profile: 36 tasks reused, 22 run). `channels.json` (`lbp_sets`) lists only those sets; the sets fastLBP computed are in `lbp.h5` and in its lineage.

**Knowing what each view is**

* The caption of every clustering figure ends with the views it shows and what each one is (`Views: UNI2H_RGB = UNI2-h embedding of the slide (1536 values per tile); …`); `cluster.json` has the same in `view_descriptions`. New colours for `LBP_H` and `LBP_E` in the curves.
* `docs/output.md` has a table of the LBP views (input set, blocks, columns); `docs/design.md` explains why `he`, `h` and `e` exist and what they answer; `docs/rolandgarros.md` has a new section 11 to add them to the finished run on the server (new `--outdir results_v0.4.1`, what is reused, what is new where); README, `docs/usage.md`, `docs/lbp.md` and `docs/faq.md` describe them.

**Other changes**

* No change to the software environments (`-profile conda` creates nothing again); container images 0.4.1. Unit tests for the new sets, views and captions (100 in all).

## 0.4.0 (2026-10-29)

How much do the feature views agree? An optional clustering step, agreed after the first run on real data (two samples on the UZH server with 0.3.0).

**Clustering of every view, per slide (`--cluster`, new process `TILEPARITY_CLUSTER`)**

* One task per sample and scale (outputs in `<sample>/mpp<scale>/cluster/`): every feature view — `UNI2H_RGB`, `UNI2H_RGB_HE`, `LBP_RGB`, `LBP_RGB_HE`, `LBP_HE`, `INTENSITY_HE` and `EXPRESSION`, those computed — is clustered on its own, and every pair of clusterings is compared.
* Two tile sets: `keep`, and as a sensitivity analysis `extended` (the extracted tiles with at least `--cluster_min_counts` = 0.1 times the slide's median molecules per spatial unit of the `keep` tiles; every extracted tile for slides without expression). A set with the same tiles as `keep` is not clustered twice.
* Preparation as in the QC UMAP, then PCA (50 components). Expression follows Scanpy's standard recipe (counts per 10 000, log1p, 2 000 highly variable genes with the 'seurat' flavour, z-scores clipped at 10).
* Two methods at the same numbers of clusters k (`--cluster_k`, default 2, 3, 4, 6, 8, 10, 12, 15): Leiden on the graph of the 15 nearest neighbours (UMAP weights; the same graph and partition as Scanpy's `neighbors` and `leiden(flavor="igraph")`), with the resolution searched by bisection until the partition has exactly k clusters, and k-means (10 starts) as a check.
* Agreement: adjusted Rand index (ARI) and normalised mutual information for every pair of views, tile set, method and k, and a spatial null (torus translation of one map over the other on the tile grid, 100 moves) for the chance agreement of patchy maps, with its percentiles and a p-value; the Leiden–k-means agreement of every view.
* Outputs: `clusters.tsv.gz` (the label of every tile in every clustering), `cluster_agreement.tsv`, `cluster.json`, and the figures `cluster_agreement_<set>.png` (ARI heatmaps at `--cluster_k_ref` = 8 and curves over k against the null), `cluster_maps_<set>.png` (the clusters of every view on the slide, colours matched to the reference view) and `cluster_contingency_keep.png`.
* The exports add the Leiden labels of the set `keep` to the tile table (`cluster_<view>_leiden_k<k>`, text; `colData(spe)`, `adata.obs`), and their lineage includes the `cluster` step.
* New parameters: `--cluster`, `--cluster_views`, `--cluster_sets`, `--cluster_methods`, `--cluster_k`, `--cluster_k_ref`, `--cluster_n_pcs`, `--cluster_n_neighbors`, `--cluster_n_hvg`, `--cluster_min_counts`, `--cluster_null_shifts`, `--cluster_seed`, all checked at start. The test profile switches the clustering on (k = 2 to 4: the test slides have at most 9 tiles per scale).
* The Python environment adds igraph 1.0.0 (Leiden); container images 0.4.0. With `-profile conda`, the changed environment is created again on the first run, and finished tasks of earlier runs are not reused.

**Documentation**

* `docs/design.md` explains the clustering step by step; `docs/output.md`, `docs/structure.md`, `docs/usage.md`, `docs/faq.md`, the README and CITATIONS.md describe it.
* `docs/rolandgarros.md` corrected after the first run on the server: `$HOME/tileparity` as the folder (the home directories are on the large disk), `env.sh` creates its cache folders (Nextflow stopped without them) and keeps pip's cache there, one folder per run with the job script inside and `cd $SLURM_SUBMIT_DIR`, a quarter of the shared node (32 CPUs, 128 GB) with a `job.config` that limits Nextflow's local executor to the job, the samplesheet written by a short script, the partition (`main`, the default) and the GPU check (`srun --gres=gpu:1 ... nvidia-smi`), no `-profile mamba` advice; new section 10 on `--cluster` and the cohort.

**Other changes**

* `figures.line_chart` takes a colour per series, and its x axis covers every tick.

## 0.3.0 (2026-10-27)

Both extractors now read the same images. Agreed before the first run on real data.

**Input sets: the same pixels for UNI2-h and fastLBP (Process 1b)**

* Process 1b is now `TILEPARITY_CHANNELS` (was `TILEPARITY_LBPCHANNELS`; step `channels` in the lineage, outputs in `<sample>/mpp<scale>/channels/`). It computes every input image of both extractors once, pixel by pixel from the resampled image, so the two extractors read exactly the same pixels.
* Input sets, with the same names for both extractors: `rgb` (the slide as it is) and `rgb_he` (the slide rebuilt from haematoxylin and eosin only: each pixel's optical density projected onto the plane of the two stain colours, i.e. without the colour that is neither H nor E). `--uni2h_inputs` (new, default `rgb,rgb_he`) gives the blocks `UNI2H_RGB` and `UNI2H_RGB_HE`; `--lbp_channels` (default now `rgb,rgb_he`) gives `LBP_RGB` (R, G, B) and `LBP_RGB_HE` (R_he, G_he, B_he). `he` (the H and E amounts, `LBP_HE`) remains available for fastLBP and is off by default.
* **Removed:** the `grey` channel set (`--lbp_channels grey` stops with a message). **Renamed:** the UNI2-h block `UNI2H` is now `UNI2H_RGB` (columns `uni2h_rgb_0000`, …; `obsm["X_uni2h_rgb"]`).
* Stain vectors per slide (`--stain_vectors slide`, default): estimated with the method of Macenko et al. (2009) from about a million pixels of each slide's extracted tiles, with the standard vectors (Ruifrok & Johnston, `--stain_vectors standard`) as an option and as the fallback when a slide's estimate is not reliable. On real H&E the slides' own vectors left 1–4 % of the optical density outside the H–E plane, the standard ones 5–22 %. The `he` channels and the intensity block use the same vectors.
* `channels/<id>.rgb_he_qc.png` and `.tsv`: the slide next to its H&E-only version, how much each pixel changed, the tiles with the median, 90th-percentile and largest change, and the share of optical density removed per tile. `channels.json` records the bands, the stain vectors (also in the lineage and in the exported objects' provenance) and the summary.
* UNI2-h embeds each input set separately (two input sets take twice the GPU time).

**Other changes**

* The exports carry `channels.json` in their provenance (`metadata(spe)$tileparity$channels`, `uns["tileparity"]["provenance"]`), and the 3-D UMAP QC has one view per extractor and input set.
* `scripts/border_effect.py` measures the R channel instead of grey (numbers in `docs/lbp.md` updated).
* `docs/rolandgarros.md`: the conda route for servers without containers (Miniforge, one SLURM job, local executor).
* Container images 0.3.0.

## 0.2.0 (2026-10-24)

Changes discussed and agreed before the first run on real data.

**Tissue mask and tile selection (Process 1)**

* Three automatic mask methods, `--mask_method saturation` (default, as before), `grey` or `od` (mean optical density), and an optional external mask per sample (samplesheet column `mask`, any image of the whole slide).
* `--mask_compare`: figure and table comparing the mask used with the other methods at 4 µm/px and with the saturation mask at finer resolutions (`--mask_compare_mpp`, default 1.0 and 0.5 µm/px; inside the tissue's bounding box for very large slides), with Dice overlap, tiles gained and lost and agreement with Space Ranger's tissue call.
* Two tissue thresholds: features are computed for tiles with at least `--min_tissue_extract` tissue (new column `extract`; default: the same as `--min_tissue`), and `keep` still uses `--min_tissue`. Every later step reads the `extract` tiles. The blur reference uses the tiles with at least `--min_tissue`.
* `tissue_thresholds.png`: which tiles each of `--qc_tissue_thresholds` (30, 50, 80 %) would keep.

**Standard Visium on the grid**

* Standard Visium and HEST samples now use grid tiles by default (`--visium_tiling grid`), like Visium HD: no overlap, and a tile's image matches the area its expression comes from. Spot-centred tiles remain available (`--visium_tiling spot`, or `spot` in a samplesheet row). `scripts/hest_download.py` no longer writes `spot` into the samplesheet.
* Each spot (a 55 µm disc, `--visium_spot_um`) is split between the tiles it touches in proportion to its area in each (`assignment.tsv.gz` has a `weight` column). Process 3 gives each molecule to one tile at random with these probabilities (`--visium_split multinomial`, seed `--split_seed`, recorded), or uses the expected values (`--visium_split fraction`, non-integer counts). New column `st_units_equiv` (spots' worth of area in the tile); tiles need at least `--min_spot_overlap` (0.25) of it.

**LBP (Processes 1b, 2b)**

* Channel sets instead of single channels: `--lbp_channels he,grey` (default), plus `rgb` (R, G, B). Sets are alternatives and stored as separate blocks (`LBP_HE`, `LBP_GREY`, `LBP_RGB`). **Changed value format:** 0.1 accepted `H,E,grey`; 0.2 takes set names.
* `--lbp_center`: optional `LBP_CENTER_*` blocks with the codes of each tile's central 2 × 2 pixels.
* `lbp_qc.png` / `.tsv`: the share of irregular patterns per channel and radius.

**Traceability**

* Every step writes `<id>.<step>.lineage.json`: command, parameters, software versions, input and output files with checksums, and the records of every upstream step. The exported objects (per sample and combined) carry their lineage (`metadata(spe)$tileparity$lineage`, `uns["tileparity"]["lineage"]`).
* Every figure has a caption inside the PNG: what it shows, how to read it, caveats, where it comes from.

**Optional QC**

* `--qc_umap`: one interactive HTML page per scale with a 3-D UMAP of UNI2-h, each LBP channel set (proportions, Hellinger, equal weight per radius and channel) and expression.

**Compatibility, running and documentation**

* Nextflow ≥ 25.04 (0.1 declared ≥ 24.10, but Nextflow 24.10 cannot compile the samplesheet subworkflow); tested with the strict syntax of the current releases (26.04, 26.10): no variable declarations in configs, completion handler inside the workflow, no deprecated `when:` sections or implicit closure parameters. CI stub-runs with 25.04.0 and the latest stable release, and lints with the latest (the linter of 25.04.0 wrongly reports `meta` as undefined in the publishDir closures).
* SLURM partitions and options are parameters (`--slurm_queue`, `--slurm_gpu_queue`, `--slurm_options`, `--slurm_gpu_options`) for `-profile uzh_rolandgarros` and `-profile slurm`.
* New docs: [lbp.md](docs/lbp.md) (LBP step by step), [structure.md](docs/structure.md) (processes, files, lineage), [rolandgarros.md](docs/rolandgarros.md) (first real run). `design.md` corrects the effect of cutting tiles without context: at R = 45 the circles of 64 % of a tile's pixels leave the tile, but only 3–5 % of the codes change (1–5 % over all radii; `scripts/border_effect.py`).
* Container images 0.2.0; the Python image adds scikit-learn, numba, umap-learn and plotly for the QC page.

## 0.1.0 (2026-10-13)

First version.

* Process 1 (`TILEPARITY_PREPARE`): multi-scale resampling (libvips), saturation/Otsu tissue mask, grid or spot-centred 224 px tiles, QC metrics, unit→tile assignment, overlay figure.
* Processes 1a/2a (`UNI2H_EMBED`): explicit UNI2-h adapter (no resize/crop, ImageNet normalisation), class-token embeddings, local weights or Hugging Face download, test mode.
* Processes 1b/2b (`TILEPARITY_LBPCHANNELS`, `FASTLBP_EXTRACT`): H/E/grey channels; per-tile uniform LBP with fastLBP's kernel and real neighbouring context (identical to fastLBP's whole-image run); H/E intensity block.
* Process 3 (`TILEPARITY_AGGREGATEST`): Y = X·A aggregation for Visium HD bins, Visium spots and HEST h5ad.
* Process 4: SpatialExperiment (R) and AnnData exports per sample and combined per scale.
* Profiles: docker, apptainer, singularity, conda, mamba, wave, gpu, slurm, test, laptop, uzh_rolandgarros.
* QC flags (blur, pen, dark) only flag tiles by default; `--drop_blurred` also removes blur-flagged tiles.
* Input checks: pixel size cross-checked between the samplesheet, Space Ranger's scale factors, the spacing of the spots/bins and the image metadata; in-tissue units must lie inside the image; samplesheet and parameter validation before any task starts.
