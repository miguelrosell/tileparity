# FAQ

Short answers to the questions that come up first. The reasoning behind each choice is in [design.md](design.md), the map of processes and files in [structure.md](structure.md), and LBP step by step in [lbp.md](lbp.md).

## Input

**Does the H&E image need a particular resolution, size or magnification?**
No. tileparity only needs the pixel size in µm/px. It takes it from the samplesheet `mpp` column, from Space Ranger's files or from the image metadata. It then resamples the image to each target scale. It never enlarges an image (2 % tolerance), so a scale finer than the scan is skipped with a warning:

| scan | native µm/px | default scales computed |
|---|---|---|
| 40× | ~0.25 | 0.2857, 0.5, 1.0 |
| 20× | ~0.5 | 0.5, 1.0 |
| 10× | ~1.0 | 1.0 |

The image must be at least one tile (224 px) wide and high at the target scale.

**Which spatial technologies are supported?**
* Visium HD (`spatial_format = spaceranger_hd`): grid tiles; each bin goes to the tile holding its centre.
* Standard Visium (`spaceranger`, or a HEST-1k `.h5ad` with `hest`): grid tiles by default, each spot split between the tiles it touches; or, with `spot` tiling, one tile centred on each spot.
* No spatial data: grid tiles, image features only.

If there is spatial data, the image must be the one Space Ranger (or HEST) used, because the coordinates are pixels of that image. Process 1 stops if the pixel sizes disagree or if the in-tissue units fall outside the image. `prepare/<id>.overlay.png` shows the alignment.

**Which file formats can the image be in?**
Anything libvips reads: TIFF, BigTIFF (`.btf`), OME-TIFF, Aperio SVS with JPEG compression, PNG and JPEG. The image must be RGB brightfield. An alpha channel is dropped and 16-bit images are converted to 8-bit. Pyramidal files are read at full resolution.

**Can I give my own tissue mask?**
Yes: a `mask` column in the samplesheet with an image of the whole slide (any resolution, the same aspect ratio as the slide; non-zero or ≥ 128 = tissue), e.g. exported from QuPath or ilastik. It replaces the automatic mask for that sample.

## What each extractor receives

**Do UNI2-h and fastLBP receive the same images?**
Yes. Process 1b computes the input images once, and each extractor reads the same ones, in input sets (`--uni2h_inputs`, `--lbp_channels`, both `rgb,rgb_he` by default):

* `rgb`: the resampled slide as it is;
* `rgb_he`: the same slide rebuilt from haematoxylin and eosin only — every pixel's colour replaced by the closest colour made of the two stains;
* `he` (fastLBP only, off by default): the amounts of H and of E as two single-channel images;
* `h` and `e` (fastLBP only, off by default): the amount of H alone, and of E alone.

UNI2-h reads each set as an RGB image; fastLBP computes one LBP per channel of it (R, G, B; R_he, G_he, B_he; H, E). Each set gives its own blocks (`UNI2H_RGB`, `UNI2H_RGB_HE`, `LBP_RGB`, `LBP_RGB_HE`, `LBP_HE`, `LBP_H`, `LBP_E`), so the two extractors can be compared on identical input, and `rgb` with `rgb_he` within each extractor.

**What exactly does fastLBP receive (Input2b)?**
An image, not precomputed features: a tiled TIFF with one 8-bit band (0–255) per channel (H and E always, R, G, B for `rgb`, R_he, G_he, B_he for `rgb_he`; the order is in `channels.json`), computed pixel by pixel from the resampled RGB image, plus the tile table. `FASTLBP_EXTRACT` reads each extracted tile together with a margin, so border pixels are compared with their real neighbours. It then computes the LBP codes and the histograms of the channels of the chosen input sets with fastLBP's kernel ([lbp.md](lbp.md)).

**What exactly does UNI2-h receive (Input2a)?**
For `rgb` the resampled RGB image, for `rgb_he` the bands R_he, G_he, B_he of the channels image, plus the tile table. Each extracted tile is processed as follows:

1. It is cut as 224 × 224 px with three values per pixel.
2. The values are scaled to [0, 1] and normalised with the ImageNet mean and standard deviation, giving a tensor of shape [3, 224, 224].

Tiles are processed in batches, and the output is one 1536-dimensional vector per tile and input set.

**What does `rgb_he` remove, and how do I check it?**
The part of each pixel's colour that two stains cannot explain: pen marks, pigment, the tint of the glass or of the scanner, noise. Technically, the optical density of each pixel is projected onto the plane spanned by the slide's H and E colours ([design.md](design.md#the-input-images-of-both-extractors-1b)). On real H&E it is a few percent of the optical density, and R, G, B move by 1–3 levels of 255 on average; strongly red blood cells can lose part of their red. `channels/<id>.rgb_he_qc.png` shows the slide, its rebuilt version and where it changed, and `rgb_he_qc.tsv` has the numbers per tile.

**Why not give UNI2-h the H and E channels themselves?**
UNI2-h takes exactly three channels (its first layer embeds 14 × 14 px patches of R, G and B) and was trained on ordinary RGB H&E images. H, E and a third channel as an image would look like nothing it has seen. `rgb_he` contains only H and E information but is still an ordinary-looking H&E image, so UNI2-h can read it, and fastLBP reads exactly the same pixels.

**Did reading the images made for UNI2-h cost fastLBP anything?**
That is what `he`, `h` and `e` measure. UNI2-h needs three channels, so the H&E-only image it reads is rebuilt as R_he, G_he and B_he, each computed from both stain amounts at once; fastLBP reads one channel at a time and can read the amounts themselves. Run with `--lbp_channels rgb,rgb_he,he,h,e` and `--cluster`, and compare `LBP_HE`, `LBP_H` and `LBP_E` with `LBP_RGB_HE` in `cluster_agreement_keep.png` (their agreement with `EXPRESSION` at the same k, against the spatial null). A view on the stain amounts that agrees clearly more with expression (at several k, above the null, with both methods) means the three-channel images cost fastLBP information; similar values mean they did not. `LBP_H` against `LBP_E` shows which stain's texture follows expression more closely. A finished run can add these sets with `-resume`: only fastLBP and the steps after it run again ([rolandgarros.md](rolandgarros.md#11-lbp-on-the-stain-amounts-he-h-e-tileparity-041-or-later)).

**Where do the H and E colours come from?**
By default each slide's own (`--stain_vectors slide`): estimated from about a million pixels of its extracted tiles with the method of Macenko et al. (2009), because stain colours vary between laboratories and scanners. `--stain_vectors standard` uses Ruifrok and Johnston's published vectors for every slide. The vectors used are in `channels.json`, in the caption of the QC figure and in the lineage.

**What happened to the grey channel?**
It was removed in tileparity 0.3. Grey is a fixed mixture of R, G and B (0.299, 0.587, 0.114, tuned to human brightness perception) that UNI2-h has no counterpart for, and its information is contained in R, G and B. `--lbp_channels grey` stops with a message.

**Do I have to set the patch size?**
No. `--tile_px 224` is the default and the same for both extractors (UNI2-h needs 224). The physical size of a tile follows from the scale: 64, 112 and 224 µm at 0.2857, 0.5 and 1.0 µm/px.

**Where is the background (glass) removed? Is there a bounding box?**
In Process 1, not in Process 1b or the adapters, which only change how pixels are represented. A tissue mask (by default saturation + Otsu on a 4 µm/px thumbnail; `--mask_method grey` or `od`, or your own mask) gives every tile a tissue fraction. Features are computed for tiles with at least `--min_tissue_extract` tissue (column `extract`), and tiles with at least `--min_tissue` (50 %) are `keep`, the default set for analysis. The image is not cropped, for two reasons: background tiles are simply not used, and keeping the original frame keeps Space Ranger's coordinates valid. `--mask_compare` shows how much the other methods and finer resolutions would change.

## Spatial transcriptomics

**How are Visium spots split between grid tiles?**
A spot is a 55 µm disc; a grid tile usually cuts some spots. Process 1 computes the share of each spot's area inside each tile it touches (`assignment.tsv.gz`, column `weight`). Process 3 then gives each molecule of the spot to one of those tiles at random, with these shares as probabilities (`--visium_split multinomial`, the default): counts stay integers and no molecule is counted twice. The seed is fixed, so a rerun gives the same counts. `--visium_split fraction` uses the expected values instead (non-integer counts). Both assume the molecules are spread evenly over the spot. Tiles need at least 0.25 spots' worth of area (`--min_spot_overlap`).

**Do Visium spots fit in spot-centred tiles?**
Yes, at all default scales: with `spot` tiling each spot gets its own tile, centred on it, and the 55 µm spot is smaller than the tile (64, 112 or 224 µm). A spot whose tile would extend beyond the image is dropped (`qc_fail = outside_image`). At 1.0 µm/px the 224 µm tile also shows neighbouring spots, but its expression is only that of the central spot.

**How are Visium HD bins assigned to tiles?**
A bin belongs to the tile that contains its centre. Process 1 computes this once and writes it to `assignment.tsv.gz`. A step is needed because Space Ranger's coordinates are pixels of the full-resolution image, whereas tiles are defined on the resampled image. Every later step reads that file, so no step can count a bin differently.

With 8 µm bins (`--hd_bin_um 8`, the default) a 112 µm tile holds 14 × 14 = 196 bins; with 2 µm bins it would hold 3136. The tile's expression is the sum of its bins.

**Why are counts summed rather than averaged?**
A sum of counts is still a count: it is what one spot with the tile's footprint would have measured. Count models and library-size normalisation therefore still apply.

## Traceability

**How do I know where a number or a figure comes from?**
Every step writes `<id>.<step>.lineage.json` with its command, parameters, software versions and the checksums of the files it read and wrote, plus the records of every step upstream; the exported objects carry the same information (`metadata(spe)$tileparity$lineage`, `adata.uns["tileparity"]["lineage"]`). Every figure has a caption whose last line names the chain of processes and the original input files. See [structure.md](structure.md#lineage-where-every-output-comes-from).

## Comparing the views (`--cluster`)

**What does `--cluster` answer?**
Whether the feature views divide a slide's tissue into the same regions. Every view (UNI2-h and LBP on each input set, the H and E intensity statistics, expression) of every slide and scale is clustered on its own, and every pair of clusterings is compared with the adjusted Rand index (ARI). The figures are in `<sample>/mpp<scale>/4_clustering/`; [design.md](design.md#optional-clustering-of-every-view-per-slide---cluster) explains every choice.

**Leiden does not take a number of clusters. How are the views compared at the same k?**
Leiden's resolution decides how many clusters come out, so for every k the resolution is searched (bisection on a log scale) until the partition has exactly k clusters. k-means takes k directly and runs as a check on the same principal components. When Leiden cannot reach a k exactly, the closest partition is used and recorded (`k_reached` in `cluster.json`), and that point is left out of the curves.

**What ARI means "the views agree"?**
1 means identical partitions, about 0 means no more agreement than random labels. Because cluster maps are made of patches, two unrelated maps already agree a little (often an ARI of 0.1–0.2); the spatial null measures this chance level for each pair by moving one map over the other. An ARI well above the null's 95th percentile (the small number in the heatmaps, the shaded band in the curves) is real agreement. Compare views at the same k: ARI changes with k.

**The same tissue gave an ARI of 0.94 in one run and 0.42 in another. Is the ARI not deterministic?**
It is: the same two label lists always give the same ARI, and every clustering uses a fixed seed, so the same files give the same results. What changed was the input: the two processings of patient P2's section by 10x Genomics differ by 0.02 % in pixel size, every tile moves by a few micrometres, and the image features change slightly. At k = 3 there were two almost equally good ways of cutting the tissue in three; Leiden took one with one input (matching the three expression domains, ARI 0.94) and the other with the other (two domains merged, one split, ARI 0.42). The measure is reliable, a single clustering is fragile. Hence the stability check (`cluster_stability_keep.png`), k-means next to Leiden, and the averages over k as the numbers to compare.

**Why do the R² values come without a p-value?**
A regression's classical p-value assumes independent observations and an R² measured on the data of the fit. Neither holds: neighbouring tiles are alike, and the R² is out of sample (every tile predicted by a model fitted on other blocks of tissue). Such p-values would be about 0 for every pair. What the tables give instead: a 95 % interval (block bootstrap), the spread between folds, and a spatial null (the predicting map moved over the tile grid: the R² of a predictor with the same spatial structure that does not describe the same tissue) with `p_null`. An R² well above its null, consistent between the two processings of one section and between patients, is the evidence.

**What do the 1536 numbers of UNI2-h mean?**
Each one alone means nothing: they are the coordinates of the tile in a space learned without labels (DINOv2 self-supervision on more than 200 million tiles) in which tiles of similar-looking tissue lie close together; a concept such as "many lymphocytes" is a direction that combines many coordinates. They are used, as their authors intend, through what they allow to predict with a simple model (a linear probe), to find similar tiles, or to group tiles. What a view groups is read from its tiles: `gallery/<id>.gallery_<view>.png`.

**Why is the diagonal of the agreement heatmap not 1?**
Because it is not a view compared with itself (that would always be 1). The grey diagonal is the ARI between the two clusterings of the same view, Leiden and k-means, at that k: how well defined the view's clusters are. Near 1, both methods find the same groups; around 0.4–0.6, the view has no sharp boundaries at that k and each method cuts it differently, so differences between views of a few hundredths are within that variation.

**Does a view that agrees more with expression carry more information?**
Not necessarily: agreement says which view divides the tissue more like expression does. Whether a view holds information another lacks is what `--redundancy` measures (how much of each view the other predicts), and whether that information relates to biology is a further question.

**Why one slide at a time?**
Clustering slides together would mostly separate the slides (scanner, staining, section) instead of tissue regions. Cluster numbers are therefore per slide (and per view): cluster 3 of one slide has nothing to do with cluster 3 of another.

**Can I use the clusters in R or Python?**
`cluster/<id>.clusters.tsv.gz` has the label of every tile in every clustering (`<set>_<view>_<method>_k<k>`), and the exported objects add the Leiden labels of the set `keep` to the tile table: `spe$cluster_UNI2H_RGB_leiden_k8` in R, `adata.obs["cluster_UNI2H_RGB_leiden_k8"]` in Python (text; empty or `NA` for tiles outside `keep`).

## Running

**Which Nextflow version?**
25.04 or newer (Java 17+). The CI runs 25.04.0 and the latest stable release.

**Which parameters and choices are there?**
Take the decisions in this order:

1. **Where and with which software:** `-profile <machine>,<software>[,gpu]`.
   * Machine: `laptop`, `uzh_rolandgarros` or `slurm`.
   * Software: `docker`, `apptainer`, `singularity`, `conda` or `mamba`.
   * `test` runs on the synthetic data.
2. **Data** (per sample, in the samplesheet): `spatial_format` (`spaceranger_hd`, `spaceranger`, `hest` or empty), optional `mask`, and `tiling` to override the tiling of one sample.
3. **Scales:** `--scales_mpp`.
4. **Branches and outputs:** `--skip_uni2h`, `--skip_lbp`, `--skip_spe`, `--skip_anndata`, `--export_combined`, `--qc_umap`, `--cluster` (with `--cluster_*`).
5. **UNI2-h weights:** `--uni2h_weights` (recommended) or a download with `HF_TOKEN`.
6. **Fine-tuning**, rarely needed:
   * tissue mask and QC: `--mask_method`, `--mask_*`, `--mask_compare`, `--min_tissue`, `--min_tissue_extract`, `--qc_tissue_thresholds`, `--blur_mad`, `--drop_blurred`;
   * LBP: `--lbp_channels`, `--lbp_center`, `--lbp_radii`, `--lbp_npoints`, `--lbp_max_radius`, `--he_h_max`, `--he_e_max`;
   * Visium HD: `--hd_bin_um`, `--min_st_coverage`;
   * standard Visium: `--visium_tiling`, `--visium_split`, `--split_seed`, `--min_spot_overlap`, `--visium_spot_um`;
   * SLURM: `--slurm_queue`, `--slurm_gpu_queue`, `--slurm_options`, `--slurm_gpu_options`;
   * resources: `--max_cpus`, `--max_memory`, `--max_time`.

Every parameter is listed with its default and a comment in [`nextflow.config`](../nextflow.config).

**Can it run without a GPU?**
Yes. UNI2-h then runs on the CPU in fp32. This works but is much slower; `--scales_mpp 0.5` keeps the run short. The other processes never use a GPU.

**How do I run only part of the pipeline?**
Use the `--skip_*` options. For example, `--skip_uni2h` runs only fastLBP and the expression aggregation. Add `-resume` to reuse finished tasks after changing a parameter that only affects later steps.
