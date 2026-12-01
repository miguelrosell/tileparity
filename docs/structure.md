# Structure: processes, files and lineage

This page is the map of the pipeline: which process runs, what it reads, what it writes, and how every output records where it comes from. The reasons behind each method are in [design.md](design.md); the output files are described column by column in [output.md](output.md).

## The processes

```mermaid
flowchart TD
    S["samplesheet + parameters"] --> I["PIPELINE_INITIALISATION<br/>checks; one item per sample x scale"]
    I --> P1["TILEPARITY_PREPARE (1)<br/>pixel size, mask, tiles,<br/>unit-to-tile assignment"]
    P1 -- "resampled image (input set rgb), tiles" --> U["UNI2H_EMBED (1a + 2a)"]
    W["UNI2H_DOWNLOAD<br/>only without --uni2h_weights"] -.-> U
    P1 -- "resampled image, tiles" --> C["TILEPARITY_CHANNELS (1b)<br/>stain vectors of the slide;<br/>H, E, R, G, B and rgb_he"]
    C -- "channels image (input set rgb_he)" --> U
    C -- "channels image" --> L["FASTLBP_EXTRACT (2b)"]
    P1 -- "tiles" --> L
    P1 -- "tiles, assignment" --> A["TILEPARITY_AGGREGATEST (3)"]
    U --> E["TILEPARITY_EXPORTSPE / TILEPARITY_EXPORTANNDATA (4)<br/>one task per scale, all samples"]
    L --> E
    A --> E
    P1 -- "tiles, report, thumbnail" --> E
    U -.-> Q["TILEPARITY_QCUMAP<br/>only with --qc_umap"]
    L -.-> Q
    A -.-> Q
    U -.-> K["TILEPARITY_CLUSTER<br/>only with --cluster;<br/>one task per sample x scale"]
    L -.-> K
    A -.-> K
    K -. "Leiden labels of the set keep" .-> E
```

Every task of Processes 1 to 3 and of the clustering works on one sample at one scale (`<id>` = `<sample>_mpp<scale>`, e.g. `A_P1_CRC_mpp0.5000`); the exports and the QC page gather all samples of one scale. Only Process 1 makes geometric decisions; every later step reads its tile table. Process 1b computes every input image of the extractors once, so UNI2-h and fastLBP read exactly the same pixels in each input set (`rgb`: the slide; `rgb_he`: the slide rebuilt from haematoxylin and eosin only).

| process | step (lineage) | reads | writes | published to |
|---|---|---|---|---|
| `PIPELINE_INITIALISATION` | — | samplesheet, parameters | nothing (stops with a message if something is wrong) | — |
| `TILEPARITY_PREPARE` | `prepare` | original image; Space Ranger folder or HEST `.h5ad` (optional); external mask (optional) | `resampled.tif`, `tiles.tsv.gz`, `assignment.tsv.gz`, `thumbnail.png`, `mask.png`, `overlay.png`, `tissue_thresholds.png`, `mask_compare.{png,tsv}` (with `--mask_compare`), `prepare.json` | `<sample>/mpp<scale>/1_prepare/` |
| `TILEPARITY_CHANNELS` | `channels` | `resampled.tif`, `tiles.tsv.gz` | `channels.tif` (H, E always; R, G, B for fastLBP's `rgb`; R_he, G_he, B_he = `rgb_he`), `channels.json` (bands, stain vectors, summary), `rgb_he_qc.{png,tsv}` (with `rgb_he`) | `<sample>/mpp<scale>/2_features/` |
| `FASTLBP_EXTRACT` | `lbp` | `channels.tif`, `channels.json`, `tiles.tsv.gz` | `lbp.h5`, `lbp_qc.{png,tsv}` | `<sample>/mpp<scale>/2_features/` |
| `UNI2H_DOWNLOAD` | — | `HF_TOKEN` | UNI2-h weights (work directory only) | — |
| `UNI2H_EMBED` | `uni2h` | `resampled.tif` (`rgb`), `channels.tif` (`rgb_he`), `tiles.tsv.gz`, weights | `uni2h.h5` (one block per input set) | `<sample>/mpp<scale>/2_features/` |
| `TILEPARITY_AGGREGATEST` | `st` | `tiles.tsv.gz`, `assignment.tsv.gz`, Space Ranger folder or HEST `.h5ad` | `counts.h5`, `counts_summary.tsv`, `aggregate.json` | `<sample>/mpp<scale>/3_expression/` |
| `TILEPARITY_EXPORTSPE` | `spe`, `spe_combined` | everything above, for all samples of a scale | `<id>.rds`, `combined_mpp<scale>.rds` | `export/mpp<scale>/spe/` |
| `TILEPARITY_EXPORTANNDATA` | `anndata`, `anndata_combined` | as the SPE export | `<id>.h5ad`, `combined_mpp<scale>.h5ad` | `export/mpp<scale>/anndata/` |
| `TILEPARITY_QCUMAP` | `qc_umap` | as the exports | `combined_mpp<scale>.qc_umap.{html,tsv.gz}` | `qc/mpp<scale>/` |
| `TILEPARITY_CLUSTER` | `cluster` | the outputs of Processes 1 to 3 for one sample and scale | `clusters.tsv.gz`, `cluster_agreement.tsv`, `cluster_summary.tsv`, `cluster_f1.tsv`, `cluster_stability.tsv`, `cluster_representatives.tsv`, `cluster.json`, `cluster_{agreement,maps,f1}_<set>.png`, `cluster_{contingency,stability}_keep.png`; with `--cluster_lbp_recipes` `cluster_lbp_recipes_<set>.png`; with `--redundancy` `redundancy.tsv`, `redundancy_pcs.tsv.gz`, `redundancy_tiles.tsv.gz`, `redundancy{,_maps}_keep.png`; with `--relevance` `relevance.tsv`, `relevance_partition.tsv`, `relevance_genes.tsv.gz`, `relevance{,_genes}_keep.png` | `<sample>/mpp<scale>/4_clustering/` (redundancy in `5_redundancy/`, relevance in `6_relevance/`, texture genes in `9_texture_genes/`; the set `extended` in `sensitivity/` inside each) |
| `TILEPARITY_GALLERY` | `gallery` | `resampled.tif`, `tiles.tsv.gz`, `cluster_representatives.tsv` | `gallery_<view>.png` | `<sample>/mpp<scale>/galleries/` |
| `TILEPARITY_COHORT` | `cohort` | the clustering tables of every slide of a scale, the samplesheet metadata | `cohort_mpp<scale>.{long.tsv.gz,key.tsv,groups.tsv,genes.tsv.gz,...}`, figures, `report.html` | `cohort/mpp<scale>/` (report, key, long, groups at the top; the figures and tables of every analysis in `4_clustering/` ... `9_texture_genes/`) |
| `UNI2H_CELLS` | `uni2h_cells` | `resampled.tif`, `tiles.tsv.gz`, weights | UNI2-h patch tokens pooled per 8 µm cell and the class token of every kept tile (work directory only) | `<sample>/mpp<scale>/8_patch_sweep/` (lineage) |
| `TILEPARITY_PATCH_SWEEP` | `patch_sweep` | `channels.tif`, `channels.json`, `tiles.tsv.gz`, `prepare.json`, the Visium HD folder, the UNI2-h tokens per cell | `patch_sweep.tsv`, `patch_sweep_radius.tsv`, `patch_sweep_partition.tsv`, `patch_sweep_genes*.tsv.gz`, `patch_sweep.json`, `patch_sweep.png`, `patch_sweep_genes.png`; the canonical correlation at every size (`patch_sweep_cca.tsv`, `patch_sweep_cca_parts.tsv`, `patch_sweep_cca.png`) | `<sample>/mpp<scale>/8_patch_sweep/` |
| `TILEPARITY_PATCH_SWEEP_COHORT` | `patch_sweep_cohort` | every slide's sweep tables of a scale | `cohort_mpp<scale>.patch_sweep*.{tsv,png}`, `patch_sweep_cohort.json` | `cohort/mpp<scale>/8_patch_sweep/` |
| `TILEPARITY_CANONICAL` | `cca` | the outputs of Processes 1 to 3 for one sample and scale | `cca.tsv`, `cca_parts.tsv`, `cca_genes.tsv`, `cca_tiles.tsv.gz`, `cca.json`, `cca.png`, `cca_maps.png`, `cca_pc_maps.png` | `<sample>/mpp<scale>/7_cca/` |
| `TILEPARITY_CANONICAL_COHORT` | `cca_cohort` | every slide's canonical correlation of a scale | `cohort_mpp<scale>.cca{.tsv,_parts.tsv,_genes.tsv,.png}`, `cca_cohort.json` | `cohort/mpp<scale>/7_cca/` |

Every process also writes `<id>.<step>.lineage.json` next to its outputs (published with them) and a `versions.yml` (collected in `pipeline_info/software_versions.yml`). The large images (`resampled.tif`, `channels.tif`) stay in the work directory unless `--publish_images` is set.

**Where results go (since 0.7.4).** One folder per analysis, numbered in reading order, for every slide and scale and for the cohort; the publishing rules are in `conf/modules.config` (`publishDir`, with a `saveAs` rule for the clustering step and its cohort summary, whose files belong to several analyses), and `bin/tileparity_lib/layout.py` repeats them for the code that links to files (a unit test checks that both agree). When a run ends, `main.nf` (`workflow.onComplete`) runs `bin/tp_index.py` on the machine that runs Nextflow: it waits until the results folder has not changed for 20 s (publishing can still be going on when the workflow completes) and writes `index.html`, the map of the results; if it cannot (no `python3` there), the log says how to write it by hand. It reads the folder, not the run, so it also maps results of earlier versions and folders that several runs wrote into (the newest copy of a file is shown).

## Which tiles each step uses

Process 1 writes one row per candidate tile (any tissue) with two decisions:

* `extract`: features and counts are computed for this tile. True when the tile lies inside the image, has at least `--min_tissue_extract` tissue (default: the same as `--min_tissue`), passes the spatial checks (`--min_st_coverage` for Visium HD, `--min_spot_overlap` for Visium on the grid) and, with `--drop_blurred`, is not blurred.
* `keep`: the default set for analysis. True when the tile is extracted *and* has at least `--min_tissue` tissue.

`qc_fail` lists every reason a tile fails `keep` (`outside_image`, `low_tissue`, `low_st_coverage`, `no_st_units`, `blurred`). Process 1b computes the channels image for the whole slide, but estimates the slide's stain colours from pixels of the `extract` tiles and reports `rgb_he` per `extract` tile. UNI2-h, LBP and the expression aggregation read the `extract` tiles; the exports contain the `extract` tiles with both columns, so an analysis can use `keep` or any stricter threshold on `tissue_fraction` without rerunning anything. The clustering uses two sets: `keep`, and `extended` (the `extract` tiles with enough RNA, a sensitivity analysis).

## Lineage: where every output comes from

A lineage file describes one step and contains the records of every step upstream of it:

```json
{
  "schema": "tileparity-lineage/1",
  "record": {
    "uid": "lbp:A_P1_mpp0.5000:3f9c2a1b7d0e",
    "step": "lbp",
    "process": "TILEPARITY_PIPELINE:TILEPARITY:FASTLBP_EXTRACT",
    "created_utc": "2026-10-24T10:00:00Z",
    "tileparity_version": "0.4.0",
    "command": ["tp_extract_lbp.py", "--channels-image", "A_P1_mpp0.5000.channels.tif", "..."],
    "parameters": {"channel_sets": "rgb,rgb_he", "...": "..."},
    "software": {"python": "3.13.16", "fastlbp": "0.3.4", "...": "..."},
    "inputs":  {"channels": {"name": "A_P1_mpp0.5000.channels.tif", "bytes": 123, "sha256": "..."}},
    "outputs": {"features": {"name": "A_P1_mpp0.5000.lbp.h5", "bytes": 456, "sha256": "..."}},
    "parents": ["channels:A_P1_mpp0.5000:..."]
  },
  "ancestors": {"channels:A_P1_mpp0.5000:...": {"...": "..."}, "prepare:A_P1_mpp0.5000:...": {"...": "..."}}
}
```

* `record` is the step itself: the exact command, every parameter, the software versions, and each input and output file with its size and SHA-256 checksum (files above 2 GiB: a checksum of their first and last 64 MiB and their size, marked `sha256_head_tail_size`). The R export uses MD5 checksums.
* `parents` are the records whose outputs this step read; `ancestors` holds each upstream record once. Following `parents` from the export back gives the whole route; the first record (`prepare`) names the original image with its checksum.
* An output can be checked against its lineage with `sha256sum <file>`. The checksum chain connects the steps: the `outputs` of `prepare` appear, with the same checksums, as the `inputs` of `uni2h` and `channels`, and the `outputs` of `channels` as the `inputs` of `lbp` and (for `rgb_he`) `uni2h`. The stain vectors of each slide are in the `parameters` of `channels` (and in `channels.json`).
* Folders (a Space Ranger `outs/`) are recorded by name only, not checksummed.

The exported objects carry their lineage too, as JSON text: `metadata(spe)$tileparity$lineage` (SpatialExperiment) and `adata.uns["tileparity"]["lineage"]` (AnnData), for every per-sample and every combined object. The `<id>.spe.lineage.json` and `<id>.anndata.lineage.json` files add the checksum of the object file itself.

```r
lin <- jsonlite::fromJSON(metadata(spe)$tileparity$lineage, simplifyVector = FALSE)
vapply(lin$ancestors, function(r) r$process, "")       # every step upstream
```

```python
import json, anndata as ad
lin = json.loads(ad.read_h5ad("combined_mpp0.5000.h5ad").uns["tileparity"]["lineage"])
sorted({r["process"] for r in lin["ancestors"].values()})
```

This is tileparity's own format (no plugin needed). Nextflow's execution report, trace and DAG in `pipeline_info/` describe the run as a whole.

## Figures

Every figure is a PNG with a title strip, the figure and a caption underneath in four parts: **What it shows**, **How to read it**, **Caveats** and **Where it comes from** (the chain of processes, the original input files and the sample and scale), so a figure keeps its meaning when it is copied out of the results folder.

| figure | made by | shows |
|---|---|---|
| `1_prepare/<id>.overlay.png` | Process 1 | the tiles (kept, dropped) and Space Ranger's spatial units over the thumbnail |
| `1_prepare/<id>.tissue_thresholds.png` | Process 1 | which tiles each tissue threshold (`--qc_tissue_thresholds`, default 30/50/80 %) would keep |
| `1_prepare/<id>.mask_compare.png` | Process 1, with `--mask_compare` | the mask used next to the other methods and finer resolutions, with Dice overlap and agreement with Space Ranger |
| `2_features/<id>.rgb_he_qc.png` | Process 1b, with input set `rgb_he` | the slide next to its version rebuilt from H and E only, how much each pixel changed, and the tiles with the median, 90th-percentile and largest change |
| `2_features/<id>.lbp_qc.png` | Process 2b | the share of irregular LBP patterns per channel and radius |
| `qc/mpp<scale>/combined_mpp<scale>.qc_umap.html` | QC, with `--qc_umap` | interactive 3-D UMAP of every feature view (UNI2-h and LBP per input set, expression) |
| `4_clustering/<id>.cluster_agreement_<set>.png` | clustering, with `--cluster` | how much the clusterings of the views agree: ARI of every pair at one k, and with the reference view for every k, against the spatial null |
| `4_clustering/<id>.cluster_maps_<set>.png` | clustering, with `--cluster` | the clusters of every view on the slide, coloured after the matching clusters of the reference view |
| `4_clustering/<id>.cluster_contingency_keep.png` | clustering, with `--cluster` | how the clusters of every view are distributed over the clusters of the reference view |
| `4_clustering/<id>.cluster_lbp_recipes_<set>.png` | clustering, with `--cluster_lbp_recipes` | every LBP view against the reference view by k, with its histograms prepared in three ways |
| `5_redundancy/<id>.redundancy_keep.png` | clustering, with `--redundancy` | how much of each image view the others predict (R² matrix), and per principal component for UNI2-h and LBP on the same pixels |
| `5_redundancy/<id>.redundancy_maps_keep.png` | clustering, with `--redundancy` | where on the slide UNI2-h and LBP each have what the other does not predict |
| `4_clustering/<id>.cluster_f1_<set>.png` | clustering, with `--cluster` | which expression domains every view finds (F1 per domain at the k shown, macro-F1 by k) |
| `4_clustering/<id>.cluster_stability_keep.png` | clustering, with `--cluster` | how much every clustering changes on subsamples of the tiles |
| `6_relevance/<id>.relevance_keep.png` | clustering, with `--relevance` | how much of the expression every image view predicts, and what each adds to another |
| `6_relevance/<id>.relevance_genes_keep.png` | clustering, with `--relevance` | every gene's R² from UNI2-h and from LBP; the genes best predicted from LBP |
| `galleries/<id>.gallery_<view>.png` | gallery, with `--cluster` | the most typical tiles of every cluster and the tiles at both ends of the first components |
| `7_cca/<id>.cca.png`, `cca_maps.png`, `cca_pc_maps.png` | canonical correlation, with `--cca` | UNI2-h, LBP and expression axis by axis, partial CCA, the partition three ways; the axes and expression components on the tissue |
| `8_patch_sweep/<id>.patch_sweep.png` | patch sweep, with `--patch_sweep` | what LBP and UNI2-h predict of the expression by patch size, radius band and context, with the noise ceiling |
| `8_patch_sweep/<id>.patch_sweep_genes.png` | patch sweep | genes one by one: LBP against UNI2-h, small against large patches |
| `8_patch_sweep/<id>.patch_sweep_cca.png` | patch sweep, with `--patch_sweep_cca` | the canonical correlation of UNI2-h, LBP and expression at every patch size |
| `cohort/mpp<scale>/report.html` and the figures in its numbered folders | cohort summaries | every slide together: agreement, ARI by k, F1, redundancy, relevance, groups (`--cluster`); canonical correlation (`--cca`); patch sweep and its canonical correlation (`--patch_sweep`) |
| `index.html` | `bin/tp_index.py`, when a run ends | the map of every result, by slide (or the cohort) and analysis |
