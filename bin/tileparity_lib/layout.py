"""Where tileparity publishes its results (since 0.7.4), and which analysis every file belongs to.

Every slide and scale has one folder per step, numbered in the order in which they are read:

    <sample>/mpp<scale>/1_prepare        image, tissue mask, tiles (Process 1)
                        2_features       stain channels, LBP, UNI2-h (Processes 1b, 2a, 2b)
                        3_expression     expression per tile (Process 3)
                        4_clustering     clusters, agreement (ARI, F1), stability, domain markers
                        5_redundancy     how much the views repeat each other
                        6_relevance      how much of the expression each view predicts
                        7_cca            canonical correlation (--cca)
                        8_patch_sweep    patch size, radius and context (--patch_sweep)
                        9_texture_genes  LBP features against genes (--texture_genes)
                        galleries        example tiles of every cluster
    cohort/mpp<scale>/                   the same numbered folders for the cohort summaries; the
                                         report, key numbers and group comparisons at the top
    qc/mpp<scale>/, export/mpp<scale>/, pipeline_info/
    index.html                           the map of all of it (bin/tp_index.py)

Figures and tables of the 'extended' tile set (a sensitivity check) go to a ``sensitivity/``
folder inside their analysis. The publishing rules themselves are in conf/modules.config
(publishDir); :func:`slide_folder` and :func:`cohort_folder` repeat them for the code that
links to files (the cohort report), and the test run checks that they agree.
:func:`analysis_of` works from the file name alone, so the results map also reads the folders
of tileparity 0.7.3 and earlier (prepare/, channels/, lbp/, uni2h/, st/, cluster/, gallery/,
cca/, patch_sweep/).

Plain Python 3.6+ and the standard library only: bin/tp_index.py imports this module on the
machine that runs Nextflow, outside the pipeline's software environment.
"""

import re
from typing import Tuple

FOLDERS = ["1_prepare", "2_features", "3_expression", "4_clustering", "5_redundancy", "6_relevance", "7_cca",
           "8_patch_sweep", "9_texture_genes", "galleries"]
SENSITIVITY = "sensitivity"
PREFIX = re.compile(r"^(?P<id>.*)_mpp(?P<scale>\d+(?:\.\d+)?)\.(?P<rest>.+)$")

# analysis: (folder, title, the question it answers)
ANALYSES = {
    "prepare": ("1_prepare", "1. Preparation", "Which parts of the image are tissue, and how is it cut into tiles?"),
    "features": ("2_features", "2. Image features", "Are the stain channels, LBP codes and UNI2-h embeddings sound?"),
    "expression": ("3_expression", "3. Expression", "How much expression does every tile carry?"),
    "clustering": ("4_clustering", "4. Clustering",
                   "Do the image views divide the tissue into the same domains as the expression?"),
    "redundancy": ("5_redundancy", "5. Redundancy", "How much of each view does another view predict?"),
    "relevance": ("6_relevance", "6. Relevance",
                  "How much of the expression does each image view predict, alone and together?"),
    "cca": ("7_cca", "7. Canonical correlation",
            "Axis by axis: what do UNI2-h and LBP share, and what does UNI2-h see of the expression beyond texture?"),
    "patch_sweep": ("8_patch_sweep", "8. Patch size and radius",
                    "From 8 to 224 um and from small to large LBP radii: when does texture come closest to UNI2-h?"),
    "texture_genes": ("9_texture_genes", "9. Texture and genes", "Which LBP patterns go with which genes?"),
    "galleries": ("galleries", "Galleries", "What do the tiles of every cluster look like?"),
    "overview": ("", "Cohort overview", "Every slide together: report, key numbers, group comparisons"),
    "qc": ("", "QC", "Do the slides look alike in feature space (UMAP)?"),
    "export": ("", "Exports", "AnnData and SpatialExperiment files for other tools"),
    "info": ("", "Run information", "How the pipeline ran: execution report, timeline, trace, software versions"),
    "other": ("", "Other", "Files of no known analysis"),
}

# (exact stems, stem prefixes, analysis), tried in this order
_RULES = [
    (("uni2h_cells",), ("patch_sweep",), "patch_sweep"),
    ((), ("cca",), "cca"),
    ((), ("texture_genes",), "texture_genes"),
    ((), ("redundancy",), "redundancy"),
    (("genes",), ("relevance", "partition", "gene_partition"), "relevance"),
    ((), ("gallery",), "galleries"),
    ((), ("cluster", "markers", "agreement", "ari_by_k", "domains", "f1", "stability"), "clustering"),
    ((), ("qc_umap",), "qc"),
    ((), ("uni2h", "lbp", "channels"), "features"),
    (("st",), ("counts", "aggregate"), "expression"),
    ((), ("prepare", "tiles", "assignment", "mask", "overlay", "thumbnail", "tissue", "resampled"), "prepare"),
    ((), ("report", "key", "long", "groups", "cohort"), "overview"),
]


def split_name(name: str) -> Tuple[str, str, str]:
    """(id, scale, rest) of '<id>_mpp<scale>.<rest>'; ('', '', name) if the name does not
    follow the convention."""
    m = PREFIX.match(name)
    return (m.group("id"), m.group("scale"), m.group("rest")) if m else ("", "", name)


def stem_of(name: str) -> str:
    """The part of the name after the prefix and before the next dot (e.g. 'relevance_keep'
    for 'A_P1_mpp0.5000.relevance_keep.png')."""
    return split_name(name)[2].split(".")[0]


def is_sensitivity(name: str) -> bool:
    return "_extended" in stem_of(name)


def cluster_folder(name: str) -> str:
    """Folder (relative to <sample>/mpp<scale>) of a file of the clustering step: the rule of
    TILEPARITY_CLUSTER's publishDir in conf/modules.config."""
    s = stem_of(name)
    base = ("5_redundancy" if s.startswith("redundancy") else "6_relevance" if s.startswith("relevance")
            else "9_texture_genes" if s.startswith("texture_genes") else "4_clustering")
    return base + "/" + SENSITIVITY if "_extended" in s else base


def cohort_folder(name: str) -> str:
    """Folder (relative to cohort/mpp<scale>) of a file of the cohort summary of the clustering
    step: the rule of TILEPARITY_COHORT's publishDir ('' = the top of the folder)."""
    s = stem_of(name)
    if s.startswith("redundancy"):
        return "5_redundancy"
    if s.startswith(("relevance", "partition", "gene_partition")) or s == "genes":
        return "6_relevance"
    if s.startswith("texture_genes"):
        return "9_texture_genes"
    if s.startswith(("agreement", "ari_by_k", "domains", "f1", "stability")):
        return "4_clustering"
    return ""


def slide_folder(name: str) -> str:
    """Folder (relative to <sample>/mpp<scale>) of any per-slide file, from its name."""
    a = analysis_of(name)
    if a in ("clustering", "redundancy", "relevance", "texture_genes"):
        return cluster_folder(name)
    return ANALYSES[a][0]


def slide_path(sample: str, scale: str, name: str) -> str:
    """Path of a per-slide file relative to the results folder."""
    return "/".join([sample, "mpp" + scale, slide_folder(name), name])


def analysis_of(name: str, parts: Tuple[str, ...] = ()) -> str:
    """The analysis a published file belongs to, from its name (and, for the files outside
    the slide and cohort folders, the top folder it is in)."""
    top = parts[0] if parts else ""
    if top == "pipeline_info":
        return "info"
    if top == "export" or name.endswith((".h5ad", ".rds")):
        return "export"
    s = stem_of(name)
    for exact, prefixes, analysis in _RULES:
        if s in exact or (prefixes and s.startswith(prefixes)):
            return analysis
    if s.endswith("_qc"):  # stain channels' check of one input set (e.g. rgb_he_qc)
        return "features"
    return "other"


def cohort_any_folder(name: str) -> str:
    """Folder (relative to cohort/mpp<scale>) of any cohort file: the canonical correlation and
    the patch sweep of every slide (their own cohort steps) in 7_cca and 8_patch_sweep, the
    rest as :func:`cohort_folder`."""
    a = analysis_of(name)
    if a == "cca":
        return "7_cca"
    if a == "patch_sweep":
        return "8_patch_sweep"
    return cohort_folder(name)
