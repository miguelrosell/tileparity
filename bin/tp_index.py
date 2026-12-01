#!/usr/bin/env python3
"""Write index.html at the top of a tileparity results folder: one page from which every result
can be found, by place (the cohort of one scale, or one slide at one scale) and by analysis, in
reading order (1_prepare ... 9_texture_genes, galleries).

For every place and analysis the page shows the question the analysis answers, the reason when a
step was not computed, the figures (each carries its own explanation underneath, as tileparity
draws them), the sensitivity checks, and every table with one line on what it holds. The first
page is an overview: which analysis exists for which slide, the cohort reports and key numbers,
and the run's own reports.

The pipeline writes it when a run ends (main.nf, workflow.onComplete). To write it again, or for
the results of an earlier version (whose folders were named prepare/, cluster/, ...):

    python3 bin/tp_index.py results_v070

Python 3.6+ and the standard library only: it runs on the machine that runs Nextflow, outside
the pipeline's software environment. The page needs no server and every link in it is relative:
open it in a browser from the results folder, also after copying or archiving the folder.
"""

import argparse
import csv
import gzip
import html
import importlib.util
import io
import json
import os
import sys
import time
from collections import OrderedDict
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_layout():
    """tileparity_lib/layout.py on its own (not the package: its other modules need numpy)."""
    spec = importlib.util.spec_from_file_location("tileparity_layout",
                                                  os.path.join(HERE, "tileparity_lib", "layout.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


layout = _load_layout()

FIGURE_EXT = (".png", ".jpg", ".jpeg", ".svg", ".gif")
TABLE_EXT = (".tsv", ".tsv.gz", ".csv", ".csv.gz", ".txt")
SLIDE_ANALYSES = ["prepare", "features", "expression", "clustering", "redundancy", "relevance", "cca", "patch_sweep",
                  "texture_genes", "galleries"]
COHORT_ANALYSES = ["overview", "clustering", "redundancy", "relevance", "cca", "patch_sweep", "texture_genes"]
RUN_ANALYSES = ["qc", "export", "info", "other"]

# Figures: a short title per stem (without its tile set), in reading order within an analysis.
FIGURES = OrderedDict([
    ("overlay", "Tiles on the slide: spatial units blue, kept tiles green, dropped tiles orange"),
    ("mask", "The tissue mask used"),
    ("thumbnail", "The slide"),
    ("tissue_thresholds", "The tiles every tissue threshold would keep"),
    ("mask_compare", "The mask used against other methods and resolutions"),
    ("rgb_he_qc", "rgb_he: the slide rebuilt from H and E only, and how much it changes"),
    ("lbp_qc", "Share of irregular LBP patterns per channel and radius"),
    ("cluster_agreement", "Agreement (ARI) of every pair of views, with the spatial null"),
    ("cluster_maps", "The clusters of every view on the slide"),
    ("cluster_f1", "F1 of every expression domain for every view"),
    ("cluster_markers", "Expression domains: F1 of every view and the best marker genes"),
    ("cluster_contingency", "Where the clusters of every view fall among the expression domains"),
    ("cluster_stability", "Stability of the clusterings on subsamples"),
    ("cluster_lbp_recipes", "LBP prepared three ways: agreement with the expression"),
    ("agreement", "Agreement of every image view with the expression, every slide"),
    ("ari_by_k", "ARI with the expression by number of clusters"),
    ("ari_by_k_corrected", "Corrected ARI with the expression by number of clusters"),
    ("f1", "Macro-F1 of every view"),
    ("stability", "Stability of the clusterings"),
    ("redundancy", "How much of each view another view predicts (R2)"),
    ("redundancy_maps", "Where on the slide one view leaves the other unexplained"),
    ("relevance", "How much of the expression each view predicts, alone and together"),
    ("relevance_genes", "Gene by gene: which views predict it beyond the spatial null"),
    ("relevance_gene_partition", "Gene by gene: only UNI2-h, shared, only LBP"),
    ("partition", "The R2 partition of the expression, every slide"),
    ("gene_partition", "The R2 partition gene by gene, every slide"),
    ("cca", "Canonical correlation: shared axes, expression per axis, partial CCA, the partition two ways"),
    ("cca_maps", "The canonical axes on the tissue, with their genes"),
    ("cca_pc_maps", "Expression components measured and predicted from each view"),
    ("patch_sweep", "LBP against UNI2-h by patch size, LBP radius and image context"),
    ("patch_sweep_cca", "Canonical correlation of UNI2-h, LBP and expression at every patch size"),
    ("patch_sweep_genes", "Genes one by one: LBP against UNI2-h, small against large patches"),
    ("texture_genes", "Which LBP patterns go with which genes"),
    ("gallery", "Typical tiles of every cluster"),
    ("groups", "Key numbers by group of the samplesheet"),
])

# Tables and summaries: what each holds (docs/output.md has every column).
TABLES = {
    "tiles": "one row per candidate tile: position, tissue share, spatial units, QC flags, extract and keep",
    "assignment": "every spatial unit (bin or spot) and its share in each tile",
    "mask_compare": "per mask method: threshold, tissue share, overlap with the mask used, tiles gained and lost",
    "prepare": "pixel size, scale factor, mask, tile counts and parameters; the reason when a scale was skipped",
    "channels": "input sets, bands of the channels image, stain vectors",
    "rgb_he_qc": "per tile: the share of optical density that rgb_he removes, and the change of R, G, B",
    "lbp_qc": "share of irregular LBP patterns per channel and radius",
    "lbp": "LBP histograms of every tile (one block per channel), raw counts",
    "uni2h": "UNI2-h embeddings of every tile (1536 values per input set)",
    "counts": "expression of every tile (genes x tiles, molecule counts)",
    "counts_summary": "per tile: units summed, molecules, genes detected",
    "aggregate": "how the expression was summed into tiles",
    "clusters": "the cluster of every tile in every clustering (columns <set>_<view>_<method>_k<k>)",
    "cluster_agreement": "ARI and NMI of every pair of views, set, method and k, with the spatial null",
    "cluster_summary": "per set, method and pair of views: ARI averaged over k and at the k shown",
    "cluster_f1": "per expression domain: precision, recall and F1 of every view",
    "cluster_stability": "per subsample: ARI with the reference view and with the clustering of all tiles",
    "cluster_representatives": "the tiles shown in the galleries",
    "cluster": "parameters, views, tile sets, k shown, and the status of every analysis of the step",
    "markers": "the best marker genes of every expression domain",
    "markers_domains": "per expression domain: its size and the F1 of every view",
    "redundancy": "R2 of every ordered pair of views, with intervals and the spatial null",
    "redundancy_pcs": "R2 of every principal component of every target view",
    "redundancy_tiles": "per tile: the part of one view the other leaves unexplained",
    "relevance": "R2 of the expression from every view and pair, spatial null, noise ceiling, share of the reachable",
    "relevance_partition": "per pair of views: only A, shared, only B, not explained",
    "relevance_genes": "per gene: R2 from every view, spatial null, q-values, reliability",
    "relevance_gene_partition": "per gene and pair of views: only A, shared, only B",
    "texture_genes": "per LBP feature and gene: partial Spearman rho, p and q",
    "texture_genes_summary": "per LBP feature: the genes with q < 0.05",
    "cca": "per analysis and axis: canonical correlation in sample, cross-validated and under the null; "
           "expression carried by every axis",
    "cca_parts": "the R2 partition computed two ways (subtraction, residuals), with the in-sample check",
    "cca_genes": "the genes of the first shared and 'UNI2-h beyond LBP' axes",
    "cca_tiles": "per tile: expression components, their predictions and the canonical axes",
    "cca_cohort": "status and summary of the canonical correlation of every slide",
    "patch_sweep": "per patch size and descriptor: R2, noise ceiling, share of the reachable, genes, ARI",
    "patch_sweep_radius": "per patch size and LBP radius: share of the reachable with that radius alone",
    "patch_sweep_partition": "per patch size: LBP against UNI2-h (only LBP, shared, only UNI2-h)",
    "patch_sweep_genes": "per patch size, descriptor and gene: R2, ceiling, share of the reachable",
    "patch_sweep_genes_lbp_vs_uni": "per patch size and gene: LBP against UNI2-h",
    "patch_sweep_genes_small_vs_large": "per gene: share of the reachable with small against large patches",
    "patch_sweep_mean": "per descriptor and patch size: mean, spread and range over the slides",
    "patch_sweep_cca": "per patch size, analysis and axis: canonical correlation (cross-validated, null) and the "
                       "expression every axis carries, as a share of the reachable",
    "patch_sweep_cca_parts": "per patch size: what each view predicts beyond the other, by subtraction and by "
                             "residuals, as a share of the reachable",
    "patch_sweep_cohort": "status, sweet spots and partition of the mean over the slides",
    "uni2h_cells": "provenance of the UNI2-h tokens per cell",
    "long": "every measured value of every slide, with the samplesheet metadata",
    "key": "key numbers per slide and view",
    "groups": "comparisons between the groups of the samplesheet (patients as the unit)",
    "ari_by_k": "ARI with the expression by k over the slides",
    "genes": "every gene's R2 from each view over the slides",
    "partition": "the R2 partition of every slide",
    "gene_partition": "the R2 partition gene by gene, every slide",
    "domains": "the expression domains of every slide with the F1 of every view and their markers",
    "qc_umap": "UMAP coordinates of every view",
    "software_versions": "versions of the software every process used",
    "execution_trace": "every task: time, memory, CPU",
    "execution_report": "Nextflow's report of the run: resources of every task",
    "execution_timeline": "Nextflow's timeline of every task",
    "pipeline_dag": "the graph of the processes",
    "report": "one page with every cohort figure, the key numbers and links to every slide's figures",
}

# Pages (HTML): what each is, where the stem alone would describe its table instead.
PAGES = {
    "qc_umap": "interactive 3-D UMAP of every view (works offline)",
    "report": "one page with every cohort figure, the key numbers and links to every slide's figures",
}

KEY_COLUMNS = ["sample", "view", "ari_corrected_mean_k_kmeans", "ari_corrected_mean_k_leiden",
               "macro_f1_mean_k_leiden", "relevance_r2", "relevance_fraction"]


# ---- the folder ------------------------------------------------------------------------------------------------
class Entry(object):
    __slots__ = ("parts", "name", "size", "mtime")

    def __init__(self, parts, name, size, mtime):
        self.parts, self.name, self.size, self.mtime = parts, name, size, mtime

    @property
    def path(self):
        return "/".join(self.parts + (self.name,))


def scan(root):
    """Every file under root (hidden files and the page itself left out)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        rel = os.path.relpath(dirpath, root)
        parts = () if rel == "." else tuple(rel.split(os.sep))
        for f in sorted(filenames):
            if f.startswith(".") or (not parts and f == "index.html"):
                continue
            try:
                st = os.stat(os.path.join(dirpath, f))
            except OSError:
                continue
            out.append(Entry(parts, f, st.st_size, st.st_mtime))
    return out


def signature(root):
    files = scan(root)
    return len(files), sum(f.size for f in files), max([f.mtime for f in files] or [0])


def wait_until_stable(root, max_wait, stable, poll=5.0):
    """Wait until the folder has not changed (number, size and times of its files) for
    ``stable`` seconds, at most ``max_wait`` seconds. True if it settled."""
    start = time.time()
    last, since = None, start
    while True:
        sig = signature(root)
        now = time.time()
        if sig != last:
            last, since = sig, now
        elif now - since >= stable:
            return True
        if now - start >= max_wait:
            return False
        time.sleep(poll)


def place_of(parts):
    """(kind, sample, scale): kind 'slide', 'cohort', 'qc', 'export', 'info' or 'other'."""
    if not parts:
        return "other", "", ""
    top = parts[0]
    scale = parts[1][3:] if len(parts) > 1 and parts[1].startswith("mpp") else ""
    if top == "pipeline_info":
        return "info", "", ""
    if top in ("cohort", "qc", "export"):
        return top, "", scale
    if scale:
        return "slide", top, scale
    return "other", "", ""


def kind_of(name):
    low = name.lower()
    if low.endswith(".lineage.json"):
        return "lineage"
    if low.endswith(FIGURE_EXT):
        return "figure"
    if low.endswith((".html", ".htm")):
        return "page"
    if low.endswith(TABLE_EXT):
        return "table"
    if low.endswith(".json"):
        return "summary"
    return "data"


def figure_key(stem):
    """(stem without its tile set or view, the set or view)."""
    for suffix in ("_keep", "_extended"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)], suffix[1:]
    if stem.startswith("gallery_"):
        return "gallery", stem[len("gallery_"):]
    return stem, ""


def figure_title(name):
    base, which = figure_key(layout.stem_of(name))
    title = FIGURES.get(base, base.replace("_", " "))
    if which == "keep":
        return title + " (tile set keep)"
    if which == "extended":
        return title + " (tile set extended: sensitivity check)"
    return title + (": " + which if which else "")


def figure_rank(name):
    base, which = figure_key(layout.stem_of(name))
    keys = list(FIGURES)
    return (keys.index(base) if base in keys else len(keys), base, which != "keep", which)


def describe(name):
    stem = layout.stem_of(name)
    for key in (stem, figure_key(stem)[0]):
        if key in TABLES:
            return TABLES[key]
    for key in ("execution_report", "execution_timeline", "execution_trace", "pipeline_dag"):
        if stem.startswith(key):
            return TABLES[key]
    return ""


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return ""


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:  # empty (stub run), partly written or not JSON
        return None


DONE = ("computed", "ok", "clustered", "used", "done")


def json_statuses(name, data):
    """[(analysis, text)]: the steps of a summary JSON that were not computed, and why."""
    out = []
    if not isinstance(data, dict):
        return out
    stem = layout.stem_of(name)
    if stem == "cluster":
        keep = (data.get("sets") or {}).get("keep") or {}
        if isinstance(keep, dict) and keep.get("status") and str(keep["status"]) not in DONE:
            out.append(("clustering", "tile set keep " + str(keep["status"])))
        for key, analysis in (("redundancy", "redundancy"), ("relevance", "relevance"), ("markers", "clustering"),
                              ("texture_genes", "texture_genes")):
            v = data.get(key)
            if isinstance(v, dict) and v.get("status") and str(v["status"]) not in DONE:
                out.append((analysis, "%s: %s" % (key.replace("_", " "), v["status"])))
        return out
    status = data.get("status")
    if isinstance(status, str) and status not in DONE:
        reason = data.get("reason")
        out.append((layout.analysis_of(name), status + (": " + str(reason) if reason else "")))
    if stem == "patch_sweep" and isinstance(data.get("uni2h"), str):
        out.append(("patch_sweep", "UNI2-h at the cell scale " + data["uni2h"]))
    return out


def key_table(path, limit=400):
    """(columns, rows) of a cohort key table, its main columns only, numbers rounded."""
    try:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
    except Exception:
        return [], []
    if not rows:
        return [], []
    cols = [c for c in KEY_COLUMNS if c in rows[0]] or list(rows[0])[:8]

    def fmt(c, v):
        if c in ("sample", "view") or v in ("", "NA") or v.isdigit():
            return v
        try:
            return "%.3f" % float(v)
        except ValueError:
            return v

    return cols, [[fmt(c, r.get(c, "") or "") for c in cols] for r in rows[:limit]]


# ---- the manifest ----------------------------------------------------------------------------------------------
def build(root, base="", expect=()):
    """Everything the page shows, as plain data; ``base``: the path from the page to the results
    folder ('' when the page is in it); ``expect``: files (relative to the results folder) that
    are written after the page, linked anyway (Nextflow's report, timeline and graph of the run
    are written after the workflow's completion handler)."""
    entries = scan(root)
    present = {e.path for e in entries}
    late = [p for p in expect if p not in present]
    entries += [Entry(tuple(p.split("/")[:-1]), p.split("/")[-1], -1, 0.0) for p in late]
    places = OrderedDict()
    older = 0
    versions, created = set(), []

    def place(pid, kind, label, sample="", scale=""):
        if pid not in places:
            places[pid] = {"id": pid, "kind": kind, "label": label, "sample": sample, "scale": scale,
                           "analyses": OrderedDict(), "_seen": {}}
        return places[pid]

    def block(p, analysis):
        if analysis not in p["analyses"]:
            p["analyses"][analysis] = {"status": [], "figures": [], "sensitivity": [], "pages": [], "tables": [],
                                       "summaries": [], "data": [], "lineage": []}
        return p["analyses"][analysis]

    for e in entries:
        kind, sample, scale = place_of(e.parts)
        if kind == "slide":
            p = place("slide|%s|%s" % (sample, scale), "slide", sample, sample, scale)
        elif kind == "cohort":
            p = place("cohort|" + scale, "cohort", "Cohort", "", scale)
        else:
            p = place("run", "run", "QC, exports and run")
        analysis = kind if kind in ("qc", "export", "info", "other") else layout.analysis_of(e.name, e.parts)
        # the same file in two folders (results of an earlier layout in the same folder): the newest
        seen_key = (analysis, e.name)
        if seen_key in p["_seen"]:
            older += 1
            if p["_seen"][seen_key].mtime >= e.mtime:
                continue
            b = block(p, analysis)
            for lst in b.values():
                if isinstance(lst, list):
                    lst[:] = [x for x in lst if not (isinstance(x, dict) and x.get("name") == e.name)]
        p["_seen"][seen_key] = e
        b = block(p, analysis)
        k = kind_of(e.name)
        item = {"path": base + e.path, "name": e.name, "size": human(e.size) if e.size >= 0 else "written last",
                "where": "/".join(e.parts[2:]) if kind in ("slide", "cohort") else "/".join(e.parts)}
        if e.size < 0:
            item["late"] = True
        if k == "figure":
            item["title"] = figure_title(e.name)
            sens = "sensitivity" in e.parts or layout.is_sensitivity(e.name)
            (b["sensitivity"] if sens else b["figures"]).append(item)
        elif k == "page":
            item["title"] = PAGES.get(layout.stem_of(e.name)) or describe(e.name) or e.name
            b["pages"].append(item)
        elif k == "table":
            item["desc"] = describe(e.name)
            b["tables"].append(item)
        elif k == "summary":
            item["desc"] = describe(e.name)
            b["summaries"].append(item)
            data = read_json(os.path.join(root, *e.parts, e.name)) if e.size < 50e6 else None
            for a, text in json_statuses(e.name, data):
                block(p, a)["status"].append(text)
        elif k == "lineage":
            b["lineage"].append(item)
            rec = (read_json(os.path.join(root, *e.parts, e.name)) or {}).get("record") or {}
            v = (rec.get("parameters") or {}).get("pipeline_version")
            if v:
                versions.add(str(v))
            if rec.get("created_utc"):
                created.append(str(rec["created_utc"]))
        else:
            item["desc"] = describe(e.name)
            b["data"].append(item)

    for p in places.values():
        p.pop("_seen")
        for b in p["analyses"].values():
            b["status"] = list(OrderedDict.fromkeys(b["status"]))
            b["figures"].sort(key=lambda x: figure_rank(x["name"]))
            b["sensitivity"].sort(key=lambda x: figure_rank(x["name"]))
            for key in ("tables", "summaries", "data", "pages", "lineage"):
                b[key].sort(key=lambda x: (x["where"], x["name"]))
    # cohort key numbers
    for p in places.values():
        if p["kind"] == "cohort":
            for t in p["analyses"].get("overview", {}).get("tables", []):
                if layout.stem_of(t["name"]) == "key":
                    cols, rows = key_table(os.path.join(root, *t["path"][len(base):].split("/")))
                    p["key"] = {"path": t["path"], "columns": cols, "rows": rows}

    order = {"cohort": 0, "slide": 1, "run": 2}
    ordered = sorted(places.values(), key=lambda p: (order[p["kind"]], p["scale"], p["sample"]))
    layouts = sorted({e.parts[2] for e in entries if place_of(e.parts)[0] == "slide" and len(e.parts) > 2})
    return {
        "title": "tileparity results: " + os.path.basename(os.path.abspath(root)),
        "root": os.path.abspath(root),
        "generated": time.strftime("%Y-%m-%d %H:%M %Z"),
        "versions": sorted(versions),
        "created": [min(created), max(created)] if created else [],
        "n_files": len(entries),
        "older_copies": older,
        "folders": layouts,
        "analyses": OrderedDict((k, list(v)) for k, v in layout.ANALYSES.items()),
        "slide_analyses": SLIDE_ANALYSES, "cohort_analyses": COHORT_ANALYSES, "run_analyses": RUN_ANALYSES,
        "places": ordered,
    }


# ---- the page --------------------------------------------------------------------------------------------------
def static_listing(m):
    """Every file by place and analysis, as plain links (readable without JavaScript)."""
    out = []
    names = m["analyses"]
    for p in m["places"]:
        label = p["label"] + (" (%s um/px)" % p["scale"] if p["scale"] else "")
        items = []
        for a, b in p["analyses"].items():
            files = [x for key in ("pages", "figures", "sensitivity", "tables", "summaries", "data", "lineage")
                     for x in b[key]]
            links = "".join('<li><a href="%s">%s</a></li>' % (quote(x["path"]), html.escape(x["path"]))
                            for x in files)
            items.append("<li>%s<ul>%s</ul></li>" % (html.escape(names.get(a, [a, a])[1]), links))
        out.append("<details><summary>%s</summary><ul>%s</ul></details>" % (html.escape(label), "".join(items)))
    return "".join(out)


def render(m, note=""):
    data = json.dumps(dict(m, note=note), separators=(",", ":")).replace("</", "<\\/")
    page = PAGE.replace("__TITLE__", html.escape(m["title"]))
    page = page.replace("__STATIC__", static_listing(m))
    return page.replace("__DATA__", data)


def check(root, m, base=""):
    """Problems: links to missing files, and files outside the folder the publishing rules give
    (conf/modules.config, mirrored by tileparity_lib/layout.py; only for results in that layout)."""
    problems = []
    for p in m["places"]:
        for b in p["analyses"].values():
            for key in ("pages", "figures", "sensitivity", "tables", "summaries", "data", "lineage"):
                for x in b[key]:
                    if not x.get("late") and not os.path.exists(os.path.join(root, *x["path"][len(base):].split("/"))):
                        problems.append("missing: " + x["path"])
    numbered = [f for f in m["folders"] if f in layout.FOLDERS]
    if not numbered:
        return problems
    for e in scan(root):
        kind, _sample, _scale = place_of(e.parts)
        where = "/".join(e.parts[2:])
        if kind == "slide":
            want = layout.slide_folder(e.name)
        elif kind == "cohort":
            want = layout.cohort_any_folder(e.name)
        else:
            continue
        if where != want:
            problems.append("in %s/ instead of %s/: %s" % (where or ".", want or ".", e.path))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="the results folder (--outdir of the run)")
    ap.add_argument("--out", default=None, help="the page to write (default: <results>/index.html)")
    ap.add_argument("--wait", type=float, default=0,
                    help="wait up to this many seconds for the folder to stop changing first (files may still be "
                         "being published when a run ends)")
    ap.add_argument("--stable", type=float, default=20, help="seconds without change that count as settled")
    ap.add_argument("--note", default="", help="a line to show at the top of the page")
    ap.add_argument("--expect", action="append", default=[],
                    help="a file (relative to the results folder) written after the page; linked anyway")
    ap.add_argument("--check", action="store_true",
                    help="also check that every file is where the publishing rules put it; exit 1 if not")
    args = ap.parse_args(argv)
    root = args.results
    if not os.path.isdir(root):
        sys.stderr.write("tp_index: no folder %s\n" % root)
        return 2
    note = args.note
    if args.wait > 0 and not wait_until_stable(root, args.wait, args.stable):
        note = (note + " " if note else "") + ("Files were still arriving after %g s when this page was written; "
                                               "write it again with: python3 bin/tp_index.py <results>" % args.wait)
    out = args.out or os.path.join(root, "index.html")
    base = os.path.relpath(os.path.abspath(root), os.path.dirname(os.path.abspath(out))).replace(os.sep, "/")
    base = "" if base == "." else base + "/"
    m = build(root, base, args.expect)
    tmp = out + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as fh:
        fh.write(render(m, note))
    os.replace(tmp, out)
    n_fig = sum(len(b["figures"]) + len(b["sensitivity"]) for p in m["places"] for b in p["analyses"].values())
    print("tileparity: map of the results written to %s (%d files, %d figures, %d places)"
          % (out, m["n_files"], n_fig, len(m["places"])))
    if args.check:
        problems = check(root, m, base)
        for line in problems:
            print("  " + line)
        if problems:
            print("tp_index --check: %d problem(s)" % len(problems))
            return 1
        print("tp_index --check: every file is where the publishing rules put it")
    return 0


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--ink:#1d2330;--muted:#5d6675;--line:#dfe3ea;--soft:#f4f6f9;--accent:#1f5fa8;--warn:#9a5b00}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink)}
header{padding:14px 22px;border-bottom:1px solid var(--line);background:#fff;position:sticky;top:0;z-index:2}
header h1{font-size:18px;margin:0 0 2px}
header .meta{color:var(--muted);font-size:12.5px}
.note{margin:8px 0 0;padding:6px 10px;background:#fff4e0;border-left:3px solid var(--warn);font-size:13px}
.wrap{display:flex;min-height:calc(100vh - 70px)}
nav#places{width:250px;flex:none;border-right:1px solid var(--line);background:var(--soft);padding:10px 0;
  overflow-y:auto;max-height:calc(100vh - 70px);position:sticky;top:70px}
nav#places .group{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);
  padding:10px 16px 4px}
nav#places a{display:block;padding:5px 16px;color:var(--ink);text-decoration:none;border-left:3px solid transparent}
nav#places a:hover{background:#e9edf3}
nav#places a.on{border-left-color:var(--accent);background:#e3ebf6;font-weight:600}
main{flex:1;min-width:0;padding:0 24px 40px}
#tabs{display:flex;flex-wrap:wrap;gap:4px;padding:12px 0;border-bottom:1px solid var(--line);
  position:sticky;top:70px;background:#fff;z-index:1}
#tabs button{font:inherit;font-size:13px;padding:5px 10px;border:1px solid var(--line);border-radius:6px;
  background:#fff;cursor:pointer;color:var(--ink)}
#tabs button.on{background:var(--accent);border-color:var(--accent);color:#fff}
#tabs button.empty{color:#a3a9b3;border-style:dashed}
h2{font-size:17px;margin:18px 0 4px}
h3{font-size:14px;margin:18px 0 6px}
.q{color:var(--muted);margin:0 0 12px}
.status{margin:8px 0;padding:6px 10px;background:#fff4e0;border-left:3px solid var(--warn)}
figure{margin:0 0 26px}
figure img{max-width:100%;border:1px solid var(--line);display:block}
figure figcaption{font-weight:600;margin:0 0 6px}
figure figcaption a{font-weight:400;font-size:12.5px;margin-left:8px}
table{border-collapse:collapse;font-size:13px;margin:6px 0 14px}
td,th{border-bottom:1px solid var(--line);padding:4px 10px 4px 0;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}
td.n{text-align:right;white-space:nowrap;color:var(--muted)}
.matrix td,.matrix th{text-align:center;padding:4px 6px}
.matrix td:first-child,.matrix th:first-child{text-align:left}
.matrix a{text-decoration:none}
.ok{color:#1e7a3c}.no{color:#a3a9b3}.warn{color:var(--warn)}
.scroll{overflow-x:auto}
details{margin:8px 0}
summary{cursor:pointer;color:var(--accent)}
code{background:var(--soft);padding:1px 4px;border-radius:3px}
.static{border-top:1px solid var(--line);margin-top:30px;padding-top:10px}
</style></head>
<body>
<header><h1 id="title">__TITLE__</h1><div class="meta" id="meta"></div><div id="note"></div></header>
<div class="wrap"><nav id="places"></nav><main><div id="tabs"></div><div id="content">
<p>This page needs JavaScript; without it, every file is listed at the bottom.</p></div>
<div class="static"><details><summary>Every file, by place and analysis</summary>__STATIC__</details></div>
</main></div>
<script type="application/json" id="tp-data">__DATA__</script>
<script>
(function(){
var D = JSON.parse(document.getElementById('tp-data').textContent);
var NOTE = D.note || '';
var A = D.analyses;  // key: [folder, title, question]
var places = {overview: {id: 'overview', kind: 'overview', label: 'Overview'}};
D.places.forEach(function(p){ places[p.id] = p; });
var state = {place: 'overview', tab: ''};

function esc(s){ return String(s).replace(/[&<>"']/g, function(c){
  return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
function href(p){ return encodeURI(p).replace(/#/g, '%23').replace(/\?/g, '%3F'); }
function title(a){ return (A[a] || [a, a])[1]; }
function el(id){ return document.getElementById(id); }
function scaleText(s){ return s ? (parseFloat(s) + ' um/px') : ''; }
function tabsOf(p){
  if (p.kind === 'slide') return D.slide_analyses;
  if (p.kind === 'cohort') return D.cohort_analyses;
  if (p.kind === 'run') return D.run_analyses.filter(function(a){ return p.analyses[a]; });
  return [];
}
function go(place, tab){ state.place = place; state.tab = tab || ''; location.hash = 'place=' +
  encodeURIComponent(place) + (tab ? '&tab=' + encodeURIComponent(tab) : ''); }
function fromHash(){
  var h = {}; location.hash.replace(/^#/, '').split('&').forEach(function(kv){
    var i = kv.indexOf('='); if (i > 0) h[kv.slice(0, i)] = decodeURIComponent(kv.slice(i + 1)); });
  state.place = places[h.place] ? h.place : 'overview';
  var p = places[state.place], tabs = tabsOf(p);
  state.tab = (h.tab && tabs.indexOf(h.tab) >= 0) ? h.tab : '';
  if (!state.tab && tabs.length){
    state.tab = tabs.filter(function(a){ return p.analyses[a]; })[0] || tabs[0];
  }
}

function header(){
  var bits = [D.n_files + ' files', D.places.filter(function(p){ return p.kind === 'slide'; }).length +
    ' slide-scale pairs'];
  if (D.versions.length) bits.push('tileparity ' + D.versions.join(', '));
  if (D.created.length) bits.push('steps run ' + D.created[0].slice(0, 10) +
    (D.created[1].slice(0, 10) !== D.created[0].slice(0, 10) ? ' to ' + D.created[1].slice(0, 10) : ''));
  bits.push('page written ' + D.generated);
  el('meta').textContent = D.root + '  |  ' + bits.join('  |  ');
  var notes = [];
  if (NOTE) notes.push(NOTE);
  if (D.older_copies) notes.push(D.older_copies + ' file(s) exist twice in this folder (results of an ' +
    'earlier run with other folder names); the page shows the newest copy of each.');
  el('note').innerHTML = notes.map(function(n){ return '<div class="note">' + esc(n) + '</div>'; }).join('');
}

function sidebar(){
  var html = '', group = '';
  [places.overview].concat(D.places).forEach(function(p){
    var g = p.kind === 'overview' ? '' : p.kind === 'cohort' ? 'Cohort' : p.kind === 'slide' ?
      'Slides at ' + scaleText(p.scale) : 'Run';
    if (g !== group){ html += '<div class="group">' + esc(g) + '</div>'; group = g; }
    var lab = p.kind === 'cohort' ? 'Cohort, ' + scaleText(p.scale) : p.label;
    html += '<a href="#place=' + encodeURIComponent(p.id) + '" data-place="' + esc(p.id) + '"' +
      (p.id === state.place ? ' class="on"' : '') + '>' + esc(lab) + '</a>';
  });
  el('places').innerHTML = html;
}

function tabs(){
  var p = places[state.place], t = tabsOf(p);
  el('tabs').innerHTML = t.map(function(a){
    var cls = (a === state.tab ? 'on' : '') + (p.analyses && p.analyses[a] ? '' : ' empty');
    return '<button data-tab="' + a + '" class="' + cls + '">' + esc(title(a)) + '</button>';
  }).join('');
  el('tabs').style.display = t.length ? '' : 'none';
}

function figures(list){
  return list.map(function(f){
    return '<figure><figcaption>' + esc(f.title) + '<a href="' + href(f.path) + '" target="_blank">open</a>' +
      ' <span class="no">' + esc(f.name) + '</span></figcaption><a href="' + href(f.path) +
      '" target="_blank"><img loading="lazy" src="' + href(f.path) + '" alt="' + esc(f.name) + '"></a></figure>';
  }).join('');
}

function fileTable(list, withDesc){
  if (!list.length) return '';
  return '<table><tr><th>file</th>' + (withDesc ? '<th>what it holds</th>' : '') + '<th>size</th></tr>' +
    list.map(function(x){
      return '<tr><td><a href="' + href(x.path) + '">' + esc(x.name) + '</a>' +
        (x.where ? ' <span class="no">' + esc(x.where) + '/</span>' : '') + '</td>' +
        (withDesc ? '<td>' + esc(x.desc || '') + '</td>' : '') + '<td class="n">' + esc(x.size) + '</td></tr>';
    }).join('') + '</table>';
}

function analysisView(p, a){
  var q = (A[a] || ['', '', ''])[2];
  if (q && !/[.?!]$/.test(q)) q += '.';
  var b = (p.analyses || {})[a], h = '<h2>' + esc(title(a)) + '</h2><p class="q">' + esc(q) +
    (p.kind === 'slide' ? ' Slide ' + esc(p.sample) + ', ' + scaleText(p.scale) + '.' :
     p.kind === 'cohort' ? ' Every slide at ' + scaleText(p.scale) + '.' : '') + '</p>';
  if (!b) return h + '<p class="no">Nothing here: this analysis was not run for this ' +
    (p.kind === 'slide' ? 'slide and scale' : 'place') + ' (or its option was off).</p>';
  b.status.forEach(function(s){ h += '<div class="status">' + esc(s) + '</div>'; });
  if (p.kind === 'cohort' && a === 'overview' && p.key && p.key.rows.length){
    h += '<h3>Key numbers per slide and view</h3><div class="scroll"><table><tr>' +
      p.key.columns.map(function(c){ return '<th>' + esc(c) + '</th>'; }).join('') + '</tr>' +
      p.key.rows.map(function(r){ return '<tr>' + r.map(function(v){ return '<td>' + esc(v) + '</td>'; }).join('') +
      '</tr>'; }).join('') + '</table></div><p class="q">Main columns of <a href="' + href(p.key.path) + '">' +
      esc(p.key.path.split('/').pop()) + '</a> (every column there; docs/output.md explains them).</p>';
  }
  if (b.pages.length) h += '<h3>Pages</h3>' + b.pages.map(function(x){
    return '<p><a href="' + href(x.path) + '" target="_blank">' + esc(x.name) + '</a> <span class="no">' +
      esc(x.title === x.name ? '' : x.title) + ' (' + esc(x.size) + ')</span></p>'; }).join('');
  if (b.figures.length) h += '<h3>Figures (' + b.figures.length + '), each with its explanation underneath</h3>' +
    figures(b.figures);
  if (b.sensitivity.length) h += '<details><summary>Sensitivity checks: ' + b.sensitivity.length +
    ' figure(s) of the tile set extended</summary>' + figures(b.sensitivity) + '</details>';
  if (b.tables.length) h += '<h3>Tables</h3>' + fileTable(b.tables, true);
  if (b.summaries.length) h += '<h3>Summaries (JSON)</h3>' + fileTable(b.summaries, true);
  if (b.data.length) h += '<h3>Data files</h3>' + fileTable(b.data, true);
  if (b.lineage.length) h += '<details><summary>Lineage: ' + b.lineage.length + ' file(s), how every output ' +
    'was made (command, parameters, software, checksums)</summary>' + fileTable(b.lineage, false) + '</details>';
  return h;
}

function overview(){
  var slides = D.places.filter(function(p){ return p.kind === 'slide'; });
  var cohorts = D.places.filter(function(p){ return p.kind === 'cohort'; });
  var run = places.run;
  var h = '<h2>Overview</h2><p class="q">Pick a slide (or the cohort) on the left, then an analysis at the top. ' +
    'Analyses are numbered in reading order, as the folders of every slide; every figure carries its own ' +
    'explanation (what it shows, how to read it, caveats, where it comes from) underneath.</p>';
  if (slides.length){
    h += '<h3>What exists for every slide</h3><div class="scroll"><table class="matrix"><tr><th>slide</th>' +
      D.slide_analyses.map(function(a){ return '<th title="' + esc(title(a)) + '">' +
        esc((A[a] || [a])[0] || a) + '</th>'; }).join('') + '</tr>';
    slides.forEach(function(p){
      h += '<tr><td><a href="#place=' + encodeURIComponent(p.id) + '">' + esc(p.sample) + '</a> <span class="no">' +
        scaleText(p.scale) + '</span></td>';
      D.slide_analyses.forEach(function(a){
        var b = p.analyses[a], link = '#place=' + encodeURIComponent(p.id) + '&tab=' + a;
        if (!b){ h += '<td class="no" title="not run">&ndash;</td>'; return; }
        var n = b.figures.length, files = n + b.tables.length + b.summaries.length + b.data.length;
        var cell = b.status.length ? '<a class="warn" href="' + link + '" title="' + esc(b.status.join('; ')) +
          '">' + (n ? n + ' fig. ' : '') + '!</a>' : '<a class="ok" href="' + link + '" title="' + files +
          ' files">' + (n ? n + ' fig.' : '&#10003;') + '</a>';
        h += '<td>' + cell + '</td>';
      });
      h += '</tr>';
    });
    h += '</table></div><p class="q">Number of figures of every analysis; &#10003;: files without figures; ' +
      '!: a step not computed (hover for the reason); &ndash;: not run.</p>';
  }
  if (cohorts.length){
    h += '<h3>Cohort</h3>';
    cohorts.forEach(function(p){
      var pages = [];
      Object.keys(p.analyses).forEach(function(a){ p.analyses[a].pages.forEach(function(x){ pages.push(x); }); });
      h += '<p><a href="#place=' + encodeURIComponent(p.id) + '">Cohort, ' + scaleText(p.scale) + '</a>' +
        pages.map(function(x){ return ' &middot; <a href="' + href(x.path) + '" target="_blank">' + esc(x.name) +
        '</a>'; }).join('') + '</p>';
    });
  }
  if (run){
    var pages = [];
    Object.keys(run.analyses).forEach(function(a){ run.analyses[a].pages.forEach(function(x){ pages.push(x); }); });
    h += '<h3>Run</h3><p>' + pages.map(function(x){ return '<a href="' + href(x.path) + '" target="_blank">' +
      esc((x.where ? x.where + '/' : '') + x.name) + '</a> <span class="no">' + esc(x.title === x.name ? '' : x.title) +
      '</span>'; }).join('<br>') + '</p><p class="q"><a href="#place=run">QC, exports and run</a>: ' +
      'software versions, trace, exports.</p>';
  }
  return h;
}

function draw(){
  fromHash(); header(); sidebar(); tabs();
  var p = places[state.place];
  el('content').innerHTML = p.kind === 'overview' ? overview() : analysisView(p, state.tab);
}
el('places').addEventListener('click', function(ev){
  var a = ev.target.closest('a[data-place]'); if (!a) return; ev.preventDefault(); go(a.getAttribute('data-place'));
});
el('tabs').addEventListener('click', function(ev){
  var b = ev.target.closest('button[data-tab]'); if (!b) return; go(state.place, b.getAttribute('data-tab'));
  window.scrollTo(0, 0);
});
window.addEventListener('hashchange', draw);
draw();
})();
</script>
</body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
