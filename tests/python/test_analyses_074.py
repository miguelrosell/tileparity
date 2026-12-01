"""tileparity 0.7.4: results in one folder per analysis (the publishing rules of conf/modules.config,
mirrored by tileparity_lib/layout.py), the map of the results (bin/tp_index.py), and the canonical
correlation of UNI2-h, LBP and the expression at every size of the patch sweep."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tileparity_lib import canonical, layout, patchsweep
from tileparity_lib import redundancy as R

ROOT = Path(__file__).resolve().parents[2]

SLIDE_NAMES = {
    "1_prepare": ["A_mpp0.5000.tiles.tsv.gz", "A_mpp0.5000.prepare.json", "A_mpp0.5000.overlay.png",
                  "A_mpp0.5000.mask_compare.tsv", "A_mpp0.5000.tissue_thresholds.png", "A_mpp0.5000.resampled.tif",
                  "A_mpp0.5000.prepare.lineage.json", "A_mpp0.5000.assignment.tsv.gz"],
    "2_features": ["A_mpp0.5000.channels.json", "A_mpp0.5000.rgb_he_qc.png", "A_mpp0.5000.lbp.h5",
                   "A_mpp0.5000.lbp_qc.tsv", "A_mpp0.5000.uni2h.h5", "A_mpp0.5000.uni2h.lineage.json",
                   "A_mpp0.5000.channels.tif"],
    "3_expression": ["A_mpp0.5000.counts.h5", "A_mpp0.5000.counts_summary.tsv", "A_mpp0.5000.aggregate.json",
                     "A_mpp0.5000.st.lineage.json"],
    "4_clustering": ["A_mpp0.5000.cluster.json", "A_mpp0.5000.cluster.lineage.json", "A_mpp0.5000.clusters.tsv.gz",
                     "A_mpp0.5000.cluster_agreement_keep.png", "A_mpp0.5000.markers_domains.tsv",
                     "A_mpp0.5000.cluster_stability.tsv", "A_mpp0.5000.cluster_representatives.tsv"],
    "4_clustering/sensitivity": ["A_mpp0.5000.cluster_agreement_extended.png", "A_mpp0.5000.cluster_maps_extended.png"],
    "5_redundancy": ["A_mpp0.5000.redundancy.tsv", "A_mpp0.5000.redundancy_maps_keep.png"],
    "6_relevance": ["A_mpp0.5000.relevance.tsv", "A_mpp0.5000.relevance_gene_partition.tsv.gz",
                    "A_mpp0.5000.relevance_genes_keep.png"],
    "6_relevance/sensitivity": ["A_mpp0.5000.relevance_extended.png"],
    "7_cca": ["A_mpp0.5000.cca.tsv", "A_mpp0.5000.cca_maps.png", "A_mpp0.5000.cca.lineage.json"],
    "8_patch_sweep": ["A_mpp0.5000.patch_sweep.tsv", "A_mpp0.5000.patch_sweep_cca.png",
                      "A_mpp0.5000.patch_sweep_cca_parts.tsv", "A_mpp0.5000.uni2h_cells.lineage.json"],
    "9_texture_genes": ["A_mpp0.5000.texture_genes.tsv.gz", "A_mpp0.5000.texture_genes_summary.tsv"],
    "galleries": ["A_mpp0.5000.gallery_UNI2H_RGB.png", "A_mpp0.5000.gallery.lineage.json"],
}
COHORT_NAMES = {
    "": ["cohort_mpp0.5000.report.html", "cohort_mpp0.5000.key.tsv", "cohort_mpp0.5000.long.tsv.gz",
         "cohort_mpp0.5000.groups.png", "cohort_mpp0.5000.cohort.lineage.json"],
    "4_clustering": ["cohort_mpp0.5000.agreement.png", "cohort_mpp0.5000.ari_by_k_corrected.png",
                     "cohort_mpp0.5000.domains.tsv", "cohort_mpp0.5000.f1.png", "cohort_mpp0.5000.stability.png"],
    "5_redundancy": ["cohort_mpp0.5000.redundancy.png"],
    "6_relevance": ["cohort_mpp0.5000.relevance.png", "cohort_mpp0.5000.partition.tsv",
                    "cohort_mpp0.5000.gene_partition.png", "cohort_mpp0.5000.genes.tsv.gz"],
    "7_cca": ["cohort_mpp0.5000.cca.png", "cohort_mpp0.5000.cca_cohort.json"],
    "8_patch_sweep": ["cohort_mpp0.5000.patch_sweep_cca.png", "cohort_mpp0.5000.patch_sweep_mean.tsv",
                      "cohort_mpp0.5000.patch_sweep_cohort.lineage.json"],
    "9_texture_genes": ["cohort_mpp0.5000.texture_genes.tsv.gz"],
}


# ---- the folders ----------------------------------------------------------------------------------------------
def test_every_file_has_its_folder():
    for folder, names in SLIDE_NAMES.items():
        for name in names:
            assert layout.slide_folder(name) == folder, name
    for folder, names in COHORT_NAMES.items():
        for name in names:
            assert layout.cohort_any_folder(name) == folder, name
    assert layout.slide_path("A_P1", "0.5000", "A_P1_mpp0.5000.relevance_keep.png") == \
        "A_P1/mpp0.5000/6_relevance/A_P1_mpp0.5000.relevance_keep.png"
    # file names of earlier versions (the results map reads them too)
    assert layout.analysis_of("A_mpp0.5000.cluster_agreement_keep.png", ("A", "mpp0.5000", "cluster")) == "clustering"
    assert layout.analysis_of("A_mpp1.0000.gallery_LBP_RGB.png") == "galleries"
    assert layout.analysis_of("x.h5ad", ("export", "mpp0.5000", "anndata")) == "export"
    assert layout.analysis_of("execution_trace_2026.txt", ("pipeline_info",)) == "info"
    assert layout.analysis_of("A_mpp0.5000.st.lineage.json") == "expression"
    assert layout.analysis_of("A_mpp0.5000.stability.png") == "clustering"  # not 'st'


def _publish_rules():
    """(process, folder or the saveAs chain) of every publishDir in conf/modules.config."""
    text = (ROOT / "conf" / "modules.config").read_text()
    rules = {}
    for m in re.finditer(r"withName: '([A-Z0-9_]+)' \{(.*?)\n    \}", text, re.S):
        name, body = m.group(1), m.group(2)
        chain = re.search(r"saveAs: \{ f ->\n(.*?)\n            \}", body, re.S)
        if chain:
            pairs = re.findall(r"f ==~ /(.*?)/ \? '([^']*)'", chain.group(1))
            default = re.findall(r": '([^']*)'\)", chain.group(1))[0]
            rules[name] = {"chain": [(rx, f.strip("/")) for rx, f in pairs if not f.startswith("/")] +
                           [(None, default.strip("/"))],
                           "sensitivity": [rx for rx, f in pairs if "sensitivity" in f]}
        else:
            paths = re.findall(r'path: \{ "\$\{params\.outdir\}/(.*?)" \}', body)
            rules[name] = sorted(set(paths))
    return rules


def _route(rule, name):
    folder = next(f for rx, f in rule["chain"] if rx is None or re.fullmatch(rx, name))
    return folder + ("/sensitivity" if any(re.fullmatch(rx, name) for rx in rule["sensitivity"]) else "")


def test_the_publishing_rules_and_layout_agree():
    rules = _publish_rules()
    # the folders of the steps that publish to one folder
    one = {"TILEPARITY_PREPARE": "1_prepare", "TILEPARITY_CHANNELS": "2_features", "FASTLBP_EXTRACT": "2_features",
           "UNI2H_EMBED": "2_features", "TILEPARITY_AGGREGATEST": "3_expression", "TILEPARITY_GALLERY": "galleries",
           "TILEPARITY_CANONICAL": "7_cca", "TILEPARITY_PATCH_SWEEP": "8_patch_sweep", "UNI2H_CELLS": "8_patch_sweep"}
    for process, folder in one.items():
        assert rules[process] == ["${meta.sample}/mpp${meta.scale_tag}/" + folder], process
    assert rules["TILEPARITY_CANONICAL_COHORT"] == ["cohort/mpp${meta.scale_tag}/7_cca"]
    assert rules["TILEPARITY_PATCH_SWEEP_COHORT"] == ["cohort/mpp${meta.scale_tag}/8_patch_sweep"]
    assert len(rules["TILEPARITY_CLUSTER"]["chain"]) == 4 and len(rules["TILEPARITY_CLUSTER"]["sensitivity"]) == 1
    checked = 0
    for folder, names in SLIDE_NAMES.items():
        for name in names:
            if layout.analysis_of(name) in ("clustering", "redundancy", "relevance", "texture_genes"):
                assert _route(rules["TILEPARITY_CLUSTER"], name) == layout.cluster_folder(name) == folder, name
                checked += 1
    for folder, names in COHORT_NAMES.items():
        for name in names:
            if layout.analysis_of(name) not in ("cca", "patch_sweep"):
                assert _route(rules["TILEPARITY_COHORT"], name) == layout.cohort_folder(name) == folder, name
                checked += 1
    assert checked >= 25


# ---- the map of the results ---------------------------------------------------------------------------------
def _tree(root: Path, layout_new: bool = True):
    """A small results folder: two slides, a cohort, QC and run information."""
    folders = {"1_prepare": "prepare", "2_features": "lbp", "4_clustering": "cluster", "6_relevance": "cluster",
               "7_cca": "cca", "8_patch_sweep": "patch_sweep", "galleries": "gallery"}
    files = []
    for s in ("S1", "S2"):
        p = f"{s}_mpp0.5000"
        for name, folder in ((f"{p}.overlay.png", "1_prepare"), (f"{p}.tiles.tsv.gz", "1_prepare"),
                             (f"{p}.lbp_qc.png", "2_features"), (f"{p}.cluster_agreement_keep.png", "4_clustering"),
                             (f"{p}.cluster_maps_keep.png", "4_clustering"), (f"{p}.relevance_keep.png", "6_relevance"),
                             (f"{p}.relevance.tsv", "6_relevance"), (f"{p}.gallery_UNI2H_RGB.png", "galleries"),
                             (f"{p}.patch_sweep.png", "8_patch_sweep")):
            files.append((f"{s}/mpp0.5000/{folder if layout_new else folders[folder]}", name, b"x"))
        files.append((f"{s}/mpp0.5000/{'4_clustering/sensitivity' if layout_new else 'cluster'}",
                      f"{p}.cluster_agreement_extended.png", b"x"))
        files.append((f"{s}/mpp0.5000/{'7_cca' if layout_new else 'cca'}", f"{p}.cca.json",
                      json.dumps({"status": "not computed: 9 keep tiles"}).encode()))
        files.append((f"{s}/mpp0.5000/{'4_clustering' if layout_new else 'cluster'}", f"{p}.cluster.json",
                      json.dumps({"sets": {"keep": {"status": "clustered"}},
                                  "relevance": {"status": "not computed: no expression"}}).encode()))
        files.append((f"{s}/mpp0.5000/{'4_clustering' if layout_new else 'cluster'}", f"{p}.cluster.lineage.json",
                      json.dumps({"record": {"parameters": {"pipeline_version": "0.7.4"},
                                             "created_utc": "2026-12-01T10:00:00Z"}}).encode()))
    files += [("cohort/mpp0.5000", "cohort_mpp0.5000.report.html", b"<html></html>"),
              ("cohort/mpp0.5000", "cohort_mpp0.5000.key.tsv",
               b"sample\tview\trelevance_r2\nS1\tUNI2H_RGB\t0.6812\nS2\tLBP_RGB\t0.5\n"),
              ("cohort/mpp0.5000/4_clustering" if layout_new else "cohort/mpp0.5000", "cohort_mpp0.5000.agreement.png",
               b"x"),
              ("qc/mpp0.5000", "combined_mpp0.5000.qc_umap.html", b"<html></html>"),
              ("pipeline_info", "execution_report_2026-12-01_10-00-00.html", b"<html></html>")]
    for folder, name, data in files:
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_bytes(data)


def _manifest(page: Path) -> dict:
    text = page.read_text()
    blob = re.search(r'<script type="application/json" id="tp-data">(.*?)</script>', text, re.S).group(1)
    return json.loads(blob.replace("<\\/", "</"))


def test_results_map_new_and_old_layouts(tmp_path):
    import tp_index

    for new in (True, False):
        root = tmp_path / ("new" if new else "old")
        _tree(root, new)
        assert tp_index.main([str(root), "--check"]) == 0
        m = _manifest(root / "index.html")
        ids = [p["id"] for p in m["places"]]
        assert ids == ["cohort|0.5000", "slide|S1|0.5000", "slide|S2|0.5000", "run"]
        s1 = m["places"][1]["analyses"]
        assert [f["name"] for f in s1["clustering"]["figures"]] == ["S1_mpp0.5000.cluster_agreement_keep.png",
                                                                     "S1_mpp0.5000.cluster_maps_keep.png"]
        assert [f["name"] for f in s1["clustering"]["sensitivity"]] == ["S1_mpp0.5000.cluster_agreement_extended.png"]
        assert s1["cca"]["status"] == ["not computed: 9 keep tiles"]
        assert s1["relevance"]["status"] == ["relevance: not computed: no expression"]
        assert s1["clustering"]["status"] == []  # 'clustered' is not a problem
        assert "noise ceiling" in s1["relevance"]["tables"][0]["desc"]
        cohort = m["places"][0]
        assert cohort["key"]["rows"][0] == ["S1", "UNI2H_RGB", "0.681"]
        assert m["versions"] == ["0.7.4"]
        # every link resolves from the page
        for p in m["places"]:
            for b in p["analyses"].values():
                for key in ("figures", "sensitivity", "tables", "pages", "summaries", "lineage", "data"):
                    for x in b[key]:
                        assert (root / x["path"]).exists(), x["path"]


def test_results_map_check_finds_misplaced_files_and_older_copies(tmp_path, capsys):
    import tp_index

    _tree(tmp_path, True)
    wrong = tmp_path / "S1/mpp0.5000/4_clustering/S1_mpp0.5000.relevance.tsv"
    wrong.write_text("x")  # a relevance table in the clustering folder
    assert tp_index.main([str(tmp_path), "--check"]) == 1
    assert "in 4_clustering/ instead of 6_relevance/" in capsys.readouterr().out
    wrong.unlink()
    # the same file in an old folder as well (an earlier run into the same --outdir): one copy shown, the newest
    old = tmp_path / "S1/mpp0.5000/cluster"
    old.mkdir()
    (old / "S1_mpp0.5000.cluster_maps_keep.png").write_text("old")
    out = tmp_path / "elsewhere" / "map.html"
    out.parent.mkdir()
    assert tp_index.main([str(tmp_path), "--out", str(out)]) == 0
    m = _manifest(out)
    assert m["older_copies"] == 1
    figs = m["places"][1]["analyses"]["clustering"]["figures"]
    assert len(figs) == 2 and all(f["path"].startswith("../") for f in figs)  # links relative to the page
    assert all((out.parent / f["path"]).exists() for f in figs)


def test_results_map_waits_for_a_settled_folder(tmp_path):
    import tp_index

    _tree(tmp_path, True)
    assert tp_index.wait_until_stable(str(tmp_path), max_wait=5, stable=0.2, poll=0.05)
    assert tp_index.main([str(tmp_path / "missing")]) == 2


# ---- the null of the patches ----------------------------------------------------------------------------------
def _grid():
    yy, xx = np.mgrid[0:40, 0:50]
    tissue = ((yy - 20) ** 2 / 19 ** 2 + (xx - 25) ** 2 / 24 ** 2) < 1
    return yy[tissue], xx[tissue]


def test_patch_null_is_the_tile_null_with_every_patch_and_covers_a_subset():
    rows, cols = _grid()
    p1, _ = patchsweep.patch_partners(rows, cols, np.arange(len(rows)), 20, 0)
    p2, _ = R.null_partners(pd.DataFrame({"row": rows, "col": cols}), 20, 0)
    assert len(p1) == len(p2) == 20 and all(np.array_equal(a, b) for a, b in zip(p1, p2))
    pick = np.sort(np.random.default_rng(0).choice(len(rows), len(rows) // 5, replace=False))
    parts, info = patchsweep.patch_partners(rows, cols, pick, 20, 0)
    assert len(parts) == 20 and info["coverage_median"] > 0.95
    r, c = rows[pick], cols[pick]
    for part in parts:
        ok = part >= 0
        assert (part[ok] < len(pick)).all()
        # partners are moved by at least 20 % of the grid (the minimum move), not neighbours
        shift = np.hypot(np.minimum(np.abs(r[ok] - r[part[ok]]), 40 - np.abs(r[ok] - r[part[ok]])) / 40,
                         np.minimum(np.abs(c[ok] - c[part[ok]]), 50 - np.abs(c[ok] - c[part[ok]])) / 50)
        assert np.median(shift) > 0.15


# ---- the canonical correlation at every size ----------------------------------------------------------------
def test_canonical_correlation_at_every_size_finds_what_each_view_sees_beyond_the_other():
    from test_analyses_072 import _slide

    # UNI2-h sees the tile-level region but not the local field; LBP sees the local field but not the region
    Hc, Yc, cr, cc, spec, U, CLS, cpt = _slide(np.random.default_rng(4), uni_local=0.0)
    Ht = patchsweep.tile_sums(Hc, cpt)
    idx = patchsweep.gene_list(Yc, cr, cc, 4, 50)
    bands = patchsweep.radius_bands(spec.radii, (2, 8))
    args = (Hc, Yc, cr, cc, 2, 16, 0.5, spec, 20, 60, 4, 200.0, 0, [4], 100000, 0, idx,
            np.array([f"g{i}" for i in idx]), np.array([str(i) for i in idx]), bands, cpt, Ht, U, CLS)
    plain = patchsweep.one_size(*args)
    res = patchsweep.one_size(*args, cca_pcs=5, cca_null_shifts=20)
    # nothing of the sweep changes
    for key in ("rows", "radius", "genes", "partition", "genes_vs"):
        assert pd.DataFrame(res[key]).equals(pd.DataFrame(plain[key])), key
    assert plain["cca"] == [] and plain["cca_info"] == []
    ax = pd.DataFrame(res["cca"])
    assert set(ax["analysis"]) == set(canonical.ANALYSES)
    assert (ax["dims_a"] == 10).all() and (ax["n_patches"] == 1600).all() and (ax["null_n"] == 20).all()
    first = ax[ax["axis"] == 1].set_index("analysis")
    for name in ("uni_expression_beyond_lbp", "lbp_expression_beyond_uni"):
        assert first.loc[name, "p_null"] < 0.05, name
        assert first.loc[name, "share_a_axis"] > 0.05, name
    (info,) = res["cca_info"]
    assert info["status"] == "computed" and info["axes_above_chance"]["lbp_expression_beyond_uni"] >= 1
    # the 'only' parts two ways: the subtraction is the sweep's own partition, the residuals agree with it
    parts = pd.DataFrame(res["cca_parts"]).set_index("view")
    (p,) = res["partition"]
    assert parts.loc["uni_tokens_tile", "by_subtraction"] == pytest.approx(p["only_uni2h"], abs=1e-6)
    assert parts.loc["lbp_all_tile", "by_subtraction"] == pytest.approx(p["only_lbp"], abs=1e-6)
    # the ridge subtraction stays close to the least-squares value both routes reduce to; the residual route
    # (least squares, then ridge) may drift from both, but not far
    assert (parts["share_by_subtraction"] - parts["share_cv_least_squares"]).abs().max() < 0.05
    assert ((parts["share_by_residuals"] - parts["share_by_subtraction"]).abs()
            < 0.25 * parts["share_by_subtraction"].abs() + 0.02).all()
    np.testing.assert_allclose(parts["in_sample_subtraction"], parts["in_sample_residuals"], atol=1e-8)
    # too few patches for the tables: not computed, with the reason
    big = patchsweep.one_size(*args[:4], 8, *args[5:], cca_pcs=5, cca_null_shifts=20)
    assert big["cca"] == [] and big["cca_info"][0]["status"].startswith("not computed: 100 patches, at least 200")


def test_least_squares_routes_are_one_number_out_of_sample():
    """Frisch-Waugh-Lovell fold by fold: the joint least-squares fit predicts the held-out tiles exactly as the
    fit on residuals, so cross-validated, the R2 difference and the residual route are one number."""
    rng = np.random.default_rng(0)
    n = 900
    Z = rng.normal(size=(n, 15))
    X = 0.5 * Z[:, :5] @ rng.normal(size=(5, 12)) + rng.normal(size=(n, 12))
    E = Z[:, :3] @ rng.normal(size=(3, 8)) + X[:, :4] @ rng.normal(size=(4, 8)) + 2 * rng.normal(size=(n, 8))
    folds = np.arange(n) % 5
    sst = ((E - E.mean(0)) ** 2).sum()
    gained = 0.0
    for f in range(5):
        te = folds == f
        Etr, Ete = canonical.residualise(Z[~te], Z[te], E[~te], E[te])
        Xtr, Xte = canonical.residualise(Z[~te], Z[te], X[~te], X[te])
        b = np.linalg.lstsq(Xtr, Etr, rcond=None)[0]
        gained += (Ete**2).sum() - ((Ete - Xte @ b) ** 2).sum()
    two = canonical.only_two_ways(X, Z, E, folds)
    assert two["cv_least_squares"] == pytest.approx(gained / sst, abs=1e-10)
    assert two["in_sample_subtraction"] == pytest.approx(two["in_sample_residuals"], abs=1e-10)
    assert set(canonical.PART_COLUMNS) >= {"by_subtraction", "by_residuals", "cv_least_squares"}
