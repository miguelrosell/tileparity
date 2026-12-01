#!/usr/bin/env python3
"""Optional (--patch_sweep, Visium HD only): what fastLBP and UNI2-h know about the expression
as a function of the patch size, the LBP radius and the image context (the patch alone or its
tile), from LBP histograms and UNI2-h token vectors computed once per 8 um cell and summed into
patches of 8 to 224 um; and, at every size, the canonical correlation of UNI2-h, LBP and the
expression (0.7.4). See tileparity_lib/patchsweep.py for the method."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tileparity_lib import channels, figures, lbp, lineage, patchsweep, spatial  # noqa: E402
from tileparity_lib.tiling import read_tiles  # noqa: E402

log = logging.getLogger("tp_patch_sweep")

# colour and line style of every descriptor in the figures (warm: fastLBP, cool: UNI2-h)
STYLE = {
    "lbp_small": ((0, 158, 115), False), "lbp_medium": ((204, 121, 167), False), "lbp_large": ((117, 77, 160), False),
    "lbp_all": ((213, 94, 0), False), "lbp_tile": ((230, 159, 0), True), "lbp_all_tile": ((140, 60, 0), False),
    "uni_tokens": ((0, 114, 178), False), "uni_tile": ((86, 180, 233), True), "uni_tokens_tile": ((0, 50, 110), False),
    "joint": ((0, 0, 0), False),
}
TICKS = (8, 16, 32, 48, 64, 96, 112, 128, 160, 192, 224)


def label(name: str, bands: dict, mpp: float) -> str:
    """Legend text of a descriptor, with its radii in px and um."""
    text = patchsweep.DESCRIPTORS[name][2]
    radii = bands.get(name)
    if radii:
        text += f" (radius {min(radii) * mpp:g}-{max(radii) * mpp:g} um = {min(radii)}-{max(radii)} px)"
    return text + (" (dashed)" if STYLE[name][1] else "")


def curves(table: pd.DataFrame, names, column: str, bands: dict, mpp: float) -> list[dict]:
    out = []
    for name in names:
        t = table[table["descriptor"] == name].dropna(subset=[column]).sort_values("size_um")
        if t.empty:
            continue
        s = {"name": label(name, bands, mpp), "x": t["size_um"].to_numpy(float), "y": t[column].to_numpy(float),
             "colour": STYLE[name][0], "dash": STYLE[name][1]}
        out.append(s)
    return out


def panel(series: list[dict], title: str, y_label: str, x, width: int = 620, y_range=(0.0, 1.0), v=None):
    if not series:
        return None
    ticks = [s for s in TICKS if np.nanmin(x) <= s <= np.nanmax(x)]
    chart = figures.line_chart(series, "patch side (um)", y_label, size=(width, 360), y_range=y_range, x_ticks=ticks,
                               v_lines=v)
    return figures.stack([figures.title_strip(width, title, 14), chart,
                          figures.legend([(s["colour"], s["name"]) for s in series], width=width)])


def _row(images):
    from tileparity_lib.clusterplots import _side_by_side

    images = [i for i in images if i is not None]
    return _side_by_side(images) if images else None


def figure(table: pd.DataFrame, radius: pd.DataFrame, part: pd.DataFrame, args, prefix: str, source: str, n_tiles: int,
           bands: dict, radii: list[int], mpp: float, tile_um: float, has_uni: bool):
    t = table.dropna(subset=["fraction"])
    if t.empty:
        return None
    n_genes = int(t["n_genes"].dropna().iloc[0]) if t["n_genes"].notna().any() else 0
    x = t["size_um"].to_numpy(float)
    v = [(tile_um, f"tile of the main analysis ({tile_um:g} um)")]
    main = ["lbp_all", "lbp_tile", "lbp_all_tile", "uni_tokens", "uni_tile", "uni_tokens_tile", "joint"]
    a = panel(curves(t, main, "fraction", bands, mpp),
              "a. fastLBP and UNI2-h at the same scale: share of the reachable", "share of the reachable", x, v=v)
    b = panel(curves(t, ["lbp_small", "lbp_medium", "lbp_large", "lbp_all", "uni_tokens"], "fraction", bands, mpp),
              "b. LBP of the patch by radius band (UNI2-h tokens for reference)", "share of the reachable", x, v=v)
    parts = [_row([a, b])]
    if radius is not None and len(radius):
        from tileparity_lib import clusterplots

        sizes = sorted(radius["size_um"].unique())
        rr = sorted(radius["radius_px"].unique())
        M = np.full((len(rr), len(sizes)), np.nan)
        for r in radius.itertuples(index=False):
            M[rr.index(r.radius_px), sizes.index(r.size_um)] = r.fraction
        heat = clusterplots.rect_heatmap(M, [f"radius {r * mpp:g} um ({int(r)} px)" for r in rr],
                                         [f"{s:g}" for s in sizes],
                                         "c. Share of the reachable with one LBP radius alone, LBP of the patch "
                                         "(columns: patch side, um)", cell=36)
        parts.append(figures.stack([heat, clusterplots.colour_bar(label="share")]))
    d = None
    if part is not None and len(part):
        p = part.sort_values("size_um")
        px_ = p["size_um"].to_numpy(float)
        d_series = [{"name": "only LBP: what UNI2-h does not predict", "x": px_, "y": p["share_only_lbp"].to_numpy(float),
                     "colour": (213, 94, 0)},
                    {"name": "shared: what either predicts", "x": px_, "y": p["share_shared"].to_numpy(float),
                     "colour": (120, 120, 120)},
                    {"name": "only UNI2-h: what LBP does not predict", "x": px_,
                     "y": p["share_only_uni2h"].to_numpy(float), "colour": (0, 114, 178)},
                    {"name": "both together (the union)", "x": px_, "y": p["share_joint"].to_numpy(float),
                     "colour": (0, 0, 0)}]
        d = panel(d_series, "d. LBP (patch + tile) against UNI2-h (tokens + class token): who predicts what",
                  "share of the reachable", px_, y_range=(-0.25, 1.0), v=v)
    e = None
    if "fraction_genes" in t and t["fraction_genes"].notna().any():
        e = panel(curves(t, ["lbp_all", "lbp_all_tile", "uni_tokens", "uni_tokens_tile", "joint"], "fraction_genes",
                         bands, mpp),
                  f"e. Genes one by one ({int(t['n_genes'].dropna().iloc[0])} genes, the same at every size)",
                  "share of the reachable, genes", x, v=v)
    parts.append(_row([d, e]))
    k = args.k[0] if args.k else None
    if k is not None and f"ari_k{k}" in t:
        f = panel(curves(t, ["lbp_all", "lbp_tile", "uni_tokens", "uni_tile"], f"ari_k{k}", bands, mpp),
                  f"f. Clusters: ARI between k-means (k = {k}) of each descriptor and of the expression", "ARI", x, v=v)
        parts.append(_row([f]))
    body = figures.stack([p_ for p_ in parts if p_ is not None])
    uni_text = ("UNI2-h: the 14 px patch tokens of every kept tile (each has attended to its whole tile) averaged per "
                "8 um cell and over the patch (uni_tokens), and the class token of the tile(s) holding the patch "
                "(uni_tile, the vector of the main analysis). " if has_uni else
                "UNI2-h was not computed at the cell scale (--patch_sweep_uni2h false), so only LBP is shown. ")
    band_text = ", ".join(f"{n.split('_')[1]} {min(r) * mpp:g}-{max(r) * mpp:g} um" for n, r in bands.items())
    caption = {
        "what": (f"What texture (fastLBP, input set {args.channel_set}) and UNI2-h predict of the expression as the patch "
                 f"grows, on the {n_tiles} kept tiles of this slide cut into cells of {args.cell_um:g} um, summed into "
                 "non-overlapping square patches; expression (Visium HD bins) summed the same way. LBP: codes with every "
                 f"radius ({min(radii) * mpp:g}-{max(radii) * mpp:g} um = {min(radii)}-{max(radii)} px, the same at "
                 "every size), counted over the patch's pixels (lbp_*: a pixel's code describes its circle, which "
                 "reaches up to the radius beyond the patch) or over the tile(s) holding the patch (lbp_tile, the "
                 f"patch's surroundings). Radius bands: {band_text}. " + uni_text +
                 "Every descriptor: 50 principal components, ridge regression with spatial blocks of "
                 f"{args.block_um:g} um, predicting half B of every patch's molecules (split at random into two "
                 "halves). Share of the reachable = R2(half B) / ceiling, the ceiling being the share of half B that is "
                 "not sampling noise (the variance the two halves share). a: the main descriptors (standard errors "
                 "over the folds: fraction_se in patch_sweep.tsv). b: LBP of the patch by radius band. c: every radius alone. d: LBP (patch + "
                 "tile) and UNI2-h (tokens + class token) fitted alone and together. e: the same share for "
                 f"{n_genes} genes one by one (most variable at {args.gene_size_um:g} um). f: k-means clusters."),
        "how": ("All shares are comparable between sizes and descriptors (the loss of molecules in small patches is "
                "removed). a: where the LBP lines come close to the UNI2-h lines, texture is about as informative; the "
                "dashed lines (the tile only) show how much of a patch's expression its surroundings explain. b and c: "
                "which pattern sizes carry the information at each patch size; if large radii help small patches, "
                "texture beyond the patch (the cell's neighbourhood) matters. d: only LBP above 0 means texture "
                "predicts something UNI2-h does not; shared is what both capture; the black line is what the two "
                "together predict. e: the same for individual genes; per gene in patch_sweep_genes_lbp_vs_uni.tsv."),
        "caveats": ("Linear prediction from 50 components per descriptor. The tile descriptors are equal for every "
                    "patch of a tile, and the UNI2-h tokens see their whole tile, so for patches smaller than a tile "
                    "they use more image than the patch; LBP of the patch uses the patch plus the largest radius "
                    "(image_um). d is drawn from -0.25: a value below is shown at the border. Tiles are cut on a fixed grid, so the context of a patch near a tile border is "
                    "one-sided. Large patches are few, so their values are less precise; at most "
                    f"{args.max_patches} patches per size. A share slightly below 0 or a 'only' part slightly below 0 "
                    "is noise. Values: patch_sweep.tsv, patch_sweep_radius.tsv, patch_sweep_partition.tsv, "
                    "patch_sweep_genes.tsv.gz."),
        "source": source,
    }
    return figures.with_caption(body, title=f"fastLBP against UNI2-h by patch size, radius and context - {prefix}",
                                min_width=1260, **caption)


def nice_range(values) -> tuple[float, float]:
    """(lo, hi) covering the values and 0 in 5 equal round steps (the 6 grid lines of
    figures.line_chart), so that the axis labels are round."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    lo_v, hi_v = (min(0.0, float(v.min())), max(0.0, float(v.max()))) if v.size else (0.0, 0.05)
    for step in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25):
        lo = np.floor(lo_v / step + 1e-9) * step
        if lo + 5 * step >= hi_v - 1e-12:
            return round(float(lo), 10), round(float(lo + 5 * step), 10)
    return float(np.floor(lo_v)), float(np.floor(lo_v)) + 5 * float(np.ceil((hi_v - np.floor(lo_v)) / 5))


def cca_figure(cca: pd.DataFrame, parts: pd.DataFrame, args, prefix: str, source: str, n_tiles: int, tile_um: float):
    """The canonical correlation at every patch size (patchsweep.cca_at_size)."""
    if cca is None or cca.empty:
        return None
    v = [(tile_um, f"tile of the main analysis ({tile_um:g} um)")]
    k2 = int(cca["dims_a"].max())

    def ax(name: str, axis: int, column: str):
        t = cca[(cca["analysis"] == name) & (cca["axis"] == axis)].sort_values("size_um")
        return t["size_um"].to_numpy(float), t[column].to_numpy(float)

    def line(name, x, y, colour, dash=False):
        return {"name": name + (" (dashed)" if dash else ""), "x": x, "y": np.asarray(y, float), "colour": colour,
                "dash": dash}

    blues, oranges = [(0, 50, 110), (0, 114, 178), (86, 180, 233)], [(140, 60, 0), (213, 94, 0), (230, 159, 0)]
    series = [line(f"axis {k}", *ax("uni_lbp", k, "rho_cv"), colour=c) for k, c in zip((1, 2, 3),
                                                                                        [(40, 40, 40), (110, 110, 110),
                                                                                         (170, 170, 170)])]
    series.append(line("axis 1 under the spatial null (95th percentile)", *ax("uni_lbp", 1, "rho_null_p95"),
                       colour=(40, 40, 40), dash=True))
    series = [dict(s_, y=np.clip(s_["y"], -0.25, 1.0)) for s_ in series if len(s_["x"])]
    a = panel(series, "a. UNI2-h against LBP: canonical correlations (cross-validated)", "canonical correlation",
              cca["size_um"].to_numpy(float), y_range=(-0.25, 1.0), v=v)
    # axes above chance, per analysis and size
    labels = {"uni_lbp": ("UNI2-h against LBP", (40, 40, 40)), "uni_expression": ("UNI2-h against expression", blues[1]),
              "lbp_expression": ("LBP against expression", oranges[1]),
              "uni_expression_beyond_lbp": ("UNI2-h against expression, beyond LBP", blues[2]),
              "lbp_expression_beyond_uni": ("LBP against expression, beyond UNI2-h", oranges[2])}
    from tileparity_lib import canonical

    b_series = []
    for name, (lab, colour) in labels.items():
        t = cca[cca["analysis"] == name]
        if t.empty or not t["p_null"].notna().any():
            continue
        sizes = sorted(t["size_um"].unique())
        counts = [canonical.axes_above_chance(t[t["size_um"] == s_]) for s_ in sizes]
        b_series.append(line(lab, np.asarray(sizes, float), np.asarray(counts, float), colour,
                             dash=name.endswith(("_beyond_lbp", "_beyond_uni"))))
    b = panel(b_series, f"b. Axes above chance (spatial null, p < 0.05), of {k2}", "axes", cca["size_um"].to_numpy(float),
              y_range=(0.0, float(max(4, k2))), v=v) if b_series else None
    # expression carried by the partial axes, share of the reachable
    c_series = []
    for name, lab, colour in (("uni_expression_beyond_lbp", "UNI2-h beyond LBP", blues[1]),
                              ("lbp_expression_beyond_uni", "LBP beyond UNI2-h", oranges[1])):
        x1, y1 = ax(name, 1, "share_a_axis")
        x3, y3 = ax(name, 3, "share_a_cumulative")
        c_series += [line(f"{lab}: axis 1", x1, y1, colour), line(f"{lab}: axes 1-3", x3, y3, colour, dash=True)]
    c_series = [s_ for s_ in c_series if len(s_["x"])]
    c = None
    if c_series:
        lo, hi = nice_range(np.concatenate([s_["y"] for s_ in c_series]))
        c_series = [dict(s_, y=np.clip(s_["y"], lo, hi)) for s_ in c_series]
        c = panel(c_series, "c. Expression carried by the partial axes (share of the reachable)",
                  "share of the reachable", cca["size_um"].to_numpy(float), y_range=(lo, hi), v=v)
    d = None
    if parts is not None and len(parts):
        d_series = []
        for view, lab, colour, light in ((patchsweep.UNI_BEST, "only UNI2-h", blues[1], blues[2]),
                                         (patchsweep.LBP_BEST, "only LBP", oranges[1], oranges[2])):
            t = parts[parts["view"] == view].sort_values("size_um")
            x_ = t["size_um"].to_numpy(float)
            d_series += [line(f"{lab}, by subtraction (as patch_sweep.png d)", x_, t["share_by_subtraction"], colour),
                         line(f"{lab}, by residuals", x_, t["share_by_residuals"], colour, dash=True),
                         line(f"{lab}, least squares (both routes)", x_, t["share_cv_least_squares"], light)]
        d_series = [s_ for s_ in d_series if len(s_["x"])]
        if d_series:
            lo, hi = nice_range(np.concatenate([s_["y"] for s_ in d_series]))
            d_series = [dict(s_, y=np.clip(s_["y"], lo, hi)) for s_ in d_series]
            d = panel(d_series, "d. What each view predicts beyond the other, two ways", "share of the reachable",
                      cca["size_um"].to_numpy(float), y_range=(lo, hi), v=v)
    e_series = []
    for name, lab, colour in (("uni_expression", "UNI2-h against expression", blues[1]),
                              ("lbp_expression", "LBP against expression", oranges[1])):
        e_series += [line(f"{lab}: axis 1", *ax(name, 1, "rho_cv"), colour=colour),
                     line(f"{lab}: axis 1 under the null (95th percentile)", *ax(name, 1, "rho_null_p95"),
                          colour=colour, dash=True)]
    e_series = [dict(s_, y=np.clip(s_["y"], -0.25, 1.0)) for s_ in e_series if len(s_["x"])]
    e = panel(e_series, "e. Each view against the expression (half B): first axis", "canonical correlation",
              cca["size_um"].to_numpy(float), y_range=(-0.25, 1.0), v=v)
    body = figures.stack([r for r in (_row([a, b]), _row([c, d]), _row([e])) if r is not None])
    k = args.cca_pcs
    caption = {
        "what": (f"Canonical correlation analysis (CCA, as --cca does with tiles) at every patch size, on the patches of "
                 f"patch_sweep.png ({n_tiles} kept tiles cut into {args.cell_um:g} um cells). Tables: UNI2-h = the first "
                 f"{k} components of the patch tokens and the first {k} of the tile's class token; LBP = the first {k} "
                 f"of the patch and the first {k} of its tile(s); expression = the first {2 * k} components of half B "
                 f"of every patch's molecules ({2 * k} columns each, the same at every size, so that sizes compare). "
                 "CCA finds pairs of weighted sums, one per table, as correlated as possible (axes). Cross-validated: "
                 f"weights fitted on 4 of 5 spatial folds (blocks of {args.block_um:g} um), correlation of the held-out "
                 f"patches. Spatial null: the first table's map moved over the patch grid ({args.cca_null_shifts} "
                 "moves; at sizes with more patches than --patch_sweep_max_patches, partner = the used patch nearest to "
                 "the moved position). a: UNI2-h against LBP, axes 1-3, and the null of axis 1. b: leading axes whose "
                 "correlation beats the null (p < 0.05), per analysis; 'beyond' = partial CCA, both tables cleared of "
                 "the other view first. c: R2 of all of half B's components from the first partial axis alone and "
                 "from axes 1-3, beyond the other view, divided by the noise ceiling (share of the reachable, as "
                 "patch_sweep.png). d: what each view's whole descriptor (patch + tile, as patch_sweep.png d) predicts "
                 "beyond the other: by subtraction, R2(both) - R2(other view), and directly, the other view regressed "
                 "out first (least squares on the training folds), both with ridge; and with least squares "
                 "throughout (light line), where the two routes give the same number; share of the reachable. e: "
                 "each view against the expression, first axis, with its null."),
        "how": ("a: how alike UNI2-h and LBP are along their most similar directions; where axis 1 stays above its null, "
                "the two views share structure at that scale. b: how many independent directions they share, and how "
                "many directions of the expression each view sees beyond the other. c: whether what one view sees "
                "beyond the other is concentrated in one or a few directions (axis 1 close to axes 1-3) and how much "
                "of the expression that is. d: with least squares the two routes are the same number, in and out of "
                "sample (Frisch-Waugh-Lovell theorem), so they can only differ through the penalty: where the solid "
                "line stays close to the light one, the subtraction is sound; a dashed line apart from both comes "
                "from the second route mixing least squares and ridge (its baseline, the other view by least "
                "squares, is weaker out of sample), not from subtracting R2 values. e: how strongly the "
                "expression's leading direction is seen by each view at each scale."),
        "caveats": ("Linear, with few components per table: the canonical correlations of different sizes are comparable "
                    "with each other, but not with --cca's (50 components, tiles). Expression correlations are lowered "
                    "by sampling noise, above all in small patches (c and d are corrected by the ceiling; a, b and e "
                    "are not). A partial axis can correlate highly while carrying little expression (c tells). An "
                    f"analysis is computed only with at least {patchsweep.CCA_MIN_PER_COLUMN} patches per column of "
                    "its tables (d: per column of both whole descriptors), so the largest sizes may be missing. In "
                    "simulations of unrelated smooth maps the null gave p < 0.05 in about 8 % of cases instead of 5 %: "
                    "read single borderline axes with care. Every panel is drawn within its axis range. Values: "
                    "patch_sweep_cca.tsv, patch_sweep_cca_parts.tsv; per size: patch_sweep.json (cca)."),
        "source": source,
    }
    return figures.with_caption(body, title=f"Canonical correlation of UNI2-h, LBP and expression by patch size - "
                                f"{prefix}", min_width=1260, **caption)


def gene_figure(gvs: pd.DataFrame, svl: pd.DataFrame, args, prefix: str, source: str, n_genes: int):
    """Per gene: share of the reachable from LBP against UNI2-h, at small sizes and at the tile
    size; and LBP of the patch with small against large patches."""
    panels = []

    def scatter(sub: pd.DataFrame, title: str):
        g = sub.groupby(["gene_id", "gene_name"])[["share_lbp", "share_uni2h"]].mean().dropna().reset_index()
        if g.empty:
            return None
        x, y = g["share_uni2h"].to_numpy(float), g["share_lbp"].to_numpy(float)
        above = y >= x
        colours = [(213, 94, 0) if a else (0, 114, 178) for a in above]
        lab = [(int(i), str(g["gene_name"].iloc[i])) for i in np.argsort(-(y - x))[:8] if y[i] - x[i] > 0]
        lo, hi = -0.2, 1.0
        chart = figures.scatter_chart(x, y, colours, "share of the reachable, UNI2-h (tokens + class token)",
                                      "share, LBP (patch + tile)", size=(560, 480), x_range=(lo, hi), y_range=(lo, hi),
                                      labels=lab)
        items = [((213, 94, 0), f"LBP at least as good ({int(above.sum())})"),
                 ((0, 114, 178), f"UNI2-h better ({int((~above).sum())})")]
        return figures.stack([figures.title_strip(560, title, 14), chart, figures.legend(items, width=560)])

    if gvs is not None and len(gvs):
        small = gvs[gvs["size_um"] <= args.small_um]
        panels.append(scatter(small, f"a. Gene by gene, patches up to {args.small_um:g} um (mean)"))
        sizes = np.sort(gvs["size_um"].unique())
        ref = sizes[np.argmin(np.abs(sizes - args.gene_size_um))]
        panels.append(scatter(gvs[gvs["size_um"] == ref], f"b. Gene by gene, patches of {ref:g} um"))
    if svl is not None and len(svl):
        s = svl[svl["descriptor"] == "lbp_all"]
        if len(s):
            x, y = s["fraction_large"].to_numpy(float), s["fraction_small"].to_numpy(float)
            above = y > x
            colours = [(213, 94, 0) if a else (0, 114, 178) for a in above]
            lab = [(int(i), str(s["gene_name"].iloc[i])) for i in np.argsort(-s["difference"].to_numpy(float))[:8]]
            lo, hi = -0.2, 1.0
            chart = figures.scatter_chart(x, y, colours, f"share, patches >= {args.large_um:g} um (mean)",
                                          f"share, patches <= {args.small_um:g} um (mean)", size=(560, 480),
                                          x_range=(lo, hi), y_range=(lo, hi), labels=lab)
            items = [((213, 94, 0), f"better with small patches ({int(above.sum())})"),
                     ((0, 114, 178), f"better with large patches ({int((~above).sum())})")]
            panels.append(figures.stack([figures.title_strip(560, "c. LBP of the patch: small against large patches",
                                                             14), chart, figures.legend(items, width=560)]))
    body = _row(panels)
    if body is None:
        return None
    return figures.with_caption(
        body, title=f"Genes one by one: fastLBP against UNI2-h, small against large patches - {prefix}",
        what=(f"Every dot is one of the {n_genes} genes followed at every size (the most variable at "
              f"{args.gene_size_um:g} um), where its ceiling (the correlation of the gene between two random halves of "
              f"the molecules) is at least {patchsweep.MIN_GENE_CEILING:g}. Share of the reachable = R2 of the gene in "
              "half B / its ceiling. a and b: LBP (patch + tile, all radii) against UNI2-h (patch tokens + class token "
              f"of the tile), averaged over the sizes up to {args.small_um:g} um (a) and at the tile size (b). c: LBP of "
              f"the patch alone, mean over the sizes up to {args.small_um:g} um against from {args.large_um:g} um."),
        how=("a, b: dots above the diagonal are genes that texture predicts at least as well as UNI2-h; how much LBP "
             "adds to UNI2-h for every gene (R2 of both together - R2 of UNI2-h) is in patch_sweep_genes_lbp_vs_uni.tsv. "
             "c: dots above the diagonal are predicted relatively better with small patches (less mixing of cells)."),
        caveats=("A gene's share is noisy, above all in small patches (few molecules); trust a gene only if it does the "
                 "same on other slides (the cohort summary counts the slides). Axes from -0.2 to 1: a share outside is "
                 "drawn at the border. Linear prediction."),
        source=source, min_width=1260)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channels-image", required=True)
    ap.add_argument("--channels-json", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--prepare-json", required=True)
    ap.add_argument("--spatial", required=True, help="Visium HD binned_outputs (or outs/) folder")
    ap.add_argument("--uni2h-cells", default=None, help="UNI2-h tokens per cell (UNI2H_CELLS); omit for LBP only")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--sizes-um", default="16:224:8")
    ap.add_argument("--cell-um", type=float, default=8.0)
    ap.add_argument("--channel-set", default="rgb")
    ap.add_argument("--max-radius-um", type=float, default=None,
                    help="largest LBP radius (um) of fastLBP's progression; default a quarter of the tile, as the "
                         "main analysis")
    ap.add_argument("--max-radius", type=float, default=None,
                    help="largest LBP radius (px) of fastLBP's progression; default a quarter of the tile, as the "
                         "main analysis")
    ap.add_argument("--radii", default=None, help="explicit comma list of radii (px), instead of --max-radius")
    ap.add_argument("--radius-bands-um", default="4,10",
                    help="upper ends (um) of the small and medium radius bands: up to a nucleus' radius, up to a "
                         "cell's, beyond")
    ap.add_argument("--k", default="4,8")
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--n-hvg", type=int, default=2000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--max-patches", type=int, default=60000)
    ap.add_argument("--genes", type=int, default=500, help="genes followed one by one at every size (0: none)")
    ap.add_argument("--gene-size-um", type=float, default=112.0,
                    help="patch side at which the genes are chosen (the most variable there)")
    ap.add_argument("--small-um", type=float, default=32.0, help="largest 'small' patch for the gene comparisons")
    ap.add_argument("--large-um", type=float, default=176.0, help="smallest 'large' patch for the gene comparison")
    ap.add_argument("--cca-pcs", type=int, default=10,
                    help="canonical correlation at every size: components per block of each view (patch and tile; "
                         "twice as many expression components); 0: none")
    ap.add_argument("--cca-null-shifts", type=int, default=20,
                    help="moves of the spatial null of the canonical correlations (at least 20 for p < 0.05: p >= 1 / (1 + moves))")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ncpus", type=int, default=1)
    lineage.add_cli(ap)
    args = ap.parse_args(argv)
    args.k = [int(x) for x in str(args.k).split(",") if x.strip()]
    process = args.process or "TILEPARITY_PATCH_SWEEP"
    prefix = args.prefix
    prep = json.loads(Path(args.prepare_json).read_text())
    mpp, scale = float(prep["mpp_target"]), float(prep["scale_factor"])
    tiles = read_tiles(args.tiles, subset="keep")
    T = int(tiles["tile_px"].iloc[0])
    cell_px = args.cell_um / mpp
    out = {"table": f"{prefix}.patch_sweep.tsv", "radius": f"{prefix}.patch_sweep_radius.tsv",
           "partition": f"{prefix}.patch_sweep_partition.tsv", "genes": f"{prefix}.patch_sweep_genes.tsv.gz",
           "genes_lbp_vs_uni": f"{prefix}.patch_sweep_genes_lbp_vs_uni.tsv.gz",
           "genes_small_vs_large": f"{prefix}.patch_sweep_genes_small_vs_large.tsv",
           "cca": f"{prefix}.patch_sweep_cca.tsv", "cca_parts": f"{prefix}.patch_sweep_cca_parts.tsv",
           "summary": f"{prefix}.patch_sweep.json"}
    summary = {"prefix": prefix, "mpp": mpp, "cell_um": args.cell_um, "parameters": {k: v for k, v in vars(args).items()
                                                                                      if k not in ("lineage_parent",)},
               "descriptors": {k: {"extractor": v[0], "context": v[1], "label": v[2]}
                               for k, v in patchsweep.DESCRIPTORS.items()}}
    parents = [p for p in (args.lineage_parent or [])]

    def finish(status: str, frames: dict | None = None):
        frames = frames or {}
        summary["status"] = status
        empty = {"table": patchsweep.TABLE_COLUMNS, "radius": patchsweep.RADIUS_COLUMNS,
                 "partition": patchsweep.PARTITION_COLUMNS, "genes": patchsweep.GENE_COLUMNS,
                 "genes_lbp_vs_uni": patchsweep.GENE_VS_COLUMNS,
                 "genes_small_vs_large": list(patchsweep.small_vs_large(None).columns),
                 "cca": patchsweep.CCA_COLUMNS, "cca_parts": patchsweep.CCA_PART_COLUMNS}
        for key, cols in empty.items():
            df = frames.get(key)
            df = df if df is not None else pd.DataFrame(columns=cols)
            gz = out[key].endswith(".gz")
            df.to_csv(out[key], sep="\t", index=False, na_rep="NA", float_format="%.6g",
                      compression="gzip" if gz else None)
        Path(out["summary"]).write_text(json.dumps(lineage._jsonable(summary), indent=2))
        lineage.write(f"{prefix}.patch_sweep.lineage.json", lineage.build(
            "patch_sweep", process, prefix, parameters=summary["parameters"],
            inputs={"channels": args.channels_image, "tiles": args.tiles, "spatial": args.spatial,
                    "uni2h_cells": args.uni2h_cells}, outputs=out, parents=parents,
            packages=["fastlbp", "scikit-learn", "numpy", "scipy", "h5py"]))
        log.info("%s: %s", prefix, status)

    if abs(cell_px - round(cell_px)) > 1e-6 or T % round(cell_px):
        return finish(f"not computed: a cell of {args.cell_um:g} um is {cell_px:g} px at {mpp:g} um/px, not a whole "
                      f"divisor of the {T} px tile")
    cell_px = int(round(cell_px))
    if args.cell_um not in (2, 8, 16):
        return finish(f"not computed: Visium HD bins are 2, 8 or 16 um, not {args.cell_um:g}")
    try:
        sp = spatial.resolve(args.spatial, "spaceranger_hd", int(args.cell_um))
    except Exception as exc:  # not Visium HD
        return finish(f"not computed: no Visium HD bins of {args.cell_um:g} um ({exc})")
    report = json.loads(Path(args.channels_json).read_text())
    bands_img = report.get("bands") or channels.band_order([args.channel_set])
    chans = list(channels.CHANNEL_SETS[args.channel_set])
    if any(c not in bands_img for c in chans):
        return finish(f"not computed: the channels image has no bands {chans} (Process 1b ran without "
                      f"'{args.channel_set}')")
    if args.radii:
        radii = sorted({int(float(r)) for r in str(args.radii).split(",") if r.strip()})
    else:
        max_r = args.max_radius_um / mpp if args.max_radius_um else (args.max_radius if args.max_radius else T / 4)
        radii = lbp.default_radii(max_r)
    edges_um = tuple(float(e) for e in str(args.radius_bands_um).split(",") if e.strip())[:2]
    edges = tuple(e / mpp for e in edges_um) if len(edges_um) == 2 else patchsweep.DEFAULT_BANDS
    bands = patchsweep.radius_bands(radii, edges)
    bands = {k: v for k, v in bands.items() if len(v) < len(radii)}  # a band with every radius is lbp_all
    summary["radii_px"] = radii
    summary["radius_bands_px"] = bands
    summary["radius_bands_um"] = {k: [r * mpp for r in v] for k, v in bands.items()}
    summary["radii_um"] = [r * mpp for r in radii]
    spec = lbp.LbpSpec(radii=radii, npoints=[lbp.npoints_for(r) for r in radii], channels=chans, tile_px=T,
                       bands=bands_img)
    k_side = T // cell_px
    cells_per_tile = k_side * k_side
    U = CLS = None
    if args.uni2h_cells:
        import h5py

        with h5py.File(args.uni2h_cells, "r") as h5:
            st = str(h5.attrs.get("status", "not computed"))
            ids = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["tile_id"][:]]
            if st != "computed" or "cells" not in h5:
                summary["uni2h"] = f"not used: {st}"
            elif ids != tiles["tile_id"].astype(str).tolist():
                summary["uni2h"] = "not used: its tiles are not the kept tiles of this slide in the same order"
            elif int(h5.attrs.get("cell_px", -1)) != cell_px:
                summary["uni2h"] = f"not used: its cells are {h5.attrs.get('cell_px')} px, not {cell_px}"
            else:
                U, CLS = h5["cells"][:], np.asarray(h5["cls"][:], np.float64)
                summary["uni2h"] = {"status": "used", "model_source": str(h5.attrs.get("model_source", "")),
                                    "pooling": str(h5.attrs.get("pooling", ""))}
        if U is None:
            log.warning("%s: UNI2-h cells %s", prefix, summary["uni2h"])
    else:
        summary["uni2h"] = "not computed (--patch_sweep_uni2h false)"
    log.info("%s: LBP per %d px cell on %d tiles (%s, radii %s; bands %s)", prefix, cell_px, len(tiles), chans, radii,
             bands)
    Hc, cr, cc = patchsweep.cell_histograms(args.channels_image, tiles, spec, cell_px, ncpus=args.ncpus)
    Ht = patchsweep.tile_sums(Hc, cells_per_tile)
    pos = spatial.read_positions(sp)
    counts = spatial.read_counts(sp)
    pos = pos.set_index("barcode").reindex(counts.barcodes)
    ok = pos["in_tissue"].fillna(0).to_numpy(int) == 1
    X = counts.matrix[:, np.flatnonzero(ok)]
    origin = (int(tiles["x0_px"].min()), int(tiles["y0_px"].min()))
    Yc = patchsweep.cell_counts(pos["x_fullres"].to_numpy(float)[ok] * scale, pos["y_fullres"].to_numpy(float)[ok] * scale,
                                X, cr, cc, origin, cell_px)
    log.info("%s: %d cells, %d molecules in them", prefix, len(cr), int(Yc.sum()))
    n_ref = max(2, int(round(args.gene_size_um / args.cell_um)))
    gene_idx = patchsweep.gene_list(Yc, cr, cc, n_ref, args.genes)
    gene_ids = np.asarray(counts.gene_ids, dtype=object)[gene_idx] if len(gene_idx) else None
    gene_names = np.asarray(counts.gene_names, dtype=object)[gene_idx] if len(gene_idx) else None
    summary["genes"] = {"n": int(len(gene_idx)), "chosen_at_um": n_ref * args.cell_um,
                        "rule": "most variable genes of the patches of that size; the same genes at every size",
                        "min_ceiling_for_a_gene_fraction": patchsweep.MIN_GENE_CEILING,
                        "lbp_adds_rule": f"R2(both) - R2(UNI2-h) >= {patchsweep.LBP_ADDS:g} x the gene's ceiling"}
    log.info("%s: %d genes followed one by one (chosen at %g um)", prefix, len(gene_idx), n_ref * args.cell_um)
    acc = {"rows": [], "radius": [], "genes": [], "partition": [], "genes_vs": [], "cca": [], "cca_parts": [],
           "cca_info": []}
    for s in patchsweep.parse_sizes(args.sizes_um, args.cell_um):
        n = int(round(s / args.cell_um))
        res = patchsweep.one_size(Hc, Yc, cr, cc, n, cell_px, mpp, spec, args.n_pcs, args.n_hvg, args.folds,
                                  args.block_um, args.seed, args.k, args.max_patches, args.bootstrap, gene_idx, gene_ids,
                                  gene_names, bands, cells_per_tile, Ht, U, CLS, args.cca_pcs, args.cca_null_shifts)
        for key in acc:
            acc[key] += res[key]
        got = {r["descriptor"]: r["fraction"] for r in res["rows"]}
        log.info("%s: %g um, share of the reachable %s", prefix, s,
                 ", ".join(f"{k} {v:.3f}" for k, v in got.items()) or "not computed")
        for ci in res["cca_info"]:
            log.info("%s: %g um, canonical correlation %s; axes above chance %s", prefix, s, ci.get("status"),
                     ci.get("axes_above_chance"))
    table = pd.DataFrame(acc["rows"])
    if table.empty:
        return finish("not computed: no patch size with enough patches")
    ari_cols = [c for c in table.columns if c.startswith("ari_k")]
    for c in patchsweep.TABLE_COLUMNS:
        if c not in table:
            table[c] = np.nan
    table = table[patchsweep.TABLE_COLUMNS + ari_cols]
    radius = pd.DataFrame(acc["radius"], columns=patchsweep.RADIUS_COLUMNS)
    part = pd.DataFrame(acc["partition"], columns=patchsweep.PARTITION_COLUMNS)
    genes = pd.DataFrame(acc["genes"], columns=patchsweep.GENE_COLUMNS)
    gvs = pd.DataFrame(acc["genes_vs"], columns=patchsweep.GENE_VS_COLUMNS)
    svl = patchsweep.small_vs_large(genes, args.small_um, args.large_um)
    cca = pd.DataFrame(acc["cca"], columns=patchsweep.CCA_COLUMNS)
    cca_parts = pd.DataFrame(acc["cca_parts"], columns=patchsweep.CCA_PART_COLUMNS)
    if args.cca_pcs > 0:
        summary["cca"] = {
            "components_per_block": args.cca_pcs, "null_shifts": args.cca_null_shifts,
            "tables": {"uni2h": f"first {args.cca_pcs} components of uni_tokens and of uni_tile",
                       "lbp": f"first {args.cca_pcs} components of lbp_all and of lbp_tile",
                       "expression": f"first {2 * args.cca_pcs} components of half B"},
            "rule": (f"an analysis needs >= {patchsweep.CCA_MIN_PER_COLUMN} patches per column of its two tables "
                     "(+ 1 per column removed); the parts two ways per column of both whole descriptors"),
            "per_size": acc["cca_info"]}
    else:
        summary["cca"] = "not computed (--patch_sweep_cca false)"
    summary["sweet_spots"] = patchsweep.sweet_spots(table)
    tile_um = T * mpp
    at_tile = table[np.isclose(table["size_um"], tile_um)]
    summary["at_tile_size"] = {"size_um": tile_um, "note": (
        "patches of one tile: lbp_all and uni_tile should come close to the R2 of LBP and UNI2-h in the main "
        "analysis (relevance.tsv; the same tiles and preparation, expression summed from the 8 um bins)"),
        "r2_full": {r.descriptor: r.r2_full for r in at_tile.itertuples(index=False)}}
    best = table.dropna(subset=["fraction"])
    lbp_only = best[best["extractor"] == "fastLBP"]
    if len(lbp_only):
        summary["best_lbp_per_size"] = {f"{s:g}": g.loc[g["fraction"].idxmax(), "descriptor"]
                                        for s, g in lbp_only.groupby("size_um")}
    if len(part):
        summary["partition"] = part[["size_um", "share_lbp", "share_uni2h", "share_joint", "share_only_lbp",
                                     "share_shared", "share_only_uni2h", "genes_compared", "genes_lbp_at_least_uni2h",
                                     "genes_lbp_adds"]].round(4).to_dict(orient="records")
    source = lineage.source_text(process, {}, parents=[str(p) for p in parents],
                                 context=f"{prefix}, {len(tiles)} kept tiles, cells of {args.cell_um:g} um, seed {args.seed}")
    fig = figure(table, radius, part, args, prefix, source, len(tiles), bands, radii, mpp, tile_um, U is not None)
    if fig is not None:
        fig.save(f"{prefix}.patch_sweep.png")
        out["figure"] = f"{prefix}.patch_sweep.png"
    gfig = gene_figure(gvs, svl, args, prefix, source, len(gene_idx))
    if gfig is not None:
        gfig.save(f"{prefix}.patch_sweep_genes.png")
        out["figure_genes"] = f"{prefix}.patch_sweep_genes.png"
    cfig = cca_figure(cca, cca_parts, args, prefix, source, len(tiles), tile_um)
    if cfig is not None:
        cfig.save(f"{prefix}.patch_sweep_cca.png")
        out["figure_cca"] = f"{prefix}.patch_sweep_cca.png"
    finish("computed", {"table": table, "radius": radius, "partition": part, "genes": genes, "genes_lbp_vs_uni": gvs,
                        "genes_small_vs_large": svl, "cca": cca, "cca_parts": cca_parts})


if __name__ == "__main__":
    from tileparity_lib import setup_logging

    setup_logging()
    main()
