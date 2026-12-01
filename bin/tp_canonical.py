#!/usr/bin/env python3
"""Optional (--cca): canonical correlation analysis of UNI2-h, LBP and the expression of one
slide (set keep, the principal components of the clustering), to take the R^2 of --relevance
apart axis by axis and to check its 'only' and 'shared' parts by a second route. Runs on its
own (it does not need --cluster). See tileparity_lib/canonical.py for the method."""

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from tileparity_lib import canonical, cluster, clusterplots, export, figures, lineage, relevance  # noqa: E402

log = logging.getLogger("tp_canonical")
ROUTES = ("by_subtraction", "by_residuals", "cv_least_squares")  # the 'only' parts: R2 difference, residuals, least squares
BLUE, ORANGE, NAVY, BROWN, GREY, RED = (0, 114, 178), (213, 94, 0), (0, 50, 110), (140, 60, 0), (150, 150, 150), (200, 30, 30)
SHORT = {"UNI2H_RGB": "UNI2-h", "LBP_RGB": "LBP"}


def short(v: str) -> str:
    return SHORT.get(v, v)


def diverging_bar(width: int = 300, label: str = "value (standardised)") -> Image.Image:
    """Colour bar of the maps: blue (low) - white (middle) - red (high)."""
    h = 54
    img = Image.new("RGB", (width, h), figures.BG)
    draw = ImageDraw.Draw(img)
    x0, x1 = 20, width - 20
    for x in range(x0, x1):
        t = (x - x0) / (x1 - x0) * 2 - 1
        draw.line([(x, 6), (x, 22)], fill=clusterplots.diverging_colour(t, 1.0))
    f = figures.font(12)
    for t, txt in ((0, "low"), (0.5, "average"), (1, "high")):
        x = x0 + t * (x1 - x0)
        draw.text((x - figures.text_width(draw, txt, f) / 2, 26), txt, fill=figures.INK, font=f)
    draw.text((x0, 40), label, fill=figures.MUTED, font=f)
    return img


def value_map(sample: dict, tiles: pd.DataFrame, values: np.ndarray, top: float, width: int) -> Image.Image:
    colours = [clusterplots.diverging_colour(v, top) if np.isfinite(v) else (240, 240, 240) for v in values]
    return clusterplots.cluster_map(sample, tiles, colours, width)


def robust_top(*arrays) -> float:
    v = np.abs(np.concatenate([np.asarray(a, float).ravel() for a in arrays]))
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 98)) if v.size and np.percentile(v, 98) > 0 else 1.0


def he_cell(sample: dict, tiles: pd.DataFrame, width: int):
    thumb = sample.get("thumbnail")
    if thumb is None:
        return None
    base, _, _, ox, oy = clusterplots._thumbnail_frame(sample, tiles)
    crop = Image.fromarray(np.asarray(thumb)[oy:oy + base.height, ox:ox + base.width, :3])
    h = max(1, int(round(crop.height * width / max(crop.width, 1))))
    return crop.resize((width, h), Image.LANCZOS)


def nice_range(values, allow_negative: bool = True) -> tuple[float, float]:
    """(lo, hi) with hi the smallest of 0.05, 0.1, 0.25, 0.5, 1 above the values and lo 0, or
    -hi / 4 when a value is negative, so that the axis labels are round (steps of hi / 4)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    top = float(v.max()) if v.size else 1.0
    hi = next((h for h in (0.05, 0.1, 0.25, 0.5, 1.0) if top <= h), float(np.ceil(top)))
    lo = -hi / 4 if (allow_negative and v.size and v.min() < 0) else 0.0
    return lo, hi


def line_panel(series, title, y_label, x_label, width=620, y_range=(0.0, 1.0), x_ticks=None, v=None):
    series = [s for s in series if len(s["x"])]
    if not series:
        return None
    chart = figures.line_chart(series, x_label, y_label, size=(width, 340), y_range=y_range, x_ticks=x_ticks, v_lines=v)
    items = [(s["colour"], s["name"] + (" (dashed)" if s.get("dash") else "")) for s in series]
    return figures.stack([figures.title_strip(width, title, 14), chart, figures.legend(items, width=width)])


def row(images):
    images = [i for i in images if i is not None]
    return clusterplots._side_by_side(images) if images else None


def cca_figure(res: dict, args, prefix: str, source: str):
    axes, parts, info = res["axes"], res["parts"], res["info"]
    va, vb = short(info["view_a"]), short(info["view_b"])

    def col(name, c, n=None):
        t = axes[axes["analysis"] == name].sort_values("axis")
        t = t.head(n) if n else t
        return t["axis"].to_numpy(float), t[c].to_numpy(float)

    ab = axes[axes["analysis"] == "uni_lbp"]
    n_ab = len(ab)
    ticks_all = [k for k in (1, 5, 10, 20, 30, 40, 50) if k <= n_ab]
    x, rin = col("uni_lbp", "rho_in_sample")
    _, rcv = col("uni_lbp", "rho_cv")
    _, rnull = col("uni_lbp", "rho_null_p95")
    above = info["axes_above_chance"]["uni_lbp"]
    a = line_panel([{"name": "in sample (biased upwards)", "x": x, "y": rin, "colour": GREY, "dash": True},
                    {"name": "cross-validated", "x": x, "y": rcv, "colour": (0, 0, 0)},
                    {"name": "chance: 95th percentile of the spatial null", "x": x, "y": rnull, "colour": RED,
                     "dash": True}],
                   f"a. {va} and {vb}, axis by axis: how alike ({above} axes above chance)", "canonical correlation",
                   f"axis (pairs of {va} and {vb} combinations, most alike first)", y_range=(-0.25, 1.0),
                   x_ticks=ticks_all)
    _, ra = col("uni_lbp", "r2_a_cumulative")
    _, rb = col("uni_lbp", "r2_b_cumulative")
    _, ra1 = col("uni_lbp", "r2_a_axis")
    _, rb1 = col("uni_lbp", "r2_b_axis")
    b = line_panel([{"name": f"{va}: first k axes together", "x": x, "y": ra, "colour": BLUE},
                    {"name": f"{vb}: first k axes together", "x": x, "y": rb, "colour": ORANGE},
                    {"name": f"{va}: axis k alone", "x": x, "y": ra1, "colour": (120, 170, 220), "dash": True},
                    {"name": f"{vb}: axis k alone", "x": x, "y": rb1, "colour": (240, 170, 120), "dash": True}],
                   "b. The expression each axis carries (cross-validated R2)", "R2 of the expression", "axis k",
                   y_range=nice_range(np.r_[ra, rb, ra1, rb1]), x_ticks=ticks_all)
    n_show = 20
    series_c, nulls = [], []
    for name, label, colour in (("uni_expression", f"{va} against expression", BLUE),
                                ("lbp_expression", f"{vb} against expression", ORANGE),
                                ("uni_expression_beyond_lbp", f"{va} beyond {vb} (partial)", NAVY),
                                ("lbp_expression_beyond_uni", f"{vb} beyond {va} (partial)", BROWN)):
        xx, yy = col(name, "rho_cv", n_show)
        n_ok = info["axes_above_chance"].get(name, 0)
        series_c.append({"name": f"{label}: {n_ok} axes above chance", "x": xx, "y": yy, "colour": colour})
        nulls.append(col(name, "rho_null_p95", n_show)[1])
    if nulls and all(len(nv) for nv in nulls):
        m = min(len(nv) for nv in nulls)
        series_c.append({"name": "chance (largest null 95th percentile of the four)", "x": np.arange(1, m + 1, dtype=float),
                         "y": np.nanmax(np.vstack([nv[:m] for nv in nulls]), axis=0), "colour": RED, "dash": True})
    c = line_panel(series_c, "c. Image against expression, and beyond the other view (cross-validated)",
                   "canonical correlation", "axis", y_range=(-0.25, 1.0), x_ticks=[k for k in (1, 5, 10, 15, 20)])
    _, pa = col("uni_expression_beyond_lbp", "r2_a_cumulative", n_show)
    _, pb = col("lbp_expression_beyond_uni", "r2_a_cumulative", n_show)
    xx = np.arange(1, len(pa) + 1, dtype=float)
    d = line_panel([{"name": f"{va} beyond {vb}", "x": xx, "y": pa, "colour": NAVY},
                    {"name": f"{vb} beyond {va}", "x": np.arange(1, len(pb) + 1, dtype=float), "y": pb, "colour": BROWN}],
                   "d. How much expression the partial axes add (first k together)",
                   "share of the expression's variation", "axis k",
                   y_range=nice_range(np.r_[pa, pb]), x_ticks=[k for k in (1, 5, 10, 15, 20)])
    p = parts.set_index(["part", "view"])
    rows_e = []
    route = {"by_subtraction": "R2 difference", "by_residuals": "residuals", "cv_least_squares": "least squares"}
    hows = [h for h in route if h in parts]
    for view, given, colour in ((info["view_a"], info["view_b"], BLUE), (info["view_b"], info["view_a"], ORANGE)):
        r_ = p.loc[("only", view)]
        for how in hows:
            v = float(r_[how])
            rows_e.append({"label": f"only {short(view)} ({route[how]})", "segments": [(v, colour)], "text": f"{v:.3f}"})
    sh = parts[parts["part"] == "shared"].iloc[0]
    for how in hows:
        v = float(sh[how])
        rows_e.append({"label": f"shared ({route[how]})", "segments": [(v, GREY)], "text": f"{v:.3f}"})
    e_chart = figures.hbar_chart(rows_e, "share of the expression's variation (cross-validated)",
                                 x_range=nice_range([r_["segments"][0][0] for r_ in rows_e]), width=620)
    e = figures.stack([figures.title_strip(620, "e. The parts of the R2 partition: R2 difference, residuals, least squares", 14), e_chart])
    arr = res["arrays"]
    f = None
    if arr["U_ab"].shape[1] and arr["E"].shape[1]:
        pc1 = arr["E"][:, 0]
        top = robust_top(pc1)
        colours = [clusterplots.diverging_colour(v, top) for v in pc1]
        u, vv = arr["U_ab"][:, 0], arr["V_ab"][:, 0]
        q = float(np.percentile(np.abs(np.r_[u, vv]), 99.5))
        lim = 2.5 * max(1.0, float(np.ceil(q / 2.5)))  # ticks at round values (-lim ... lim in 5 steps)
        chart = figures.scatter_chart(u, vv, colours, f"{va} variate of axis 1", f"{vb} variate of axis 1",
                                      size=(620, 470), x_range=(-lim, lim), y_range=(-lim, lim), radius=2)
        f = figures.stack([figures.title_strip(620, f"f. Tiles on axis 1 of {va} and {vb} (rho in sample "
                                                    f"{float(ab['rho_in_sample'].iloc[0]):.2f}), coloured by expression PC1",
                                               14), chart, diverging_bar(620, "expression PC1 of the tile")])
    body = figures.stack([r for r in (row([a, b]), row([c, d]), row([e, f])) if r is not None])
    r2a, r2b = info["r2"][info["view_a"]], info["r2"][info["view_b"]]
    caption = {
        "what": (f"Canonical correlation analysis (CCA, Hotelling 1936) of the {info['n_tiles']} keep tiles: the "
                 f"principal components of {va} ({info['components'][info['view_a']]}), {vb} "
                 f"({info['components'][info['view_b']]}) and the expression ({info['components']['EXPRESSION']}), "
                 "as in the clustering. CCA finds a weighted sum of one table's columns and one of the other's that are "
                 "as correlated as possible over the tiles (axis 1), then the next pair, uncorrelated with the first, "
                 "and so on. a: how alike the two image views are along each axis. b: how much of the expression "
                 f"({va} alone: R2 {r2a:.2f}, {vb} alone: {r2b:.2f}, ridge as --relevance) each axis carries, in the "
                 "order of a. c: CCA of each view with the expression, and partial CCA: a view against the "
                 "expression after both are cleared of the other view. d: how much expression the partial axes "
                 "add. e: the 'only' and 'shared' parts of the R2 partition computed by subtraction (as --relevance) "
                 "and directly from residuals, both with ridge, and with least squares throughout (both routes give "
                 "that one number). f: every tile on axis 1 of a, coloured by its expression PC1. Weights "
                 f"fitted on {info['n_folds']} spatial folds of {info['block']:g} {info['block_unit']} and applied "
                 "to the held-out tiles (cross-validated); chance from the spatial null (the view's map moved over "
                 f"the tile grid, {int(axes['null_n'].max())} realizations)."),
        "how": ("a: a cross-validated correlation near 1 means the two views describe the same variation along that "
                "axis; the axes above the red line are what they share beyond chance. b: where the blue and orange "
                "curves rise together, the expression is carried by variation both views share; where only the blue "
                f"curve keeps rising (axes on which the views differ), {va} predicts expression that {vb} does not - "
                "the 'only' part, found here without subtracting R2 values. c and d: a partial axis above chance "
                "with an expression share near 0 is a real but small association. e: with least squares the two routes "
                "are the same number, in and out of sample (the increase in R2 when a set of predictors is added is "
                "its squared semipartial correlation, Frisch-Waugh-Lovell), so they can only differ through the "
                "penalty: an R2 difference close to the least-squares value is sound; a 'residuals' value apart from "
                "both comes from that route mixing least squares and ridge (its baseline, the other view by least "
                "squares, is weaker out of sample), not from subtracting R2 values."),
        "caveats": ("Linear. CCA weighs every component equally, whatever its variance, so a high canonical "
                    "correlation can concern little of the expression (b and d say how much). In-sample canonical "
                    "correlations are biased upwards (grey line in a); only the cross-validated ones are compared with "
                    "chance. The axes depend on the 50 components kept per view. Signs of the axes are arbitrary "
                    "(oriented so that the most correlated gene is positive)."),
        "source": source,
    }
    return figures.with_caption(body, title=f"Canonical correlation: {va}, {vb} and expression, axis by axis - {prefix}",
                                min_width=1300, **caption)


def maps_figure(sample: dict, tiles: pd.DataFrame, res: dict, genes: pd.DataFrame, prefix: str, source: str,
                width: int = 300):
    arr, info, axes = res["arrays"], res["info"], res["axes"]
    va, vb = short(info["view_a"]), short(info["view_b"])
    cells, texts = [], []
    he = he_cell(sample, tiles, width)
    rho_cv = axes[axes["analysis"] == "uni_lbp"].set_index("axis")["rho_cv"]
    rho_p = axes[axes["analysis"] == "uni_expression_beyond_lbp"].set_index("axis")
    for k in range(min(3, arr["U_ab"].shape[1])):
        u, v = arr["U_ab"][:, k], arr["V_ab"][:, k]
        top = robust_top(u, v)
        g = genes[(genes["analysis"] == "uni_lbp") & (genes["axis"] == k + 1) & (genes["sign"] == "+")]
        hint = (": high with " + ", ".join(g["gene_name"].astype(str).head(4))) if len(g) else ""
        cells += [value_map(sample, tiles, u, top, width), value_map(sample, tiles, v, top, width)]
        texts += [f"Shared axis {k + 1}, {va} side (rho cv {rho_cv.get(k + 1, np.nan):.2f}){hint}",
                  f"Shared axis {k + 1}, {vb} side"]
    for k in range(min(2, arr["U_p"].shape[1])):
        u, v = arr["U_p"][:, k], arr["V_p"][:, k]
        top = robust_top(u, v)
        g = genes[(genes["analysis"] == "uni_expression_beyond_lbp") & (genes["axis"] == k + 1)]
        pos = ", ".join(g[g["sign"] == "+"]["gene_name"].astype(str).head(5))
        neg = ", ".join(g[g["sign"] == "-"]["gene_name"].astype(str).head(3))
        p = rho_p["p_null"].get(k + 1, np.nan)
        r = rho_p["rho_cv"].get(k + 1, np.nan)
        cells += [value_map(sample, tiles, u, top, width), value_map(sample, tiles, v, top, width)]
        texts += [f"{va} beyond {vb}, axis {k + 1}: image side (rho cv {r:.2f}, p {p:.2g})",
                  f"... expression side: high {pos or '-'}; low {neg or '-'}"]
    grid = figures.grid(cells, texts, ncols=4, cell_width=width)
    parts = [grid, diverging_bar(320)]
    if he is not None:
        parts = [figures.grid([he], ["H&E (thumbnail)"], ncols=1, cell_width=width)] + parts
    body = figures.stack(parts)
    return figures.with_caption(
        body, title=f"Where the canonical axes lie on the tissue - {prefix}",
        what=(f"Every keep tile coloured by its value on a canonical axis (in-sample, all tiles), on the faded H&E. "
              f"Shared axes 1-3: the pairs of combinations of {va}'s and {vb}'s components that are most correlated "
              f"(panel a of cca.png), the {va} side next to the {vb} side, with the genes that follow the {va} side "
              f"most closely. '{va} beyond {vb}': the first axes of the partial CCA - {va} against the expression after "
              f"both are cleared of what {vb} predicts - the image side next to the expression side, with the genes "
              "most correlated with the expression side (high and low)."),
        how=("Two maps of one shared axis that look the same mean both views see that pattern. The partial axes show "
             f"where in the tissue {va} sees expression that texture does not, and which genes it is; their image and "
             "expression sides look alike when the axis is strong. Colours: blue low, red high, the same scale for the "
             "two maps of an axis (98th percentile of the absolute values)."),
        caveats=("In-sample axes (the cross-validated strength is in cca.tsv and cca.png). Signs are arbitrary "
                 "(oriented so that the most correlated gene is positive). Genes: Pearson correlation with the "
                 "variate over the tiles (cca_genes.tsv), a description, not a test. Per-tile values: cca_tiles.tsv.gz."),
        source=source, min_width=1000)


def pc_maps_figure(sample: dict, tiles: pd.DataFrame, res: dict, prefix: str, source: str, width: int = 300,
                   n: int = 4):
    arr, info = res["arrays"], res["info"]
    va, vb = info["view_a"], info["view_b"]
    E, pa, pb = arr["E"], arr["pa"], arr["pb"]
    cells, texts = [], []
    he = he_cell(sample, tiles, width)
    for j in range(min(n, E.shape[1])):
        top = robust_top(E[:, j])
        cells += [value_map(sample, tiles, E[:, j], top, width), value_map(sample, tiles, pa[:, j], top, width),
                  value_map(sample, tiles, pb[:, j], top, width)]
        texts += [f"Expression PC{j + 1} (measured)", f"PC{j + 1} predicted from {short(va)} (R2 {info['pc_r2'][va][j]:.2f})",
                  f"PC{j + 1} predicted from {short(vb)} (R2 {info['pc_r2'][vb][j]:.2f})"]
    grid = figures.grid(cells, texts, ncols=3, cell_width=width)
    parts = [grid, diverging_bar(320, "component score")]
    if he is not None:
        parts = [figures.grid([he], ["H&E (thumbnail)"], ncols=1, cell_width=width)] + parts
    return figures.with_caption(
        figures.stack(parts), title=f"Expression components and their prediction from the image - {prefix}",
        what=(f"The first {min(n, E.shape[1])} principal components of the expression (the targets of --relevance), "
              f"per keep tile, measured and predicted from {short(va)} and from {short(vb)} (ridge regression on the "
              "view's 50 components, cross-validated with spatial blocks: every tile is predicted by a model that did "
              "not see its block). R2 per component in the labels."),
        how=("Read a row: the left map is the pattern of that expression component, the other two what each image view "
             "makes of it. Where a prediction loses the pattern, that view misses that part of the expression. The "
             "first components are the large tissue compartments; later ones finer patterns, which texture tends to "
             "predict less well."),
        caveats=("Predictions are shrunk towards the mean (ridge), so their colours are paler than the measured map; "
                 "compare patterns, not intensity. Same colour scale in a row."),
        source=source, min_width=1000)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=".")
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--view-a", default="UNI2H_RGB")
    ap.add_argument("--view-b", default="LBP_RGB")
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--n-hvg", type=int, default=2000)
    ap.add_argument("--min-counts-ratio", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--null-shifts", type=int, default=20)
    ap.add_argument("--genes-top", type=int, default=25, help="genes listed per axis and sign")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expression-thin-to", type=float, default=0, help="as the clustering (0: off)")
    lineage.add_cli(ap)
    args = ap.parse_args(argv)
    process = args.process or "TILEPARITY_CANONICAL"
    prefixes = export.discover(args.input_dir)
    if args.prefix is None:
        if len(prefixes) != 1:
            raise SystemExit(f"--prefix is needed: {len(prefixes)} samples in {args.input_dir}")
        args.prefix = prefixes[0]
    prefix = args.prefix
    sample = export.load_sample(args.input_dir, prefix)
    parents = [str(p) for p in sample["lineage_parents"]]
    out = {"axes": f"{prefix}.cca.tsv", "parts": f"{prefix}.cca_parts.tsv", "genes": f"{prefix}.cca_genes.tsv",
           "tiles": f"{prefix}.cca_tiles.tsv.gz", "summary": f"{prefix}.cca.json"}
    summary = {"prefix": prefix, "parameters": {k: v for k, v in vars(args).items() if k not in ("lineage_parent",)},
               "analyses": canonical.ANALYSES}

    def finish(status, res=None):
        summary["status"] = status
        frames = {"axes": (canonical.AXIS_COLUMNS, None), "parts": (canonical.PART_COLUMNS, None),
                  "genes": (canonical.GENE_COLUMNS, None), "tiles": (["tile_id"], None)}
        for key, (cols, _) in frames.items():
            df = res[key] if res is not None and key in res else pd.DataFrame(columns=cols)
            if out[key].endswith(".gz"):
                with gzip.open(out[key], "wt") as fh:
                    df.to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.6g")
            else:
                df.to_csv(out[key], sep="\t", index=False, na_rep="NA", float_format="%.6g")
        Path(out["summary"]).write_text(json.dumps(lineage._jsonable(summary), indent=2))
        lineage.write(f"{prefix}.cca.lineage.json", lineage.build(
            "cca", process, prefix, parameters=summary["parameters"], inputs={"input_dir": args.input_dir},
            outputs=out, parents=parents, packages=["numpy", "scikit-learn", "pandas"]))
        log.info("%s: %s", prefix, status)

    if sample["counts"].shape[0] == 0:
        return finish("not computed: no expression for this slide")
    if args.expression_thin_to > 0:
        summary["thinning"] = cluster.thin_counts(sample, args.expression_thin_to, args.seed)
    masks, _ = cluster.tile_sets(sample, args.min_counts_ratio)
    sel = masks["keep"]
    tiles = sample["tiles"][sel]
    if sel.sum() < 30:
        return finish(f"not computed: {int(sel.sum())} keep tiles")
    views = ["EXPRESSION", args.view_a, args.view_b]
    mats = cluster.view_matrices(sample, sel, views, args.n_hvg)
    missing = [v for v in views if v not in mats]
    if missing:
        return finish(f"not computed: no {', '.join(missing)} for this slide")
    scores = {v: cluster.pca(X, args.n_pcs, args.seed)[0] for v, (X, _d) in mats.items()}
    from scipy import sparse

    Yset = sparse.csc_matrix(sample["counts"])[:, np.flatnonzero(sel)]
    Z, idx = relevance.expression_genes(Yset, args.n_hvg)
    genes = (Z, np.asarray(sample["gene_ids"])[idx], np.asarray(sample["gene_names"])[idx])
    mpp = (sample["provenance"].get("prepare") or {}).get("mpp_target")
    res = canonical.run(scores, tiles, mpp, args.view_a, args.view_b, genes=genes, n_folds=args.folds,
                        block_um=args.block_um, seed=args.seed, null_shifts=args.null_shifts,
                        n_top_genes=args.genes_top, log=log)
    summary["info"] = res["info"]
    if res["info"].get("status") != "computed":
        return finish(res["info"].get("status", "not computed"))
    parts = res["parts"].set_index(["part", "view"])
    summary["headline"] = {
        "shared_axes_above_chance": res["info"]["axes_above_chance"]["uni_lbp"],
        "r2_alone": res["info"]["r2"],
        "only_a": {k: float(parts.loc[("only", args.view_a), k]) for k in ROUTES},
        "only_b": {k: float(parts.loc[("only", args.view_b), k]) for k in ROUTES},
        "partial_axes_above_chance": {k: v for k, v in res["info"]["axes_above_chance"].items() if "beyond" in k},
    }
    source = lineage.source_text(process, {}, parents=parents,
                                 context=f"{prefix}, set 'keep' ({int(sel.sum())} tiles), seed {args.seed}"
                                         + (f", counts thinned to {args.expression_thin_to:g}" if args.expression_thin_to else ""))
    figs = {"cca": cca_figure(res, args, prefix, source),
            "cca_maps": maps_figure(sample, tiles, res, res["genes"], prefix, source),
            "cca_pc_maps": pc_maps_figure(sample, tiles, res, prefix, source)}
    for name, img in figs.items():
        if img is not None:
            img.save(f"{prefix}.{name}.png")
            out[f"figure_{name}"] = f"{prefix}.{name}.png"
    finish("computed", res)


if __name__ == "__main__":
    from tileparity_lib import setup_logging

    setup_logging()
    main()
