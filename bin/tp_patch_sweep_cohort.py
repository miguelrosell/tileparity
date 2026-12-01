#!/usr/bin/env python3
"""The patch sweep across the Visium HD slides of one scale (with --patch_sweep; independent of
--cluster, so a run of the sweep alone gets it too): every slide's sweep gathered into tables
and one figure, the mean over the slides of every descriptor, radius and part of the LBP
against UNI2-h partition, and the genes for which LBP does at least as well as UNI2-h, or adds
to it, on several slides; and the canonical correlation at every size (0.7.4), with its own
figure."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tileparity_lib import clusterplots, figures, lineage, patchsweep  # noqa: E402

log = logging.getLogger("tp_patch_sweep_cohort")
STYLE = {
    "lbp_small": ((0, 158, 115), False), "lbp_medium": ((204, 121, 167), False), "lbp_large": ((117, 77, 160), False),
    "lbp_all": ((213, 94, 0), False), "lbp_tile": ((230, 159, 0), True), "lbp_all_tile": ((140, 60, 0), False),
    "uni_tokens": ((0, 114, 178), False), "uni_tile": ((86, 180, 233), True), "uni_tokens_tile": ((0, 50, 110), False),
    "joint": ((0, 0, 0), False),
}
TICKS = (8, 16, 32, 48, 64, 96, 112, 128, 160, 192, 224)


def sample_of(name: str, suffix: str) -> str:
    return name[: -len(suffix)].rsplit("_mpp", 1)[0]


def gather(d: Path, suffix: str) -> pd.DataFrame:
    frames = []
    for f in sorted(d.glob(f"*{suffix}")):
        t = pd.read_csv(f, sep="\t")
        if len(t):
            frames.append(t.assign(sample=sample_of(f.name, suffix)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mean_table(sw: pd.DataFrame) -> pd.DataFrame:
    """Per size and descriptor: mean, standard deviation, minimum and maximum over the slides."""
    cols = [c for c in ("fraction", "fraction_genes", "r2_full", "r2_half", "r2_ceiling") if c in sw]
    agg = {}
    for c in cols:
        agg.update({f"{c}_mean": (c, "mean"), f"{c}_sd": (c, "std"), f"{c}_min": (c, "min"), f"{c}_max": (c, "max")})
    agg["slides"] = ("sample", "nunique")
    out = sw.groupby(["descriptor", "size_um"]).agg(**agg).reset_index()
    order = {d: i for i, d in enumerate(patchsweep.DESCRIPTORS)}
    return out.assign(_o=out["descriptor"].map(order)).sort_values(["_o", "size_um"]).drop(columns="_o")


def gene_replication(gvs: pd.DataFrame, n_slides: int) -> pd.DataFrame:
    """Per gene and size: on how many slides the gene is measured (ceiling >= the minimum), LBP
    is at least as good as UNI2-h, and LBP adds to UNI2-h (R2 of both - R2 of UNI2-h >= the
    share of the ceiling of the rule); the means of the shares over the slides where measured."""
    if gvs.empty:
        return pd.DataFrame()
    g = gvs.dropna(subset=["share_lbp", "share_uni2h"]).copy()
    if g.empty:
        return pd.DataFrame()
    g["lbp_at_least"] = g["r2_lbp"] >= g["r2_uni2h"]
    g["lbp_adds"] = g["share_only_lbp"] >= patchsweep.LBP_ADDS
    out = g.groupby(["gene_id", "gene_name", "size_um"]).agg(
        slides_measured=("sample", "nunique"), slides_lbp_at_least_uni2h=("lbp_at_least", "sum"),
        slides_lbp_adds=("lbp_adds", "sum"), share_lbp_mean=("share_lbp", "mean"),
        share_uni2h_mean=("share_uni2h", "mean"), share_only_lbp_mean=("share_only_lbp", "mean")).reset_index()
    out["slides_total"] = n_slides
    return out.sort_values(["slides_lbp_adds", "share_only_lbp_mean"], ascending=[False, False]).reset_index(drop=True)


def panel(series, title, y_label, x, width=620, y_range=(0.0, 1.0), v=None):
    if not series:
        return None
    ticks = [s for s in TICKS if np.nanmin(x) <= s <= np.nanmax(x)]
    chart = figures.line_chart(series, "patch side (um)", y_label, size=(width, 360), y_range=y_range, x_ticks=ticks,
                               v_lines=v)
    return figures.stack([figures.title_strip(width, title, 14), chart,
                          figures.legend([(s["colour"], s["name"]) for s in series], width=width)])


def mean_curves(mean: pd.DataFrame, names, column: str, band_for=()) -> list[dict]:
    out = []
    for name in names:
        t = mean[mean["descriptor"] == name].dropna(subset=[f"{column}_mean"]).sort_values("size_um")
        if t.empty:
            continue
        s = {"name": patchsweep.DESCRIPTORS[name][2] + (" (dashed)" if STYLE[name][1] else ""),
             "x": t["size_um"].to_numpy(float), "y": t[f"{column}_mean"].to_numpy(float), "colour": STYLE[name][0],
             "dash": STYLE[name][1]}
        if name in band_for:
            s["lo"], s["hi"] = t[f"{column}_min"].to_numpy(float), t[f"{column}_max"].to_numpy(float)
            s["name"] += " (band: slides' range)"
        out.append(s)
    return out


def _row(images):
    images = [i for i in images if i is not None]
    return clusterplots._side_by_side(images) if images else None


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


CCA_LABELS = {"uni_lbp": ("UNI2-h against LBP", (40, 40, 40)), "uni_expression": ("UNI2-h against expression", (0, 114, 178)),
              "lbp_expression": ("LBP against expression", (213, 94, 0)),
              "uni_expression_beyond_lbp": ("UNI2-h against expression, beyond LBP", (86, 180, 233)),
              "lbp_expression_beyond_uni": ("LBP against expression, beyond UNI2-h", (230, 159, 0))}


def cca_counts(cca: pd.DataFrame) -> pd.DataFrame:
    """Per slide, size and analysis: the leading axes above chance (p < 0.05 until the first that is not)."""
    from tileparity_lib import canonical

    rows = []
    for (sample, size, name), t in cca.groupby(["sample", "size_um", "analysis"]):
        if t["p_null"].notna().any():
            rows.append({"sample": sample, "size_um": size, "analysis": name,
                         "axes_above_chance": canonical.axes_above_chance(t), "axes": int(len(t))})
    return pd.DataFrame(rows, columns=["sample", "size_um", "analysis", "axes_above_chance", "axes"])


def cca_figure(cca: pd.DataFrame, parts: pd.DataFrame, counts: pd.DataFrame, n: int, samples, source: str):
    """The canonical correlation at every size, mean over the slides (bands: the slides' range)."""
    x_all = cca["size_um"].to_numpy(float)
    v = [(112.0, "tile of the main analysis")] if x_all.min() <= 112 <= x_all.max() else None

    def mean_of(name, axis, column, band=False, colour=(0, 0, 0), label="", dash=False, clip=None):
        t = cca[(cca["analysis"] == name) & (cca["axis"] == axis)]
        g = t.groupby("size_um")[column].agg(["mean", "min", "max"]).reset_index().dropna(subset=["mean"])
        if g.empty:
            return None
        lo, hi = clip if clip else (-np.inf, np.inf)
        s_ = {"name": label + (" (dashed)" if dash else ""), "x": g["size_um"].to_numpy(float),
              "y": np.clip(g["mean"].to_numpy(float), lo, hi), "colour": colour, "dash": dash}
        if band:
            s_["lo"], s_["hi"] = np.clip(g["min"].to_numpy(float), lo, hi), np.clip(g["max"].to_numpy(float), lo, hi)
            s_["name"] += " (band: slides' range)"
        return s_

    a_series = [mean_of("uni_lbp", 1, "rho_cv", True, (40, 40, 40), "axis 1", clip=(-0.25, 1.0)),
                mean_of("uni_lbp", 2, "rho_cv", False, (110, 110, 110), "axis 2", clip=(-0.25, 1.0)),
                mean_of("uni_lbp", 3, "rho_cv", False, (170, 170, 170), "axis 3", clip=(-0.25, 1.0)),
                mean_of("uni_lbp", 1, "rho_null_p95", False, (40, 40, 40), "axis 1 under the spatial null (95th percentile)",
                        dash=True, clip=(-0.25, 1.0))]
    a = panel([s_ for s_ in a_series if s_], f"a. UNI2-h against LBP: canonical correlations, mean of {n} slides",
              "canonical correlation", x_all, y_range=(-0.25, 1.0), v=v)
    b = None
    if len(counts):
        k2 = int(cca["dims_a"].max()) if "dims_a" in cca and cca["dims_a"].notna().any() else int(counts["axes"].max())
        b_series = []
        for name, (lab, colour) in CCA_LABELS.items():
            g = counts[counts["analysis"] == name].groupby("size_um")["axes_above_chance"].agg(["mean", "min", "max"])
            if g.empty:
                continue
            dash = name.endswith(("_beyond_lbp", "_beyond_uni"))
            b_series.append({"name": lab + (" (dashed)" if dash else "") + " (band: slides' range)",
                             "x": g.index.to_numpy(float), "y": g["mean"].to_numpy(float),
                             "lo": g["min"].to_numpy(float), "hi": g["max"].to_numpy(float), "colour": colour,
                             "dash": dash})
        b = panel(b_series, f"b. Axes above chance (p < 0.05), of {k2}: mean of the slides", "axes", x_all,
                  y_range=(0.0, float(max(4, k2))), v=v) if b_series else None
    c_series = []
    for name, lab, colour in (("uni_expression_beyond_lbp", "UNI2-h beyond LBP", (0, 114, 178)),
                              ("lbp_expression_beyond_uni", "LBP beyond UNI2-h", (213, 94, 0))):
        c_series += [mean_of(name, 1, "share_a_axis", True, colour, f"{lab}: axis 1"),
                     mean_of(name, 3, "share_a_cumulative", False, colour, f"{lab}: axes 1-3", dash=True)]
    c_series = [s_ for s_ in c_series if s_]
    c = None
    if c_series:
        lo, hi = nice_range(np.concatenate([np.r_[s_.get("lo", s_["y"]), s_.get("hi", s_["y"])] for s_ in c_series]))
        c_series = [dict(s_, **{k_: np.clip(s_[k_], lo, hi) for k_ in ("y", "lo", "hi") if k_ in s_})
                    for s_ in c_series]
        c = panel(c_series, "c. Expression carried by the partial axes, mean (share of the reachable)",
                  "share of the reachable", x_all, y_range=(lo, hi), v=v)
    d = None
    if parts is not None and len(parts):
        d_series = []
        for view, lab, colour in ((patchsweep.UNI_BEST, "only UNI2-h", (0, 114, 178)),
                                  (patchsweep.LBP_BEST, "only LBP", (213, 94, 0))):
            g = parts[parts["view"] == view].groupby("size_um")[["share_by_subtraction", "share_by_residuals"]].mean()
            if g.empty:
                continue
            d_series += [{"name": f"{lab}, by subtraction", "x": g.index.to_numpy(float),
                          "y": g["share_by_subtraction"].to_numpy(float), "colour": colour},
                         {"name": f"{lab}, by residuals (dashed)", "x": g.index.to_numpy(float),
                          "y": g["share_by_residuals"].to_numpy(float), "colour": colour, "dash": True}]
        if d_series:
            lo, hi = nice_range(np.concatenate([s_["y"] for s_ in d_series]))
            d_series = [dict(s_, y=np.clip(s_["y"], lo, hi)) for s_ in d_series]
            d = panel(d_series, "d. What each view predicts beyond the other, two ways, mean", "share of the reachable",
                      x_all, y_range=(lo, hi), v=v)
    body = figures.stack([r for r in (_row([a, b]), _row([c, d])) if r is not None])
    return figures.with_caption(
        body, title=f"Canonical correlation of UNI2-h, LBP and expression by patch size across {n} Visium HD slides",
        what=("Every slide's canonical correlation at every patch size (patch_sweep_cca.png of each slide: UNI2-h = "
              "patch tokens and tile class token, LBP = patch and tile, expression = half B of the molecules, the same "
              "number of components at every size; cross-validated over spatial folds; spatial null), averaged over "
              "the slides. a: UNI2-h against LBP, axes 1-3, and the null of axis 1. b: axes above chance per analysis "
              "('beyond' = partial CCA, both tables cleared of the other view). c: the expression carried by the first "
              "partial axis and by axes 1-3, beyond the other view, as a share of the reachable. d: what each view's "
              "whole descriptor predicts beyond the other, by subtraction (as patch_sweep.png d) and directly on "
              "residuals."),
        how=("Lines that hold on every slide (narrow bands) are the robust ones. a and b: how much and in how many "
             "directions UNI2-h and LBP see the same at each scale; c: whether what UNI2-h (or LBP) sees beyond the other "
             "is concentrated in a few directions, and how much of the expression it is; d: where the solid and dashed "
             "lines agree, the 'only' parts are not an artefact of subtracting R2 values."),
        caveats=(f"{n} slides: read the means as descriptive. A size enters a slide's values only where the slide had "
                 "enough patches for it (the largest sizes may rest on fewer slides). Values: patch_sweep_cca.tsv, "
                 "patch_sweep_cca_parts.tsv (every slide), patch_sweep_cohort.json (axes above chance per slide)."),
        source=source, min_width=1260)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=".")
    ap.add_argument("--prefix", required=True, help="cohort_mpp<scale>")
    ap.add_argument("--samples", default=None, help="samples.tsv: sample and its metadata columns")
    lineage.add_cli(ap)
    args = ap.parse_args(argv)
    process = args.process or "TILEPARITY_PATCH_SWEEP_COHORT"
    d = Path(args.input_dir)
    out = args.prefix
    files = {}
    sw = gather(d, ".patch_sweep.tsv")
    if not sw.empty and "descriptor" not in sw:
        sw = sw.assign(descriptor="lbp_all")  # a table of tileparity <= 0.7.1
    sw = sw[sw["fraction"].notna()] if not sw.empty else sw
    summary = {"prefix": out, "status": "computed"}
    if sw.empty:
        summary["status"] = "not computed: no slide with a computed patch sweep"
        Path(f"{out}.patch_sweep_cohort.json").write_text(json.dumps(summary, indent=2))
        log.info("%s: %s", out, summary["status"])
        return
    meta = (pd.read_csv(args.samples, sep="\t", dtype=str, keep_default_na=False) if args.samples
            else pd.DataFrame({"sample": sorted(sw["sample"].unique())}))
    samples = sorted(sw["sample"].unique())
    n = len(samples)
    summary["slides"] = samples
    files["table"] = f"{out}.patch_sweep.tsv"
    sw.merge(meta, on="sample", how="left").to_csv(files["table"], sep="\t", index=False, na_rep="NA",
                                                   float_format="%.6g")
    mean = mean_table(sw)
    files["mean"] = f"{out}.patch_sweep_mean.tsv"
    mean.to_csv(files["mean"], sep="\t", index=False, na_rep="NA", float_format="%.6g")
    spots = {}
    for name, g in mean.groupby("descriptor", sort=False):
        t = g.rename(columns={"fraction_mean": "fraction"})
        t["fraction_se"] = t["fraction_sd"] / np.sqrt(t["slides"].clip(lower=1))
        spots[name] = patchsweep.sweet_spot(t) if n > 1 else {}
    summary["sweet_spots_of_the_mean"] = spots
    rad = gather(d, ".patch_sweep_radius.tsv")
    rad_mean = pd.DataFrame()
    if not rad.empty:
        agg = {"fraction_mean": ("fraction", "mean"), "slides": ("sample", "nunique")}
        if "radius_um" in rad:
            agg["radius_um"] = ("radius_um", "first")
        rad_mean = rad.groupby(["radius_px", "size_um"]).agg(**agg).reset_index()
        files["radius"] = f"{out}.patch_sweep_radius.tsv"
        rad_mean.to_csv(files["radius"], sep="\t", index=False, na_rep="NA", float_format="%.6g")
    part = gather(d, ".patch_sweep_partition.tsv")
    part_mean = pd.DataFrame()
    if not part.empty:
        cols = ["share_lbp", "share_uni2h", "share_joint", "share_only_lbp", "share_shared", "share_only_uni2h"]
        part_mean = part.groupby("size_um")[cols].mean().reset_index()
        files["partition"] = f"{out}.patch_sweep_partition.tsv"
        part.merge(meta, on="sample", how="left").to_csv(files["partition"], sep="\t", index=False, na_rep="NA",
                                                         float_format="%.6g")
        summary["partition_mean"] = part_mean.round(4).to_dict(orient="records")
    gvs = gather(d, ".patch_sweep_genes_lbp_vs_uni.tsv.gz")
    rep = gene_replication(gvs, n)
    if len(rep):
        files["genes_lbp_vs_uni"] = f"{out}.patch_sweep_genes_lbp_vs_uni.tsv"
        rep.to_csv(files["genes_lbp_vs_uni"], sep="\t", index=False, na_rep="NA", float_format="%.6g")
        every = rep[rep["slides_measured"] == n]
        summary["genes_on_every_slide"] = {
            "rule": (f"measured on all {n} slides (ceiling >= {patchsweep.MIN_GENE_CEILING:g}); LBP adds: R2(both) - "
                     f"R2(UNI2-h) >= {patchsweep.LBP_ADDS:g} x ceiling"),
            "lbp_adds_on_every_slide": {f"{s:g}": sorted(g.loc[g["slides_lbp_adds"] == n, "gene_name"].astype(str))
                                        for s, g in every.groupby("size_um")},
            "lbp_at_least_uni2h_on_every_slide": {
                f"{s:g}": sorted(g.loc[g["slides_lbp_at_least_uni2h"] == n, "gene_name"].astype(str))
                for s, g in every.groupby("size_um")}}
    svl = gather(d, ".patch_sweep_genes_small_vs_large.tsv")
    if len(svl):
        if "descriptor" not in svl:
            svl = svl.assign(descriptor="lbp_all")
        r = svl.groupby(["descriptor", "gene_id", "gene_name"]).agg(
            slides=("sample", "nunique"), slides_better_small=("difference", lambda x: int((x > 0).sum())),
            difference_mean=("difference", "mean"), fraction_small_mean=("fraction_small", "mean"),
            fraction_large_mean=("fraction_large", "mean")).reset_index()
        files["genes_small_vs_large"] = f"{out}.patch_sweep_genes_small_vs_large.tsv"
        r.sort_values(["descriptor", "slides_better_small", "difference_mean"], ascending=[True, False, False]).to_csv(
            files["genes_small_vs_large"], sep="\t", index=False, na_rep="NA", float_format="%.6g")

    cca = gather(d, ".patch_sweep_cca.tsv")
    cca_parts = gather(d, ".patch_sweep_cca_parts.tsv")
    counts = pd.DataFrame()
    if len(cca):
        files["cca"] = f"{out}.patch_sweep_cca.tsv"
        cca.merge(meta, on="sample", how="left").to_csv(files["cca"], sep="\t", index=False, na_rep="NA",
                                                        float_format="%.6g")
        counts = cca_counts(cca)
        summary["cca"] = {"axes_above_chance": {
            f"{s:g}": {name: g.set_index("sample")["axes_above_chance"].to_dict() for name, g in t.groupby("analysis")}
            for s, t in counts.groupby("size_um")}} if len(counts) else {}
    if len(cca_parts):
        files["cca_parts"] = f"{out}.patch_sweep_cca_parts.tsv"
        cca_parts.merge(meta, on="sample", how="left").to_csv(files["cca_parts"], sep="\t", index=False, na_rep="NA",
                                                              float_format="%.6g")

    # figure
    x = mean["size_um"].to_numpy(float)
    v = [(112.0, "tile of the main analysis")] if x.min() <= 112 <= x.max() else None
    main_names = ["lbp_all", "lbp_tile", "lbp_all_tile", "uni_tokens", "uni_tile", "uni_tokens_tile", "joint"]
    a = panel(mean_curves(mean, main_names, "fraction", band_for=("lbp_all_tile", "uni_tokens_tile")),
              f"a. Mean of {n} slides: share of the reachable", "share of the reachable", x, v=v)
    b = panel(mean_curves(mean, ["lbp_small", "lbp_medium", "lbp_large", "lbp_all", "uni_tokens"], "fraction"),
              "b. LBP of the patch by radius band (mean)", "share of the reachable", x, v=v)
    rows = [_row([a, b])]
    if len(rad_mean):
        sizes = sorted(rad_mean["size_um"].unique())
        rr = sorted(rad_mean["radius_px"].unique())
        M = np.full((len(rr), len(sizes)), np.nan)
        for t in rad_mean.itertuples(index=False):
            M[rr.index(t.radius_px), sizes.index(t.size_um)] = t.fraction_mean
        um = (rad_mean.groupby("radius_px")["radius_um"].first().to_dict() if "radius_um" in rad_mean else {})
        rows.append(figures.stack([clusterplots.rect_heatmap(
            M, [f"radius {um[r]:g} um ({int(r)} px)" if r in um else f"radius {int(r)} px" for r in rr],
            [f"{s:g}" for s in sizes],
            "c. Share of the reachable with one LBP radius alone, mean of the slides (columns: patch side, um)", cell=36),
            clusterplots.colour_bar(label="share")]))
    dpan = None
    if len(part_mean):
        px_ = part_mean["size_um"].to_numpy(float)
        dpan = panel([{"name": "only LBP", "x": px_, "y": part_mean["share_only_lbp"].to_numpy(float),
                       "colour": (213, 94, 0)},
                      {"name": "shared", "x": px_, "y": part_mean["share_shared"].to_numpy(float),
                       "colour": (120, 120, 120)},
                      {"name": "only UNI2-h", "x": px_, "y": part_mean["share_only_uni2h"].to_numpy(float),
                       "colour": (0, 114, 178)},
                      {"name": "both together", "x": px_, "y": part_mean["share_joint"].to_numpy(float),
                       "colour": (0, 0, 0)}],
                     "d. LBP (patch + tile) against UNI2-h (tokens + class token), mean", "share of the reachable",
                     px_, y_range=(-0.25, 1.0), v=v)
    epan = None
    if len(rep):
        every = rep[rep["slides_measured"] == n]
        cnt = every.groupby("size_um").agg(measured=("gene_id", "nunique"),
                                           at_least=("slides_lbp_at_least_uni2h", lambda s: int((s == n).sum())),
                                           adds=("slides_lbp_adds", lambda s: int((s == n).sum()))).reset_index()
        cx = cnt["size_um"].to_numpy(float)
        top = float(max(1, cnt["measured"].max()))
        epan = panel([{"name": f"genes measured on all {n} slides", "x": cx, "y": cnt["measured"].to_numpy(float),
                       "colour": (150, 150, 150)},
                      {"name": "LBP at least as good as UNI2-h on every slide", "x": cx,
                       "y": cnt["at_least"].to_numpy(float), "colour": (230, 159, 0)},
                      {"name": f"LBP adds >= {patchsweep.LBP_ADDS:g} of the reachable on every slide", "x": cx,
                       "y": cnt["adds"].to_numpy(float), "colour": (213, 94, 0)}],
                     "e. Genes for which LBP holds its own on every slide", "number of genes", cx,
                     y_range=(0.0, top), v=v)
    rows.append(_row([dpan, epan]))
    body = figures.stack([r for r in rows if r is not None])
    parents = [str(p) for p in sorted(d.glob("*.patch_sweep.lineage.json"))]
    source = lineage.source_text(process, {}, parents=parents, context=f"{out}, {n} Visium HD slides: {', '.join(samples)}")
    fig = figures.with_caption(
        body, title=f"fastLBP against UNI2-h by patch size, radius and context across {n} Visium HD slides",
        what=("For every patch size, the mean over the slides of each slide's share of the reachable (R2 of half of every "
              "patch's molecules predicted from a descriptor, divided by the share of that half that is not sampling "
              "noise). a: the main descriptors - LBP of the patch (all radii), of its tile(s) and both; UNI2-h patch "
              "tokens, tile class token and both; LBP and UNI2-h together (bands: range over the slides). b: LBP of the "
              "patch by radius band. c: every radius alone. d: what only LBP, both and only UNI2-h predict. e: genes "
              "measured on every slide (ceiling >= 0.1) for which LBP does at least as well as UNI2-h, or adds to it, on "
              "every slide."),
        how=("Where an LBP line meets a UNI2-h line, texture is as informative as UNI2-h at that scale; a positive "
             "'only LBP' part or genes in e mean texture predicts something UNI2-h does not. Lines that hold on every "
             "slide (narrow bands) are the robust ones."),
        caveats=(f"{n} slides: read the means as descriptive. See each slide's patch_sweep.png for its own curves and "
                 "patch_sweep_genes.png for its genes. Values: patch_sweep_mean.tsv, patch_sweep_partition.tsv, "
                 "patch_sweep_radius.tsv, patch_sweep_genes_lbp_vs_uni.tsv."),
        source=source, min_width=1260)
    fig.save(f"{out}.patch_sweep.png")
    files["figure"] = f"{out}.patch_sweep.png"
    if len(cca):
        cparents = [str(p) for p in sorted(d.glob("*.patch_sweep.lineage.json"))]
        csource = lineage.source_text(process, {}, parents=cparents,
                                      context=f"{out}, {cca['sample'].nunique()} Visium HD slides")
        cfig = cca_figure(cca, cca_parts, counts, int(cca["sample"].nunique()), samples, csource)
        if cfig is not None:
            cfig.save(f"{out}.patch_sweep_cca.png")
            files["figure_cca"] = f"{out}.patch_sweep_cca.png"
    Path(f"{out}.patch_sweep_cohort.json").write_text(json.dumps(lineage._jsonable(summary), indent=2))
    lineage.write(f"{out}.patch_sweep_cohort.lineage.json", lineage.build(
        "patch_sweep_cohort", process, out, parameters={"slides": samples}, inputs={"input_dir": str(d)}, outputs=files,
        parents=parents, packages=["numpy", "pandas", "pillow"]))
    log.info("%s: patch sweep of %d slides", out, n)


if __name__ == "__main__":
    from tileparity_lib import setup_logging

    setup_logging()
    main()
