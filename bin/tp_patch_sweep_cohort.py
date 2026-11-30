#!/usr/bin/env python3
"""The patch sweep across the Visium HD slides of one scale (with --patch_sweep; independent of
--cluster, so a run of the sweep alone gets it too): every slide's sweep gathered into tables
and one figure, the mean over the slides of every descriptor, radius and part of the LBP
against UNI2-h partition, and the genes for which LBP does at least as well as UNI2-h, or adds
to it, on several slides."""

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
TICKS = (16, 32, 48, 64, 96, 112, 128, 160, 192, 224)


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
        rad_mean = rad.groupby(["radius_px", "size_um"]).agg(fraction_mean=("fraction", "mean"),
                                                              slides=("sample", "nunique")).reset_index()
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
        rows.append(figures.stack([clusterplots.rect_heatmap(
            M, [f"radius {int(r)} px" for r in rr], [f"{s:g}" for s in sizes],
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
    Path(f"{out}.patch_sweep_cohort.json").write_text(json.dumps(lineage._jsonable(summary), indent=2))
    lineage.write(f"{out}.patch_sweep_cohort.lineage.json", lineage.build(
        "patch_sweep_cohort", process, out, parameters={"slides": samples}, inputs={"input_dir": str(d)}, outputs=files,
        parents=parents, packages=["numpy", "pandas", "pillow"]))
    log.info("%s: patch sweep of %d slides", out, n)


if __name__ == "__main__":
    from tileparity_lib import setup_logging

    setup_logging()
    main()
