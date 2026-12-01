#!/usr/bin/env python3
"""The canonical correlation analysis (--cca) of every slide of one scale gathered: tables of all
slides, one figure (UNI2-h against LBP axis by axis, the expression carried by the axes, the
partial axes, and the 'only' parts computed two ways on every slide) and the genes that recur
among the top genes of the 'UNI2-h beyond LBP' axes on several slides. Independent of --cluster."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tileparity_lib import clusterplots, figures, lineage  # noqa: E402

log = logging.getLogger("tp_canonical_cohort")
BLUE, ORANGE, NAVY, BROWN, RED = (0, 114, 178), (213, 94, 0), (0, 50, 110), (140, 60, 0), (200, 30, 30)


def sample_of(name: str, suffix: str) -> str:
    return name[: -len(suffix)].rsplit("_mpp", 1)[0]


def gather(d: Path, suffix: str) -> pd.DataFrame:
    frames = []
    for f in sorted(d.glob(f"*{suffix}")):
        t = pd.read_csv(f, sep="\t")
        if len(t):
            frames.append(t.assign(sample=sample_of(f.name, suffix)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def band(axes: pd.DataFrame, analysis: str, column: str, name: str, colour, n: int | None = None, dash: bool = False):
    t = axes[axes["analysis"] == analysis]
    if n:
        t = t[t["axis"] <= n]
    g = t.groupby("axis")[column]
    m = g.mean().dropna()
    if m.empty:
        return None
    s = {"name": name, "x": m.index.to_numpy(float), "y": m.to_numpy(float), "colour": colour, "dash": dash}
    if g.size().max() > 1 and not dash:
        s["lo"], s["hi"] = g.min().loc[m.index].to_numpy(float), g.max().loc[m.index].to_numpy(float)
    return s


def panel(series, title, y_label, x_label, y_range, x_ticks, width=620):
    series = [s for s in series if s is not None]
    if not series:
        return None
    chart = figures.line_chart(series, x_label, y_label, size=(width, 340), y_range=y_range, x_ticks=x_ticks)
    items = [(s["colour"], s["name"] + (" (dashed)" if s.get("dash") else "")) for s in series]
    return figures.stack([figures.title_strip(width, title, 14), chart, figures.legend(items, width=width)])


def recurring_genes(genes: pd.DataFrame, n_slides: int, top: int = 25) -> pd.DataFrame:
    """Genes among the ``top`` positively correlated genes of any of the first partial axes
    ('UNI2-h beyond LBP') on several slides."""
    g = genes[(genes["analysis"] == "uni_expression_beyond_lbp") & (genes["sign"] == "+") & (genes["rank"] <= top)]
    if g.empty:
        return pd.DataFrame()
    out = g.groupby(["gene_id", "gene_name"]).agg(
        slides=("sample", "nunique"), axes=("axis", lambda a: ",".join(map(str, sorted(set(a))))),
        correlation_mean=("correlation", "mean"), slides_list=("sample", lambda s: ",".join(sorted(set(s))))
    ).reset_index()
    out["slides_total"] = n_slides
    return out.sort_values(["slides", "correlation_mean"], ascending=[False, False]).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=".")
    ap.add_argument("--prefix", required=True, help="cohort_mpp<scale>")
    ap.add_argument("--samples", default=None, help="samples.tsv: sample and its metadata columns")
    lineage.add_cli(ap)
    args = ap.parse_args(argv)
    process = args.process or "TILEPARITY_CANONICAL_COHORT"
    d = Path(args.input_dir)
    out = args.prefix
    axes = gather(d, ".cca.tsv")
    summary = {"prefix": out, "status": "computed"}
    if axes.empty:
        summary["status"] = "not computed: no slide with a computed canonical correlation analysis"
        Path(f"{out}.cca_cohort.json").write_text(json.dumps(summary, indent=2))
        log.info("%s: %s", out, summary["status"])
        return
    meta = (pd.read_csv(args.samples, sep="\t", dtype=str, keep_default_na=False) if args.samples
            else pd.DataFrame({"sample": sorted(axes["sample"].unique())}))
    samples = sorted(axes["sample"].unique())
    n = len(samples)
    summary["slides"] = samples
    files = {"axes": f"{out}.cca.tsv", "parts": f"{out}.cca_parts.tsv"}
    axes.merge(meta, on="sample", how="left").to_csv(files["axes"], sep="\t", index=False, na_rep="NA",
                                                     float_format="%.6g")
    parts = gather(d, ".cca_parts.tsv")
    if len(parts):
        parts.merge(meta, on="sample", how="left").to_csv(files["parts"], sep="\t", index=False, na_rep="NA",
                                                          float_format="%.6g")
    genes = gather(d, ".cca_genes.tsv")
    rec = recurring_genes(genes, n) if len(genes) else pd.DataFrame()
    if len(rec):
        files["genes"] = f"{out}.cca_genes.tsv"
        rec.to_csv(files["genes"], sep="\t", index=False, na_rep="NA", float_format="%.6g")
        summary["genes_beyond_on_several_slides"] = rec[rec["slides"] >= min(2, n)]["gene_name"].astype(str).head(40).tolist()
    per = {}
    for f in sorted(d.glob("*.cca.json")):
        j = json.loads(f.read_text())
        if j.get("status") == "computed":
            per[sample_of(f.name, ".cca.json")] = j.get("headline", {})
    summary["per_slide"] = per

    n_ab = int(axes[axes["analysis"] == "uni_lbp"]["axis"].max())
    ticks = [k for k in (1, 5, 10, 20, 30, 40, 50) if k <= n_ab]
    a = panel([band(axes, "uni_lbp", "rho_cv", "cross-validated (band: slides' range)", (0, 0, 0)),
               band(axes, "uni_lbp", "rho_null_p95", "chance: 95th percentile of the spatial null (mean)", RED,
                    dash=True)],
              f"a. UNI2-h and LBP, axis by axis: how alike (mean of {n} slides)", "canonical correlation",
              "axis (most alike first)", (-0.25, 1.0), ticks)
    b = panel([band(axes, "uni_lbp", "r2_a_cumulative", "UNI2-h: first k axes together", BLUE),
               band(axes, "uni_lbp", "r2_b_cumulative", "LBP: first k axes together", ORANGE)],
              "b. The expression the axes carry (cross-validated R2, mean)", "R2 of the expression", "axis k",
              (-0.25, 1.0), ticks)
    c = panel([band(axes, "uni_expression_beyond_lbp", "rho_cv", "UNI2-h beyond LBP", NAVY, n=20),
               band(axes, "lbp_expression_beyond_uni", "rho_cv", "LBP beyond UNI2-h", BROWN, n=20),
               band(axes, "uni_expression_beyond_lbp", "rho_null_p95", "chance (UNI2-h beyond LBP)", RED, n=20,
                    dash=True)],
              "c. Partial canonical correlations (mean)", "canonical correlation", "axis", (-0.25, 1.0),
              [1, 5, 10, 15, 20])
    dpan = None
    if len(parts):
        only = parts[parts["part"] == "only"]
        x, y = only["by_subtraction"].to_numpy(float), only["by_residuals"].to_numpy(float)
        colours = [BLUE if str(v).startswith("UNI") else ORANGE for v in only["view"]]
        lab = [(i, f"{s} {'UNI2-h' if str(v).startswith('UNI') else 'LBP'}")
               for i, (s, v) in enumerate(zip(only["sample"], only["view"]))]
        top = float(np.nanmax(np.r_[x, y]))
        hi = next((h for h in (0.05, 0.1, 0.25, 0.5, 1.0) if top <= h), 1.0)
        lo = -hi / 4 if float(np.nanmin(np.r_[x, y])) < 0 else 0.0
        chart = figures.scatter_chart(x, y, colours, "only (R2 difference, as --relevance)",
                                      "only (residuals: fitted directly)", size=(620, 470), x_range=(lo, hi),
                                      y_range=(lo, hi), labels=lab)
        dpan = figures.stack([figures.title_strip(620, "d. The 'only' parts computed two ways, every slide", 14), chart,
                              figures.legend([(BLUE, "only UNI2-h (beyond LBP)"), (ORANGE, "only LBP (beyond UNI2-h)")],
                                             width=620)])
    rows = [r for r in (clusterplots._side_by_side([i for i in (a, b) if i is not None]) if (a or b) else None,
                        clusterplots._side_by_side([i for i in (c, dpan) if i is not None]) if (c or dpan) else None)
            if r is not None]
    body = figures.stack(rows)
    parents = [str(p) for p in sorted(d.glob("*.cca.lineage.json"))]
    source = lineage.source_text(process, {}, parents=parents, context=f"{out}, {n} slides: {', '.join(samples)}")
    fig = figures.with_caption(
        body, title=f"Canonical correlation of UNI2-h, LBP and expression across {n} slides",
        what=("Mean over the slides (bands: lowest and highest slide) of each slide's canonical correlation analysis "
              "(set keep, 50 principal components per view). a: cross-validated canonical correlations of UNI2-h with "
              "LBP, axis by axis. b: the expression predicted from the first k axes of each view (cross-validated R2). "
              "c: partial canonical correlations - each view against the expression after both are cleared of the "
              "other view. d: per slide, the 'only' parts of the R2 partition by subtraction (x) and fitted "
              "directly on residuals (y)."),
        how=("a: the number of axes above the red line is how many independent patterns the two views share. b: where "
             "the curves part, UNI2-h carries expression that LBP does not. c: axes of 'UNI2-h beyond LBP' above chance "
             "are what UNI2-h sees of the expression beyond texture; their genes are in cohort cca_genes.tsv. d: points "
             "on the diagonal mean the subtraction and the direct computation agree; with least squares throughout "
             "they are one number (cv_least_squares in cca_parts.tsv), so points off the diagonal reflect the "
             "penalty of the direct route (least squares, then ridge), not the subtraction."),
        caveats=(f"{n} slides; the axes of different slides are not the same patterns (each slide has its own CCA), so "
                 "the mean curves summarise strength, not identity. Linear; see each slide's cca.png."),
        source=source, min_width=1260)
    fig.save(f"{out}.cca.png")
    files["figure"] = f"{out}.cca.png"
    Path(f"{out}.cca_cohort.json").write_text(json.dumps(lineage._jsonable(summary), indent=2))
    lineage.write(f"{out}.cca_cohort.lineage.json", lineage.build(
        "cca_cohort", process, out, parameters={"slides": samples}, inputs={"input_dir": str(d)}, outputs=files,
        parents=parents, packages=["numpy", "pandas", "pillow"]))
    log.info("%s: canonical correlation of %d slides", out, n)


if __name__ == "__main__":
    from tileparity_lib import setup_logging

    setup_logging()
    main()
