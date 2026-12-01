"""tileparity 0.7.3: canonical correlation analysis (--cca) of UNI2-h, LBP and the expression, the
R^2 partition computed two ways, and the patch sweep in micrometres from one 8 um cell."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from tileparity_lib import canonical as C
from tileparity_lib import lineage
from tileparity_lib import redundancy as R


def _views(rng, n=2000, noise=1.0):
    """Three shared factors seen by both 'images' and the expression, two seen only by the first."""
    S, O = rng.normal(size=(n, 3)), rng.normal(size=(n, 2))

    def mix(F, p, s):
        return F @ rng.normal(size=(F.shape[1], p)) + s * rng.normal(size=(n, p))

    X = mix(np.hstack([S, O]), 20, noise)
    Y = mix(S, 20, noise)
    E = mix(np.hstack([S, O]), 10, 2.0)
    return X, Y, E


def test_cca_matches_the_textbook_solution_and_its_variates_behave():
    rng = np.random.default_rng(0)
    X, Y, _ = _views(rng)
    rho, A, B, mx, my = C.cca_fit(X, Y)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    Sxy = Xc.T @ Yc
    ev = np.linalg.eigvals(np.linalg.solve(Xc.T @ Xc, Sxy) @ np.linalg.solve(Yc.T @ Yc, Sxy.T)).real
    np.testing.assert_allclose(rho**2, np.sort(ev)[::-1][: len(rho)], atol=1e-8)
    U, V = (X - mx) @ A, (Y - my) @ B
    np.testing.assert_allclose(np.corrcoef(U.T), np.eye(U.shape[1]), atol=1e-8)  # uncorrelated, unit variance
    np.testing.assert_allclose(U.var(axis=0, ddof=1), 1.0)
    np.testing.assert_allclose([np.corrcoef(U[:, k], V[:, k])[0, 1] for k in range(len(rho))], rho, atol=1e-8)
    assert (rho[:3] > 0.85).all() and rho[3] < 0.3  # three shared factors


def test_in_sample_canonical_correlations_are_inflated_and_cross_validation_is_not():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(1200, 30)), rng.normal(size=(1200, 30))  # unrelated tables
    folds = rng.integers(0, 5, 1200)
    rho_in = C.cca_fit(X, Y)[0]
    rho_cv = C.cv_correlations(X, Y, folds)
    assert rho_in[0] > 0.2  # chance alone gives a sizeable first canonical correlation in sample
    assert np.abs(rho_cv[:5]).max() < 0.12


def test_the_r2_partition_two_ways_and_the_frisch_waugh_lovell_identity():
    rng = np.random.default_rng(2)
    X, Y, E = _views(rng)
    folds = rng.integers(0, 5, len(X))
    for a, b in ((X, Y), (Y, X)):
        o = C.only_two_ways(a, b, E, folds)
        assert o["in_sample_subtraction"] == pytest.approx(o["in_sample_residuals"], abs=1e-9)  # FWL
        assert o["by_subtraction"] == pytest.approx(o["by_residuals"], abs=0.02)
    assert C.only_two_ways(X, Y, E, folds)["by_residuals"] > 0.1  # X has two factors of its own
    assert C.only_two_ways(Y, X, E, folds)["by_residuals"] < 0.03


def test_axis_r2_adds_up_and_partial_axes_find_what_only_one_view_sees():
    rng = np.random.default_rng(3)
    X, Y, E = _views(rng)
    folds = rng.integers(0, 5, len(X))
    r = C.axis_r2(X, Y, E, folds)
    pred = np.zeros_like(E)
    for f in range(5):
        te = folds == f
        P1 = np.hstack([np.ones(((~te).sum(), 1)), X[~te]])
        pred[te] = np.hstack([np.ones((te.sum(), 1)), X[te]]) @ np.linalg.lstsq(P1, E[~te], rcond=None)[0]
    # 20 x 20 columns: the 20 axes span X, so their cumulative R^2 is the least-squares R^2 of X
    assert r["a_cumulative"][-1] == pytest.approx(R.r2_scores(E, pred)[0], abs=1e-6)
    assert r["b_cumulative"][2] == pytest.approx(r["b_cumulative"][-1], abs=0.01)  # Y: all in the 3 shared axes
    assert r["a_cumulative"][-1] > r["b_cumulative"][-1] + 0.1
    rho_p = C.cv_correlations(X, E, folds, Y)
    share = C.axis_r2(X, E, E, folds, Y, ("a",))["a_cumulative"]
    assert rho_p[0] > 0.7 and share[1] > 0.1  # the two factors only X sees
    share_y = C.axis_r2(Y, E, E, folds, X, ("a",))["a_cumulative"]
    assert share_y.max() < 0.03  # Y adds little expression beyond X, whatever its partial correlations


def _slide(seed: int, side: int = 34):
    rng = np.random.default_rng(seed)

    def field(s):
        z = gaussian_filter(rng.normal(size=(side, side)), s)
        return (z - z.mean()) / z.std()

    r, c = np.divmod(np.arange(side * side), side)
    n = len(r)
    S = np.column_stack([field(4)[r, c], field(3)[r, c]])
    O = field(3)[r, c][:, None]

    def view(F, p, noise):
        X = F @ rng.normal(size=(F.shape[1], p)) + noise * rng.normal(size=(n, p))
        return np.linalg.svd(X - X.mean(0), full_matrices=False)[0][:, :p] * np.sqrt(n)

    U, L = view(np.hstack([S, O]), 30, 1.5), view(S, 30, 1.5)
    G = np.hstack([S, O]) @ rng.normal(size=(3, 120)) + 1.5 * rng.normal(size=(n, 120))
    G[:, :8] += 3 * O
    sv = np.linalg.svd(G - G.mean(0), full_matrices=False)
    E = sv[0][:, :30] * sv[1][:30]
    tiles = pd.DataFrame({"tile_id": [f"t{i}" for i in range(n)], "row": r, "col": c, "x0_px": c * 224,
                          "y0_px": r * 224, "tile_px": 224})
    names = np.array([("ONLYUNI" if i < 8 else "G") + str(i) for i in range(120)])
    gz = (G - G.mean(0)) / G.std(0)
    return {"EXPRESSION": E, "UNI2H_RGB": U, "LBP_RGB": L}, tiles, (gz, names, names)


def test_run_end_to_end_and_figures():
    import tp_canonical as T

    scores, tiles, genes = _slide(4)
    res = C.run(scores, tiles, 0.5, genes=genes, null_shifts=20)  # >= 20 realizations: p can fall below 0.05
    info = res["info"]
    assert info["status"] == "computed"
    assert set(res["axes"]["analysis"]) == set(C.ANALYSES) and list(res["axes"].columns) == C.AXIS_COLUMNS
    assert info["axes_above_chance"]["uni_lbp"] >= 2
    g = res["genes"]
    top = g[(g["analysis"] == "uni_expression_beyond_lbp") & (g["axis"] == 1) & (g["sign"] == "+")]
    # the axis names the genes only UNI2-h sees (other genes load on that factor too, by their random weights)
    assert top["gene_name"].head(8).str.startswith("ONLYUNI").sum() >= 6
    parts = res["parts"].set_index(["part", "view"])
    assert parts.loc[("only", "UNI2H_RGB"), "by_residuals"] > 5 * max(parts.loc[("only", "LBP_RGB"), "by_residuals"], 0.01)
    assert {"expression_pc1", "shared_axis1_UNI2H_RGB", "beyond_axis1_expression"} <= set(res["tiles"].columns)
    sample = {"thumbnail": None, "provenance": {}, "tiles": tiles}
    for img in (T.cca_figure(res, None, "s", "test"), T.maps_figure(sample, tiles, res, g, "s", "test"),
                T.pc_maps_figure(sample, tiles, res, "s", "test")):
        assert img is not None and img.width >= 1000


def test_cohort_gathers_slides_and_recurring_genes(tmp_path, monkeypatch):
    import tp_canonical_cohort

    for seed, name in ((5, "A"), (6, "B")):
        scores, tiles, genes = _slide(seed)
        res = C.run(scores, tiles, 0.5, genes=genes, null_shifts=5)
        pre = tmp_path / f"{name}_mpp0.5000"
        res["axes"].to_csv(f"{pre}.cca.tsv", sep="\t", index=False)
        res["parts"].to_csv(f"{pre}.cca_parts.tsv", sep="\t", index=False)
        res["genes"].to_csv(f"{pre}.cca_genes.tsv", sep="\t", index=False)
        (tmp_path / f"{name}_mpp0.5000.cca.json").write_text(json.dumps(lineage._jsonable(
            {"status": "computed", "headline": res["info"]["axes_above_chance"]})))
    monkeypatch.chdir(tmp_path)
    tp_canonical_cohort.main(["--input-dir", str(tmp_path), "--prefix", "cohort_mpp0.5000"])
    for suffix in ("cca.tsv", "cca_parts.tsv", "cca_genes.tsv", "cca.png", "cca_cohort.json"):
        assert (tmp_path / f"cohort_mpp0.5000.{suffix}").exists(), suffix
    rec = pd.read_csv(tmp_path / "cohort_mpp0.5000.cca_genes.tsv", sep="\t")
    head = rec.head(8)
    assert head["gene_name"].str.startswith("ONLYUNI").sum() >= 6
    assert (head[head["gene_name"].str.startswith("ONLYUNI")]["slides"] == 2).all()


def test_patch_sweep_bands_in_micrometres():
    from tileparity_lib import lbp, patchsweep

    radii = lbp.default_radii(56)
    mpp = 0.5
    bands = patchsweep.radius_bands(radii, (4 / mpp, 10 / mpp))  # what tp_patch_sweep does with --radius-bands-um 4,10
    assert bands == {"lbp_small": [1, 2, 3, 4, 5, 6, 8], "lbp_medium": [11, 14, 19], "lbp_large": [25, 34, 45]}
    assert patchsweep.parse_sizes("8:32:8", 8) == [8, 16, 24, 32]
