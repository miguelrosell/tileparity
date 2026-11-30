"""tileparity 0.7.2: the patch sweep as a grid of patch size x LBP radius x image context, with
UNI2-h at the same scale (patch tokens per cell, class token per tile), the LBP against UNI2-h
partition and its own cohort summary."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.ndimage import gaussian_filter

from tileparity_lib import lbp, patchsweep


# ---- geometry ------------------------------------------------------------------------------------------------
def test_token_weights_are_area_shares_of_the_14_px_tokens():
    pytest.importorskip("torch")
    from tileparity_lib import uni2h

    W = uni2h.token_cell_weights(224, 16)
    assert W.shape == (196, 256)
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    assert ((W > 0).sum(axis=1) == 4).all()  # 16 px cells over 14 px tokens: always 2 x 2 tokens
    # cell (0, 0) covers 14 x 14 px of token (0, 0), 14 x 2 of tokens (0, 1) and (1, 0), 2 x 2 of (1, 1)
    np.testing.assert_allclose(W[0, [0, 1, 16, 17]], np.array([196, 28, 28, 4]) / 256)
    with pytest.raises(ValueError):
        uni2h.token_cell_weights(224, 24)


def test_radius_bands_tiles_and_sparse_products():
    radii = lbp.default_radii(56)
    assert radii == [1, 2, 3, 4, 5, 6, 8, 11, 14, 19, 25, 34, 45]  # the main analysis' radii
    bands = patchsweep.radius_bands(radii)
    assert bands == {"lbp_small": [1, 2, 3, 4, 5, 6, 8], "lbp_medium": [11, 14, 19], "lbp_large": [25, 34, 45]}
    assert patchsweep.radius_bands([1, 2, 11], (2, 8)) == {"lbp_small": [1, 2], "lbp_large": [11]}  # empty band out
    # 2 tiles of 2 x 2 cells side by side; cells numbered tile by tile
    cr = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    cc = np.array([0, 1, 0, 1, 2, 3, 2, 3])
    H = np.arange(16, dtype=np.uint16).reshape(8, 2)
    np.testing.assert_allclose(patchsweep.tile_sums(H, 4), [[12, 16], [44, 48]])
    M, pr, pc = patchsweep.patches(cr, cc, 2)
    W = patchsweep.tile_weights(M, 4).toarray()
    order = np.argsort(pc)
    np.testing.assert_allclose(W[order], [[1, 0], [0, 1]])  # patches of 2 cells a side = the tiles
    M1, _, _ = patchsweep.patches(cr, cc, 1)
    np.testing.assert_allclose(patchsweep.tile_weights(M1, 4).sum(axis=1), 1.0)
    A = np.random.default_rng(0).integers(0, 50, size=(8, 600)).astype(np.uint16)
    np.testing.assert_allclose(patchsweep.sparse_dense(M, A, chunk=256), M.toarray() @ A.astype(float), rtol=1e-6)


# ---- descriptors and partition on a synthetic slide ------------------------------------------------------------
def _slide(rng, uni_local=1.0, n_tiles_side=10, k=8, n_genes=60, depth=60.0):
    """Tiles of k x k cells, numbered tile by tile. Genes 0-19 follow a local field (varies
    inside a tile), genes 20-39 a tile-level region. LBP radii 1-2 see the local field, radius
    11 a smoothed one; UNI2-h tokens see the region and (uni_local) the local field; the class
    token sees the region."""
    side = n_tiles_side * k
    zl = gaussian_filter(rng.normal(size=(side, side)), 1.5)
    zl = (zl - zl.mean()) / zl.std()
    reg_t = rng.normal(size=(n_tiles_side, n_tiles_side))
    reg = np.kron(reg_t, np.ones((k, k)))
    zs = gaussian_filter(zl, 4)
    zs = (zs - zs.mean()) / zs.std()
    ii, jj = np.divmod(np.arange(k * k), k)
    cr = np.concatenate([tr * k + ii for tr in range(n_tiles_side) for _ in range(n_tiles_side)])
    cc = np.concatenate([tc * k + jj for _ in range(n_tiles_side) for tc in range(n_tiles_side)])
    z_loc, z_reg, z_s = zl[cr, cc], reg[cr, cc], zs[cr, cc]
    radii = [1, 2, 11]
    spec = lbp.LbpSpec(radii=radii, npoints=[lbp.npoints_for(r) for r in radii], channels=["R"], tile_px=k * 16)
    blocks = []
    for r, P in zip(spec.radii, spec.npoints):
        drive = z_loc if r <= 2 else z_s
        prob = np.ones((len(cr), P + 2))
        prob[:, 0] += 2 * (drive > 0)
        prob[:, P] += 1 + np.clip(drive, -0.9, None)
        prob /= prob.sum(axis=1, keepdims=True)
        blocks.append(np.vstack([rng.multinomial(256, q) for q in prob]))
    Hc = np.hstack(blocks).astype(np.uint16)
    rate = np.full((len(cr), n_genes), depth / n_genes)
    rate[:, :20] *= np.exp(0.8 * z_loc)[:, None]
    rate[:, 20:40] *= np.exp(0.8 * z_reg)[:, None]
    Yc = sparse.csr_matrix(rng.poisson(rate))
    d = 48
    U = (uni_local * np.outer(z_loc, rng.normal(size=d)) + np.outer(z_reg, rng.normal(size=d))
         + rng.normal(size=(len(cr), d))).astype(np.float16)
    CLS = np.outer(reg_t.ravel(), rng.normal(size=d)) + 0.3 * rng.normal(size=(n_tiles_side**2, d))
    return Hc, Yc, cr, cc, spec, U, CLS, k * k


def _sweep(seed, uni_local, sizes=(2, 8)):
    Hc, Yc, cr, cc, spec, U, CLS, cpt = _slide(np.random.default_rng(seed), uni_local)
    Ht = patchsweep.tile_sums(Hc, cpt)
    idx = patchsweep.gene_list(Yc, cr, cc, 4, 50)
    bands = patchsweep.radius_bands(spec.radii, (2, 8))
    out = {}
    for n in sizes:
        out[n] = patchsweep.one_size(Hc, Yc, cr, cc, n, 16, 0.5, spec, 20, 60, 4, 200.0, 0, [4], 100000, 0, idx,
                                     np.array([f"g{i}" for i in idx]), np.array([str(i) for i in idx]), bands, cpt, Ht,
                                     U, CLS)
    return out


def test_every_descriptor_is_computed_and_the_partition_adds_up():
    res = _sweep(3, uni_local=1.0, sizes=(2,))[2]
    t = pd.DataFrame(res["rows"])
    assert list(t["descriptor"]) == ["lbp_small", "lbp_large", "lbp_all", "lbp_tile", "lbp_all_tile", "uni_tokens",
                                     "uni_tile", "uni_tokens_tile", "joint"]
    assert t["n_predictors"].tolist() == [20, 20, 20, 20, 40, 20, 20, 40, 80]
    assert t.set_index("descriptor").loc["lbp_all", "image_um"] == 16 + 2 * 11 * 0.5  # patch + largest radius
    assert t.set_index("descriptor").loc["uni_tile", "radii_px"] == ""
    assert t["ari_k4"].notna().sum() == 6  # clusters of the single descriptors only (no medium band here)
    (p,) = res["partition"]
    assert p["share_shared"] + p["share_only_lbp"] == pytest.approx(p["share_lbp"])
    assert p["share_shared"] + p["share_only_uni2h"] == pytest.approx(p["share_uni2h"])
    assert p["share_shared"] + p["share_only_lbp"] + p["share_only_uni2h"] == pytest.approx(p["share_joint"])
    # UNI2-h sees everything here: LBP adds next to nothing
    assert p["share_only_lbp"] < 0.05 and p["share_uni2h"] > p["share_lbp"]
    g = pd.DataFrame(res["genes"])
    assert set(g["descriptor"]) == set(t["descriptor"]) and len(g) == 9 * 50
    assert len(res["radius"]) == 3 and {r["radius_px"] for r in res["radius"]} == {1, 2, 11}


def test_lbp_adds_where_uni2h_misses_the_local_signal_and_less_in_large_patches():
    res = _sweep(4, uni_local=0.0, sizes=(2, 8))
    small, large = res[2]["partition"][0], res[8]["partition"][0]
    assert small["share_only_lbp"] > 0.2  # the local field: only LBP sees it
    assert large["share_only_lbp"] < small["share_only_lbp"]  # averaged out in large patches
    gv = pd.DataFrame(res[2]["genes_vs"]).dropna(subset=["share_only_lbp"])
    gv["kind"] = np.where(gv["gene_name"].astype(int) < 20, "local", np.where(gv["gene_name"].astype(int) < 40,
                                                                                "region", "other"))
    m = gv.groupby("kind")["share_only_lbp"].mean()
    assert m["local"] > 0.3 and m["local"] > m["region"] + 0.2
    assert res[2]["partition"][0]["genes_lbp_adds"] >= 15


def test_tile_descriptors_are_equal_inside_a_tile():
    Hc, Yc, cr, cc, spec, U, CLS, cpt = _slide(np.random.default_rng(5))
    M, pr, pc = patchsweep.patches(cr, cc, 2)
    W = patchsweep.tile_weights(M, cpt)
    D, X, by_radius = patchsweep.descriptors_at(patchsweep.sparse_dense(M, Hc), spec, {}, 10, 0,
                                                np.asarray(W @ patchsweep.tile_sums(Hc, cpt)),
                                                patchsweep.sparse_dense(M, U) / 4, np.asarray(W @ CLS))
    tile = W.toarray().argmax(axis=1)
    for name in ("lbp_tile", "uni_tile"):
        for t_ in np.unique(tile)[:5]:
            rows = D[name][tile == t_]
            np.testing.assert_allclose(rows, np.broadcast_to(rows[0], rows.shape), atol=1e-8)
    assert D["lbp_all"].shape[1] == 10 and set(by_radius) == {1, 2, 11}


def test_uni2h_cells_match_the_class_token_and_the_pooled_tokens(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    import pyvips

    from tileparity_lib import uni2h
    from tileparity_lib.image import write_tiled_tiff

    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 256, size=(224, 448, 3), dtype=np.uint8)
    path = tmp_path / "img.tif"
    write_tiled_tiff(pyvips.Image.new_from_array(rgb).copy(interpretation="srgb"), path, compression="deflate")
    tiles = pd.DataFrame({"x0_px": [0, 224], "y0_px": [0, 0]})
    model, _ = uni2h.build_model(None, test_mode=True)
    got = {}

    def write(start, cells, cls):
        got.setdefault("cells", []).append(cells)
        got.setdefault("cls", []).append(cls)

    info = uni2h.embed_cells(str(path), tiles, model, 16, write, device="cpu", batch_size=2, num_workers=0)
    cells, cls = np.vstack(got["cells"]), np.vstack(got["cls"])
    assert cells.shape == (2 * 196, 1536) and info["prefix_tokens"] == 9
    emb, _ = uni2h.embed(str(path), tiles, model, device="cpu", batch_size=2, num_workers=0)
    np.testing.assert_allclose(cls, emb, atol=1e-4)  # the class token of Process 2a
    x = uni2h.TileDataset(str(path), tiles, 224)[1][None]
    with torch.inference_mode():
        tok = model.forward_features(x)[0, 9:].numpy()
    np.testing.assert_allclose(cells[196:], uni2h.token_cell_weights(224, 16) @ tok, atol=1e-4)


# ---- cohort summary of the sweep ------------------------------------------------------------------------------
def test_sweep_cohort_gathers_slides_without_the_clustering(tmp_path, monkeypatch):
    import tp_patch_sweep_cohort

    res = _sweep(6, uni_local=0.0, sizes=(2, 4))
    for name in ("A", "B"):
        pre = tmp_path / f"{name}_mpp0.5000"
        rows = [r for n in res for r in res[n]["rows"]]
        pd.DataFrame(rows).to_csv(f"{pre}.patch_sweep.tsv", sep="\t", index=False)
        pd.DataFrame([r for n in res for r in res[n]["radius"]]).to_csv(f"{pre}.patch_sweep_radius.tsv", sep="\t",
                                                                          index=False)
        pd.DataFrame([r for n in res for r in res[n]["partition"]]).to_csv(f"{pre}.patch_sweep_partition.tsv",
                                                                             sep="\t", index=False)
        pd.DataFrame([r for n in res for r in res[n]["genes_vs"]]).to_csv(
            f"{pre}.patch_sweep_genes_lbp_vs_uni.tsv.gz", sep="\t", index=False, compression="gzip")
    monkeypatch.chdir(tmp_path)
    tp_patch_sweep_cohort.main(["--input-dir", str(tmp_path), "--prefix", "cohort_mpp0.5000"])
    for suffix in ("patch_sweep.tsv", "patch_sweep_mean.tsv", "patch_sweep_radius.tsv", "patch_sweep_partition.tsv",
                   "patch_sweep_genes_lbp_vs_uni.tsv", "patch_sweep.png", "patch_sweep_cohort.json"):
        assert (tmp_path / f"cohort_mpp0.5000.{suffix}").exists(), suffix
    mean = pd.read_csv(tmp_path / "cohort_mpp0.5000.patch_sweep_mean.tsv", sep="\t")
    assert (mean["slides"] == 2).all() and (mean["fraction_sd"].fillna(0) < 1e-9).all()  # two copies of one slide
    rep = pd.read_csv(tmp_path / "cohort_mpp0.5000.patch_sweep_genes_lbp_vs_uni.tsv", sep="\t")
    assert set(rep["slides_lbp_adds"]) <= {0, 2}  # copies agree
    summary = json.loads((tmp_path / "cohort_mpp0.5000.patch_sweep_cohort.json").read_text())
    assert summary["slides"] == ["A", "B"] and len(summary["genes_on_every_slide"]["lbp_adds_on_every_slide"]["16"]) >= 10
