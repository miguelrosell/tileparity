"""Optional (``--patch_sweep``, Visium HD only): what fastLBP and UNI2-h know about the
expression as a function of three settings, measured on a near-continuous range of patch sizes
without running fastLBP or UNI2-h again for every size:

* the **patch size** s: the square whose expression is predicted (16 to 224 µm);
* the **LBP radius** R: the size of the pattern that a pixel's code describes (how far the
  pixel looks around itself);
* the **image context**: the patch alone, or the 112 µm tile(s) around it.

Until 0.7.1 only the first one changed: the radii were capped at 8 px (and at a quarter of
the patch), so a larger patch counted more pixels but never larger patterns, and LBP was not
compared with UNI2-h at the same scale.

1. Cells. Every tile of the set ``keep`` is cut into square cells of ``cell_um`` (default
   8 µm = 16 px at 0.5 µm/px, the Visium HD bin). LBP codes are computed once per tile, with
   every radius (by default those of the main analysis, fastLBP's progression up to a quarter
   of the tile: 1 ... 45 px) and with the tile's real neighbourhood (as in Process 2b), and
   counted per cell: one histogram per cell, channel and radius. A pixel's code at radius R
   compares it with its circle of radius R wherever the circle reaches, so a cell's histogram
   at a large radius describes the cell's pixels by patterns up to R beyond the cell. Every
   8 µm bin of expression goes to the cell that contains its centre. With UNI2-h
   (``UNI2H_CELLS``), every cell also has the area-weighted mean of the UNI2-h patch tokens
   (14 px) that overlap it, and every tile its class token.
2. Patches. A patch of side s = n x ``cell_um`` is a square of n x n cells on the cell grid
   (patches do not overlap; only patches whose cells all lie in kept tiles are used). Its LBP
   histogram is the sum of its cells' histograms (histograms add up), its token vector the
   mean of its cells' vectors and its expression the sum of its cells' molecules, so every
   size comes from the same computation. Every radius is used at every size.
3. Descriptors of a patch, each prepared as in the main analysis (LBP: proportions, square
   root, equal weight per channel and radius; UNI2-h: z-scores) and reduced to ``n_pcs``
   principal components (see :data:`DESCRIPTORS`):

   * ``lbp_small``, ``lbp_medium``, ``lbp_large``: LBP of the patch's pixels with the radii of
     one band (``bands``; default up to 8 px, 9 to 19 px, from 20 px);
   * ``lbp_all``: LBP of the patch's pixels with every radius;
   * ``lbp_tile``: LBP (every radius) of the tile or tiles that hold the patch, each tile
     weighted by the number of the patch's cells in it: the patch's surroundings;
   * ``lbp_all_tile``: ``lbp_all`` and ``lbp_tile`` side by side (their components);
   * ``uni_tokens``: the UNI2-h patch tokens averaged over the patch. A token has attended to
     its whole 224 px tile, so this describes the patch as seen within its tile;
   * ``uni_tile``: the UNI2-h class token of the tile(s) holding the patch (the vector of the
     main analysis);
   * ``uni_tokens_tile``: both UNI2-h descriptors side by side;
   * ``joint``: ``lbp_all_tile`` and ``uni_tokens_tile`` side by side.

   ``lbp_tile`` and ``uni_tile`` are equal for every patch of a tile: they measure how much
   of a small patch's expression is explained by knowing which tile it lies in.
4. Prediction and noise ceiling, for every descriptor: the expression's principal
   components (counts per 10 000, log1p, most variable genes, z-scores, PCA) predicted with
   ridge regression and spatial block cross-validation (as ``--relevance``). Small patches
   hold few molecules, so their expression is noisy and any predictor does worse: every
   patch's molecules are split at random into two halves (binomial thinning); half B is
   prepared like the expression, half A on the same genes and projected on half B's
   component axes; the variance the halves share along those axes, over half B's variance,
   is the share of half B that is not sampling noise (``r2_ceiling``, see
   :func:`tileparity_lib.relevance.split_half_components`). ``fraction`` = R^2(half B from
   the descriptor) / r2_ceiling, the share of the reachable; it does not depend on the
   number of molecules, so it is comparable between sizes and descriptors. Every radius is
   also used alone (``lbp`` of the patch, one radius).
5. LBP against UNI2-h at every size: LBP = ``lbp_all_tile``, UNI2-h = ``uni_tokens_tile``
   (the richest descriptor of each, which contains every other one), both = ``joint``.
   Only LBP = R^2(both) - R^2(UNI2-h), only UNI2-h = R^2(both) - R^2(LBP), shared = R^2(LBP)
   + R^2(UNI2-h) - R^2(both), on half B, also divided by the ceiling.
6. Genes: one fixed list of genes, the most variable at a reference size (``gene_size_um``,
   the tile of the main analysis), at every size and for every descriptor: each gene of half
   B predicted on its own (ridge, one penalty per gene) and its own ceiling, the correlation
   of the gene between the halves. ``fraction_genes`` = sum of the genes' R^2 / sum of their
   ceilings; per gene, LBP against UNI2-h as in 5.
7. Agreement: ARI between k-means clusters of a descriptor and of the expression.

The sweet spot of a descriptor is the smallest size whose ``fraction`` is within one
standard error (over the folds) of its largest ``fraction``.
"""

from __future__ import annotations

import math
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import sparse

from . import lbp as L
from . import redundancy as R

# name: (extractor, image context, label)
DESCRIPTORS = {
    "lbp_small": ("fastLBP", "patch", "LBP of the patch, small radii"),
    "lbp_medium": ("fastLBP", "patch", "LBP of the patch, medium radii"),
    "lbp_large": ("fastLBP", "patch", "LBP of the patch, large radii"),
    "lbp_all": ("fastLBP", "patch", "LBP of the patch, all radii"),
    "lbp_tile": ("fastLBP", "tile", "LBP of the tile(s) holding the patch"),
    "lbp_all_tile": ("fastLBP", "patch + tile", "LBP of the patch and of its tile(s)"),
    "uni_tokens": ("UNI2-h", "patch, seen within its tile", "UNI2-h patch tokens of the patch"),
    "uni_tile": ("UNI2-h", "tile", "UNI2-h class token of the tile(s) holding the patch"),
    "uni_tokens_tile": ("UNI2-h", "patch + tile", "UNI2-h patch tokens and class token"),
    "joint": ("both", "patch + tile", "LBP (patch and tile) with UNI2-h (tokens and class token)"),
}
CLUSTERED = ("lbp_small", "lbp_medium", "lbp_large", "lbp_all", "lbp_tile", "uni_tokens", "uni_tile")
LBP_BEST, UNI_BEST, BOTH = "lbp_all_tile", "uni_tokens_tile", "joint"

TABLE_COLUMNS = ["size_um", "descriptor", "extractor", "context", "radii_px", "image_um", "cells_per_side", "patch_px",
                 "n_patches", "n_predictors", "molecules_median", "r2_full", "r2_full_ci_low", "r2_full_ci_high",
                 "r2_half", "r2_ceiling", "fraction", "fraction_se", "n_folds", "n_genes", "r2_genes_mean",
                 "ceiling_genes_mean", "fraction_genes"]
RADIUS_COLUMNS = ["size_um", "radius_px", "radius_um", "r2_half", "r2_ceiling", "fraction"]
PARTITION_COLUMNS = ["size_um", "lbp", "uni2h", "r2_ceiling", "r2_lbp", "r2_uni2h", "r2_joint", "only_lbp", "shared",
                     "only_uni2h", "share_lbp", "share_uni2h", "share_joint", "share_only_lbp", "share_shared",
                     "share_only_uni2h", "genes_compared", "genes_lbp_at_least_uni2h", "genes_lbp_adds"]
GENE_COLUMNS = ["size_um", "descriptor", "gene_id", "gene_name", "r2_half", "ceiling", "fraction"]
GENE_VS_COLUMNS = ["size_um", "gene_id", "gene_name", "ceiling", "r2_lbp", "r2_uni2h", "r2_joint", "only_lbp", "shared",
                   "only_uni2h", "share_lbp", "share_uni2h", "share_only_lbp"]
MIN_GENE_CEILING = 0.1  # a gene's fraction is reported only where its ceiling reaches this
LBP_ADDS = 0.05  # a gene to which LBP adds: R^2(both) - R^2(UNI2-h) >= 5 % of the gene's ceiling
DEFAULT_BANDS = (8, 19)  # radius bands (px): <= 8, 9-19, >= 20


def parse_sizes(text: str, cell_um: float) -> list[int]:
    """Patch sides in µm from 'start:end:step' or a comma list, kept when a multiple of the
    cell (one cell, 8 µm by default, is the smallest patch: one Visium HD bin)."""
    text = str(text).strip()
    if ":" in text:
        a, b, c = (int(float(x)) for x in text.split(":"))
        sizes = list(range(a, b + 1, c))
    else:
        sizes = [int(float(x)) for x in text.split(",") if x.strip()]
    return sorted({s for s in sizes if s >= cell_um and abs(s / cell_um - round(s / cell_um)) < 1e-6})


# ---- 1. LBP histograms per cell -------------------------------------------------------------------------------
def _cells_batch(batch: list[tuple[int, int, int]]) -> list[tuple[int, np.ndarray]]:
    from fastlbp.lbp import uniform_lbp_uint8_padded_absolute

    from .image import read_region

    img, spec = L._worker_state["img"], L._worker_state["spec"]
    cell = L._worker_state["cell_px"]
    pad, T = spec.pad, spec.tile_px
    k = T // cell
    out = []
    for idx, x0, y0 in batch:
        crop = read_region(img, x0 - pad, y0 - pad, T + 2 * pad, T + 2 * pad)
        parts = []
        for c in spec.channels:
            band = crop[:, :, spec.bands.index(c)]
            for r, p in zip(spec.radii, spec.npoints):
                m = int(math.ceil(r)) + 1
                sub = np.ascontiguousarray(band[pad - m: pad + T + m, pad - m: pad + T + m])
                codes = uniform_lbp_uint8_padded_absolute(sub, int(p), float(r), int(y0), int(x0), [m, m, m, m])
                cells = codes.reshape(k, cell, k, cell).transpose(0, 2, 1, 3).reshape(k * k, cell * cell).astype(np.int64)
                flat = (cells + (np.arange(k * k)[:, None] * (p + 2))).ravel()
                parts.append(np.bincount(flat, minlength=k * k * (p + 2)).reshape(k * k, p + 2).astype(np.uint16))
        out.append((idx, np.hstack(parts)))
    return out


def cell_histograms(channels_path: str, tiles: pd.DataFrame, spec: L.LbpSpec, cell_px: int, ncpus: int = 1,
                    batch_size: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cells x bins uint16 histograms, cell row, cell column) for every tile of ``tiles``;
    cells are numbered tile by tile, row-major inside a tile; rows and columns count cells
    from the top-left tile of the set."""
    T = spec.tile_px
    if T % cell_px:
        raise ValueError(f"the tile ({T} px) is not a whole number of cells of {cell_px} px")
    k = T // cell_px
    n = len(tiles)
    nb = len(spec.channels) * spec.n_features_per_channel
    H = np.zeros((n * k * k, nb), np.uint16)
    x0, y0 = tiles["x0_px"].astype(int).to_numpy(), tiles["y0_px"].astype(int).to_numpy()
    jobs = list(zip(range(n), x0, y0))
    batches = [jobs[i: i + batch_size] for i in range(0, n, batch_size)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, ncpus), initializer=_init, initargs=(channels_path, spec, cell_px)) as pool:
        for results in pool.imap_unordered(_cells_batch, batches):
            for idx, h in results:
                H[idx * k * k:(idx + 1) * k * k] = h
    ii, jj = np.divmod(np.arange(k * k), k)
    cr = (((y0 - y0.min()) // cell_px)[:, None] + ii[None, :]).ravel()
    cc = (((x0 - x0.min()) // cell_px)[:, None] + jj[None, :]).ravel()
    return H, cr, cc


def _init(channels_path: str, spec, cell_px: int) -> None:
    L._init_worker(channels_path, spec)
    L._worker_state["cell_px"] = cell_px


# ---- 2. expression per cell --------------------------------------------------------------------------------------
def cell_counts(x_px: np.ndarray, y_px: np.ndarray, counts_genes_x_units, cr: np.ndarray, cc: np.ndarray,
                origin: tuple[int, int], cell_px: int) -> sparse.csr_matrix:
    """Cells x genes molecule counts: every unit (bin) goes to the cell containing its centre
    (x, y in pixels of the resampled image); units outside the cells are dropped."""
    gr = np.floor((np.asarray(y_px) - origin[1]) / cell_px).astype(np.int64)
    gc = np.floor((np.asarray(x_px) - origin[0]) / cell_px).astype(np.int64)
    lookup = pd.Series(np.arange(len(cr)), index=pd.MultiIndex.from_arrays([cr, cc]))
    key = pd.MultiIndex.from_arrays([gr, gc])
    pos = lookup.reindex(key).to_numpy()
    ok = np.isfinite(pos)
    A = sparse.csr_matrix((np.ones(int(ok.sum())), (pos[ok].astype(int), np.flatnonzero(ok))),
                          shape=(len(cr), len(gr)))
    return sparse.csr_matrix(A @ sparse.csc_matrix(counts_genes_x_units).T)


# ---- 3-7. one patch size -------------------------------------------------------------------------------------------
def patches(cr: np.ndarray, cc: np.ndarray, n: int) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """(patches x cells indicator of the complete n x n patches, patch row, patch column)."""
    pr, pc = cr // n, cc // n
    key = pd.Series(list(zip(pr.tolist(), pc.tolist())))
    codes, uniques = pd.factorize(key)
    full = np.bincount(codes) == n * n
    keep = full[codes]
    remap = -np.ones(len(uniques), int)
    remap[np.flatnonzero(full)] = np.arange(int(full.sum()))
    rows = remap[codes[keep]]
    M = sparse.csr_matrix((np.ones(int(keep.sum())), (rows, np.flatnonzero(keep))), shape=(int(full.sum()), len(cr)))
    up = np.array([uniques[i] for i in np.flatnonzero(full)]).reshape(-1, 2) if full.any() else np.zeros((0, 2), int)
    return M, up[:, 0], up[:, 1]


def radius_bands(radii: list[int], edges=DEFAULT_BANDS) -> dict[str, list[int]]:
    """{band: radii} for the bands small (<= edges[0]), medium (<= edges[1]) and large; empty
    bands are left out."""
    e0, e1 = edges
    out = {"lbp_small": [r for r in radii if r <= e0], "lbp_medium": [r for r in radii if e0 < r <= e1],
           "lbp_large": [r for r in radii if r > e1]}
    return {k: v for k, v in out.items() if v}


def radii_text(radii) -> str:
    radii = sorted(int(r) for r in radii)
    return f"{radii[0]}-{radii[-1]}" if len(radii) > 1 else (str(radii[0]) if radii else "")


def lbp_features(Hp: np.ndarray, spec: L.LbpSpec, radii_keep: list[int]) -> tuple[np.ndarray, dict]:
    """Patch histograms -> proportions, square root, equal block weights (per channel and
    radius: every block divided by the square root of its largest eigenvalue); also
    {radius: columns} to use some radii only."""
    keep = set(radii_keep)
    n_cols = len(spec.channels) * sum(p + 2 for r, p in zip(spec.radii, spec.npoints) if r in keep)
    out = np.empty((len(Hp), n_cols), np.float64)  # filled block by block (no second copy)
    offset, by_radius = 0, {}
    col = 0
    for _c in spec.channels:
        for r, p in zip(spec.radii, spec.npoints):
            if r in keep:
                S = out[:, col: col + p + 2]
                S[:] = Hp[:, offset: offset + p + 2]
                tot = S.sum(axis=1, keepdims=True)
                S /= np.where(tot > 0, tot, 1)
                np.sqrt(S, out=S)
                S -= S.mean(axis=0)
                lam = np.linalg.eigvalsh(np.cov(S.T, bias=True))[-1] if S.shape[0] > 1 else 1.0
                S /= math.sqrt(lam) if lam > 0 else 1.0
                by_radius.setdefault(r, []).extend(range(col, col + p + 2))
                col += p + 2
            offset += p + 2
    return out, by_radius


def _pcs(X: np.ndarray, n: int, seed: int) -> np.ndarray:
    from .cluster import pca

    return pca(X, n, seed)[0]


def sparse_dense(M, A: np.ndarray, chunk: int = 256) -> np.ndarray:
    """``M @ A`` (sparse x dense, float32) by blocks of columns, so that a large integer or
    half-precision ``A`` is never copied whole."""
    Mf = sparse.csr_matrix(M, dtype=np.float32)
    out = np.empty((Mf.shape[0], A.shape[1]), np.float32)
    for j in range(0, A.shape[1], chunk):
        out[:, j: j + chunk] = Mf @ np.asarray(A[:, j: j + chunk], np.float32)
    return out


def tile_sums(Hc: np.ndarray, cells_per_tile: int) -> np.ndarray:
    """Tiles x bins: the sum of every tile's cells (cells are numbered tile by tile)."""
    n_tiles = Hc.shape[0] // cells_per_tile
    return Hc.reshape(n_tiles, cells_per_tile, -1).sum(axis=1, dtype=np.float64)


def tile_weights(M, cells_per_tile: int) -> sparse.csr_matrix:
    """Patches x tiles: the share of every patch's cells in every tile (rows sum to 1)."""
    n_cells = M.shape[1]
    S = sparse.csr_matrix((np.ones(n_cells), (np.arange(n_cells), np.arange(n_cells) // cells_per_tile)),
                          shape=(n_cells, -(-n_cells // cells_per_tile)))
    W = sparse.csr_matrix(sparse.csr_matrix(M, dtype=float) @ S)
    tot = np.asarray(W.sum(axis=1)).ravel()
    return sparse.csr_matrix(sparse.diags(1.0 / np.where(tot > 0, tot, 1.0)) @ W)


def gene_list(Yc: sparse.csr_matrix, cr, cc, n_ref: int, n_genes: int) -> np.ndarray:
    """Indices of the ``n_genes`` most variable genes of the patches of ``n_ref`` cells a side
    (the list used at every size)."""
    from .cluster import highly_variable_genes
    from .relevance import normalise

    M, _, _ = patches(cr, cc, n_ref)
    if M.shape[0] < 20 or n_genes <= 0:
        return np.zeros(0, int)
    return np.asarray(highly_variable_genes(normalise(M @ Yc), n_genes), int)


def gene_halves(A: sparse.csr_matrix, B: sparse.csr_matrix, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(z-scores of the genes ``idx`` in half B, centred; every gene's ceiling = the variance
    of the gene shared by the two halves over its variance in half B; NaN without variance)."""
    from .relevance import zscore_genes

    zA, zB = zscore_genes(A, idx), zscore_genes(B, idx)
    zA -= zA.mean(axis=0)
    zB -= zB.mean(axis=0)
    tot = (zB**2).sum(axis=0)
    ceiling = np.where(tot > 0, (zA * zB).sum(axis=0) / np.where(tot > 0, tot, 1.0), np.nan)
    return zB, ceiling


def genes_at_size(A: sparse.csr_matrix, B: sparse.csr_matrix, idx: np.ndarray, P: np.ndarray,
                  folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R^2 of every gene of half B from ``P``, its ceiling); NaN for a gene without variance."""
    from .relevance import _r2_columns, ridge_gcv_predict

    zB, ceiling = gene_halves(A, B, idx)
    return _r2_columns(zB, ridge_gcv_predict(P, zB, folds)), ceiling


def _gene_summary(r2g: np.ndarray, ceil_g: np.ndarray) -> dict:
    ok = np.isfinite(ceil_g)
    r2_sum, ceil_sum = float(np.nansum(np.where(ok, r2g, 0.0))), float(np.nansum(np.where(ok, ceil_g, 0.0)))
    n = len(r2g)
    return {"n_genes": int(n), "r2_genes_mean": r2_sum / n if n else np.nan,
            "ceiling_genes_mean": ceil_sum / n if n else np.nan,
            "fraction_genes": r2_sum / ceil_sum if ceil_sum > 0 else np.nan}


def descriptors_at(Hp: np.ndarray, spec: L.LbpSpec, bands: dict, n_pcs: int, seed: int, Hpt: np.ndarray | None = None,
                   Up: np.ndarray | None = None, Cp: np.ndarray | None = None) -> tuple[dict, np.ndarray, dict]:
    """({descriptor: patches x components}, LBP features of the patch, {radius: their
    columns}) from the patches' LBP histograms ``Hp``, the LBP histograms of their tiles
    ``Hpt``, their mean UNI2-h token vectors ``Up`` and their tiles' class tokens ``Cp`` (each
    optional)."""
    from .cluster import zscore

    X, by_radius = lbp_features(Hp, spec, spec.radii)
    out = {}
    for band, radii in bands.items():
        cols = [c for r in radii for c in by_radius.get(r, [])]
        if cols and len(radii) < len(spec.radii):
            out[band] = _pcs(X[:, cols], n_pcs, seed)
    out["lbp_all"] = _pcs(X, n_pcs, seed)  # a band holding every radius would be lbp_all itself: left out
    if Hpt is not None:
        Xt = lbp_features(Hpt, spec, spec.radii)[0]
        out["lbp_tile"] = _pcs(Xt, n_pcs, seed)
        del Xt
        out["lbp_all_tile"] = np.hstack([out["lbp_all"], out["lbp_tile"]])
    if Up is not None:
        out["uni_tokens"] = _pcs(zscore(Up), n_pcs, seed)
    if Cp is not None:
        out["uni_tile"] = _pcs(zscore(Cp), n_pcs, seed)
    if "uni_tokens" in out and "uni_tile" in out:
        out["uni_tokens_tile"] = np.hstack([out["uni_tokens"], out["uni_tile"]])
    if LBP_BEST in out and UNI_BEST in out:
        out[BOTH] = np.hstack([out[LBP_BEST], out[UNI_BEST]])
    # a descriptor without variation (e.g. the tile when every patch lies in one tile) is left out
    return {k: out[k] for k in DESCRIPTORS if k in out and out[k].shape[1] > 0}, X, by_radius


def one_size(Hc: np.ndarray, Yc: sparse.csr_matrix, cr, cc, n: int, cell_px: int, mpp: float, spec, n_pcs: int,
             n_hvg: int, n_folds: int, block_um: float, seed: int, ks, max_patches: int, n_boot: int, gene_idx=None,
             gene_ids=None, gene_names=None, bands: dict | None = None, cells_per_tile: int | None = None,
             Ht: np.ndarray | None = None, U: np.ndarray | None = None, CLS: np.ndarray | None = None) -> dict:
    """Every descriptor at one patch size (n cells a side). ``Ht``: tiles x bins LBP
    histograms of the tiles (for ``lbp_tile``); ``U``: cells x 1536 UNI2-h token vectors and
    ``CLS``: tiles x 1536 class tokens (for the UNI2-h descriptors); cells are numbered tile
    by tile, ``cells_per_tile`` to a tile. Returns {"rows", "radius", "genes", "partition",
    "genes_vs"} (lists of dicts)."""
    from .cluster import ari, kmeans
    from .relevance import (
        _r2_columns,
        ceiling_of,
        expression_genes,
        ridge_gcv_predict,
        split_half_components,
        zscore_genes,
    )

    out = {"rows": [], "radius": [], "genes": [], "partition": [], "genes_vs": []}
    bands = bands if bands is not None else radius_bands(spec.radii)
    M, pr, pc = patches(cr, cc, n)
    patch_px = n * cell_px
    size = round(n * cell_px * mpp, 6)
    base = {"size_um": size, "cells_per_side": n, "patch_px": patch_px, "n_patches": int(M.shape[0])}
    rng = np.random.default_rng(seed + n)
    if M.shape[0] > max_patches:
        pick = np.sort(rng.choice(M.shape[0], max_patches, replace=False))
        M, pr, pc = M[pick], pr[pick], pc[pick]
    if M.shape[0] < 20:
        return out
    Yp = sparse.csr_matrix(M @ Yc)
    Yp.data = np.round(Yp.data)
    base["molecules_median"] = float(np.median(np.asarray(Yp.sum(axis=1)).ravel()))
    x_um = (pc + 0.5) * patch_px * mpp
    y_um = (pr + 0.5) * patch_px * mpp
    folds = R.spatial_folds(x_um, y_um, block_um, n_folds, seed)
    if folds is None:
        return out
    blocks = R.spatial_blocks(x_um, y_um, block_um)
    base["n_folds"] = int(folds.max()) + 1
    # expression, its two halves and the ceiling
    Z, _idx = expression_genes(Yp.T, n_hvg)
    E = _pcs(Z.astype(np.float32), n_pcs, seed)
    A = Yp.copy()
    A.data = rng.binomial(A.data.astype(np.int64), 0.5).astype(float)
    B = Yp - A
    A.eliminate_zeros()
    B.eliminate_zeros()
    ZB, idx_b = expression_genes(sparse.csr_matrix(B).T, n_hvg)
    ZA = zscore_genes(A, idx_b)
    EB, shared, total = split_half_components(ZA, ZB, n_pcs, seed)
    ceiling = ceiling_of(shared, total)
    ok_c = bool(np.isfinite(ceiling) and ceiling > 0)
    base["r2_ceiling"] = ceiling
    zB, ceil_g = (gene_halves(A, B, gene_idx) if gene_idx is not None and len(gene_idx) else (None, None))
    labels = {k: kmeans(E, k, seed) for k in ks if M.shape[0] >= 2 * k}
    # descriptors
    Hp = sparse_dense(M, Hc)
    W = tile_weights(M, cells_per_tile) if cells_per_tile else None
    Hpt = np.asarray(W @ Ht, np.float32) if (W is not None and Ht is not None) else None
    Up = sparse_dense(M, U) / float(n * n) if U is not None else None
    Cp = np.asarray(W @ CLS) if (W is not None and CLS is not None) else None
    D, X, by_radius = descriptors_at(Hp, spec, bands, n_pcs, seed, Hpt, Up, Cp)
    del Hp, Hpt, Up, Cp
    half_r2, gene_r2 = {}, {}
    for name, P in D.items():
        extractor, context, _label = DESCRIPTORS[name]
        radii = bands.get(name, spec.radii) if extractor in ("fastLBP", "both") else []
        row = dict(base, descriptor=name, extractor=extractor, context=context, radii_px=radii_text(radii),
                   image_um=(size + 2 * max(radii) * mpp) if context == "patch" and radii else np.nan,
                   n_predictors=int(P.shape[1]))
        pred, _ = R.cross_predict(P, E, folds)
        row["r2_full"] = R.r2_scores(E, pred)[0]
        boot = R.block_bootstrap_r2(E, pred, blocks, n_boot, seed)
        row["r2_full_ci_low"] = float(np.nanpercentile(boot, 2.5)) if boot.size else np.nan
        row["r2_full_ci_high"] = float(np.nanpercentile(boot, 97.5)) if boot.size else np.nan
        ph, _ = R.cross_predict(P, EB, folds)
        row["r2_half"] = half_r2[name] = R.r2_scores(EB, ph)[0]
        row["fraction"] = row["r2_half"] / ceiling if ok_c else np.nan
        frac = R.fold_r2(EB, ph, folds) / ceiling if ok_c else np.array([np.nan])
        row["fraction_se"] = (float(np.nanstd(frac, ddof=1) / math.sqrt(np.isfinite(frac).sum()))
                              if np.isfinite(frac).sum() > 1 else np.nan)
        if name in CLUSTERED:
            for k, lab in labels.items():
                row[f"ari_k{k}"] = ari(kmeans(P, k, seed), lab)
        if zB is not None:
            r2g = gene_r2[name] = _r2_columns(zB, ridge_gcv_predict(P, zB, folds))
            row.update(_gene_summary(r2g, ceil_g))
            for g in range(len(gene_idx)):
                c = ceil_g[g]
                out["genes"].append({"size_um": size, "descriptor": name,
                                     "gene_id": gene_ids[g] if gene_ids is not None else gene_idx[g],
                                     "gene_name": gene_names[g] if gene_names is not None else "", "r2_half": r2g[g],
                                     "ceiling": c,
                                     "fraction": r2g[g] / c if np.isfinite(c) and c >= MIN_GENE_CEILING else np.nan})
        out["rows"].append(row)
    # every radius alone (LBP of the patch)
    for r in spec.radii:
        cols = by_radius.get(r, [])
        if not cols:
            continue
        Pr = _pcs(X[:, cols], min(n_pcs, len(cols)), seed)
        if Pr.shape[1] == 0:
            continue
        pr_, _ = R.cross_predict(Pr, EB, folds)
        r2r = R.r2_scores(EB, pr_)[0]
        out["radius"].append({"size_um": size, "radius_px": r, "radius_um": r * mpp, "r2_half": r2r,
                              "r2_ceiling": ceiling, "fraction": r2r / ceiling if ok_c else np.nan})
    # LBP against UNI2-h
    if BOTH in half_r2:
        Lr, Ur, Jr = half_r2[LBP_BEST], half_r2[UNI_BEST], half_r2[BOTH]
        part = {"size_um": size, "lbp": LBP_BEST, "uni2h": UNI_BEST, "r2_ceiling": ceiling, "r2_lbp": Lr, "r2_uni2h": Ur,
                "r2_joint": Jr, "only_lbp": Jr - Ur, "shared": Lr + Ur - Jr, "only_uni2h": Jr - Lr}
        for key in ("lbp", "uni2h", "joint", "only_lbp", "shared", "only_uni2h"):
            src = f"r2_{key}" if key in ("lbp", "uni2h", "joint") else key
            part[f"share_{key}"] = part[src] / ceiling if ok_c else np.nan
        if BOTH in gene_r2:
            gl, gu, gj = gene_r2[LBP_BEST], gene_r2[UNI_BEST], gene_r2[BOTH]
            measured = np.isfinite(ceil_g) & (ceil_g >= MIN_GENE_CEILING)
            part["genes_compared"] = int(measured.sum())
            part["genes_lbp_at_least_uni2h"] = int((measured & (gl >= gu)).sum())
            part["genes_lbp_adds"] = int((measured & ((gj - gu) >= LBP_ADDS * np.where(measured, ceil_g, np.inf))).sum())
            for g in range(len(gene_idx)):
                c = ceil_g[g]
                m = bool(measured[g])
                out["genes_vs"].append({
                    "size_um": size, "gene_id": gene_ids[g] if gene_ids is not None else gene_idx[g],
                    "gene_name": gene_names[g] if gene_names is not None else "", "ceiling": c, "r2_lbp": gl[g],
                    "r2_uni2h": gu[g], "r2_joint": gj[g], "only_lbp": gj[g] - gu[g], "shared": gl[g] + gu[g] - gj[g],
                    "only_uni2h": gj[g] - gl[g], "share_lbp": gl[g] / c if m else np.nan,
                    "share_uni2h": gu[g] / c if m else np.nan, "share_only_lbp": (gj[g] - gu[g]) / c if m else np.nan})
        out["partition"].append(part)
    return out


def small_vs_large(genes: pd.DataFrame, small_max_um: float = 32.0, large_min_um: float = 176.0) -> pd.DataFrame:
    """Per descriptor and gene: mean fraction over the small sizes (<= ``small_max_um``) where
    the gene's ceiling reaches the minimum, and over the large ones (>= ``large_min_um``), for
    genes measured at least at half of the small sizes; ``difference`` = small - large
    (positive: the gene is predicted better, relative to what its molecules allow, with small
    patches)."""
    cols = ["descriptor", "gene_id", "gene_name", "fraction_small", "fraction_large", "difference", "ceiling_small"]
    if genes is None or genes.empty:
        return pd.DataFrame(columns=cols)
    if "descriptor" not in genes:
        genes = genes.assign(descriptor="lbp_all")
    small = genes[genes["size_um"] <= small_max_um]
    large = genes[genes["size_um"] >= large_min_um]
    if small.empty or large.empty:
        return pd.DataFrame(columns=cols)
    measured = small.groupby(["descriptor", "gene_id"])["fraction"].apply(lambda f: f.notna().mean() >= 0.5)
    s = small.groupby(["descriptor", "gene_id", "gene_name"]).agg(fraction_small=("fraction", "mean"),
                                                                  ceiling_small=("ceiling", "mean"))
    lg = large.groupby(["descriptor", "gene_id", "gene_name"]).agg(fraction_large=("fraction", "mean"))
    out = s.join(lg).reset_index()
    keep = [bool(measured.get((d, g), False)) for d, g in zip(out["descriptor"], out["gene_id"])]
    out = out[np.asarray(keep, bool)].copy()
    out["difference"] = out["fraction_small"] - out["fraction_large"]
    order = {d: i for i, d in enumerate(DESCRIPTORS)}
    out = out.assign(_o=out["descriptor"].map(order)).sort_values(["_o", "difference"], ascending=[True, False])
    return out[cols].reset_index(drop=True)


def sweet_spot(table: pd.DataFrame) -> dict:
    """The smallest size whose fraction is within one standard error of the largest (of one
    descriptor's rows)."""
    t = table.dropna(subset=["fraction"])
    if t.empty:
        return {}
    best = t.loc[t["fraction"].idxmax()]
    se = float(best["fraction_se"]) if np.isfinite(best.get("fraction_se", np.nan)) else 0.0
    ok = t[t["fraction"] >= best["fraction"] - se].sort_values("size_um")
    pick = ok.iloc[0]
    return {"best_size_um": float(best["size_um"]), "best_fraction": float(best["fraction"]),
            "sweet_spot_um": float(pick["size_um"]), "sweet_spot_fraction": float(pick["fraction"]),
            "rule": "smallest size with fraction >= the largest fraction - its standard error over the folds"}


def sweet_spots(table: pd.DataFrame) -> dict:
    """{descriptor: sweet spot} for every descriptor of the table."""
    if table is None or table.empty or "descriptor" not in table:
        return {}
    return {d: sweet_spot(g) for d, g in table.groupby("descriptor", sort=False)}
