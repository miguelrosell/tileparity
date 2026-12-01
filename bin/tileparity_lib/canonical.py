"""Optional (``--cca``): canonical correlation analysis (CCA; Hotelling 1936) of the views of one
slide, to take apart, axis by axis, what UNI2-h and LBP share and what each predicts of the
expression, and to check the R^2 partition of ``--relevance`` by a second route.

What CCA does. Two tables describe the same tiles: X (n tiles x p columns, e.g. the 50
principal components of UNI2-h) and Y (n x q, e.g. the 50 components of LBP). CCA looks for a
weighted sum of X's columns, u1 = X a1, and one of Y's, v1 = Y b1, whose correlation over the
tiles, rho1, is as large as possible; then for u2, v2, uncorrelated with u1 and v1, with the
next largest correlation; and so on up to min(p, q) pairs. Each pair (u_k, v_k) is an *axis*
along which the two tables vary together; rho_k says how alike the two tables are along it
(1: the same, 0: unrelated). Within one table the variates u_1, u_2, ... are uncorrelated, so
they split the table's space into independent directions. Computed here from the singular
value decomposition of the product of the two tables' orthonormal bases (Bjorck & Golub 1973):
its singular values are the canonical correlations.

What is computed (set ``keep``, the components of the clustering: 50 per view):

1. UNI2-h against LBP (no expression): rho_k in sample, cross-validated (weights fitted on
   the training tiles of a spatial fold, correlation of the held-out tiles' variates, pooled
   over the folds) and under the spatial null (UNI2-h's map moved over the tile grid, as the
   null of ``--relevance``). In-sample canonical correlations are biased upwards (with 50 and
   50 columns and a few thousand tiles, unrelated tables already give rho1 around 0.3); the
   cross-validated ones are not.
2. The expression carried by every UNI2-h/LBP axis: on the training tiles of every fold, the
   expression's components regressed (least squares) on every variate alone; R^2 of the held-out
   tiles per axis and cumulative (the variates are uncorrelated on the training tiles, so the
   prediction from the first k variates is the sum of the single predictions). This takes the
   R^2 of each view apart axis by axis, ordered from the most shared to the least shared axis,
   without subtracting R^2 values.
3. Each view against the expression, and *partial* CCA: the view against the expression after
   both are cleared of what the other view predicts (residuals of a least-squares regression
   on the other view's components, fitted on the training tiles). Partial CCA is the
   multivariate, testable form of 'only UNI2-h' and 'only LBP' (fractions [a] and [c] of
   variation partitioning, Borcard et al. 1992; Legendre 2008).
4. 'Only' parts computed two ways: by subtraction, R^2(both) - R^2(other view) (ridge,
   cross-validated, as ``--relevance``), and directly, as the R^2 of the expression left over
   after the other view, predicted from what is left of the view (ridge), times the share of
   the expression left over. With least squares the two are identical (Frisch-Waugh-Lovell
   theorem: the increase in R^2 when a set of predictors is added is the squared semipartial
   correlation of that set), in sample and, fold by fold, out of sample too; so the
   cross-validated least-squares value (0.7.4, ``cv_least_squares``) is the reference both
   routes reduce to without a penalty, and a gap between the two ridge routes comes from the
   penalty (the second route mixes least squares and ridge), not from subtracting R^2 values.
5. Genes of the axes: the correlation of every gene (z-scores of the most variable genes) with
   the in-sample variates of the first shared axes (UNI2-h side) and of the first partial axes
   (expression side), so that every axis can be named.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import redundancy as R

ANALYSES = {
    "uni_lbp": "UNI2-h against LBP (image against image)",
    "uni_expression": "UNI2-h against expression",
    "lbp_expression": "LBP against expression",
    "uni_expression_beyond_lbp": "UNI2-h against expression, both cleared of LBP (partial CCA)",
    "lbp_expression_beyond_uni": "LBP against expression, both cleared of UNI2-h (partial CCA)",
}
# r2_a_*: the expression predicted from the first table's variates (UNI2-h for uni_*, LBP for lbp_*); r2_b_*: from
# the second table's (LBP, only for uni_lbp). With a partial analysis, the share of the expression's whole variation
# that the axis adds beyond the other view.
AXIS_COLUMNS = ["analysis", "axis", "rho_in_sample", "rho_cv", "rho_null_mean", "rho_null_p95", "p_null", "null_n",
                "r2_a_axis", "r2_a_cumulative", "r2_b_axis", "r2_b_cumulative"]
PART_COLUMNS = ["part", "view", "given", "by_subtraction", "by_residuals", "cv_least_squares", "in_sample_subtraction",
                "in_sample_residuals"]
GENE_COLUMNS = ["analysis", "axis", "side", "sign", "rank", "gene_id", "gene_name", "correlation"]


# ---- CCA ------------------------------------------------------------------------------------------------------
def cca_fit(X: np.ndarray, Y: np.ndarray, tol: float = 1e-9):
    """Canonical correlation analysis of the columns of X (n x p) and Y (n x q).

    Returns (rho, A, B, mx, my): rho (m,) the canonical correlations in decreasing order
    (m = min of the two ranks), A (p x m) and B (q x m) the weights, mx and my the column
    means; the variates (X - mx) @ A and (Y - my) @ B have unit variance (ddof 1), are
    uncorrelated within each table and corr(u_k, v_k) = rho_k."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    n = X.shape[0]
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    Ux, sx, Vxt = np.linalg.svd(X - mx, full_matrices=False)
    Uy, sy, Vyt = np.linalg.svd(Y - my, full_matrices=False)
    kx = sx > tol * (sx[0] if sx.size else 1.0)
    ky = sy > tol * (sy[0] if sy.size else 1.0)
    Ux, sx, Vx = Ux[:, kx], sx[kx], Vxt[kx].T
    Uy, sy, Vy = Uy[:, ky], sy[ky], Vyt[ky].T
    if Ux.shape[1] == 0 or Uy.shape[1] == 0 or n < 3:
        return np.zeros(0), np.zeros((X.shape[1], 0)), np.zeros((Y.shape[1], 0)), mx, my
    P, rho, Qt = np.linalg.svd(Ux.T @ Uy, full_matrices=False)
    scale = np.sqrt(n - 1.0)
    A = Vx @ (P / sx[:, None]) * scale
    B = Vy @ (Qt.T / sy[:, None]) * scale
    return np.clip(rho, 0.0, 1.0), A, B, mx, my


def residualise(Z_train: np.ndarray, Z_test: np.ndarray, X_train: np.ndarray, X_test: np.ndarray):
    """What is left of X once Z is removed by least squares fitted on the training rows:
    (residuals of the training rows, residuals of the test rows)."""
    mz, mx = Z_train.mean(axis=0), X_train.mean(axis=0)
    beta = np.linalg.lstsq(Z_train - mz, X_train - mx, rcond=None)[0]
    return (X_train - mx) - (Z_train - mz) @ beta, (X_test - mx) - (Z_test - mz) @ beta


def cv_correlations(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, Z: np.ndarray | None = None) -> np.ndarray:
    """Cross-validated canonical correlations (partial on Z when given): in every fold, the
    weights come from the training tiles and are applied to the held-out tiles; axis k is the
    k-th largest training correlation; the held-out variates of every fold are centred and
    their correlation is pooled over the folds."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    suv = suu = svv = None
    m = None
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if tr.sum() < 3 or te.sum() < 2:
            continue
        Xtr, Xte, Ytr, Yte = X[tr], X[te], Y[tr], Y[te]
        if Z is not None:
            Xtr, Xte = residualise(Z[tr], Z[te], Xtr, Xte)
            Ytr, Yte = residualise(Z[tr], Z[te], Ytr, Yte)
        _rho, A, B, mx, my = cca_fit(Xtr, Ytr)
        U = (Xte - mx) @ A
        V = (Yte - my) @ B
        U -= U.mean(axis=0)
        V -= V.mean(axis=0)
        k = U.shape[1]
        if m is None or k < m:
            m = k
            suv = np.zeros(k) if suv is None else suv[:k]
            suu = np.zeros(k) if suu is None else suu[:k]
            svv = np.zeros(k) if svv is None else svv[:k]
        suv += (U[:, :m] * V[:, :m]).sum(axis=0)
        suu += (U[:, :m] ** 2).sum(axis=0)
        svv += (V[:, :m] ** 2).sum(axis=0)
    if m is None:
        return np.zeros(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((suu > 0) & (svv > 0), suv / np.sqrt(suu * svv), np.nan)


def null_correlations(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, partners, Z: np.ndarray | None = None
                      ) -> np.ndarray:
    """Cross-validated canonical correlations with X's map moved over the tile grid (one row
    per null realization; Y and Z stay in place; see :func:`redundancy.null_r2`)."""
    rows = []
    for partner in partners:
        ok = np.flatnonzero(partner >= 0)
        f = folds[ok]
        if len(np.unique(f)) < 2:
            continue
        rows.append(cv_correlations(X[partner[ok]], Y[ok], f, None if Z is None else Z[ok]))
    if not rows:
        return np.zeros((0, 0))
    m = min(len(r) for r in rows)
    return np.vstack([r[:m] for r in rows])


def axis_table(name: str, rho_in: np.ndarray, rho_cv: np.ndarray, null: np.ndarray) -> pd.DataFrame:
    """One row per axis: the three canonical correlations and the null's mean, 95th percentile
    and p-value ((1 + realizations at least as high) / (1 + realizations))."""
    m = len(rho_cv)
    out = pd.DataFrame({"analysis": name, "axis": np.arange(1, m + 1), "rho_in_sample": np.r_[rho_in, [np.nan] * m][:m],
                        "rho_cv": rho_cv})
    if null.size and null.shape[1]:
        k = min(m, null.shape[1])
        nm = np.full(m, np.nan)
        p95 = np.full(m, np.nan)
        p = np.full(m, np.nan)
        nm[:k] = null[:, :k].mean(axis=0)
        p95[:k] = np.percentile(null[:, :k], 95, axis=0)
        p[:k] = (1 + (null[:, :k] >= rho_cv[:k][None, :]).sum(axis=0)) / (1 + null.shape[0])
        out["rho_null_mean"], out["rho_null_p95"], out["p_null"] = nm, p95, p
        out["null_n"] = int(null.shape[0])
    else:
        out["rho_null_mean"] = out["rho_null_p95"] = out["p_null"] = np.nan
        out["null_n"] = 0
    return out


def axes_above_chance(table: pd.DataFrame, alpha: float = 0.05) -> int:
    """Leading axes whose cross-validated correlation beats the null (p < alpha), counted
    until the first that does not."""
    n = 0
    for p in table.sort_values("axis")["p_null"]:
        if np.isfinite(p) and p < alpha:
            n += 1
        else:
            break
    return n


# ---- the expression carried by every axis ------------------------------------------------------------------------
def axis_r2(X: np.ndarray, Y: np.ndarray, E: np.ndarray, folds: np.ndarray, Z: np.ndarray | None = None,
            sides=("a", "b")) -> dict:
    """CCA of X and Y on the training tiles of every fold (both cleared of Z first, by least
    squares on the training tiles, when Z is given); the expression E (cleared of Z too)
    predicted on the held-out tiles from every variate alone (least squares on the training
    tiles). Returns, for every side in ``sides`` ("a": X's variates, "b": Y's), per axis k the
    R^2 of E from variate k alone (``<side>_axis``) and from the first k variates together
    (``<side>_cumulative``; the variates are uncorrelated on the training tiles, so that
    prediction is the sum of the single ones). R^2 is a share of E's whole variation (sums of
    squares around the mean of all tiles, as :func:`redundancy.r2_scores`), pooled over the
    folds; with Z it is the share of E's whole variation that the axis adds beyond Z."""
    X, Y, E = np.asarray(X, float), np.asarray(Y, float), np.asarray(E, float)
    sst = float(((E - E.mean(axis=0)) ** 2).sum())
    acc: dict = {}
    base = 0.0
    m = None
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if tr.sum() < 3 or te.sum() < 1:
            continue
        Xtr, Xte, Ytr, Yte = X[tr], X[te], Y[tr], Y[te]
        if Z is not None:
            Xtr, Xte = residualise(Z[tr], Z[te], Xtr, Xte)
            Ytr, Yte = residualise(Z[tr], Z[te], Ytr, Yte)
            Ttr, Tte = residualise(Z[tr], Z[te], E[tr], E[te])
        else:
            me = E[tr].mean(axis=0)
            Ttr, Tte = E[tr] - me, E[te] - me
        _rho, A, B, mx, my = cca_fit(Xtr, Ytr)
        k = A.shape[1]
        dd = float((Tte**2).sum())
        res = {}
        for side in sides:
            W, M_, dtr, dte = (A, mx, Xtr, Xte) if side == "a" else (B, my, Ytr, Yte)
            Utr = (dtr - M_) @ W
            Ute = (dte - M_) @ W
            coef = (Utr.T @ Ttr) / np.maximum((Utr**2).sum(axis=0), 1e-12)[:, None]  # axis x E columns
            single = dd - 2 * np.einsum("ik,iq,kq->k", Ute, Tte, coef) + (Ute**2).sum(axis=0) * (coef**2).sum(axis=1)
            Rm = Tte.copy()
            cum = np.empty(k)
            for j in range(k):
                Rm -= np.outer(Ute[:, j], coef[j])
                cum[j] = float((Rm**2).sum())
            res[f"{side}_axis"], res[f"{side}_cumulative"] = single, cum
        if m is None or k < m:
            m = k
            acc = {key: (acc[key][:k] if key in acc else np.zeros(k)) for key in res}
        for key, v in res.items():
            acc[key] += v[:m]
        base += dd
    keys = [f"{s}_{t}" for s in sides for t in ("axis", "cumulative")]
    if m is None or sst <= 0:
        return {key: np.zeros(0) for key in keys}
    if Z is None:
        return {key: 1 - v / sst for key, v in acc.items()}
    return {key: (base - v) / sst for key, v in acc.items()}


# ---- 'only' parts two ways ---------------------------------------------------------------------------------------
def cv_r2_least_squares(P: np.ndarray, E: np.ndarray, folds: np.ndarray) -> float:
    """Cross-validated R^2 of E from P by least squares (with intercept), as a share of E's whole
    variation: no penalty, the reference both routes of :func:`only_two_ways` reduce to."""
    P, E = np.asarray(P, float), np.asarray(E, float)
    pred = np.zeros_like(E)
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        b = np.linalg.lstsq(np.hstack([np.ones((int(tr.sum()), 1)), P[tr]]), E[tr], rcond=None)[0]
        pred[te] = np.hstack([np.ones((int(te.sum()), 1)), P[te]]) @ b
    return R.r2_scores(E, pred)[0]


def only_two_ways(X: np.ndarray, Z: np.ndarray, E: np.ndarray, folds: np.ndarray) -> dict:
    """What X predicts of E beyond Z, two ways, cross-validated with the same folds:
    ``by_subtraction`` = R^2(X and Z) - R^2(Z) (ridge, as ``--relevance``);
    ``by_residuals`` = the R^2 of E's residual on Z predicted from X's residual on Z (ridge on
    the training tiles, residuals by least squares on the training tiles), times the share of
    E's variation that the residual keeps.
    ``cv_least_squares``: both routes with least squares throughout, cross-validated. Then they
    are the same number even out of sample: in every fold the joint least-squares fit predicts the
    held-out tiles exactly as the fit on residuals does (Frisch-Waugh-Lovell), so the routes can
    only differ through the penalty. A gap between ``by_subtraction`` and ``by_residuals`` comes
    from the mix of least squares and ridge in the second route (its baseline, Z by least
    squares, is weaker out of sample than Z by ridge), not from the subtraction. The in-sample
    least-squares values of both routes (equal) are given as a check of the computation."""
    from sklearn.linear_model import RidgeCV

    X, Z, E = np.asarray(X, float), np.asarray(Z, float), np.asarray(E, float)
    sst = float(((E - E.mean(axis=0)) ** 2).sum())
    pXZ, _ = R.cross_predict(np.hstack([X, Z]), E, folds)
    pZ, _ = R.cross_predict(Z, E, folds)
    by_sub = R.r2_scores(E, pXZ)[0] - R.r2_scores(E, pZ)[0]
    gained = 0.0
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        Etr, Ete = residualise(Z[tr], Z[te], E[tr], E[te])
        Xtr, Xte = residualise(Z[tr], Z[te], X[tr], X[te])
        model = RidgeCV(alphas=R.ALPHAS).fit(Xtr, Etr)
        pred = model.predict(Xte)
        gained += float((Ete**2).sum() - ((Ete - pred) ** 2).sum())
    by_res = gained / sst if sst > 0 else np.nan

    def ols_r2(P):
        P1 = np.hstack([np.ones((len(P), 1)), P])
        fit = P1 @ np.linalg.lstsq(P1, E, rcond=None)[0]
        return 1 - float(((E - fit) ** 2).sum()) / sst

    in_sub = ols_r2(np.hstack([X, Z])) - ols_r2(Z)
    Er, _ = residualise(Z, Z[:1], E, E[:1])
    Xr, _ = residualise(Z, Z[:1], X, X[:1])
    fit = Xr @ np.linalg.lstsq(Xr, Er, rcond=None)[0]
    in_res = (float((Er**2).sum()) - float(((Er - fit) ** 2).sum())) / sst
    cv_ls = cv_r2_least_squares(np.hstack([X, Z]), E, folds) - cv_r2_least_squares(Z, E, folds)
    return {"by_subtraction": float(by_sub), "by_residuals": float(by_res), "cv_least_squares": float(cv_ls),
            "in_sample_subtraction": float(in_sub), "in_sample_residuals": float(in_res)}


# ---- in-sample axes (maps and genes) -----------------------------------------------------------------------------
def axes_in_sample(X: np.ndarray, Y: np.ndarray, Z: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rho, U, V): canonical correlations and variates of all tiles (partial on Z when given),
    each pair signed so that its two variates correlate positively."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if Z is not None:
        X, _ = residualise(Z, Z[:1], X, X[:1])
        Y, _ = residualise(Z, Z[:1], Y, Y[:1])
    rho, A, B, mx, my = cca_fit(X, Y)
    return rho, (X - mx) @ A, (Y - my) @ B


def orient(U: np.ndarray, V: np.ndarray, G: np.ndarray, side: str = "v") -> tuple[np.ndarray, np.ndarray]:
    """Flip every pair (both variates) so that the gene most correlated with it (with the
    chosen side's variate) correlates positively: signs are arbitrary in CCA."""
    U, V = U.copy(), V.copy()
    ref = V if side == "v" else U
    for k in range(ref.shape[1]):
        c = gene_correlations(ref[:, k], G)
        if c.size and np.isfinite(c).any() and c[np.nanargmax(np.abs(c))] < 0:
            U[:, k] *= -1
            V[:, k] *= -1
    return U, V


def gene_correlations(variate: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Pearson correlation of every column of G (tiles x genes) with ``variate``."""
    v = np.asarray(variate, float) - np.mean(variate)
    Gc = np.asarray(G, float) - np.asarray(G, float).mean(axis=0)
    den = np.sqrt((Gc**2).sum(axis=0) * float((v**2).sum()))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (Gc * v[:, None]).sum(axis=0) / den, np.nan)


def top_genes(variate: np.ndarray, G: np.ndarray, gene_ids, gene_names, analysis: str, axis: int, side: str,
              n: int = 25) -> list[dict]:
    """The ``n`` genes most positively and most negatively correlated with a variate."""
    c = gene_correlations(variate, G)
    order = np.argsort(-np.nan_to_num(c, nan=-np.inf))
    rows = []
    for sign, idx in (("+", order[:n]), ("-", np.argsort(np.nan_to_num(c, nan=np.inf))[:n])):
        for rank, g in enumerate(idx, 1):
            if not np.isfinite(c[g]) or (sign == "+" and c[g] <= 0) or (sign == "-" and c[g] >= 0):
                continue
            rows.append({"analysis": analysis, "axis": axis, "side": side, "sign": sign, "rank": rank,
                         "gene_id": gene_ids[g], "gene_name": gene_names[g], "correlation": float(c[g])})
    return rows


# ---- everything for one slide ------------------------------------------------------------------------------------
def run(scores: dict, tiles: pd.DataFrame, mpp: float | None, view_a: str = "UNI2H_RGB", view_b: str = "LBP_RGB",
        genes: tuple | None = None, n_folds: int = 5, block_um: float = 1000.0, seed: int = 0, null_shifts: int = 20,
        n_axes_genes: int = 3, n_top_genes: int = 25, log=None) -> dict:
    """The whole analysis of one tile set. ``scores``: {view: tiles x components} with
    EXPRESSION, ``view_a`` and ``view_b``; ``genes``: (tiles x genes z-scores, ids, names) or
    None. Returns {"axes", "parts", "genes", "tiles", "info"} or {"info"} with the reason it
    could not run."""
    info = {"n_tiles": int(len(tiles)), "view_a": view_a, "view_b": view_b}
    for v in ("EXPRESSION", view_a, view_b):
        if v not in scores or scores[v].shape[1] == 0:
            info["status"] = f"not computed: no {v} in this set"
            return {"info": info}
    E, A_, B_ = (np.asarray(scores[v], float) for v in ("EXPRESSION", view_a, view_b))
    x, y, unit = R.tile_centres_um(tiles, mpp)
    block = block_um if unit == "um" else max(1.0, round(block_um / 112.0))
    folds = R.spatial_folds(x, y, block, n_folds, seed)
    if folds is None:
        info["status"] = f"not computed: the tiles fit in fewer than 2 blocks of {block:g} {unit}"
        return {"info": info}
    info.update({"n_folds": int(folds.max()) + 1, "block": float(block), "block_unit": unit,
                 "components": {v: int(scores[v].shape[1]) for v in ("EXPRESSION", view_a, view_b)}})
    partners, info["null"] = R.null_partners(tiles, null_shifts, seed)
    partners = partners[:null_shifts]

    def analysis(name, X, Y, Z=None):
        rho_in = axes_in_sample(X, Y, Z)[0]
        rho_cv = cv_correlations(X, Y, folds, Z)
        null = null_correlations(X, Y, folds, partners, Z) if partners else np.zeros((0, 0))
        if log:
            log.info("cca %s: rho_cv %s", name, np.round(rho_cv[:5], 3).tolist())
        return axis_table(name, rho_in, rho_cv, null)

    specs = [("uni_lbp", A_, B_, None, ("a", "b")), ("uni_expression", A_, E, None, ("a",)),
             ("lbp_expression", B_, E, None, ("a",)), ("uni_expression_beyond_lbp", A_, E, B_, ("a",)),
             ("lbp_expression_beyond_uni", B_, E, A_, ("a",))]
    tables = []
    for name, X, Y, Z, sides in specs:
        t = analysis(name, X, Y, Z)
        r2 = axis_r2(X, Y, E, folds, Z, sides)
        m = len(t)
        for key, v_ in r2.items():
            v = np.full(m, np.nan)
            k = min(m, len(v_))
            v[:k] = v_[:k]
            t[f"r2_{key}"] = v
        tables.append(t)
    axes = pd.concat(tables, ignore_index=True)
    for c in AXIS_COLUMNS:
        if c not in axes:
            axes[c] = np.nan
    axes = axes[AXIS_COLUMNS]

    # 'only' parts two ways, and the shared part
    pa, _ = R.cross_predict(A_, E, folds)
    pb, _ = R.cross_predict(B_, E, folds)
    r2a, r2b = R.r2_scores(E, pa)[0], R.r2_scores(E, pb)[0]
    lsa, lsb = cv_r2_least_squares(A_, E, folds), cv_r2_least_squares(B_, E, folds)
    oa, ob = only_two_ways(A_, B_, E, folds), only_two_ways(B_, A_, E, folds)
    parts = pd.DataFrame([
        {"part": "only", "view": view_a, "given": view_b, **oa},
        {"part": "only", "view": view_b, "given": view_a, **ob},
        {"part": "shared", "view": f"{view_a} and {view_b}", "given": "",
         "by_subtraction": r2a - oa["by_subtraction"], "by_residuals": r2a - oa["by_residuals"],
         "cv_least_squares": lsa - oa["cv_least_squares"], "in_sample_subtraction": np.nan,
         "in_sample_residuals": np.nan},
        {"part": "alone", "view": view_a, "given": "", "by_subtraction": r2a, "by_residuals": r2a,
         "cv_least_squares": lsa, "in_sample_subtraction": np.nan, "in_sample_residuals": np.nan},
        {"part": "alone", "view": view_b, "given": "", "by_subtraction": r2b, "by_residuals": r2b,
         "cv_least_squares": lsb, "in_sample_subtraction": np.nan, "in_sample_residuals": np.nan},
    ])[PART_COLUMNS]

    # in-sample axes for the maps and the genes
    rho_ab, U_ab, V_ab = axes_in_sample(A_, B_)
    rho_p, U_p, V_p = axes_in_sample(A_, E, B_)
    gene_rows = []
    if genes is not None:
        G, ids, names = genes
        U_ab, V_ab = orient(U_ab, V_ab, G, side="u")
        U_p, V_p = orient(U_p, V_p, G, side="v")
        for k in range(min(n_axes_genes, U_ab.shape[1])):
            gene_rows += top_genes(U_ab[:, k], G, ids, names, "uni_lbp", k + 1, "UNI2-h variate", n_top_genes)
        for k in range(min(n_axes_genes, V_p.shape[1])):
            gene_rows += top_genes(V_p[:, k], G, ids, names, "uni_expression_beyond_lbp", k + 1,
                                   "expression variate", n_top_genes)
    genes_table = pd.DataFrame(gene_rows, columns=GENE_COLUMNS)

    # per tile: expression components, their cross-validated predictions, the axes
    per_tile = pd.DataFrame({"tile_id": tiles["tile_id"].to_numpy()})
    n_show = min(5, E.shape[1])
    for j in range(n_show):
        per_tile[f"expression_pc{j + 1}"] = E[:, j]
        per_tile[f"expression_pc{j + 1}_from_{view_a}"] = pa[:, j]
        per_tile[f"expression_pc{j + 1}_from_{view_b}"] = pb[:, j]
    for k in range(min(3, U_ab.shape[1])):
        per_tile[f"shared_axis{k + 1}_{view_a}"] = U_ab[:, k]
        per_tile[f"shared_axis{k + 1}_{view_b}"] = V_ab[:, k]
    for k in range(min(3, U_p.shape[1])):
        per_tile[f"beyond_axis{k + 1}_{view_a}"] = U_p[:, k]
        per_tile[f"beyond_axis{k + 1}_expression"] = V_p[:, k]
    pc_r2 = {view_a: R.r2_scores(E, pa)[1][:n_show].tolist(), view_b: R.r2_scores(E, pb)[1][:n_show].tolist()}

    info["status"] = "computed"
    info["axes_above_chance"] = {name: axes_above_chance(axes[axes["analysis"] == name]) for name in ANALYSES}
    info["r2"] = {view_a: float(r2a), view_b: float(r2b)}
    info["pc_r2"] = pc_r2
    info["rho_in_sample_first"] = {"uni_lbp": rho_ab[:5].round(4).tolist(),
                                   "uni_expression_beyond_lbp": rho_p[:5].round(4).tolist()}
    return {"axes": axes, "parts": parts, "genes": genes_table, "tiles": per_tile, "info": info,
            "arrays": {"E": E, "pa": pa, "pb": pb, "U_ab": U_ab, "V_ab": V_ab, "U_p": U_p, "V_p": V_p}}
