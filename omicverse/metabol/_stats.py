r"""Univariate statistics for metabolomics differential analysis.

Provides the same interface for t-test, Wilcoxon, and moderated
(limma-style) tests, operating on an AnnData with a two-group factor
in ``adata.obs['group']`` (or a configurable column). Returns a
``pd.DataFrame`` indexed by metabolite with columns:

    stat       test statistic
    pvalue     raw p-value
    padj       BH-FDR adjusted p-value
    log2fc     log2 fold-change (group_a / group_b)
    mean_a     mean intensity in group_a
    mean_b     mean intensity in group_b

This keeps the output schema aligned with omicverse's existing
``pyDEG`` so downstream plotting (volcano, heatmap) can consume both.
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import stats

from ._utils import bh_fdr as _bh_fdr

from .._registry import register_function


TestMethod = Literal["t", "welch_t", "wilcoxon", "limma"]
ANOVAMethod = Literal["welch_anova", "anova", "kruskal"]


@register_function(
    aliases=[
        'differential',
        '代谢物差异分析',
        'welch_t',
        'limma_metabol',
    ],
    category='metabolomics',
    description='Per-metabolite univariate two-group test (Welch t / Student t / Wilcoxon / limma-moderated) with BH-FDR. Matches pyDEG output schema.',
    examples=[
        "ov.metabol.differential(adata, group_col='group', group_a='case', group_b='control', method='welch_t')",
    ],
    related=[
        'metabol.volcano',
        'metabol.msea_ora',
    ],
)
def differential(
    adata: AnnData,
    *,
    group_col: str = "group",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    method: TestMethod = "welch_t",
    layer: Optional[str] = None,
    log_transformed: bool = True,
) -> pd.DataFrame:
    """Run a univariate two-group test across all metabolites.

    Parameters
    ----------
    group_col
        Name of the factor column in ``adata.obs``.
    group_a, group_b
        Which two values of ``group_col`` to contrast. When ``None``,
        the first two unique values are used. ``log2fc`` is reported
        as ``group_a / group_b``.
    method
        - ``"welch_t"`` (default) — Welch's t-test; handles unequal
          variances. The MetaboAnalyst default.
        - ``"t"`` — Student's t (equal-variance).
        - ``"wilcoxon"`` — Mann-Whitney U; non-parametric.
        - ``"limma"`` — empirical-Bayes moderated t (Smyth 2004), computed
          by :mod:`pylimma` (``lm_fit`` + ``ebayes``, the same limma port
          pyDEG uses) on a ``~ group`` design restricted to the two groups.
          Missing values are handled as limma does: each metabolite is fit
          on its observed samples with its own residual df, and the prior
          is fitted as limma >= 3.62 does (unequal df when values are
          missing). A metabolite with no observation in one group gets
          ``NaN`` and is left out of the BH adjustment; one with no residual
          df (one observation per group) is tested with the prior variance
          alone; a zero-variance metabolite with equal means gets
          ``stat = 0`` and ``pvalue = 1``.
    layer
        AnnData layer holding the values to test. Default ``None`` =
        use ``adata.X`` (which the pyMetabo pipeline leaves normalized
        and transformed).
    log_transformed
        If True (default), data are assumed already log-transformed and
        ``log2fc = mean_a - mean_b`` (difference of logs). If False,
        the fold-change is computed as ``log2(mean_a/mean_b)`` on the
        raw scale.

    Returns
    -------
    pd.DataFrame
        Indexed by metabolite (``adata.var_names``) with columns
        ``stat``, ``pvalue``, ``padj``, ``log2fc``, ``mean_a``,
        ``mean_b``.
    """
    if group_col not in adata.obs.columns:
        raise KeyError(f"adata.obs has no column {group_col!r}")
    groups = adata.obs[group_col].astype(str).to_numpy()
    if group_a is None or group_b is None:
        unique = pd.unique(adata.obs[group_col])
        if len(unique) < 2:
            raise ValueError(
                f"{group_col!r} has fewer than 2 unique values: {list(unique)}"
            )
        group_a = group_a or str(unique[0])
        group_b = group_b or str(unique[1])

    mask_a = groups == group_a
    mask_b = groups == group_b
    if mask_a.sum() < 2 or mask_b.sum() < 2:
        raise ValueError(
            f"Groups need ≥2 samples each; got "
            f"{mask_a.sum()} ({group_a}) and {mask_b.sum()} ({group_b})"
        )

    X = adata.X if layer is None else adata.layers[layer]
    X = np.asarray(X, dtype=np.float64)
    Xa = X[mask_a]
    Xb = X[mask_b]

    if method in ("t", "welch_t"):
        equal_var = method == "t"
        stat, pvalue = stats.ttest_ind(Xa, Xb, equal_var=equal_var, nan_policy="omit", axis=0)
    elif method == "wilcoxon":
        stat, pvalue = stats.mannwhitneyu(Xa, Xb, alternative="two-sided", axis=0)
    elif method == "limma":
        stat, pvalue = _limma_ebayes(Xa, Xb)
    else:
        raise ValueError(f"unknown method={method!r}")

    pvalue = np.asarray(pvalue, dtype=np.float64)
    padj = _bh_fdr(pvalue)

    mean_a = np.nanmean(Xa, axis=0)
    mean_b = np.nanmean(Xb, axis=0)
    if log_transformed:
        log2fc = mean_a - mean_b
    else:
        safe_b = np.where(mean_b > 0, mean_b, np.nan)
        log2fc = np.log2(mean_a / safe_b)

    out = pd.DataFrame({
        "stat": np.asarray(stat, dtype=np.float64),
        "pvalue": pvalue,
        "padj": padj,
        "log2fc": log2fc,
        "mean_a": mean_a,
        "mean_b": mean_b,
    }, index=adata.var_names.copy())
    out.attrs.update({"group_a": group_a, "group_b": group_b, "method": method})
    return out


def _limma_ebayes(Xa: np.ndarray, Xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moderated t of ``group_a - group_b`` from :func:`pylimma.lm_fit` +
    :func:`pylimma.ebayes` (limma's ``lmFit`` / ``eBayes``).

    ``Xa`` / ``Xb`` are samples x features. NaNs are passed through: lm_fit
    fits each feature on its observed samples with its own residual df
    (limma's NA handling), and eBayes estimates the prior from the features
    with positive finite variance. Non-estimable features return NaN.
    """
    import warnings
    import pylimma

    Y = np.concatenate([Xa, Xb], axis=0).T  # features x samples
    is_a = np.r_[np.ones(Xa.shape[0]), np.zeros(Xb.shape[0])]
    design = np.column_stack([np.ones(is_a.size), is_a])
    with warnings.catch_warnings():
        # zero-variance / non-estimable rows divide by zero inside eBayes;
        # limma returns NA for those rows too
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = pylimma.ebayes(pylimma.lm_fit(Y, design))
    return np.asarray(fit.t[:, 1], dtype=np.float64), np.asarray(fit.p_value[:, 1], dtype=np.float64)


# ---------------------------------------------------------------------------
# anova — 3+ groups
# ---------------------------------------------------------------------------
@register_function(
    aliases=[
        'anova',
        'welch_anova',
        'kruskal',
        '多组方差分析',
    ],
    category='metabolomics',
    description='Per-metabolite 3+ group test — Welch ANOVA (Alexander-Govern, default; handles unequal variances), classic one-way ANOVA, or Kruskal-Wallis. Matches differential output schema plus per-group means.',
    examples=[
        "ov.metabol.anova(adata, group_col='dose')",
        "ov.metabol.anova(adata, group_col='time', method='kruskal')",
    ],
    related=[
        'metabol.differential',
        'metabol.asca',
        'metabol.meba',
    ],
)
def anova(
    adata: AnnData,
    *,
    group_col: str = "group",
    groups: Optional[list] = None,
    method: ANOVAMethod = "welch_anova",
    layer: Optional[str] = None,
) -> pd.DataFrame:
    """Per-metabolite test across 3+ groups.

    Parameters
    ----------
    group_col
        Factor column in ``adata.obs``.
    groups
        Subset of levels to test. ``None`` → use every unique level
        in ``group_col`` with at least 2 samples.
    method
        - ``"welch_anova"`` (default) — Alexander-Govern test
          (``scipy.stats.alexandergovern``), Welch's generalisation
          for unequal variances. Robust and recommended.
        - ``"anova"`` — classic one-way ``f_oneway``. Assumes equal
          variances across groups; most sensitive when that holds.
        - ``"kruskal"`` — non-parametric ``kruskal``. Use when the
          Gaussian / symmetry assumption fails even after log.
    layer
        AnnData layer (default ``None`` → ``adata.X``).

    Returns
    -------
    pd.DataFrame
        Indexed by metabolite with columns:

        - ``stat`` — test statistic (F, Kruskal H, or Alexander-Govern A)
        - ``pvalue``, ``padj`` — raw and BH-FDR
        - ``mean_<level>`` — one column per tested group level
        - ``n_groups`` — number of levels actually tested
    """
    if group_col not in adata.obs.columns:
        raise KeyError(f"adata.obs has no column {group_col!r}")

    labels = adata.obs[group_col].astype(str).to_numpy()
    if groups is None:
        uniq = [str(v) for v in pd.unique(adata.obs[group_col])]
        groups = [g for g in uniq if (labels == g).sum() >= 2]
    else:
        groups = [str(g) for g in groups]
    if len(groups) < 3:
        raise ValueError(
            f"anova needs ≥3 groups, got {len(groups)}: {groups}. "
            "For two-group tests use metabol.differential."
        )
    if any((labels == g).sum() < 2 for g in groups):
        small = [g for g in groups if (labels == g).sum() < 2]
        raise ValueError(f"groups with <2 samples: {small}")

    Xraw = adata.X if layer is None else adata.layers[layer]
    X = np.asarray(Xraw, dtype=np.float64)
    group_data = [X[labels == g] for g in groups]

    p = X.shape[1]
    stat = np.full(p, np.nan)
    pval = np.full(p, np.nan)

    if method == "welch_anova":
        for j in range(p):
            cols = [g[:, j] for g in group_data]
            cols = [c[np.isfinite(c)] for c in cols]
            if any(len(c) < 2 for c in cols):
                continue
            try:
                r = stats.alexandergovern(*cols, nan_policy="omit")
                stat[j] = float(r.statistic)
                pval[j] = float(r.pvalue)
            except Exception:
                continue
    elif method == "anova":
        for j in range(p):
            cols = [g[:, j] for g in group_data]
            cols = [c[np.isfinite(c)] for c in cols]
            if any(len(c) < 2 for c in cols):
                continue
            try:
                F, pv = stats.f_oneway(*cols)
                stat[j] = float(F)
                pval[j] = float(pv)
            except Exception:
                continue
    elif method == "kruskal":
        for j in range(p):
            cols = [g[:, j] for g in group_data]
            cols = [c[np.isfinite(c)] for c in cols]
            if any(len(c) < 2 for c in cols):
                continue
            try:
                H, pv = stats.kruskal(*cols, nan_policy="omit")
                stat[j] = float(H)
                pval[j] = float(pv)
            except Exception:
                continue
    else:
        raise ValueError(f"unknown method={method!r}")

    padj = _bh_fdr(pval)

    means = {f"mean_{g}": np.nanmean(group_data[i], axis=0)
             for i, g in enumerate(groups)}
    out = pd.DataFrame({
        "stat": stat,
        "pvalue": pval,
        "padj": padj,
        **means,
        "n_groups": len(groups),
    }, index=adata.var_names.copy())
    out.attrs.update({"groups": groups, "method": method,
                      "group_col": group_col})
    return out
