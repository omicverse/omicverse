"""ov.metabol.differential(method="limma") and ov.protein.de(method="limma")
run on pylimma (lm_fit + ebayes) — issue #1127."""
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

pylimma = pytest.importorskip("pylimma")
from omicverse.metabol import differential
from omicverse.metabol._utils import bh_fdr


def _issue_1127_data():
    """The #1127 reproduction: limma-model null data, true d0=4, s0^2=0.25."""
    rng = np.random.default_rng(0)
    sigma2 = 0.25 * 4.0 / rng.chisquare(4.0, 500)
    X = rng.normal(0.0, np.sqrt(sigma2), size=(8, 500))
    obs = pd.DataFrame({"group": ["case"] * 4 + ["control"] * 4},
                       index=[f"s{i}" for i in range(8)])
    adata = AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"m{j}" for j in range(500)]))
    return adata, X


def _direct(X, is_a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pylimma.ebayes(pylimma.lm_fit(X.T, np.column_stack([np.ones(len(is_a)), is_a])))


def test_issue_1127_parity_with_pylimma_ebayes():
    adata, X = _issue_1127_data()
    res = differential(adata, group_col="group", group_a="case", group_b="control", method="limma")
    fit = _direct(X, np.array([1.0] * 4 + [0.0] * 4))
    np.testing.assert_allclose(res["stat"].to_numpy(), fit.t[:, 1], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res["pvalue"].to_numpy(), fit.p_value[:, 1], rtol=1e-10, atol=1e-14)
    assert np.max(np.abs(res["stat"].to_numpy() / fit.t[:, 1])) == pytest.approx(1.0)
    n_ov = int((res["pvalue"] < 0.05).sum())
    n_limma = int((fit.p_value[:, 1] < 0.05).sum())
    assert n_ov == n_limma == 30
    # the prior is recovered close to the truth (d0=4, s0^2=0.25)
    assert fit.df_prior == pytest.approx(4.61, abs=0.01)
    assert fit.s2_prior == pytest.approx(0.265, abs=0.001)


def test_schema_unchanged():
    adata, X = _issue_1127_data()
    res = differential(adata, group_col="group", group_a="case", group_b="control", method="limma")
    assert list(res.columns) == ["stat", "pvalue", "padj", "log2fc", "mean_a", "mean_b"]
    assert res.index.equals(adata.var_names)
    np.testing.assert_allclose(res["log2fc"], X[:4].mean(0) - X[4:].mean(0))
    np.testing.assert_allclose(res["padj"], bh_fdr(res["pvalue"].to_numpy()))
    assert res.attrs["method"] == "limma"


def test_missing_values_follow_limma():
    """NaNs: per-feature fit on observed samples (limma's NA handling), same as
    pylimma on the raw matrix; non-estimable features are NaN and do not
    poison the BH adjustment of the others."""
    adata, X = _issue_1127_data()
    X = X.copy()
    X[0, 3] = np.nan                 # one missing value
    X[:4, 7] = np.nan                # feature 7: no observation in group a
    X[[1, 2, 3, 5, 6, 7], 9] = np.nan  # feature 9: 1 obs per group -> no residual df
    adata.X = X
    res = differential(adata, group_col="group", group_a="case", group_b="control", method="limma")
    fit = _direct(X, np.array([1.0] * 4 + [0.0] * 4))
    np.testing.assert_allclose(res["stat"].to_numpy(), fit.t[:, 1], equal_nan=True)
    np.testing.assert_allclose(res["pvalue"].to_numpy(), fit.p_value[:, 1], equal_nan=True)
    assert np.isfinite(res.loc["m3", "stat"])
    assert np.isnan(res.loc["m7", "stat"]) and np.isnan(res.loc["m7", "padj"])
    # no residual df (one observation per group): limma uses the prior variance
    # alone (s2_post = s0^2, df_total = d0), so t is finite (python-limma >= 0.1.2)
    assert fit.df_residual[9] == 0 and np.isfinite(res.loc["m9", "stat"])
    assert fit.s2_post[9] == pytest.approx(fit.s2_prior)
    ok = res["pvalue"].notna()
    assert res.loc[ok, "padj"].notna().all()
    np.testing.assert_allclose(res.loc[ok, "padj"], bh_fdr(res.loc[ok, "pvalue"].to_numpy()))


def test_zero_variance_and_small_groups():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 20))
    X[:, 0] = 2.0                    # constant feature: s2 = 0
    obs = pd.DataFrame({"group": ["a", "a", "b", "b"]}, index=[f"s{i}" for i in range(4)])
    adata = AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"f{j}" for j in range(20)]))
    res = differential(adata, group_col="group", group_a="a", group_b="b", method="limma")
    fit = _direct(X, np.array([1.0, 1.0, 0.0, 0.0]))
    np.testing.assert_allclose(res["stat"].to_numpy(), fit.t[:, 1])
    assert res.loc["f0", "stat"] == 0.0 and res.loc["f0", "pvalue"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="≥2 samples"):
        differential(adata[[0, 1, 2]].copy(), group_col="group", group_a="a", group_b="b",
                     method="limma")


def test_bh_fdr_ignores_nan():
    p = np.array([0.01, np.nan, 0.04, 0.5])
    q = bh_fdr(p)
    assert np.isnan(q[1])
    np.testing.assert_allclose(q[[0, 2, 3]], bh_fdr(p[[0, 2, 3]]))


def _protein_inputs(seed, heteroscedastic):
    rng = np.random.default_rng(seed)
    n = 300
    sd = np.sqrt(0.5 * 4.0 / rng.chisquare(4.0, n)) if heteroscedastic else np.ones(n)
    X = rng.normal(size=(6, n)) * sd + np.r_[np.zeros(3), np.ones(3)][:, None] * \
        (np.arange(n) < 30)[None, :]
    adata = AnnData(X=X, var=pd.DataFrame(index=[f"p{j}" for j in range(n)]))
    return adata, X, np.array(["A"] * 3 + ["B"] * 3)


def _old_pydeqms_limma(X, labels, names):
    """The previous ov.protein limma path (pydeqms' vendored eBayes)."""
    from pydeqms import ebayes, lm_fit
    from pydeqms.pipeline import _resolve_contrast
    M = pd.DataFrame(X.T, index=names, columns=[f"s{i}" for i in range(X.shape[0])])
    D = pd.DataFrame(np.column_stack([labels == "A", labels == "B"]).astype(float),
                     index=M.columns, columns=["group_A", "group_B"])
    fit = lm_fit(M, D)
    fit, _ = _resolve_contrast(fit, np.array([-1.0, 1.0]))
    ebayes(fit)
    return pd.DataFrame({"t": fit.t[:, 0], "P.Value": fit.p_value[:, 0],
                         "logFC": fit.coefficients[:, 0]}, index=fit.protein_names)


def test_protein_limma_on_pylimma_matches_previous_pydeqms_path():
    pytest.importorskip("pydeqms")
    from omicverse.protein._de import _de_limma
    adata, X, labels = _protein_inputs(2, heteroscedastic=True)   # finite d0
    new = _de_limma(adata, labels, ["A", "B"]).set_index("gene")
    old = _old_pydeqms_limma(X, labels, adata.var_names).loc[new.index]
    np.testing.assert_allclose(new["t"], old["t"], rtol=1e-8)
    np.testing.assert_allclose(new["P.Value"], old["P.Value"], rtol=1e-8)
    np.testing.assert_allclose(new["logFC"], old["logFC"], rtol=1e-10)


def test_protein_limma_caps_df_total_like_limma_when_d0_is_infinite():
    """Homoscedastic data -> d0 = Inf. limma caps df.total at the pooled
    residual df (here 4 x 300 = 1200); pydeqms' vendored eBayes did not
    (df = Inf), so its p-values differed by a few percent. t is unchanged."""
    pytest.importorskip("pydeqms")
    from omicverse.protein._de import _de_limma
    adata, X, labels = _protein_inputs(2, heteroscedastic=False)
    new = _de_limma(adata, labels, ["A", "B"]).set_index("gene")
    old = _old_pydeqms_limma(X, labels, adata.var_names).loc[new.index]
    np.testing.assert_allclose(new["t"], old["t"], rtol=1e-8)
    from scipy import stats
    np.testing.assert_allclose(new["P.Value"], 2 * stats.t.sf(np.abs(new["t"]), df=1200.0),
                               rtol=1e-10)
