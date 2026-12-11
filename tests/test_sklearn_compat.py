"""omicverse._sklearn_compat must behave the same on every scikit-learn."""
import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from omicverse._sklearn_compat import logistic_c_grid, logistic_regression, make_mds


def _data(n_classes, seed=0):
    rs = np.random.RandomState(seed)
    X = rs.randn(200, 12)
    W = rs.randn(12, n_classes)
    y = np.argmax(X @ W + rs.randn(200, n_classes) * 0.5, 1)
    return X, y


@pytest.mark.parametrize("C", [0.05, 1.0, 20.0])
def test_l2_C_is_inverse_regularisation(C):
    """Stationarity of  sum_i logloss + ||w||^2 / (2C)  (intercept unpenalised).

    Independent of how the installed scikit-learn spells the penalty, so it
    pins the meaning of C (and hence alpha = 1/C on >= 1.10).
    """
    X, y = _data(2)
    m = logistic_regression("l2", C, solver="lbfgs", max_iter=5000, tol=1e-12).fit(X, y)
    w, b = m.coef_.ravel(), m.intercept_[0]
    p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
    grad_w = X.T @ (p - y) + w / C
    assert np.abs(grad_w).max() < 1e-5
    assert abs((p - y).sum()) < 1e-5


@pytest.mark.parametrize("n_classes", [2, 4])
def test_ovr_is_one_vs_rest(n_classes):
    X, y = _data(n_classes)
    m = logistic_regression("l2", 0.5, multi_class="ovr", solver="lbfgs",
                            max_iter=5000, tol=1e-10).fit(X, y)
    assert m.coef_.shape == ((1 if n_classes == 2 else n_classes), X.shape[1])
    if n_classes == 2:
        return
    dec = np.column_stack([
        logistic_regression("l2", 0.5, solver="lbfgs", max_iter=5000, tol=1e-10)
        .fit(X, (y == k).astype(int)).decision_function(X)
        for k in range(n_classes)
    ])
    assert (m.classes_[dec.argmax(1)] == m.predict(X)).all()
    np.testing.assert_allclose(m.predict_proba(X).sum(1), 1.0)
    clone(m).fit(X, y)  # usable in cross_val_score / GridSearchCV


def test_l1_gives_sparse_coefficients():
    X, y = _data(2)
    dense = logistic_regression("l2", 0.05, solver="saga", max_iter=5000).fit(X, y)
    sparse = logistic_regression("l1", 0.05, solver="saga", max_iter=5000).fit(X, y)
    assert (sparse.coef_ == 0).sum() > (dense.coef_ == 0).sum()


def test_rejects_unknown_options():
    with pytest.raises(ValueError):
        logistic_regression("elasticnet")
    with pytest.raises(ValueError):
        logistic_regression("l2", multi_class="bogus")


def test_c_grid_round_trips():
    Cs = [0.01, 0.1, 1.0, 10.0]
    grid, restore = logistic_c_grid("clf__", Cs)
    (name, vals), = grid.items()
    assert len(vals) == 4
    # alpha = 1/C on >= 1.10 (same order), C itself before that
    expected = [1.0 / c for c in Cs] if name == "clf__alpha" else Cs
    assert vals == expected
    for c, v in zip(Cs, vals):
        assert restore({name: v, "clf__x": 3}) == {"clf__C": c, "clf__x": 3}


def test_mds_precomputed():
    rs = np.random.RandomState(0)
    P = rs.randn(25, 3)
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    for metric in (True, False):
        emb = make_mds(2, metric=metric, n_init=2, random_state=0,
                       normalized_stress="auto").fit_transform(D)
        assert emb.shape == (25, 2) and np.isfinite(emb).all()
    again = make_mds(2, n_init=2, random_state=0).fit_transform(D)
    again2 = make_mds(2, n_init=2, random_state=0).fit_transform(D)
    np.testing.assert_allclose(again, again2)
