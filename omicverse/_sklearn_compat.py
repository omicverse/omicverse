"""Build scikit-learn estimators for whichever scikit-learn is installed.

scikit-learn 1.10 removed ``LogisticRegression(penalty=, multi_class=)`` (and,
earlier, ``n_jobs=``) and ``MDS(dissimilarity=)``, while omicverse still
supports scikit-learn >= 1.2.  The helpers below keep omicverse-level callers
speaking the old vocabulary (``penalty`` / ``C`` / ``multi_class``) and build
the estimator for the installed version.  The version is detected by
inspecting constructor signatures, never by comparing version strings.

On a scikit-learn that still has the old parameters, the estimator is built
exactly as before this module existed, so behaviour is unchanged there.
"""
from __future__ import annotations

import inspect

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS
from sklearn.multiclass import OneVsRestClassifier

__all__ = [
    "logistic_regression",
    "logistic_c_grid",
    "make_mds",
]


def _init_params(cls) -> set:
    return set(inspect.signature(cls.__init__).parameters)


def _solver_choices():
    """Solver names accepted by the installed LogisticRegression (or None)."""
    try:
        for c in LogisticRegression._parameter_constraints["solver"]:
            opts = getattr(c, "options", None)
            if opts:
                return set(opts)
    except Exception:  # pragma: no cover - private API moved
        pass
    return None


class _OvRLogisticRegression(OneVsRestClassifier):
    """One-vs-rest wrapper that also exposes ``coef_`` / ``intercept_``.

    Stands in for ``LogisticRegression(multi_class="ovr")`` on scikit-learn
    versions that no longer have that parameter.  ``coef_`` has shape
    ``(n_classes, n_features)`` (``(1, n_features)`` for two classes), as for
    the estimator it replaces.
    """

    @property
    def coef_(self):
        return np.vstack([np.atleast_2d(e.coef_) for e in self.estimators_])

    @property
    def intercept_(self):
        return np.concatenate([np.ravel(e.intercept_) for e in self.estimators_])


def logistic_regression(penalty="l2", C=1.0, *, multi_class=None, solver=None,
                        **kwargs):
    """``LogisticRegression`` with the pre-1.10 ``penalty`` / ``C`` vocabulary.

    Parameters
    ----------
    penalty : {"l1", "l2"}
        ``"l1"`` maps to ``l1_ratio=1`` on scikit-learn >= 1.10.
    C : float
        Inverse regularisation strength.  On scikit-learn >= 1.10 this is
        passed as ``alpha = 1 / C`` (the documented, and empirically verified,
        equivalence); ``C=inf`` becomes ``alpha=0``.
    multi_class : {None, "multinomial", "ovr"}
        ``"ovr"`` is kept as a real one-vs-rest rule: natively where
        scikit-learn still accepts ``multi_class``, otherwise by wrapping the
        binary estimator in :class:`~sklearn.multiclass.OneVsRestClassifier`.
        ``None`` leaves scikit-learn's own default (multinomial for >= 3
        classes except with ``liblinear``).
    solver : str or None
        Passed through; ``"liblinear"`` is replaced by ``"newton-cd"`` only on
        a scikit-learn that no longer ships it.
    """
    if multi_class not in (None, "auto", "multinomial", "ovr"):
        raise ValueError(f"multi_class must be None, 'multinomial' or 'ovr', got {multi_class!r}")
    if penalty not in ("l1", "l2"):
        raise ValueError(f"penalty must be 'l1' or 'l2', got {penalty!r}")

    params = _init_params(LogisticRegression)
    kw = dict(kwargs)
    if solver is not None:
        choices = _solver_choices()
        if solver == "liblinear" and choices is not None and "liblinear" not in choices:
            solver = "newton-cd"
        kw["solver"] = solver

    wrap_ovr = False
    if "multi_class" in params:
        if multi_class in ("ovr", "multinomial"):
            kw["multi_class"] = multi_class
    elif multi_class == "ovr":
        wrap_ovr = True

    if "alpha" in params:  # scikit-learn >= 1.10
        kw["alpha"] = 0.0 if np.isinf(C) else 1.0 / float(C)
        kw["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
    else:
        kw["C"] = C
        if "penalty" in params:
            kw["penalty"] = penalty
    est = LogisticRegression(**kw)
    return _OvRLogisticRegression(est) if wrap_ovr else est


def logistic_c_grid(prefix, Cs):
    """Grid over ``C`` for ``GridSearchCV``, expressed for the installed version.

    Returns ``(grid, restore)``.  ``grid`` is ``{prefix + name: values}`` with
    ``name`` ``"C"`` (values ``Cs``) or, on scikit-learn >= 1.10, ``"alpha"``
    (values ``1 / C``, same order so ties resolve identically).  ``restore``
    maps a ``best_params_`` dict back to ``{prefix + "C": C}``.
    """
    Cs = [float(c) for c in Cs]
    if "alpha" not in _init_params(LogisticRegression):
        return {prefix + "C": Cs}, (lambda p: dict(p))
    alphas = [1.0 / c for c in Cs]
    back = dict(zip(alphas, Cs))

    def restore(p):
        p = dict(p)
        key = prefix + "alpha"
        if key in p:
            p[prefix + "C"] = back[p.pop(key)]
        return p

    return {prefix + "alpha": alphas}, restore


def make_mds(n_components=2, *, metric=True, n_init=None, random_state=None,
             normalized_stress="auto", **kwargs):
    """Precomputed-dissimilarity ``MDS`` for the installed scikit-learn.

    ``metric`` keeps its old meaning (True = metric MDS, False = non-metric).
    scikit-learn >= 1.8 renamed that to ``metric_mds`` and uses ``metric=`` for
    the distance (here ``"precomputed"``); 1.10 dropped ``dissimilarity``.
    ``n_init=None`` keeps the installed version's own default.  On >= 1.8 the
    initialisation is pinned to ``"random"``, the behaviour of every earlier
    release, because 1.10 changed the default to classical MDS.
    """
    params = _init_params(MDS)
    kw = dict(n_components=n_components, random_state=random_state,
              normalized_stress=normalized_stress, **kwargs)
    if n_init is not None:
        kw["n_init"] = n_init
    if "metric_mds" in params:
        kw.update(metric="precomputed", metric_mds=bool(metric))
        if "init" in params:
            kw.setdefault("init", "random")
    else:
        kw.update(dissimilarity="precomputed", metric=bool(metric))
    return MDS(**kw)
