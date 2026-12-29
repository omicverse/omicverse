"""Rendering a report must not restyle the session that asked for it.

``ov.report.from_anndata`` draws with ``ov.style()``, which writes about twenty
entries into matplotlib's global rcParams -- ``figure.dpi``, ``font.size``,
``figure.figsize``, the colour cycle. Those used to stay changed for the rest
of the process, so every plot drawn after a report came out at a different size
and dpi than the user asked for. ``omicverse/report/_plots.py`` now applies the
style inside ``rc_context``.

It also made the test suite order-dependent: ``tests/pl/test_declutter.py``
measures rendered text extents, so whenever a report render happened to run
before it in the same process, its collision detection saw different metrics
and four of its cases failed. Under pytest-xdist that ordering is what the
scheduler happens to produce, which is how this was found.
"""
import matplotlib

import pytest

anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")


# The rcParams a report render is known to touch; asserting on the whole dict
# would also catch unrelated churn from other libraries.
WATCHED = (
    "figure.dpi",
    "figure.figsize",
    "font.size",
    "font.family",
    "axes.labelsize",
    "axes.titlesize",
    "axes.prop_cycle",
)


def _toy_adata():
    rng = np.random.default_rng(0)
    return anndata.AnnData(rng.poisson(1.0, (50, 20)).astype("float32"))


def test_from_anndata_leaves_rcparams_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("OMICVERSE_DISABLE_LLM", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    import omicverse as ov
    from omicverse.report import record_step

    adata = _toy_adata()
    record_step(adata, "qc", function="ov.pp.qc", params={"mode": "seurat"},
                backend="omicverse(cpu)", duration_s=0.1,
                n_obs_before=50, n_obs_after=adata.n_obs, viz=[])

    before = {k: repr(matplotlib.rcParams[k]) for k in WATCHED}
    out = tmp_path / "report.html"
    ov.report.from_anndata(adata, output=out, title="toy")
    after = {k: repr(matplotlib.rcParams[k]) for k in WATCHED}

    assert out.exists(), "the render must still produce a report"
    changed = sorted(k for k in WATCHED if before[k] != after[k])
    assert not changed, (
        "ov.report.from_anndata changed the session's matplotlib settings: "
        + ", ".join(changed)
    )


def test_style_applied_is_scoped():
    """The context manager restores rcParams even though ov.style() ran.

    The dpi is set to a sentinel first, inside an outer ``rc_context`` so this
    test leaks nothing of its own. Reading the ambient dpi instead would make
    the assertion depend on what ran earlier: once something has already leaked
    ov.style(), before and after both read 80 and the test passes while
    checking nothing.
    """
    from omicverse.report import _plots

    sentinel = 123.0
    with matplotlib.rc_context({"figure.dpi": sentinel}):
        before = matplotlib.rcParams["figure.dpi"]
        with _plots._style_applied():
            inside = matplotlib.rcParams["figure.dpi"]
        after = matplotlib.rcParams["figure.dpi"]

    assert before == sentinel
    assert inside != sentinel, "the style was never applied inside the block"
    assert after == sentinel, "rcParams were not restored on exit"
