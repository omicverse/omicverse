"""``tree_key`` selects which tree in ``adata.uns`` the phylogenetic metrics use."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skbio")
ad = pytest.importorskip("anndata")

from omicverse.micro import Alpha, Beta  # noqa: E402

TREE = "((A:1,B:2):1,C:3);"
OTHER_TREE = "((A:9,B:1):1,C:1);"


def _table(**trees):
    adata = ad.AnnData(np.array([[5.0, 3, 0], [0, 4, 6], [2, 2, 2]]))
    adata.obs_names = ["s1", "s2", "s3"]
    adata.var_names = ["A", "B", "C"]
    adata.uns.update(trees)
    return adata


def _faith_pd(adata, **kwargs):
    return Alpha(adata).run("faith_pd", **kwargs)


def _unifrac(adata, **kwargs):
    return Beta(adata).run("unweighted_unifrac", **kwargs)


@pytest.mark.parametrize("run", [_faith_pd, _unifrac])
@pytest.mark.parametrize("extra", [{}, {"tree": OTHER_TREE}])
def test_tree_key_selects_the_tree(run, extra):
    expected = run(_table(tree=TREE))
    result = run(_table(phylo=TREE, **extra), tree_key="phylo")
    pd.testing.assert_frame_equal(result, expected)
