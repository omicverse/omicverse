"""CPU disk reads can use a named on-disk layer as the primary matrix."""
import anndata as ad
import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import omicverse as ov


@pytest.fixture
def layered_file(tmp_path):
    path = tmp_path / "counts.h5ad"
    a = ad.AnnData(csr_matrix([[0.5, 0.5], [0, 1.0]]))
    a.layers["counts"] = csr_matrix([[2, 4], [0, 9]])
    a.write_h5ad(path)
    return path


@pytest.mark.parametrize("backend", ["anndataoom", "anndataoom_fast.oom"])
def test_disk_layer_qc(layered_file, backend):
    ops = pytest.importorskip(backend)
    for kwargs, expected in [({"layer": "counts"}, [6, 9]), ({}, [1, 1])]:
        a = ov.read(str(layered_file), storage="disk", **kwargs)
        try:
            ops.chunked_qc_metrics(a, chunk_size=1)
            np.testing.assert_array_equal(a.obs["nUMIs"], expected)
        finally:
            a.close()


def test_disk_layer_errors(layered_file):
    pytest.importorskip("anndataoom")
    with pytest.raises(KeyError):
        ov.read(str(layered_file), storage="disk", layer="missing")
    with h5py.File(layered_file, "r+") as f:
        f["layers/counts/indices"][:2] = [1, 0]
    with pytest.raises(ValueError, match="layers/counts.*unsorted"):
        ov.read(str(layered_file), storage="disk", layer="counts")
    ov.read(str(layered_file), storage="disk").close()
