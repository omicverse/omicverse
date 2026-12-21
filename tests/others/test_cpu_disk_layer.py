"""CPU disk reads can use a named on-disk layer or raw/X as the primary matrix."""
import anndata as ad
import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, issparse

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
    sidecar = layered_file.with_suffix(".h5ad.layers.h5")
    assert not sidecar.exists()
    with h5py.File(sidecar, "w") as f:
        f.create_dataset("layers/missing", data=np.ones((2, 2)))
    with pytest.raises(KeyError, match="missing"):
        ov.read(str(layered_file), storage="disk", layer="missing", check_sorted=False)
    with h5py.File(layered_file, "r+") as f:
        f["layers/counts/indices"][:2] = [1, 0]
    with pytest.raises(ValueError, match="layers/counts.*unsorted"):
        ov.read(str(layered_file), storage="disk", layer="counts")
    ov.read(str(layered_file), storage="disk").close()


@pytest.fixture
def raw_file(tmp_path):
    full = ad.AnnData(csr_matrix([[1, 0, 6], [0, 3, 8]]))
    full.obs_names = ["cell2", "cell1"]
    full.var_names = ["g3", "g1", "g2"]
    full.var["rank"] = [3, 1, 2]
    a = full[:, ["g2", "g1"]].copy()
    a.X = csr_matrix([[1., 0.], [0., 1.]])
    a.layers["normalized"] = a.X.copy()
    a.raw = full
    path = tmp_path / "raw.h5ad"
    a.write_h5ad(path)
    return path


@pytest.mark.parametrize("backend", ["anndataoom", "anndataoom_fast.oom"])
def test_raw_disk_qc(raw_file, backend):
    ops = pytest.importorskip(backend)
    a = ov.read(str(raw_file), storage="disk", X_key="raw/X")
    try:
        assert a.shape == (2, 3)
        assert list(a.obs_names) == ["cell2", "cell1"]
        assert list(a.var_names) == ["g3", "g1", "g2"]
        assert list(a.var["rank"]) == [3, 1, 2]
        assert "normalized" not in a.layers
        ops.chunked_qc_metrics(a, chunk_size=1)
        np.testing.assert_array_equal(a.obs["nUMIs"], [7, 11])
        np.testing.assert_array_equal(a.var["n_cells"], [1, 1, 2])
    finally:
        a.close()


def test_raw_disk_preflight(raw_file):
    pytest.importorskip("anndataoom")
    with h5py.File(raw_file, "r+") as f:
        f["raw/X/indices"][:2] = [2, 0]
    with pytest.raises(ValueError, match="raw/X.*unsorted"):
        ov.read(str(raw_file), storage="disk", X_key="raw/X")


def test_cpp_layer_with_same_first_eight_rows(tmp_path):
    ops = pytest.importorskip("anndataoom_fast.oom")
    path = tmp_path / "shared-prefix.h5ad"
    x = np.ones((12, 2), dtype=np.float32)
    counts = x.copy()
    counts[8:] *= 5
    source = ad.AnnData(csr_matrix(x))
    source.layers["counts"] = csr_matrix(counts)
    source.write_h5ad(path)

    # Exercise both the source inference and the per-dataset QC cache.
    for kwargs, expected in [({}, x), ({"layer": "counts"}, counts)]:
        a = ov.read(str(path), storage="disk", **kwargs)
        try:
            ops.chunked_qc_metrics(a)
            np.testing.assert_array_equal(a.obs["nUMIs"], expected.sum(axis=1))
            subset = a[9:, :]
            ops.chunked_qc_metrics(subset)
            np.testing.assert_array_equal(subset.obs["nUMIs"], expected[9:].sum(axis=1))
        finally:
            a.close()


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_raw_disk_public_qc_after_filter(raw_file, backend):
    pytest.importorskip("anndataoom")
    if backend == "cpp":
        pytest.importorskip("anndataoom_fast")
    a = ov.read(raw_file, storage="disk", X_key="raw/X")
    try:
        result = ov.pp.qc(
            a, backend=backend, doublets=False, min_cells=0, min_genes=0,
            mt_startswith="MT-",
            tresh={"mito_perc": 1.0, "nUMIs": 8, "detected_genes": 0},
        )
        assert list(result.obs_names) == ["cell1"]
        np.testing.assert_array_equal(result.obs["nUMIs"], [11])
        np.testing.assert_array_equal(result.X[:].toarray(), [[0, 3, 8]])
    finally:
        a.close()


@pytest.mark.parametrize("kwargs", [
    {"layer": "counts", "X_key": "X"},
    {"X_key": "raw/var"},
    {"X_key": "layers/"},
])
def test_invalid_matrix_selector(layered_file, kwargs):
    with pytest.raises(ValueError, match="layer|X_key"):
        ov.read(layered_file, storage="disk", **kwargs)


def test_raw_missing(layered_file):
    with pytest.raises(KeyError, match="raw"):
        ov.read(layered_file, storage="disk", X_key="raw/X")


@pytest.mark.parametrize("layout", ["dense", "csc"])
def test_raw_disk_row_blocks(tmp_path, monkeypatch, layout):
    from omicverse.io.single import _read

    values = np.array([[1, 0, 1], [2, 0, 0], [3, 0, 4], [4, 0, 0]])
    raw = ad.AnnData(csc_matrix(values) if layout == "csc" else values)
    a = raw[:, :1].copy()
    a.raw = raw
    path = tmp_path / "blocks.h5ad"
    a.write_h5ad(path)
    # Cover empty columns, a split column and reordered row indices.
    monkeypatch.setattr(_read, "_SPARSE_BLOCK_NNZ", 2)
    reads = {"data": [], "indices": []}
    getitem = h5py.Dataset.__getitem__

    def record_read(dataset, key):
        result = getitem(dataset, key)
        if dataset.name in ("/raw/X/data", "/raw/X/indices"):
            reads[dataset.name.rsplit("/", 1)[1]].append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_read)
    backed = ov.read(path, storage="disk", X_key="raw/X")
    try:
        for index in [slice(1, 3), [3, 1, 3]]:
            got = backed.X[index]
            np.testing.assert_array_equal(got.toarray() if issparse(got) else got, values[index])
        if layout == "csc":
            for sizes in reads.values():
                assert sizes and max(sizes) <= 2, reads
    finally:
        backed.close()


def test_raw_csc_unsorted_across_blocks(tmp_path, monkeypatch):
    from omicverse.io.single import _read

    path = tmp_path / "unsorted.h5ad"
    source = ad.AnnData(csc_matrix(np.ones((4, 1))))
    source.raw = source
    source.write_h5ad(path)
    with h5py.File(path, "r+") as f:
        f["raw/X/indices"][:] = [0, 2, 1, 3]
    monkeypatch.setattr(_read, "_SPARSE_BLOCK_NNZ", 2)
    with pytest.raises(ValueError, match="raw/X.*unsorted"):
        ov.read(path, storage="disk", X_key="raw/X")


@pytest.mark.parametrize("key", ["raw/X", "layers/counts"])
def test_disk_estimate_uses_selected_matrix_density(tmp_path, key):
    from omicverse._oom_guard import estimate_nbytes

    path = tmp_path / "densities.h5ad"
    shape = (64, 32)
    data = ad.AnnData(csr_matrix(shape, dtype=np.float32))
    counts = csr_matrix(np.ones(shape, dtype=np.float32))
    if key == "raw/X":
        data.raw = ad.AnnData(counts, obs=data.obs.copy(), var=data.var.copy())
    else:
        data.layers["counts"] = counts
    data.write_h5ad(path)
    a = ov.read(path, storage="disk", X_key=key)
    try:
        # Named counts are materialised twice (X and layers); raw promotion
        # has a single matrix. The empty top-level X must not lower the estimate.
        target = (counts.data.nbytes + counts.indices.nbytes) * (2 if key.startswith("layers/") else 1)
        assert estimate_nbytes(a) >= target
        assert estimate_nbytes(a[:-1]) >= target * 0.9
    finally:
        a.close()
