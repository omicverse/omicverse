import os
import time
from pathlib import Path

import pandas as pd

try:
    from anndata.io import read_h5ad as _anndata_read_h5ad
except ImportError:
    from anndata import read_h5ad as _anndata_read_h5ad

from ..._registry import register_function

# Bound sparse reads even when a single CSC column spans many cells.
_SPARSE_BLOCK_NNZ = 262_144


def _log_rust_read(path: str, size_mb: float | None, elapsed: float) -> None:
    size_str = f"  ({size_mb:.1f} MB)" if size_mb is not None else ""
    print(
        "📂 Reading with anndata-rs (Rust · out-of-memory)\n"
        f"   {path}{size_str}\n"
        f"   ✓ Loaded in {elapsed:.2f}s\n\n"
        "💡 Data stays on disk. Use ov.pp.* for chunked processing.\n"
        "   adata.close() when done · adata.to_adata() to materialise"
    )


def _h5ad_csr_sorted(path, n_windows: int = 3, window_lanes: int = 512, *, matrix_key="X") -> bool:
    r"""Quick probe: if the selected dataset is a CSR/CSC matrix, are its minor indices sorted
    within each lane? anndata-rs panics on unsorted minor indices with a cryptic
    Rust stack trace, so we pre-flight using ``h5py``. Instead of many scattered
    lane reads (slow on networked storage) a few contiguous windows (head,
    middle, tail; ``window_lanes`` lanes each) are checked in bounded blocks.
    Returns ``True`` when sorted / not
    sparse / can't be checked, ``False`` only when a violation is found.
    """
    try:
        import h5py
        import numpy as np
    except ImportError:
        return True
    try:
        with h5py.File(str(path), "r") as f:
            if matrix_key not in f:
                return True
            X = f[matrix_key]
            if not isinstance(X, h5py.Group):
                return True
            enc = X.attrs.get("encoding-type", b"")
            if isinstance(enc, bytes):
                enc = enc.decode(errors="ignore")
            if "csr" not in enc and "csc" not in enc:
                return True
            if "indptr" not in X or "indices" not in X:
                return True
            indptr = X["indptr"]
            indices_d = X["indices"]
            n_lanes = indptr.shape[0] - 1
            if n_lanes <= 0:
                return True
            w = min(int(window_lanes), n_lanes)
            if n_windows <= 1:
                starts = [0]
            else:
                starts = np.linspace(0, n_lanes - w, n_windows).astype(np.int64)
            for a in sorted({int(x) for x in starts}):
                b = min(a + w, n_lanes)
                offsets = np.asarray(indptr[a:b + 1], dtype=np.int64)
                s, e = int(offsets[0]), int(offsets[-1])
                # Overlap by one to catch inversions across block boundaries.
                for lo in range(s, e - 1, _SPARSE_BLOCK_NNZ - 1):
                    hi = min(lo + _SPARSE_BLOCK_NNZ, e)
                    idx = indices_d[lo:hi]
                    bad = idx[1:] < idx[:-1]
                    # A drop across a row (CSR) or column (CSC) is legitimate.
                    bounds = offsets[(offsets > lo) & (offsets < hi)]
                    bad[bounds - lo - 1] = False
                    if bad.any():
                        return False
        return True
    except Exception:
        return True


def _resolve_disk_matrix_key(layer, X_key):
    if X_key is not None and layer is not None:
        raise ValueError("Pass either layer or X_key, not both.")
    if X_key is None:
        if layer is None:
            return "X"
        if isinstance(layer, str) and layer and "/" not in layer:
            return f"layers/{layer}"
        raise ValueError("layer must be a nonempty layer name.")
    if isinstance(X_key, str):
        if X_key in ("X", "raw/X"):
            return X_key
        group, _, name = X_key.partition("/")
        if group == "layers" and name and "/" not in name:
            return X_key
    raise ValueError("X_key must be 'X', 'raw/X', or 'layers/<name>'.")


class _RawDiskMatrix:
    """Slice raw/X independently of the backend's shared raw snapshot handle."""

    def __init__(self, path, shape, dtype, sparse_dataset):
        self.path = os.path.abspath(path)
        self.shape = shape
        self.dtype = dtype
        self.sparse_dataset = sparse_dataset

    def __getitem__(self, index):
        import h5py
        import numpy as np
        from scipy import sparse

        with h5py.File(self.path, "r") as source:
            matrix = source["raw/X"]
            if not isinstance(matrix, h5py.Group):
                return matrix[index]
            backed = self.sparse_dataset(matrix)
            if backed.format == "csr":
                if isinstance(index, slice) and index.step in (None, 1):
                    start, stop, _ = index.indices(self.shape[0])
                    pointers = matrix["indptr"][start:stop + 1]
                    span = slice(pointers[0], pointers[-1])
                    return sparse.csr_matrix(
                        (matrix["data"][span], matrix["indices"][span], pointers - pointers[0]),
                        shape=(stop - start, self.shape[1]),
                    )
                return backed[index]
            # AnnData's CSC row slicer first loads every requested column.
            # Restrict each read to a block of columns before filtering rows.
            pointers = matrix["indptr"][:]
            blocks = []
            block_nnz = _SPARSE_BLOCK_NNZ
            start = 0
            while start < self.shape[1]:
                stop = np.searchsorted(pointers, int(pointers[start]) + block_nnz, side="right") - 1
                stop = min(self.shape[1], max(start + 1, stop))
                if pointers[stop] - pointers[start] > block_nnz:
                    # One unusually deep column can exceed the block budget.
                    # Partition its nonzeros as well, retaining only selected rows.
                    col = sparse.csc_matrix((self.shape[0], 1), dtype=self.dtype)[index]
                    for lo in range(int(pointers[start]), int(pointers[stop]), block_nnz):
                        hi = min(lo + block_nnz, pointers[stop])
                        part = sparse.csc_matrix(
                            (matrix["data"][lo:hi], matrix["indices"][lo:hi], [0, hi - lo]),
                            shape=(self.shape[0], 1),
                        )
                        col = col + part[index]
                    blocks.append(col)
                else:
                    blocks.append(backed[:, start:stop][index])
                start = stop
            if not blocks:
                return sparse.csr_matrix((self.shape[0], 0), dtype=self.dtype)[index]
            return sparse.hstack(blocks, format="csr")


def _select_raw_matrix(adata, path):
    """Promote raw/X and raw's annotations, retaining observation metadata."""
    import tempfile
    import weakref

    import h5py
    from anndataoom import BackedLayers
    try:
        from anndata.io import read_elem, sparse_dataset
    except ImportError:  # anndata 0.10
        from anndata.experimental import read_elem, sparse_dataset

    with h5py.File(path, "r") as source:
        for key in ("raw/X", "raw/var"):
            if key not in source:
                raise KeyError(f"{key} was not found in {path}")
        matrix = source["raw/X"]
        if isinstance(matrix, h5py.Group):
            matrix = sparse_dataset(matrix)
        var = read_elem(source["raw/var"])
        if matrix.shape != (adata.n_obs, len(var)):
            raise ValueError("raw/X shape must match obs and raw/var.")
        varm = read_elem(source["raw/varm"]) if "raw/varm" in source else {}
        backed = _RawDiskMatrix(path, matrix.shape, matrix.dtype, sparse_dataset)

    # A temporary AnnDataOOM subset closes its shared .raw snapshot on GC.
    # The promoted X must survive that close, including QC's in-place subsets.
    if adata.raw is not None:
        adata.raw.close()
        adata.raw = None
    # The public setter wraps the sliceable source and adopts both dimensions.
    adata.X = backed
    adata.var = var
    adata.varm = varm
    adata.varp = {}
    adata.layers.close()
    # Top-level layers (including any persisted sidecar) use the old gene axis.
    scratch = tempfile.TemporaryDirectory(prefix="omicverse-raw-layers-")
    adata.layers = BackedLayers(Path(scratch.name) / "raw", shape=backed.shape)
    weakref.finalize(adata.layers, scratch.cleanup)


def _read_h5ad_rust(path, check_sorted: bool = True, *, layer=None, X_key=None, **kwargs):
    try:
        import anndataoom
    except ImportError:
        raise ImportError(
            "ov.read(storage='disk') needs the 'anndataoom' package (a dependency of "
            "omicverse): pip install anndataoom. Or read into memory with "
            "ov.read(path, storage='memory')."
        ) from None

    matrix_key = _resolve_disk_matrix_key(layer, X_key)
    layer = matrix_key[7:] if matrix_key.startswith("layers/") else None
    if check_sorted and not _h5ad_csr_sorted(path, matrix_key=matrix_key):
        matrix_expr = "a.X" if layer is None else f"a.layers[{layer!r}]"
        if matrix_key == "raw/X":
            matrix_expr = "a.raw.X"
        raise ValueError(
            f"Cannot read {path} with storage='disk': its sparse {matrix_key} matrix has "
            "unsorted minor indices, which anndata-rs rejects.\n"
            "Read it into memory instead with ov.read(path, storage='memory'), or "
            "rewrite it with sorted indices, e.g.:\n"
            "    import anndata as ad\n"
            f"    a = ad.read_h5ad('{path}')\n"
            f"    {matrix_expr}.sort_indices()\n"
            "    a.write_h5ad('<fixed>.h5ad')\n"
            "Or use ov.utils.convert_adata_for_rust(a, output_file='<fixed>.h5ad')."
        )

    kwargs.setdefault("backed", "r")
    try:
        size_mb = os.path.getsize(path) / 1024**2
    except OSError:
        size_mb = None

    if layer is not None:
        # AnnDataOOM also looks in a writable sidecar for missing layers.
        # A read selector must resolve in the caller's original h5ad.
        import h5py
        with h5py.File(path, "r") as source:
            if matrix_key not in source:
                raise KeyError(f"Layer {layer!r} was not found in {path}")

    t0 = time.perf_counter()
    adata = anndataoom.read(str(path), **kwargs)
    if matrix_key == "raw/X":
        try:
            _select_raw_matrix(adata, path)
        except BaseException:
            adata.close()
            raise
    if layer is not None:
        try:
            adata.X = adata.layers[layer]
            # The C++ backend otherwise guesses the HDF5 key from the first
            # eight rows, which can be identical across different layers.
            try:
                from anndataoom_fast._view import register_root
            except ModuleNotFoundError as exc:
                if exc.name != "anndataoom_fast":
                    raise
            else:
                register_root(adata.X, os.path.abspath(path), matrix_key)
        except Exception:
            adata.close()
            raise
    if matrix_key != "X":
        adata.X._ov_h5ad_key = matrix_key
    _log_rust_read(str(path), size_mb, time.perf_counter() - t0)
    return adata


def _read_h5ad_threaded(path):
    """``anndata.read_h5ad`` with a CSR ``X`` read by anndataoom-fast on all
    threads (int32 indices).  None when it does not apply (backend='python',
    anndataoom-fast without ``read_csr``, non-CSR ``X`` or a ``raw`` section)."""
    from ..._backend import resolve_backend
    if resolve_backend(None) != 'cpp':
        return None
    try:
        import h5py
        from anndataoom_fast.memory import read_csr
    except ImportError:
        return None
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    import anndata
    with h5py.File(path, 'r') as f:
        if 'X' not in f or 'raw' in f or not isinstance(f['X'], h5py.Group):
            return None
        enc = f['X'].attrs.get('encoding-type', b'')
        enc = enc.decode() if isinstance(enc, bytes) else str(enc)
        if enc != 'csr_matrix':
            return None
        parts = {k: read_elem(f[k]) for k in
                 ('obs', 'var', 'uns', 'obsm', 'varm', 'obsp', 'varp', 'layers') if k in f}
    return anndata.AnnData(X=read_csr(path), **parts)


@register_function(
    aliases=["读取数据", "read", "load_data", "数据读取", "file_reader"],
    category="utils",
    description="Universal file reader for common bioinformatics data formats including h5ad, csv, tsv, txt, and gzipped files; h5ad read into memory (default) or kept on disk (storage='disk')",
    examples=[
        "# Read AnnData file into memory",
        "adata = ov.read('data.h5ad')",
        "# Keep the matrix on disk (data larger than RAM / GPU memory)",
        "adata = ov.read('data.h5ad', storage='disk')",
        "# Read CSV file",
        "df = ov.read('data.csv')",
        "# Read TSV file",
        "df = ov.read('data.tsv')",
        "# Read compressed file",
        "df = ov.read('data.csv.gz')",
        "# Pass additional parameters",
        "df = ov.read('data.csv', index_col=0, header=0)",
    ],
    related=["utils.read_csv", "utils.read_h5ad", "pp.preprocess", "settings.gpu_init"]
)
def read(path, storage='memory', *, backend=None, check_sorted=True, **kwargs):
    r"""
    Read common omics file formats into AnnData or pandas DataFrame.

    For ``.h5ad`` files two choices decide how omicverse runs: where the
    matrix lives (``storage``, here) and where it is computed on
    (``ov.settings.cpu_init()`` / ``cpu_gpu_mixed_init()`` / ``gpu_init()``,
    called *before* ``ov.read``):

    ==============  ======================  ===================================
    mode            ``storage='memory'``    ``storage='disk'``
    ==============  ======================  ===================================
    cpu             AnnData in RAM          AnnDataOOM (anndataoom): streamed
                                            from disk by the C++ kernels
    cpu-gpu-mixed   AnnData in RAM          AnnDataOOM; PCA/kNN/UMAP on GPU
    gpu             AnnData in RAM, moved   Dask row blocks streamed from disk
                    to the GPU (RAPIDS)     to the GPU (``chunk_size`` cells)
    ==============  ======================  ===================================

    ``storage='disk'`` keeps memory low (SEA-AD, 1.38M cells / 91 GB: 13 GB
    on CPU, 5 GB in GPU mode); every step re-reads the file, so it relies on
    disk / page-cache bandwidth. Not every omicverse / scanpy function accepts
    a disk-backed object yet; the default ``storage='memory'`` returns a plain
    ``anndata.AnnData``.

    Parameters
    ----------
    path : str or pathlib.Path
        Input file path.
    storage : {'memory', 'disk'}, default='memory'
        Where the ``.h5ad`` matrix lives; see the table above.
    backend : {'python', 'rust'}, optional
        Deprecated spelling: ``'python'`` = ``storage='memory'``, ``'rust'`` =
        AnnDataOOM whatever the mode.
    check_sorted : bool, default=True
        CPU disk mode checks that the selected sparse matrix has
        sorted minor indices (anndata-rs rejects unsorted ones). It reads a few
        contiguous windows of the file; pass ``False`` to skip it for files
        known to be sorted (saves time on network filesystems).
    **kwargs
        With ``storage='disk'``, pass ``layer='counts'`` to read a named
        layer as ``X``. Alternatively, ``X_key`` accepts ``'X'`` (the default),
        ``'layers/<name>'``, or ``'raw/X'``. Selecting ``'raw/X'`` uses the
        columns and annotations from ``raw.var`` and ``raw.varm``. Top-level
        layers, varm and varp belong to the original gene axis and are omitted. GPU
        disk mode also accepts ``chunk_size``. Table options are forwarded
        to ``pandas.read_csv``.

    Returns
    -------
    anndata.AnnData, AnnDataOOM or pandas.DataFrame
        Loaded object (for ``.h5ad``) or DataFrame (for table files).

    Raises
    ------
    ImportError
        If ``anndataoom`` (CPU modes) or ``dask`` (GPU mode), both hard
        dependencies, are missing from the environment.
    ValueError
        If ``storage``/``backend`` is invalid, the file suffix is unsupported,
        or the ``.h5ad`` has an unsorted sparse ``X`` (AnnDataOOM; see
        :func:`ov.utils.convert_adata_for_rust`).
    """
    ext = Path(path).suffix.lower()
    if storage in ('python', 'rust') and backend is None:  # read(path, 'rust')
        storage, backend = 'memory', storage

    if ext == '.h5ad':
        if kwargs.get("X_key") is not None and not (
            backend == "rust" or (backend is None and storage == "disk")
        ):
            raise ValueError("X_key requires storage='disk'.")
        if backend is not None:
            import warnings
            if backend not in ('python', 'rust'):
                raise ValueError("backend must be 'python' or 'rust' (deprecated; use storage=)")
            warnings.warn(
                f"ov.read(backend={backend!r}) is deprecated; use "
                f"storage={'memory' if backend == 'python' else 'disk'!r} "
                "(storage='disk' streams to the GPU in ov.settings.gpu_init() mode).",
                FutureWarning, stacklevel=2)
            if backend == 'python':
                return _anndata_read_h5ad(path, **kwargs)
            return _read_h5ad_rust(path, check_sorted=check_sorted, **kwargs)
        if storage == 'memory':
            fast = None if kwargs else _read_h5ad_threaded(path)
            return fast if fast is not None else _anndata_read_h5ad(path, **kwargs)
        if storage == 'disk':
            from ..._settings import settings
            if settings.mode == 'gpu':
                from ...pp._dask import read_h5ad as _read_h5ad_dask
                return _read_h5ad_dask(path, **kwargs)
            kwargs.pop('chunk_size', None)
            return _read_h5ad_rust(path, check_sorted=check_sorted, **kwargs)
        raise ValueError("storage must be 'memory' or 'disk'")

    if ext in {'.csv', '.tsv', '.txt', '.gz'}:
        sep = '\t' if ext in {'.tsv', '.txt'} or path.endswith(('.tsv.gz', '.txt.gz')) else ','
        return pd.read_csv(path, sep=sep, **kwargs)

    raise ValueError('The type is not supported.')
