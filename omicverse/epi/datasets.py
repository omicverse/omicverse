r"""``ov.epi.datasets`` — fetch-on-demand example epigenomics datasets.

Convenience wrappers over epione's pooch registry
(:func:`epione.utils.register_datasets`). Each fetcher downloads (once,
then caches under epione's pooch cache) a small public dataset suitable
for running an ``ov.epi`` tutorial end-to-end, mirroring the
``scanpy.datasets`` style.

>>> import omicverse as ov
>>> frag = ov.epi.datasets.atac_pbmc5k_fragments()   # 10x PBMC 5k fragments
>>> adata = ov.epi.datasets.atac_pbmc5k()            # prebuilt tile-matrix h5ad
"""

from __future__ import annotations

from ._utils import epione_module, import_epione


def register_datasets():
    r"""Return epione's :class:`pooch.Pooch` example-data registry.

    Use ``.fetch(key)`` to download any registered file; see
    :data:`available_keys` for the catalogue. Wraps
    :func:`epione.utils.register_datasets`.
    """
    return epione_module("utils").register_datasets()


def available_keys():
    """List the keys available in epione's example-data registry."""
    return list(register_datasets().registry.keys())


def _fetch(key: str) -> str:
    return register_datasets().fetch(key)


def _read_h5ad(path: str):
    import anndata as ad
    return ad.read_h5ad(path)


# ---- 10x PBMC 5k scATAC ----------------------------------------------------
def atac_pbmc5k_fragments() -> str:
    """Path to the 10x PBMC-5k scATAC ``fragments.tsv.gz`` (GRCh38).

    Feed straight into :func:`ov.epi.pp.import_fragments`.
    """
    return _fetch("atac_pbmc_5k.tsv.gz")


def atac_pbmc5k(annotated: bool = False):
    """Prebuilt 10x PBMC-5k scATAC tile-matrix AnnData (GRCh38).

    Parameters
    ----------
    annotated
        If True, return the version carrying published cell-type labels
        (``atac_pbmc_5k_annotated.h5ad``); otherwise the unlabeled
        tile-matrix (``atac_pbmc_5k.h5ad``).
    """
    key = "atac_pbmc_5k_annotated.h5ad" if annotated else "atac_pbmc_5k.h5ad"
    return _read_h5ad(_fetch(key))


# ---- 10x PBMC 500 scATAC (smallest) ---------------------------------------
def atac_pbmc500_fragments(downsample: bool = False) -> str:
    """Path to the 10x PBMC-500 scATAC ``fragments.tsv.gz`` (GRCh38).

    The smallest fragments file in the registry — handy for fast,
    low-memory demos. Set ``downsample=True`` for the even smaller
    downsampled variant.
    """
    return _fetch("atac_pbmc_500_downsample.tsv.gz" if downsample else "atac_pbmc_500.tsv.gz")


# ---- 10x PBMC 10k multiome -------------------------------------------------
def pbmc10k_multiome():
    """The paired 10x PBMC-10k multiome ATAC + RNA AnnData pair (GRCh38).

    Returns
    -------
    (atac, rna)
        Two :class:`~anndata.AnnData` objects sharing cell barcodes —
        the input for :func:`ov.epi.tl.peak_to_gene`.
    """
    atac = _read_h5ad(_fetch("10x-Multiome-Pbmc10k-ATAC.h5ad"))
    rna = _read_h5ad(_fetch("10x-Multiome-Pbmc10k-RNA.h5ad"))
    return atac, rna


def pbmc10k_atac_fragments() -> str:
    """Path to the 10x PBMC-10k multiome ATAC ``fragments.tsv.gz`` (GRCh38)."""
    return _fetch("pbmc_10k_atac.tsv.gz")


def __getattr__(name):  # forward e.g. raw registry helpers
    import_epione()
    return getattr(epione_module("datasets"), name)


__all__ = [
    "register_datasets", "available_keys", "atac_pbmc5k_fragments",
    "atac_pbmc5k", "atac_pbmc500_fragments", "pbmc10k_multiome",
    "pbmc10k_atac_fragments",
]


# -- epione's own documented loaders ----------------------------------------
#
# The four fetchers above pull single files out of the pooch registry by key.
# epione also ships eleven named loaders that assemble a dataset from several
# files and document what each one is; forwarding those is steadier than
# re-deriving keys here, which drift when the registry is reorganised.


def archr_hematopoiesis(*args, **kwargs):
    r"""ArchR's hematopoiesis fragment files. Wraps :func:`epione.datasets.archr_hematopoiesis`."""
    return epione_module("datasets").archr_hematopoiesis(*args, **kwargs)


def granja2021_cellline_mix(*args, **kwargs):
    r"""Cell-line mixture scATAC-seq with demuxlet doublet calls.

    Wraps :func:`epione.datasets.granja2021_cellline_mix`.
    """
    return epione_module("datasets").granja2021_cellline_mix(*args, **kwargs)


def corces2016_bulk_atac(*args, **kwargs):
    r"""Bulk ATAC-seq counts of sorted hematopoietic populations.

    Wraps :func:`epione.datasets.corces2016_bulk_atac`.
    """
    return epione_module("datasets").corces2016_bulk_atac(*args, **kwargs)


def drosophila_s2_hic(*args, **kwargs):
    r"""Drosophila S2 Hi-C from the HiCExplorer tutorial.

    Wraps :func:`epione.datasets.drosophila_s2_hic`. Input for
    :mod:`ov.epi.hic`.
    """
    return epione_module("datasets").drosophila_s2_hic(*args, **kwargs)


def hicexplorer_test_matrices(*args, **kwargs):
    r"""Small ``.cool`` matrices from HiCExplorer's test data.

    Wraps :func:`epione.datasets.hicexplorer_test_matrices`.
    """
    return epione_module("datasets").hicexplorer_test_matrices(*args, **kwargs)


def pbmc10k_multiome(*args, **kwargs):
    r"""Paired scRNA-seq and scATAC-seq of 10x PBMC 10k.

    Wraps :func:`epione.datasets.pbmc10k_multiome`.
    """
    return epione_module("datasets").pbmc10k_multiome(*args, **kwargs)


def pbmc10k_multiome_10x(*args, **kwargs):
    r"""The cellranger-arc output of the same 10x PBMC 10k sample.

    Wraps :func:`epione.datasets.pbmc10k_multiome_10x`.
    """
    return epione_module("datasets").pbmc10k_multiome_10x(*args, **kwargs)


def pbmc10k_multiome_atac(*args, **kwargs):
    r"""ATAC fragments and cell types of 10x Multiome PBMC 10k.

    Wraps :func:`epione.datasets.pbmc10k_multiome_atac`.
    """
    return epione_module("datasets").pbmc10k_multiome_atac(*args, **kwargs)


def pbmc3k_multiome_atac(*args, **kwargs):
    r"""ATAC files of the 10x Multiome PBMC 3k sample.

    Wraps :func:`epione.datasets.pbmc3k_multiome_atac`.
    """
    return epione_module("datasets").pbmc3k_multiome_atac(*args, **kwargs)


def zhang2023_hippocampus_atac_rna(*args, **kwargs):
    r"""Spatial ATAC-RNA-seq of a human hippocampus section.

    Wraps :func:`epione.datasets.zhang2023_hippocampus_atac_rna`.
    """
    return epione_module("datasets").zhang2023_hippocampus_atac_rna(*args, **kwargs)


def spatialglue_mouse_brain(*args, **kwargs):
    r"""Preprocessed mouse brain spatial ATAC-RNA-seq (SpatialGlue).

    Wraps :func:`epione.datasets.spatialglue_mouse_brain`.
    """
    return epione_module("datasets").spatialglue_mouse_brain(*args, **kwargs)


from ._utils import make_passthrough_getattr  # noqa: E402

__getattr__ = make_passthrough_getattr("datasets")
