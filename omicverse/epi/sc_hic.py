r"""``ov.epi.sc_hic`` — single-cell Hi-C.

Loading ``.scool`` collections, scHiCluster imputation and the cell embedding
built from imputed contacts, delegating to :mod:`epione.sc_hic`. Each function
imports epione internally.

The module docstring of :mod:`ov.epi` has listed scHiCluster since the adapter
was written, but no entry point existed; this provides it.
"""

from __future__ import annotations

from ._utils import epione_module, make_passthrough_getattr


def load_scool_cells(*args, **kwargs):
    r"""Load the per-cell matrices of a ``.scool`` file.

    Wraps :func:`epione.sc_hic.load_scool_cells`.
    """
    return epione_module("sc_hic").load_scool_cells(*args, **kwargs)


def load_cool_collection(*args, **kwargs):
    r"""Load a directory of single-cell ``.cool`` files as one collection.

    Wraps :func:`epione.sc_hic.load_cool_collection`.
    """
    return epione_module("sc_hic").load_cool_collection(*args, **kwargs)


def impute_cell_chromosome(*args, **kwargs):
    r"""scHiCluster imputation of one chromosome of one cell.

    Wraps :func:`epione.sc_hic.impute_cell_chromosome`. Use
    :func:`impute_cells` to run the whole collection.
    """
    return epione_module("sc_hic").impute_cell_chromosome(*args, **kwargs)


def impute_cells(*args, **kwargs):
    r"""scHiCluster imputation across cells and chromosomes.

    Wraps :func:`epione.sc_hic.impute_cells`. The imputed contacts are what
    :func:`embedding` reduces.
    """
    return epione_module("sc_hic").impute_cells(*args, **kwargs)


def embedding(*args, **kwargs):
    r"""Cell embedding from imputed single-cell contacts.

    Wraps :func:`epione.sc_hic.embedding`.
    """
    return epione_module("sc_hic").embedding(*args, **kwargs)


def plot_cell_contacts(*args, **kwargs):
    r"""Contact map of a single cell. Wraps :func:`epione.sc_hic.plot_cell_contacts`."""
    return epione_module("sc_hic").plot_cell_contacts(*args, **kwargs)


def plot_embedding(*args, **kwargs):
    r"""Scatter of the cell embedding. Wraps :func:`epione.sc_hic.plot_embedding`."""
    return epione_module("sc_hic").plot_embedding(*args, **kwargs)


__all__ = [
    "load_scool_cells",
    "load_cool_collection",
    "impute_cell_chromosome",
    "impute_cells",
    "embedding",
    "plot_cell_contacts",
    "plot_embedding",
]

__getattr__ = make_passthrough_getattr("sc_hic")
