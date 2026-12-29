r"""``ov.epi.hic`` — bulk Hi-C contact maps.

Pairs extraction, cooler construction, balancing and the standard contact
diagnostics, delegating to :mod:`epione.hic`. Each function imports epione
internally, so ``import omicverse`` stays light and cooler/pysam load only when
one of these is first called.

The module docstring of :mod:`ov.epi` has advertised Hi-C since the adapter was
written, but no entry point existed; this provides it.
"""

from __future__ import annotations

from ._utils import epione_module, make_passthrough_getattr


def pairs_from_bam(*args, **kwargs):
    r"""Extract a ``.pairs`` file from an aligned Hi-C BAM.

    Wraps :func:`epione.hic.pairs_from_bam`. The result is the input to
    :func:`ov.epi.hic.pairs_to_cool`.
    """
    return epione_module("hic").pairs_from_bam(*args, **kwargs)


def pairs_to_cool(*args, **kwargs):
    r"""Bin a ``.pairs`` file into a ``.cool`` contact matrix.

    Wraps :func:`epione.hic.pairs_to_cool`.
    """
    return epione_module("hic").pairs_to_cool(*args, **kwargs)


def balance_cool(*args, **kwargs):
    r"""Iterative-correction (ICE) balancing of a cooler.

    Wraps :func:`epione.hic.balance_cool`. Balancing is a prerequisite for the
    plots below, which read the balanced weights.
    """
    return epione_module("hic").balance_cool(*args, **kwargs)


def plot_contact_matrix(*args, **kwargs):
    r"""Heatmap of a contact matrix region. Wraps :func:`epione.hic.plot_contact_matrix`."""
    return epione_module("hic").plot_contact_matrix(*args, **kwargs)


def plot_coverage(*args, **kwargs):
    r"""Per-bin marginal coverage. Wraps :func:`epione.hic.plot_coverage`."""
    return epione_module("hic").plot_coverage(*args, **kwargs)


def plot_decay_curve(*args, **kwargs):
    r"""Contact probability against genomic distance.

    Wraps :func:`epione.hic.plot_decay_curve`.
    """
    return epione_module("hic").plot_decay_curve(*args, **kwargs)


__all__ = [
    "pairs_from_bam",
    "pairs_to_cool",
    "balance_cool",
    "plot_contact_matrix",
    "plot_coverage",
    "plot_decay_curve",
    "HIC_TOOLS",   # constant, resolved through __getattr__
]

# Anything in epione.hic not wrapped above stays reachable.
__getattr__ = make_passthrough_getattr("hic")
