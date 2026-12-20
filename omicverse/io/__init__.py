r"""
Input/Output utilities for OmicVerse datasets.

Subpackages:
    general: Shared I/O helpers for tabular data and serialization.
    bulk: I/O helpers for bulk omics resources.
    single: I/O helpers for single-cell data.
    spatial: I/O helpers for spatial omics data.
    cytometry: I/O helpers for flow / mass cytometry (.fcs).

Compatibility shortcuts:
    - ``ov.io.read(...)``
    - ``ov.io.read_h5ad(...)``
    - ``ov.io.read_10x_h5(...)``
    - ``ov.io.read_10x_mtx(...)``
    - ``ov.io.read_visium(...)``, ``ov.io.read_visium_hd(...)``,
      ``ov.io.read_xenium(...)``, ``ov.io.read_stereoseq(...)`` — every reader
      in ``ov.io.spatial`` is reachable here under the same name
    - ``ov.io.read_fcs(...)``
    - ``ov.io.read_csv(...)``, ``ov.io.save(...)``, ``ov.io.load(...)``
"""

# Subpackages are bound lazily (PEP 562). Importing them all eagerly made
# `ov.read` on a plain .h5ad pull in cytometry and spatial, and through
# spatial's _settings import the whole plotting and numba stack.
_SUBPKGS = ("bulk", "cytometry", "general", "single", "spatial")

# Every public spatial reader is re-exported here, deliberately. The list used
# to hold five of the eight, and the three it left out were `read_visium`,
# `read_atera` and `read_stereoseq` — so `ov.io.read_visium_hd` worked while
# `ov.io.read_visium`, the commonest call of the set, raised AttributeError.
# Nothing distinguished the five from the three; downstream code and docs read
# the namespace as uniform and wrote the shorter form, which then failed at
# runtime. Adding a reader to `spatial.__all__` without adding it here
# reintroduces that trap.
_LAZY = {
    "parse_spillover": "cytometry", "read_fcs": "cytometry",
    "load": "general", "read_csv": "general", "read_table": "general", "save": "general",
    "read": "single", "read_10x_h5": "single", "read_10x_mtx": "single", "read_h5ad": "single",
    "bin_stereoseq": "spatial", "read_atera": "spatial", "read_nanostring": "spatial",
    "read_stereoseq": "spatial", "read_visium": "spatial", "read_visium_hd": "spatial",
    "read_visium_hd_bin": "spatial", "read_visium_hd_seg": "spatial",
    "read_xenium": "spatial", "write_visium_hd_cellseg": "spatial",
}


def __getattr__(name):
    """Resolve a reader (or a subpackage) on first use, PEP 562.

    Eagerly importing all five subpackages meant `ov.read` on a plain .h5ad
    executed io.cytometry and io.spatial; io.spatial reaches omicverse._settings,
    which reached omicverse.utils and from there seaborn, numba and sklearn --
    roughly 3 s of imports that reading an h5ad does not need.
    """
    import importlib
    if name in _SUBPKGS:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    sub = _LAZY.get(name)
    if sub is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    obj = getattr(importlib.import_module(f".{sub}", __name__), name)
    globals()[name] = obj
    return obj


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | set(_SUBPKGS))


__all__ = [
    "general",
    "bulk",
    "single",
    "spatial",
    "cytometry",
    # top-level compatibility exports
    "read",
    "read_h5ad",
    "read_10x_h5",
    "read_10x_mtx",
    "read_visium",
    "read_visium_hd",
    "read_visium_hd_bin",
    "read_visium_hd_seg",
    "write_visium_hd_cellseg",
    "read_nanostring",
    "read_xenium",
    "read_atera",
    "read_stereoseq",
    "bin_stereoseq",
    "read_fcs",
    "parse_spillover",
    "read_csv",
    "read_table",
    "save",
    "load",
]
