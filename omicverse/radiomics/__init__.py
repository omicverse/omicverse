"""Optional access to the independently distributed ov-radiomics package.

Start with a synthetic image and its region of interest::

    import omicverse as ov
    sample = ov.radiomics.datasets.phantom()
    cohort = ov.radiomics.Radiomics.from_images(sample)
    print(len(cohort.features))
    print(ov.radiomics.recipes.catalog())

The external package owns all computations and optional imaging dependencies.
"""

from importlib import import_module
from types import ModuleType
from typing import Any, List

_EXPORTS = (
    "Radiomics",
    "datasets",
    "backend_info",
    "read_cohort",
    "filters",
    "io",
    "pp",
    "features",
    "regions",
    "voxel",
    "habitat",
    "delta",
    "multimodal",
    "harmonization",
    "ml",
    "evaluation",
    "explain",
    "pl",
    "report",
    "recipes",
    "validation",
    "study",
    "survival",
    "reliability",
    "FeatureSelector",
    "SplitPlan",
    "rank_features",
    "load_inference",
    "image",
    "mask",
    "ImageSample",
    "extract",
    "FeatureTable",
    "fit_fusion",
    "load_model",
    "evaluate",
    "interop",
)
__all__ = list(_EXPORTS)

_INSTALL = (
    "First install an accepted local wheel for your platform with: "
    "python -m pip install '<path-to-accepted-ov-radiomics-wheel.whl>'. "
    "After registry publication and activation of the extra, the future command "
    "will be: pip install 'omicverse[radiomics]'."
)


def _load() -> ModuleType:
    try:
        backend = import_module("ov_radiomics")
    except ImportError as exc:
        raise ImportError(
            "omicverse.radiomics requires the optional 'ov-radiomics' package. "
            + _INSTALL
        ) from exc

    # The adapter supports the stable 0.1 release series. Reject prerelease or
    # malformed identities as well as incompatible major/minor releases before
    # forwarding API objects. No packaging or imaging library is imported here.
    version = getattr(backend, "__version__", "")
    release = version.partition("+")[0] if isinstance(version, str) else ""
    components = release.split(".")
    if (
        len(components) < 3
        or components[:2] != ["0", "1"]
        or not all(component.isdecimal() for component in components)
    ):
        raise ImportError(
            "omicverse.radiomics requires ov-radiomics>=0.1.0,<0.2 "
            f"(found {version!r}). " + _INSTALL
        )
    return backend


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    backend = _load()
    try:
        return getattr(backend, name)
    except AttributeError as exc:
        raise ImportError(
            f"The installed ov-radiomics build does not expose {name!r}. "
            "Use a wheel containing this workflow. " + _INSTALL
        ) from exc


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_EXPORTS))
