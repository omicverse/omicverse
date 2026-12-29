"""Optional access to the independently distributed ov-radiomics package.

Start with a synthetic image and its region of interest::

    import omicverse as ov
    sample = ov.radiomics.datasets.phantom()
    cohort = ov.radiomics.Radiomics.from_images(sample)
    print(len(cohort.features))
    print(ov.radiomics.recipes.catalog())

Find a research task using English or Chinese even before installing the
external imaging backend::

    measure = ov.find_function("影像组学")
    cohort = measure(sample)
    view = cohort.to_anndata()
    ov.report.from_anndata(view, output="radiomics.html")

An imaging AnnData view is sample-by-feature. Reading that view back through
Radiomics.from_anndata requires the cohort API of ov-radiomics 0.1.1 or later.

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
    "read_study",
    "train_models",
    "plot_lasso_path",
    "plot_lasso_cv",
    "pathology",
    "clinical",
    "dicom",
)

# These modules are absent from earlier 0.1.0 development wheels.
_STUDY_API = {"doctor", "read", "settings", "tl", "errors"}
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
    if name == "tasks":
        return import_module(".tasks", __name__)
    if name not in _EXPORTS and name not in _STUDY_API:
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
    return sorted(set(globals()) | set(_EXPORTS) | _STUDY_API | {"tasks"})
