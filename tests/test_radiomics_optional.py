"""The optional radiomics facade stays lazy and forwards supported API objects."""

from __future__ import annotations

import importlib.util
import runpy
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "omicverse" / "radiomics" / "__init__.py"


@pytest.fixture
def adapter():
    spec = importlib.util.spec_from_file_location("radiomics_under_test", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plain_import_needs_only_standard_library(tmp_path):
    code = textwrap.dedent(
        """
        import importlib.abc
        import sys

        sys.path.insert(0, sys.argv[1])
        forbidden = {
            "ov_radiomics", "SimpleITK", "radiomics", "pydicom", "nibabel",
        }

        class BlockImaging(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in forbidden:
                    raise AssertionError("Unexpected imaging import: " + fullname)

        sys.meta_path.insert(0, BlockImaging())
        import omicverse as ov
        assert "omicverse.radiomics" not in sys.modules
        facade = ov.radiomics
        import omicverse.radiomics as radiomics

        assert facade is radiomics
        assert "radiomics" in ov.__all__
        assert "radiomics" in dir(ov)
        assert set(radiomics._EXPORTS) <= set(dir(radiomics))
        assert "ov_radiomics" not in sys.modules
        print("Standard-library-only import did not load imaging packages.")
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(ROOT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_real_missing_backend_in_standard_library_process(tmp_path):
    code = textwrap.dedent(
        """
        import sys

        sys.path.insert(0, sys.argv[1])
        import omicverse.radiomics as radiomics

        assert "ov_radiomics" not in sys.modules
        try:
            radiomics.ImageSample
        except ImportError as exc:
            assert "pip install 'omicverse[radiomics]'" in str(exc)
            assert isinstance(exc.__cause__, ModuleNotFoundError)
        else:
            raise AssertionError("A process without site-packages loaded a backend.")
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(ROOT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_unknown_attribute_and_dir_do_not_load_backend(adapter, monkeypatch):
    def unexpected():
        raise AssertionError("Unknown attributes must not load a backend.")

    monkeypatch.setattr(adapter, "_load", unexpected)
    with pytest.raises(AttributeError, match="unknown_feature"):
        getattr(adapter, "unknown_feature")
    assert set(adapter._EXPORTS) <= set(dir(adapter))


@pytest.mark.parametrize(
    "cause",
    [
        ModuleNotFoundError("Missing optional package.", name="ov_radiomics"),
        ImportError("Simulated incompatible native extension."),
    ],
)
def test_unavailable_backend_explains_optional_install(adapter, monkeypatch, cause):
    def unavailable(name):
        assert name == "ov_radiomics"
        raise cause

    monkeypatch.setattr(adapter, "import_module", unavailable)
    with pytest.raises(
        ImportError, match="pip install 'omicverse\\[radiomics\\]'"
    ) as error:
        getattr(adapter, "ImageSample")
    assert error.value.__cause__ is cause


@pytest.mark.parametrize("version", ["0.1.0", "0.1.9", "0.1.0+candidate"])
def test_supported_backend_forwards_explicit_exports(adapter, monkeypatch, version):
    backend = ModuleType("ov_radiomics")
    backend.__version__ = version
    for name in adapter._EXPORTS:
        setattr(backend, name, object())
    monkeypatch.setattr(adapter, "import_module", lambda name: backend)
    assert isinstance(adapter._EXPORTS, tuple)
    assert adapter.__all__ == list(adapter._EXPORTS)
    for name in adapter._EXPORTS:
        assert getattr(adapter, name) is getattr(backend, name)


@pytest.mark.parametrize(
    "version", ["0.0.9", "0.2.0", "1.0.0", "0.1.0rc1", "bad", None]
)
def test_incompatible_version_is_explicit(adapter, monkeypatch, version):
    backend = ModuleType("ov_radiomics")
    backend.__version__ = version
    monkeypatch.setattr(adapter, "import_module", lambda name: backend)
    with pytest.raises(ImportError, match="ov-radiomics>=0.1.0,<0.2") as error:
        getattr(adapter, "extract")
    assert "pip install 'omicverse[radiomics]'" in str(error.value)


def test_every_export_and_interop_function_exists_in_installed_package():
    backend = pytest.importorskip("ov_radiomics")
    from omicverse import radiomics

    for name in radiomics._EXPORTS:
        assert getattr(radiomics, name) is getattr(backend, name)
    for name in ("from_arrays", "from_anndata", "snapshot_wsidata", "from_wsidata"):
        assert callable(getattr(backend.interop, name))
        assert getattr(radiomics.interop, name) is getattr(backend.interop, name)


def test_small_array_tutorial_matches_independent_package_exactly():
    backend = pytest.importorskip("ov_radiomics")
    from pandas.testing import assert_frame_equal

    from omicverse import radiomics

    tutorial = runpy.run_path(str(ROOT / "examples" / "radiomics_optional.py"))
    direct = tutorial["extract_small_array"](backend)
    adapted = tutorial["extract_small_array"](radiomics)
    assert_frame_equal(direct, adapted, check_exact=True)


def test_installed_workflows_match_independent_backend():
    backend = pytest.importorskip("ov_radiomics")
    from pandas.testing import assert_frame_equal

    import omicverse as ov

    api = ov.radiomics
    sample = api.datasets.phantom()
    for profile, count in (("original", 107), ("transforms", 572)):
        direct = backend.Radiomics.from_images(sample, profile=profile)
        adapted = api.Radiomics.from_images(sample, profile=profile)
        assert len(adapted.features) == count
        assert_frame_equal(direct.data, adapted.data, check_exact=True)
        assert direct.data.attrs == adapted.data.attrs
    table = api.datasets.survival()
    direct = backend.Radiomics(table, features=["age", "score"]).survival()
    via_ov = api.Radiomics(table, features=["age", "score"]).survival()
    assert_frame_equal(direct.predictions, via_ov.predictions, check_exact=True)
    cohort = api.datasets.binary()
    terms = ["volume", "texture", "age"]
    direct = backend.Radiomics(cohort, features=terms).compare(center="center")
    via_ov = api.Radiomics(cohort, features=terms).compare(center="center")
    assert_frame_equal(direct.metrics, via_ov.metrics, check_exact=True)
    assert_frame_equal(direct.predictions, via_ov.predictions, check_exact=True)


def test_regional_measurements_and_study_replay_match_backend(tmp_path):
    backend = pytest.importorskip("ov_radiomics")
    from pandas.testing import assert_frame_equal

    from omicverse import radiomics

    sample = radiomics.datasets.phantom()
    for mode in ("2d", "2.5d"):
        direct = backend.regions.extract(sample, mode=mode)
        via_ov = radiomics.regions.extract(sample, mode=mode)
        assert_frame_equal(direct.features, via_ov.features, check_exact=True)
    assert radiomics.pl.roc is backend.pl.roc
    assert_frame_equal(radiomics.recipes.catalog(), backend.recipes.catalog())
    directory = tmp_path / "study"
    result = radiomics.recipes.run(1, directory)
    assert result.summary["synthetic"]
    assert result.summary["verified_rows"] == 16
    table = directory / "unlabeled.csv"
    assert_frame_equal(
        backend.recipes.predict(directory, table),
        radiomics.recipes.predict(directory, table),
        check_exact=True,
    )


def test_build_without_requested_workflow_has_actionable_error(adapter, monkeypatch):
    backend = ModuleType("ov_radiomics")
    backend.__version__ = "0.1.0"
    monkeypatch.setattr(adapter, "_load", lambda: backend)
    with pytest.raises(ImportError, match="does not expose 'Radiomics'"):
        adapter.Radiomics
