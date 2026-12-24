"""Registry-only search must not require the standalone radiomics wheel."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def test_imaging_tasks_are_searchable_without_imaging_imports(tmp_path):
    source = Path(__file__).resolve().parents[1]
    code = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, sys.argv[1])
        import omicverse as ov

        for word, target in [
            ("radiomics", "image_features"),
            ("影像组学", "image_features"),
            ("Radiomics.from_images", "image_features"),
            ("ov.radiomics.recipes.run", "run_study"),
            ("影像质控", "audit_sequences"),
            ("DICOM to radiomics", "series_sample"),
            ("ov.radiomics.io.convert_rtstruct", "import_contours"),
            ("瘤周", "measure_regions"),
            ("ITH", "spatial_habitats"),
            ("临床联合模型", "compare_models"),
            ("影像预后分析", "survival_models"),
            ("影像多中心校正", "fit_combat"),
            ("外院验证", "lock_predictions"),
            ("影像科研报告", "export_results"),
        ]:
            fn = ov.find_function(word)
            assert fn is not None and fn.__name__ == target, (word, fn)
        assert callable(ov.radiomics.tasks.image_features)
        assert not {"ov_radiomics", "radiomics", "SimpleITK", "pydicom"} & set(sys.modules)
        try:
            ov.find_function("影像组学")(None)
        except ImportError as exc:
            assert "ov-radiomics" in str(exc)
        else:
            raise AssertionError("Backend must be external")
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", "-c", code, str(source)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf8",
        timeout=90,
    )
    assert not result.returncode, result.stderr + result.stdout[-2000:]


def test_search_in_a_redirected_windows_console():
    import inspect
    import io
    from contextlib import redirect_stdout

    import omicverse as ov

    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding="gbk", errors="strict") as stream:
        with redirect_stdout(stream):
            match = ov.find_function("影像组学", verbose=True)
        stream.flush()
        output = buffer.getvalue().decode("gbk")
        assert stream.errors == "strict" and stream.encoding == "gbk"
    assert inspect.unwrap(match) is inspect.unwrap(ov.radiomics.tasks.image_features)
    assert "image_features" in output


def test_tasks_forward_named_arguments(monkeypatch):
    from types import SimpleNamespace

    import omicverse as ov

    received = []

    def capture(*args, **kwargs):
        received.append((args, kwargs))

    tasks = ov.radiomics.tasks
    io = SimpleNamespace(from_dicom_series=capture, convert_rtstruct=capture)
    monkeypatch.setattr(tasks, "_load", lambda: SimpleNamespace(io=io))
    tasks.series_sample("series", "roi", sample_id="s", patient_id="p")
    tasks.import_contours(
        "images", "rt", "out", sample_id="s", patient_id="p", roi_name="tumor"
    )
    assert received == [
        (("series", "roi"), {"sample_id": "s", "patient_id": "p"}),
        (
            ("images", "rt", "out"),
            {"sample_id": "s", "patient_id": "p", "roi_name": "tumor"},
        ),
    ]


def test_installed_cohort_report_describes_samples_and_features(tmp_path):
    pytest.importorskip("anndata")
    installed = pytest.importorskip("ov_radiomics")
    if not hasattr(installed.Radiomics, "from_anndata"):
        pytest.skip("This development wheel predates imaging cohort views")
    from pandas.testing import assert_frame_equal

    import omicverse as ov

    study = ov.radiomics.tasks.image_features(ov.radiomics.datasets.phantom())
    view = study.to_anndata()
    assert any("extract" in step["name"] for step in ov.report.get_provenance(view))
    document = ov.report.from_anndata(view, output=tmp_path / "report.html")
    html = Path(document).read_text(encoding="utf8")
    assert "107 features" in html and "107 genes" not in html
    restored = ov.radiomics.Radiomics.from_anndata(view)
    assert_frame_equal(study.var, restored.var)
    assert study.input_protocol == restored.input_protocol
