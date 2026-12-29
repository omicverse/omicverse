"""Discoverable workflows backed by the separately installed ov-radiomics package.

Importing this module registers call signatures and examples. Resolving the
imaging backend is deferred to the call, preserving independent installation.
"""

from .._registry import register_function
from . import _load


@register_function(
    aliases=[
        "radiomics",
        "影像组学",
        "影像特征提取",
        "Radiomics.from_images",
        "ov.radiomics.Radiomics.from_images",
        "radiomics extraction",
    ],
    category="radiomics",
    description="Measure identified images and ROI masks in a radiomics cohort.",
    examples=[
        "study = ov.radiomics.tasks.image_features(ov.radiomics.datasets.phantom())"
    ],
    related=["audit_sequences", "compare_models"],
)
def image_features(samples, *, profile="original", **options):
    """Extract a 3D profile from an ImageSample or a cohort manifest with patient keys."""
    return _load().Radiomics.from_images(samples, profile=profile, **options)


@register_function(
    aliases=[
        "radiomics recipe",
        "研究课题",
        "影像组学示例",
        "recipes.run",
        "ov.radiomics.recipes.run",
    ],
    category="radiomics",
    description="Run an offline research example or an explicitly supplied local study.",
    examples=["fit = ov.radiomics.tasks.run_study(1, 'first-ct')"],
    related=["image_features", "export_results"],
)
def run_study(number, output, **options):
    """Run a numbered study in a new directory. Omitted data selects a simulation."""
    return _load().recipes.run(number, output, **options)


@register_function(
    aliases=["radiomics image QC", "影像质控", "序列重复检查", "multimodal.audit"],
    category="radiomics",
    description="Check repeated images, units, mask alignment and sequence coverage.",
    examples=[
        "qc = ov.radiomics.tasks.audit_sequences({'T1': 't1.csv'}, headers_only=True)"
    ],
    related=["image_features"],
)
def audit_sequences(series, *, headers_only=False, **options):
    """Audit named sequence manifests. The header-only option cannot compare voxels."""
    return _load().multimodal.audit(series, headers_only=headers_only, **options)


@register_function(
    aliases=["DICOM to radiomics", "影像序列转组学", "from_dicom_series"],
    category="radiomics",
    description="Convert one ov.radiology.DicomSeries and an explicit ROI to an image sample.",
    examples=[
        "sample = ov.radiomics.tasks.series_sample(series, 'roi.nii.gz', "
        "sample_id='S1', patient_id='P1')"
    ],
    related=["read_dicom_study", "image_features"],
)
def series_sample(series, mask=None, *, sample_id, patient_id, **options):
    """Check geometry, identity, intensities and labels before accepting a single series."""
    io = _load().io
    if not hasattr(io, "from_dicom_series"):
        raise ImportError(
            "Install an ov-radiomics wheel containing io.from_dicom_series."
        )
    return io.from_dicom_series(
        series, mask, sample_id=sample_id, patient_id=patient_id, **options
    )


@register_function(
    aliases=["ov.radiomics.io.convert_rtstruct", "radiomics RTSTRUCT", "放疗轮廓导入"],
    category="radiomics",
    description="Import a supported RT structure set with its original image series.",
    examples=[
        "ov.radiomics.tasks.import_contours('dicom', 'roi.dcm', 'output', "
        "sample_id='S1', patient_id='P1', roi_number=1)"
    ],
    related=["series_sample", "image_features"],
)
def import_contours(series_dir, rtstruct, output, *, sample_id, patient_id, **options):
    """Convert an explicitly selected ROI from a supported single-series RT structure set."""
    return _load().io.convert_rtstruct(
        series_dir,
        rtstruct,
        output,
        sample_id=sample_id,
        patient_id=patient_id,
        **options,
    )


@register_function(
    aliases=["peritumoral", "瘤周", "瘤周分层", "regions.extract"],
    category="radiomics",
    description="Measure labeled regions and physical peritumoral rings.",
    examples=[
        "regions = ov.radiomics.tasks.measure_regions(sample, rings_mm=(2, 4, 6))"
    ],
    related=["image_features", "spatial_habitats"],
)
def measure_regions(sample, *, rings_mm=(), **options):
    """Extract intralesional and perilesional measurements with explicit physical units."""
    return _load().regions.extract(sample, rings_mm=rings_mm, **options)


@register_function(
    aliases=["habitat radiomics", "肿瘤生境", "瘤内异质性", "ITH", "habitat.analyze"],
    category="radiomics",
    description="Measure spatial habitats and heterogeneity within a selected ROI.",
    examples=["result = ov.radiomics.tasks.spatial_habitats(sample, n_clusters=3)"],
    related=["measure_regions"],
)
def spatial_habitats(sample, **options):
    """Describe one scan. Cross-patient region IDs require a training-only cohort fit."""
    return _load().habitat.analyze(sample, **options)


@register_function(
    aliases=[
        "影像组学建模",
        "临床联合模型",
        "radiomics model comparison",
        "radiomics mRMR",
    ],
    category="radiomics",
    description="Compare prediction models using patient-grouped development folds.",
    examples=["fit = ov.radiomics.tasks.compare_models(study, models=['LR'], cv=3)"],
    related=["image_features", "export_results"],
)
def compare_models(cohort, **options):
    """Fit image, clinical or combined predictors using the declared research cohort."""
    return cohort.compare(**options)


@register_function(
    aliases=["影像生存模型", "影像预后分析", "radiomics Cox", "radiomics survival"],
    category="radiomics",
    description="Analyze right-censored follow-up with a predefined development cohort.",
    examples=["fit = ov.radiomics.tasks.survival_models(study, horizons=(12, 24, 36))"],
    related=["compare_models", "export_results"],
)
def survival_models(cohort, **options):
    """Fit Cox models using declared predictors. Specify time and event column roles."""
    return cohort.survival(**options)


@register_function(
    aliases=["影像多中心校正", "影像批次效应", "radiomics ComBat"],
    category="radiomics",
    description="Fit a ComBat correction on independent calibration records only.",
    examples=[
        "adjuster = ov.radiomics.tasks.fit_combat(pilot, batch='center', features=['texture'])"
    ],
    related=["compare_models"],
)
def fit_combat(calibration_data, *, batch, features, **options):
    """Freeze batch effects using a development calibration table for subsequent transform."""
    return (
        _load()
        .harmonization.ComBat(batch=batch, features=features, **options)
        .fit(calibration_data)
    )


@register_function(
    aliases=[
        "外院验证",
        "影像外部验证",
        "radiomics external validation",
        "validation.freeze",
    ],
    category="radiomics",
    description="Lock unlabeled external predictions before the site receives outcomes.",
    examples=[
        "digest = ov.radiomics.tasks.lock_predictions("
        "'model.rad-inference', 'study.json', 'predictions', study_type='independent_site')"
    ],
    related=["export_results"],
)
def lock_predictions(model, study, output, *, study_type, **options):
    """Return an independently retained digest for a subsequent validation.score_site call."""
    return _load().validation.freeze(
        model, study, output, study_type=study_type, **options
    )


@register_function(
    aliases=["影像科研报告", "影像研究图表", "radiomics report", "radiomics ROC"],
    category="radiomics",
    description="Export selected tables and publication figures from a fitted result.",
    examples=[
        "ov.radiomics.tasks.export_results(fit, 'figures', formats=('html', 'pdf'))"
    ],
    related=["run_study", "compare_models"],
)
def export_results(result, output, **options):
    """Export a completed study. Individual records require explicit inclusion."""
    return _load().report.export(result, output, **options)
