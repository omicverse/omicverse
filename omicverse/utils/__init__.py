r"""
Utility functions for data handling and analysis.

This module provides essential utility functions for data I/O, manipulation,
visualization, clustering, and various computational tasks across the omicverse
ecosystem. It serves as the foundation for many higher-level analysis functions.

Data I/O and manipulation:
    read: Universal data reader for various formats
    read_csv, read_10x_mtx, read_h5ad, read_10x_h5: Format-specific readers
    data_downloader: Download datasets and models
    geneset_prepare: Prepare gene sets for analysis
    get_gene_annotation: Gene annotation utilities
    
Visualization utilities:
    palette: Color palette management
    ov_plot_set, plot_set: Global plot settings
    Various plotting helper functions
    
Clustering and analysis:
    cluster: General clustering functions
    LDA_topic: Topic modeling for single-cell data
    filtered, refine_label: Data filtering and label refinement
    
Statistical and computational tools:
    correlation_pseudotime: Pseudotime correlation analysis
    np_mean, np_std: Numpy-based statistical functions
    neighbors: Neighbor graph construction
    mde: Minimum distortion embedding
    
Data structures and conversion:
    anndata_sparse: Sparse matrix utilities for AnnData
    store_layers, retrieve_layers: Layer management
    
Specialized analysis:
    roe: Ratio of expression analysis
    cal_paga, plot_paga: PAGA trajectory analysis
    venny4py: Venn diagram utilities
    syn: Synthetic data generation
    scatterplot: Advanced scatter plot functions
    knn: K-nearest neighbors utilities
    heatmap: Heatmap generation and customization
    lsi: Latent semantic indexing

Examples:
    >>> import omicverse as ov
    >>> # Data reading
    >>> adata = ov.utils.read('data.h5ad')
    >>> 
    >>> # Clustering
    >>> labels = ov.utils.cluster(
    ...     adata.obsm['X_pca'], 
    ...     method='leiden', 
    ...     resolution=0.5
    ... )
    >>> 
    >>> # Visualization setup
    >>> ov.utils.ov_plot_set()
    >>> 
    >>> # Download data
    >>> ov.utils.data_downloader('pbmc3k')
"""

# All functions imported via wildcard imports from submodules

# ---------------------------------------------------------------------------
# Submodules are bound lazily (PEP 562).
#
# Importing them eagerly meant that any module doing `from ..utils import X` --
# 154 of them do -- paid for _genomics (networkx, statsmodels), _heatmap
# (matplotlib, and through omicverse.pl, seaborn) and _neighboors (numba,
# sklearn). `ov.pp.qc` on a 2,702-spot slice spent 3.7 s of its first call
# there, none of it on anything qc needs.
#
# _LAZY maps every name this package used to re-export to the submodule that
# defines it, so `from omicverse.utils import plot_heatmap` still works and
# still returns the same object -- it just loads matplotlib at that moment
# rather than at import of omicverse.utils.
# ---------------------------------------------------------------------------
_LAZY = {
    'read_gtf': ('_genomics', 'read_gtf'),
    'Gtf': ('_genomics', 'Gtf'),
    'Array': ('_lsi', 'Array'),
    'DefaultOverrideWarning': ('_provenance', 'DefaultOverrideWarning'),
    'LDA_topic': ('_cluster', 'LDA_topic'),
    'PAGA_tree': ('_paga', 'PAGA_tree'),
    'PreflightResult': ('_sample_metadata_alignment', 'PreflightResult'),
    'RegistryScanner': ('_ovagent_lookup', 'RegistryScanner'),
    '_infer_species_and_release': ('_gene_id_conversion', '_infer_species_and_release'),
    'additional_colors': ('_heatmap', 'additional_colors'),
    'adjust_palette': ('_heatmap', 'adjust_palette'),
    'align_samples': ('_sample_metadata_alignment', 'align_samples'),
    'align_to_common': ('_sample_metadata_alignment', 'align_to_common'),
    'anndata_sparse': ('_data', 'anndata_sparse'),
    'audit_override': ('_provenance', 'audit_override'),
    'blue_palette': ('_plot', 'blue_palette'),
    'cal_paga': ('_paga', 'cal_paga'),
    'calc_kBET': ('_neighboors', 'calc_kBET'),
    'calc_kSIM': ('_neighboors', 'calc_kSIM'),
    'check_deliverable': ('_provenance', 'check_deliverable'),
    'clear_provenance': ('_provenance', 'clear_provenance'),
    'clip': ('_heatmap', 'clip'),
    'cluster': ('_cluster', 'cluster'),
    'compare_shannon_diversity': ('_shannon_diversity', 'compare_shannon_diversity'),
    'compare_to_default': ('_provenance', 'compare_to_default'),
    'convert2gene_id': ('_gene_id_conversion', 'convert2gene_id'),
    'convert2gene_symbol': ('_gene_id_conversion', 'convert2gene_symbol'),
    'convert2symbol': ('_gene_id_conversion', 'convert2symbol'),
    'convert_adata_for_rust': ('_data', 'convert_adata_for_rust'),
    'convert_to_pandas': ('_data', 'convert_to_pandas'),
    'correlation_pseudotime': ('_data', 'correlation_pseudotime'),
    'declare_departure': ('_provenance', 'declare_departure'),
    'default_color': ('_heatmap', 'default_color'),
    'default_palette': ('_heatmap', 'default_palette'),
    'diffmap': ('_scatterplot', 'diffmap'),
    'download_CaDRReS_model': ('_data', 'download_CaDRReS_model'),
    'download_GDSC_data': ('_data', 'download_GDSC_data'),
    'download_geneid_annotation_pair': ('_data', 'download_geneid_annotation_pair'),
    'download_pathway_database': ('_data', 'download_pathway_database'),
    'download_tosica_gmt': ('_data', 'download_tosica_gmt'),
    'draw_graph': ('_scatterplot', 'draw_graph'),
    'easter_egg': ('_data', 'easter_egg'),
    'embedding': ('_scatterplot', 'embedding'),
    'filtered': ('_cluster', 'filtered'),
    'gen_mpl_labels': ('_plot', 'gen_mpl_labels'),
    'geneset_prepare': ('_data', 'geneset_prepare'),
    'geneset_wordcloud': ('_plot', 'geneset_wordcloud'),
    'get_colors': ('_heatmap', 'get_colors'),
    'get_gene_annotation': ('_data', 'get_gene_annotation'),
    'green_palette': ('_plot', 'green_palette'),
    'gtf_to_pair_tsv': ('_data', 'gtf_to_pair_tsv'),
    'id2symbol': ('_gene_id_conversion', 'id2symbol'),
    'initialize_skill_registry': ('_ovagent_lookup', 'initialize_skill_registry'),
    'installed_version': ('_versions', 'installed_version'),
    'interpret_colorkey': ('_heatmap', 'interpret_colorkey'),
    'is_categorical': ('_heatmap', 'is_categorical'),
    'is_list': ('_heatmap', 'is_list'),
    'is_list_of_str': ('_heatmap', 'is_list_of_str'),
    'is_list_or_array': ('_heatmap', 'is_list_or_array'),
    'is_view': ('_heatmap', 'is_view'),
    'load': ('_data', 'load'),
    'load_metabolights': ('_metabolights', 'load_metabolights'),
    'load_signatures_from_file': ('_data', 'load_signatures_from_file'),
    'logger': ('_syn', 'logger'),
    'lsi': ('_lsi', 'lsi'),
    'make_dense': ('_heatmap', 'make_dense'),
    'mde': ('_mde', 'mde'),
    'neighbors': ('_neighboors', 'neighbors'),
    'np_mean': ('_data', 'np_mean'),
    'np_std': ('_data', 'np_std'),
    'odds_ratio': ('_odds_ratio', 'odds_ratio'),
    'optimal_resolution': ('_resolution', 'optimal_resolution'),
    'orange_palette': ('_plot', 'orange_palette'),
    'ov_plot_set': ('_plot', 'ov_plot_set'),
    'palette': ('_plot', 'palette'),
    'pancreas': ('_syn', 'pancreas'),
    'patch_rust_adata': ('_anndata_rust_patch', 'patch_rust_adata'),
    'pca': ('_scatterplot', 'pca'),
    'plot_ConvexHull': ('_plot', 'plot_ConvexHull'),
    'plot_boxplot': ('_plot', 'plot_boxplot'),
    'plot_cellproportion': ('_plot', 'plot_cellproportion'),
    'plot_embedding_celltype': ('_plot', 'plot_embedding_celltype'),
    'plot_heatmap': ('_heatmap', 'plot_heatmap'),
    'plot_network': ('_plot', 'plot_network'),
    'plot_odds_ratio_heatmap': ('_odds_ratio', 'plot_odds_ratio_heatmap'),
    'plot_paga': ('_paga', 'plot_paga'),
    'plot_pca_variance_ratio': ('_plot', 'plot_pca_variance_ratio'),
    'plot_resolution_optimization': ('_resolution', 'plot_resolution_optimization'),
    'plot_set': ('_plot', 'plot_set'),
    'plot_shannon_diversity': ('_shannon_diversity', 'plot_shannon_diversity'),
    'plot_text_set': ('_plot', 'plot_text_set'),
    'plotset': ('_plot', 'plotset'),
    'predefined_signatures': ('_data', 'predefined_signatures'),
    'preflight_alignment': ('_sample_metadata_alignment', 'preflight_alignment'),
    'print_tree': ('_data', 'print_tree'),
    'provenance_dir': ('_provenance', 'provenance_dir'),
    'provenance_log': ('_provenance', 'provenance_log'),
    'provenance_report': ('_provenance', 'provenance_report'),
    'pyomic_palette': ('_plot', 'pyomic_palette'),
    'read': ('_data', 'read'),
    'read_10x_h5': ('_data', 'read_10x_h5'),
    'read_10x_mtx': ('_data', 'read_10x_mtx'),
    'read_csv': ('_data', 'read_csv'),
    'read_h5ad': ('_data', 'read_h5ad'),
    'record_output': ('_provenance', 'record_output'),
    'red_palette': ('_plot', 'red_palette'),
    'refine_label': ('_cluster', 'refine_label'),
    'registry_lookup': ('_ovagent_lookup', 'registry_lookup'),
    'registry_summary': ('_ovagent_lookup', 'registry_summary'),
    'resolution_stability_analysis': ('_resolution', 'resolution_stability_analysis'),
    'retrieve_layers': ('_data', 'retrieve_layers'),
    'roe': ('_roe', 'roe'),
    'roe_plot_heatmap': ('_roe', 'roe_plot_heatmap'),
    'save': ('_data', 'save'),
    'set_colors_for_categorical_obs': ('_heatmap', 'set_colors_for_categorical_obs'),
    'set_seed': ('_seed', 'set_seed'),
    'shannon_diversity': ('_shannon_diversity', 'shannon_diversity'),
    'skill_lookup': ('_ovagent_lookup', 'skill_lookup'),
    'spatial': ('_scatterplot', 'spatial'),
    'stacking_vol': ('_plot', 'stacking_vol'),
    'store_layers': ('_data', 'store_layers'),
    'strings_to_categoricals': ('_heatmap', 'strings_to_categoricals'),
    'symbol2id': ('_gene_id_conversion', 'symbol2id'),
    'synthetic_iid': ('_syn', 'synthetic_iid'),
    'tfidf': ('_lsi', 'tfidf'),
    'ticks_range': ('_plot', 'ticks_range'),
    'to_list': ('_heatmap', 'to_list'),
    'to_memory': ('_oom', 'to_memory'),
    'transform_roe_values': ('_roe', 'transform_roe_values'),
    'tsne': ('_scatterplot', 'tsne'),
    'umap': ('_scatterplot', 'umap'),
    'url_datadir': ('_syn', 'url_datadir'),
    'validated_defaults': ('_provenance', 'validated_defaults'),
    'venny4py': ('_venn', 'venny4py'),
    'version_at_least': ('_versions', 'version_at_least'),
    'version_lt': ('_versions', 'version_lt'),
    'weighted_knn_trainer': ('_knn', 'weighted_knn_trainer'),
    'weighted_knn_transfer': ('_knn', 'weighted_knn_transfer'),
    'wrap_dataframe': ('_data', 'wrap_dataframe'),
    'write_provenance': ('_provenance', 'write_provenance'),
}



#from ._genomics import *

# Import smart_agent module to make it accessible and expose key entrypoints
# Store verifier with a private name first to ensure reference is preserved
from . import agent_backend, agent_backend_streaming, biocontext, smart_agent
from . import ovagent  # ensure ovagent subpackage is a direct attribute
from . import verifier as _verifier_module
from .agent_backend import BackendConfig, OmicVerseLLMBackend, Usage
from .smart_agent import Agent, OmicVerseAgent, list_supported_models

# P0-2 / P0-3 / P1-1 / P2-1 / P2-2: New agent infrastructure modules
from .agent_config import AgentConfig, HarnessConfig, SandboxFallbackPolicy
from .agent_errors import (
    OVAgentError, WorkflowNeedsFallback, ProviderError,
    ConfigError, ExecutionError, SandboxDeniedError,
)
from .agent_reporter import AgentEvent, EventLevel, Reporter, make_reporter
from .context_compactor import ContextCompactor, estimate_tokens
from .session_history import SessionHistory, HistoryEntry
# gpuex is reached through __getattr__ below: importing it here pulls
# gpuex.umap._embedding, and with it sklearn, into every `from ..utils
# import X`. ov.utils.gpuex.scipy.rankdata still works.
from .harness import (
    HARNESS_EVENT_TYPES,
    STREAM_EVENT_TYPES,
    ArtifactRef,
    HarnessEvent,
    RunTrace,
    RunTraceRecorder,
    RunTraceStore,
    StepTrace,
    build_stream_event,
    make_step_id,
    make_trace_id,
    make_turn_id,
)

# Python 3.10 compatibility: Provide __getattr__ to dynamically return verifier
# This ensures getattr(omicverse.utils, 'verifier') works in unittest.mock.patch
def __getattr__(name):
    """Dynamically return module attributes for submodule and symbol resolution.

    Handles two cases that arise when sys.modules is manipulated (e.g. by test
    isolation stubs) and Python's normal import-time attribute-setting on the
    parent package is skipped:

    1. Submodule lookup: if ``omicverse.utils.<name>`` is in ``sys.modules``
       but was never set as an attribute on *this* module object (common when a
       test replaces ``sys.modules['omicverse.utils']`` with a fresh stub),
       return and cache the submodule so that ``getattr(omicverse.utils, name)``
       and ``monkeypatch.setattr("omicverse.utils.<name>.<sym>", ...)`` work.
    2. Legacy symbol forwarding for ``verifier`` and smart-agent entrypoints.
    """
    import sys as _sys

    # Fast-path: check if a submodule with this name is already imported
    fqn = f"{__name__}.{name}"
    submod = _sys.modules.get(fqn)
    if submod is not None:
        # Cache it on the module so future lookups are O(1)
        globals()[name] = submod
        return submod

    # Not imported yet: with the re-exports bound lazily, `omicverse.utils._data`
    # and friends are no longer bound as a side effect of this package's import,
    # so resolve a real submodule on demand to keep that access working.
    if not name.startswith("__"):
        import importlib.util as _ilu
        if _ilu.find_spec(fqn) is not None:
            import importlib
            submod = importlib.import_module(fqn)
            globals()[name] = submod
            return submod

    if name == 'verifier':
        return _verifier_module
    if name in {'Agent', 'OmicVerseAgent', 'list_supported_models'}:
        return getattr(smart_agent, name)

    # Lazily bound re-export: _LAZY maps every name this package used to import
    # eagerly to the submodule that defines it. Resolving here, rather than at
    # package import, is what keeps `from ..utils import X` from loading
    # networkx, matplotlib, seaborn, numba and sklearn.
    entry = _LAZY.get(name)
    if entry is not None:
        import importlib
        obj = getattr(importlib.import_module(f".{entry[0]}", __name__), entry[1])
        globals()[name] = obj
        return obj

    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | set(__all__))

# Also make verifier accessible via normal attribute access
verifier = _verifier_module

# Explicit public exports for stable, non-wildcard imports
__all__ = [
    # @ _seed
    "set_seed",
    # @ _oom
    "to_memory",
    # @ _metabolights
    "load_metabolights",
    # @ _data
    "read",
    "read_csv",
    "read_10x_mtx",
    "read_h5ad",
    "read_10x_h5",
    "convert_to_pandas",
    "wrap_dataframe",
    "download_CaDRReS_model",
    "download_GDSC_data",
    "download_pathway_database",
    "download_geneid_annotation_pair",
    "gtf_to_pair_tsv",
    "download_tosica_gmt",
    "geneset_prepare",
    "get_gene_annotation",
    "correlation_pseudotime",
    "store_layers",
    "retrieve_layers",
    "easter_egg",
    "save",
    "load",
    "convert_adata_for_rust",
    "anndata_sparse",
    "np_mean",
    "np_std",
    "load_signatures_from_file",
    "predefined_signatures",
    "print_tree",
    # @ _anndata_rust_patch
    "patch_rust_adata",
    # @ _plot
    "plot_set",
    "plotset",
    "ov_plot_set",
    "pyomic_palette",
    "palette",
    "blue_palette",
    "orange_palette",
    "red_palette",
    "green_palette",
    "plot_text_set",
    "ticks_range",
    "plot_boxplot",
    "plot_network",
    "plot_cellproportion",
    "plot_embedding_celltype",
    "geneset_wordcloud",
    "plot_pca_variance_ratio",
    "plot_ConvexHull",
    "stacking_vol",
    "gen_mpl_labels",
    # @ _mde
    "mde",
    # @ _syn
    "logger",
    "pancreas",
    "synthetic_iid",
    "url_datadir",
    # @ _scatterplot
    "diffmap",
    "draw_graph",
    "embedding",
    "pca",
    "spatial",
    "tsne",
    "umap",
    # @ _knn
    "weighted_knn_trainer",
    "weighted_knn_transfer",
    # @ _heatmap
    "additional_colors",
    "adjust_palette",
    "clip",
    "default_color",
    "default_palette",
    "get_colors",
    "interpret_colorkey",
    "is_categorical",
    "is_list",
    "is_list_of_str",
    "is_list_or_array",
    "is_view",
    "make_dense",
    "plot_heatmap",
    "set_colors_for_categorical_obs",
    "strings_to_categoricals",
    "to_list",
    # @ _roe
    "roe",
    "roe_plot_heatmap",
    "transform_roe_values",
    # @ _odds_ratio
    "odds_ratio",
    "plot_odds_ratio_heatmap",
    # @ _shannon_diversity
    "shannon_diversity",
    "compare_shannon_diversity",
    "plot_shannon_diversity",
    # @ _resolution
    "optimal_resolution",
    "plot_resolution_optimization",
    "resolution_stability_analysis",
    # @ _paga
    "cal_paga",
    "plot_paga",
    "PAGA_tree",
    # @ _cluster
    "cluster",
    "LDA_topic",
    "filtered",
    "refine_label",
    # @ _venn
    "venny4py",
    # @ _lsi
    "Array",
    "lsi",
    "tfidf",
    # @ _neighboors
    "neighbors",
    "calc_kBET",
    "calc_kSIM",
    # @ _gene_id_conversion
    "convert2gene_symbol",
    "convert2symbol",
    "id2symbol",
    "convert2gene_id",
    "symbol2id",
    # @ _ovagent_lookup
    "RegistryScanner",
    "initialize_skill_registry",
    "registry_lookup",
    "registry_summary",
    "skill_lookup",
    # @ agent_backend
    "agent_backend",
    "agent_backend_streaming",
    "biocontext",
    "BackendConfig",
    "OmicVerseLLMBackend",
    "Usage",
    # @ ovagent
    "ovagent",
    # @ smart_agent
    "smart_agent",
    "Agent",
    "OmicVerseAgent",
    "list_supported_models",
    "HarnessConfig",
    # @ harness
    "HARNESS_EVENT_TYPES",
    "STREAM_EVENT_TYPES",
    "ArtifactRef",
    "HarnessEvent",
    "RunTrace",
    "RunTraceRecorder",
    "RunTraceStore",
    "StepTrace",
    "build_stream_event",
    "make_step_id",
    "make_trace_id",
    "make_turn_id",
    # @ verifier
    "verifier",
    # @ agent_config
    "AgentConfig",
    "SandboxFallbackPolicy",
    # @ agent_errors — public compatibility shims and error hierarchy
    "OVAgentError",
    "WorkflowNeedsFallback",
    "ProviderError",
    "ConfigError",
    "ExecutionError",
    "SandboxDeniedError",
    # @ agent_reporter
    "AgentEvent",
    "EventLevel",
    "Reporter",
    "make_reporter",
    # @ context_compactor
    "ContextCompactor",
    "estimate_tokens",
    # @ session_history
    "SessionHistory",
    "HistoryEntry",
    # @ _gene_id_conversion (private, re-exported for compatibility)
    "_infer_species_and_release",
]
