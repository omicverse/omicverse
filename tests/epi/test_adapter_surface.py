"""The ov.epi adapter must expose what its own documentation promises.

These tests do not need epione installed: they read the adapter's source. The
gap they guard against is cheap to reintroduce — the module docstring listed
Hi-C and scHiCluster for months while neither had an entry point — and a test
that imports epione would simply skip on most machines.
"""
import ast
import pathlib

import pytest

EPI = pathlib.Path(__file__).resolve().parents[2] / "omicverse" / "epi"


def _module_names():
    """Submodules ov.epi imports in its __init__."""
    tree = ast.parse((EPI / "__init__.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None:
            names |= {a.name for a in node.names}
    return names


def _all_list():
    tree = ast.parse((EPI / "__init__.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    return {e.value for e in node.value.elts
                            if isinstance(e, ast.Constant)}
    return set()


@pytest.mark.parametrize("mod", ["pp", "tl", "pl", "io", "datasets", "data",
                                 "single", "bulk", "upstream", "utils",
                                 "hic", "sc_hic"])
def test_submodule_is_imported_and_exported(mod):
    assert mod in _module_names(), f"ov.epi does not import .{mod}"
    assert mod in _all_list(), f"{mod} missing from ov.epi.__all__"
    assert (EPI / f"{mod}.py").exists() or (EPI / mod).is_dir()


@pytest.mark.parametrize("promised", ["hic", "sc_hic"])
def test_docstring_promises_have_an_entry_point(promised):
    """Whatever the module docstring advertises must be reachable.

    This is the check that was missing: the docstring described Hi-C support
    that no module provided.
    """
    doc = ast.get_docstring(ast.parse((EPI / "__init__.py").read_text())) or ""
    assert f"ov.epi.{promised}" in doc, f"{promised} not described in the docstring"
    assert promised in _module_names()


def _wrapper(mod: str, name: str):
    tree = ast.parse((EPI / f"{mod}.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{mod}.{name} not found")


@pytest.mark.parametrize("mod,name,upstream,alias", [
    ("io", "get_gene_annotation", "genome_or_path", "genome"),
    ("pl", "fragment_histogram", "data", "adata"),
])
def test_first_parameter_matches_upstream(mod, name, upstream, alias):
    """These wrappers renamed epione's first parameter, so a keyword call
    written from epione's documentation raised TypeError. Both names are
    accepted now; the upstream one must come first."""
    args = [a.arg for a in _wrapper(mod, name).args.args]
    assert args[0] == upstream, f"{mod}.{name} first parameter is {args[0]!r}"
    assert alias in args, f"{mod}.{name} dropped the {alias!r} alias"


@pytest.mark.parametrize("mod", ["pp", "tl", "pl", "io", "single", "bulk",
                                 "upstream", "utils", "hic", "sc_hic", "datasets"])
def test_submodule_forwards_unknown_names(mod):
    """Every submodule keeps epione's full surface reachable, so a function
    added upstream does not need an adapter change to be usable."""
    src = (EPI / f"{mod}.py").read_text()
    assert "make_passthrough_getattr" in src, f"{mod} has no passthrough __getattr__"


def test_hic_does_not_wrap_a_constant_as_a_function():
    """HIC_TOOLS is a tuple of executable names in epione; wrapping it as a
    callable would only fail when called."""
    src = (EPI / "hic.py").read_text()
    assert "def HIC_TOOLS" not in src
