"""Acceptance tests for ``ov.mol.state_path`` / ``ov.mol.geometry_checks``.

Tiers
-----
1. **Always** — synthetic PDB files (written to tmp_path) exercise the honesty
   contract: derived ``evidence_kind`` / ``reconstruction``, mixed-source
   refusal, NaN + reason for unmeasurable criteria (missing atom, unresolved
   residue, residue substitution), the missing-fpocket-rs path, provenance.
2. **PTP1B real data** — 1SUG / 1T49 / 1PTY numbers against the published
   demo. Needs the four PDB files: either a directory in
   ``OV_MOL_TEST_PTP1B_DIR`` or network access via ``OMICOS_MD_NETWORK_TESTS=1``;
   otherwise SKIPPED (not passed).
3. **fpocket-rs installed** — the ``pocket_volume`` happy path is NOT covered
   here (the backend was unavailable when this suite was written); only its
   missing-backend report is tested, and that test skips if fpocket-rs exists.
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("biotite")

import omicverse.mol as mol  # noqa: E402
from omicverse.mol._structure import _parse_pdb  # noqa: E402

_HAS_FPOCKET = importlib.util.find_spec("fpocket_rs") is not None
_PTP1B_DIR = os.environ.get("OV_MOL_TEST_PTP1B_DIR")
_NET = bool(os.environ.get("OMICOS_MD_NETWORK_TESTS"))
needs_ptp1b = pytest.mark.skipif(
    not (_PTP1B_DIR or _NET),
    reason="PTP1B PDBs unavailable — set OV_MOL_TEST_PTP1B_DIR or "
           "OMICOS_MD_NETWORK_TESTS=1 (test SKIPPED, not passed)")


# ---------------------------------------------------------------- helpers
def _pdb(path, residues, expdta="X-RAY DIFFRACTION"):
    """residues: list of (resnum, resname, {atom: (x, y, z)})."""
    lines = [f"EXPDTA    {expdta}"] if expdta else []
    n = 1
    for num, rn, atoms in residues:
        for name, (x, y, z) in atoms.items():
            lines.append(
                f"ATOM  {n:5d} {name:<4s} {rn:>3s} A{num:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}")
            n += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _chain(n=12, c215=("CYS", True), shift=0.0):
    """Ten-ish residues on a line; residue 5 is the CYS/SER of interest."""
    res = []
    for i in range(1, n + 1):
        atoms = {"N": (3.8 * i - 1, 0, 0), "CA": (3.8 * i, shift * (i == 3), 0),
                 "C": (3.8 * i + 1, 0, 0), "O": (3.8 * i + 1, 1, 0)}
        rn = "ALA"
        if i == 5:
            rn = c215[0]
            atoms["CB"] = (3.8 * i, 1.5, 0)
            atoms["SG" if c215[0] == "CYS" else "OG"] = (3.8 * i, 3.0, 0)
        if i == 2:
            rn = "ASP"
            atoms["CB"] = (3.8 * i, -1.5, 0)
            atoms["CG"] = (3.8 * i, -3.0, 0)
        if i == 7 and not c215[1]:
            continue                      # unresolved residue 7
        res.append((i, rn, atoms))
    return res


@pytest.fixture
def syn(tmp_path):
    ref = _pdb(tmp_path / "REF.pdb", _chain())
    mut = _pdb(tmp_path / "MUT.pdb", _chain(c215=("SER", False), shift=2.0))
    return ref, mut


DIST = {"name": "D2-C5", "type": "distance", "a": (2, "CG"), "b": (5, "SG"),
        "op": ">", "limit": 3}


# ---------------------------------------------------------------- tier 1
def test_public_surface_is_lazy():
    for n in ("geometry_checks", "state_path", "StatePath"):
        assert n in dir(mol) and getattr(mol, n) is not None


def test_distance_value_and_provenance_recomputable(syn):
    ref, _ = syn
    df = mol.geometry_checks(ref, [DIST])
    r = df.iloc[0]
    assert r.value == pytest.approx(np.linalg.norm([3.8 * 2 - 3.8 * 5, -3.0 - 3.0, 0]))
    pa = r.provenance["atoms"]
    assert [a["atom"] for a in pa] == ["CG", "SG"] and pa[0]["res_name"] == "ASP"
    recomputed = np.linalg.norm(np.array(pa[0]["coord"]) - np.array(pa[1]["coord"]))
    assert recomputed == pytest.approx(r.value, abs=1e-2)
    assert r.provenance["structure"]["sha256"] and bool(r.satisfied) is True


def test_substitution_missing_atom_and_unresolved_give_nan_with_reason(syn):
    ref, mut = syn
    crit = [DIST,
            {"name": "missing atom", "type": "distance", "a": (2, "CG"),
             "b": (3, "SG")},                                  # ALA has no SG
            {"name": "unresolved", "type": "distance", "a": (2, "CA"),
             "b": (7, "CA")},
            {"name": "backbone ok across subst", "type": "distance",
             "a": (2, "CA"), "b": (5, "CA")}]
    sp = mol.state_path([ref, mut], crit)
    c = sp.checks
    m = c[c["index"] == 1].set_index("name")
    assert np.isnan(m.loc["D2-C5", "value"]) and pd.isna(m.loc["D2-C5", "satisfied"])
    assert "substitution" in m.loc["D2-C5", "reason"]
    assert "SER" in m.loc["D2-C5", "reason"] and "CYS" in m.loc["D2-C5", "reason"]
    assert "missing" in m.loc["missing atom", "reason"]
    assert "unresolved" in m.loc["unresolved", "reason"]
    assert np.isfinite(m.loc["backbone ok across subst", "value"])
    assert "substitution" in m.loc["backbone ok across subst", "provenance"]["atoms"][1]["note"]
    # nothing dropped: every state x criterion has a row
    assert len(c) == 2 * len(crit)
    assert (c[c.value.isna()].reason != "").all()
    s = sp.summary().set_index("index")
    assert s.loc[1, "n_criteria"] == 1 and s.loc[1, "n_unmeasurable"] == 1
    assert pd.isna(s.loc[1, "all_satisfied"])          # unknown, not False


def test_rmsd_partial_requires_opt_in_and_needs_ref(syn):
    ref, mut = syn
    crit = {"name": "r", "type": "rmsd", "measure_on": (6, 9), "fit_on": [(1, 4)]}
    with pytest.raises(ValueError, match="reference"):
        mol.geometry_checks(ref, [crit])
    sp = mol.state_path([ref, mut], [crit])
    row = sp.checks[sp.checks["index"] == 1].iloc[0]
    assert np.isnan(row.value) and "unresolved" in row.reason     # residue 7 absent
    ok = mol.state_path([ref, mut], [{**crit, "allow_partial": True}])
    row = ok.checks[ok.checks["index"] == 1].iloc[0]
    assert np.isfinite(row.value)
    assert row.provenance["measured_missing_residues"] == [7]
    assert row.provenance["measured_residues_used"] == 3


def test_kabsch_recovers_zero_for_rigid_motion(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(20, 3)) * 8
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    mk = lambda X: [(i + 1, "ALA", {"CA": tuple(x)}) for i, x in enumerate(X)]  # noqa: E731
    a = _pdb(tmp_path / "a.pdb", mk(xyz))
    b = _pdb(tmp_path / "b.pdb", mk(xyz @ Q + 5.0))
    df = mol.geometry_checks(b, [{"name": "r", "type": "rmsd", "measure_on": (1, 20),
                                  "fit_on": (1, 10)}], ref=a)
    assert df.value.iloc[0] == pytest.approx(0.0, abs=1e-2)   # PDB 3-decimal rounding


def test_angle_dihedral_resolved_contacts(syn):
    ref, _ = syn
    crit = [{"name": "ang", "type": "angle", "a": (1, "CA"), "b": (2, "CA"), "c": (3, "CA")},
            {"name": "dih", "type": "dihedral", "a": (1, "CA"), "b": (2, "CA"),
             "c": (3, "CA"), "d": (4, "CA")},
            {"name": "res", "type": "resolved", "residues": (1, 12), "op": ">", "limit": 5},
            {"name": "cc", "type": "contact_count", "a": (1, 2), "b": (3, 4), "cutoff": 4.0},
            {"name": "sasa", "type": "sasa", "residues": (1, 12)}]
    c = mol.geometry_checks(ref, crit).set_index("name")
    assert c.loc["ang", "value"] == pytest.approx(180.0, abs=0.5)
    assert c.loc["res", "value"] == 12
    assert c.loc["cc", "value"] >= 1 and c.loc["cc", "provenance"]["pairs"]
    assert c.loc["sasa", "value"] > 0


def test_evidence_kind_is_derived_not_set(syn, tmp_path):
    ref, mut = syn
    sp = mol.state_path([ref, mut], [DIST], hypotheses=["h"], goal="g")
    assert sp.evidence_kind == "experimental" and sp.reconstruction is True
    with pytest.raises(AttributeError):
        sp.evidence_kind = "simulation"
    with pytest.raises(AttributeError):
        sp.reconstruction = False
    with pytest.raises(TypeError):
        mol.state_path([ref], [DIST], evidence_kind="simulation")
    j = sp.to_json(str(tmp_path / "p.json"))
    assert j["reconstruction"] is True and "after the fact" in j["disclaimer"]
    assert j["hypotheses"] == [{"id": "H1", "claim": "h", "validated": False}]
    back = json.load(open(tmp_path / "p.json"))
    assert back["checks"][1]["measured"] is None and back["checks"][1]["reason"]
    assert all("provenance" in k for k in back["checks"])


def test_file_without_expdta_is_unknown_reconstruction(tmp_path):
    p = _pdb(tmp_path / "x.pdb", _chain(), expdta=None)
    sp = mol.state_path([p], [DIST])
    assert sp.evidence_kind == "unknown" and sp.reconstruction is True
    j = sp.to_json()
    assert j["states"][0]["origin"]["source"] == "origin not recorded in the file"
    assert "UNKNOWN" in j["disclaimer"] and "could not be established" in j["disclaimer"]


def test_unknown_plus_experimental_is_mixed(syn, tmp_path):
    ref, _ = syn
    p = _pdb(tmp_path / "x.pdb", _chain(), expdta=None)
    with pytest.raises(ValueError, match="mixed"):
        mol.state_path([ref, p], [DIST])
    sp = mol.state_path([ref, p], [DIST], allow_mixed=True)
    assert sp.evidence_kind == "mixed" and sp.reconstruction is True
    assert "unknown" in sp.to_json()["disclaimer"]


def test_mixed_sources_refused_unless_allowed(syn, tmp_path):
    ref, mut = syn
    model = _parse_pdb(_pdb(tmp_path / "m.pdb", _chain(), expdta="THEORETICAL MODEL"),
                       "pdb")
    af = _parse_pdb(ref, "alphafold")
    assert mol.state_path([model, af], [DIST]).evidence_kind == "predicted"
    frame = _parse_pdb(ref, "pdb")
    frame.meta["_evidence"], frame.meta["trajectory"] = "simulation", "t.dcd"
    with pytest.raises(ValueError, match="mixed"):
        mol.state_path([ref, frame], [DIST])
    sp = mol.state_path([ref, frame], [DIST], allow_mixed=True)
    assert sp.evidence_kind == "mixed" and sp.reconstruction is True
    assert "MIXED" in sp.to_json()["disclaimer"]


def test_simulation_frames_are_not_a_reconstruction(syn):
    ref, _ = syn
    frames = []
    for k in range(3):
        f = _parse_pdb(ref, "pdb")
        f.meta.update(_evidence="simulation", trajectory="t.dcd", frame=k,
                      time_ps=10.0 * k, _label=f"frame {k}")
        frames.append(f)
    with pytest.warns(UserWarning, match="resolved"):
        sp = mol.state_path(frames, [{"name": "res", "type": "resolved",
                                      "residues": (1, 5)}])
    assert sp.evidence_kind == "simulation" and sp.reconstruction is False
    assert sp.to_json()["disclaimer"] is None
    assert sp.checks.note.str.contains("not evidence").all()


def test_bad_criteria_rejected(syn):
    ref, _ = syn
    with pytest.raises(ValueError, match="unknown type"):
        mol.geometry_checks(ref, [{"name": "x", "type": "nope"}])
    with pytest.raises(ValueError, match="missing"):
        mol.geometry_checks(ref, [{"name": "x", "type": "distance", "a": (1, "CA")}])
    with pytest.raises(ValueError, match="both"):
        mol.geometry_checks(ref, [{**DIST, "limit": None}])


@pytest.mark.skipif(_HAS_FPOCKET, reason="fpocket-rs installed; missing-backend path not applicable")
def test_pocket_volume_missing_backend_is_reported_not_dropped(syn):
    ref, mut = syn
    crit = [DIST, {"name": "pocket opens", "type": "pocket_volume",
                   "near": (5, "CA"), "op": ">", "limit": 200}]
    sp = mol.state_path([ref, mut], crit)
    p = sp.checks[sp.checks.name == "pocket opens"]
    assert len(p) == 2 and p.value.isna().all()
    assert p.reason.str.contains("fpocket-rs").all()
    assert p.satisfied.isna().all()           # not False


# ---------------------------------------------------------------- tier 2
PTP1B = [
    {"name": "alpha7 released", "type": "resolved", "residues": (282, 298),
     "op": "<", "limit": 9},
    {"name": "WPD loop displaced", "type": "rmsd", "measure_on": (177, 185),
     "fit_on": [(30, 176), (191, 279)], "op": ">", "limit": 1.5},
    {"name": "D181 apart from C215", "type": "distance", "a": (181, "CG"),
     "b": (215, "SG"), "op": ">", "limit": 10},
    {"name": "D181 near R221", "type": "distance", "a": (181, "CA"),
     "b": (221, "CZ"), "op": "<", "limit": 8},
]


@pytest.fixture(scope="module")
def ptp1b_files(tmp_path_factory):
    d = _PTP1B_DIR
    if not d:
        d = str(tmp_path_factory.mktemp("ptp1b"))
        for pid in ("1SUG", "1T49", "1PTY"):
            mol.fetch_structure(pid, source="pdb", dir=d)
    return {p: os.path.join(d, f"{p}.pdb") for p in ("1SUG", "1T49", "1PTY")}


@needs_ptp1b
def test_ptp1b_reproduces_demo_numbers(ptp1b_files):
    f = ptp1b_files
    sp = mol.state_path([f["1SUG"], f["1T49"]], PTP1B, goal="PTP1B allostery")
    c = sp.checks.set_index(["state", "name"])
    v = lambda s, n: c.loc[(s, n), "value"]  # noqa: E731
    assert v("1SUG", "alpha7 released") == 17 and v("1T49", "alpha7 released") == 1
    assert v("1SUG", "WPD loop displaced") == pytest.approx(0.0, abs=0.05)
    assert v("1T49", "WPD loop displaced") == pytest.approx(3.18, abs=0.05)
    assert v("1SUG", "D181 apart from C215") == pytest.approx(7.7, abs=0.05)
    assert v("1T49", "D181 apart from C215") == pytest.approx(13.5, abs=0.05)
    assert v("1SUG", "D181 near R221") == pytest.approx(3.5, abs=0.05)
    assert v("1T49", "D181 near R221") == pytest.approx(6.1, abs=0.05)
    s = sp.summary().set_index("state")
    assert (s.loc["1SUG", "n_satisfied"], s.loc["1T49", "n_satisfied"]) == (1, 4)
    assert s.loc["1T49", "n_criteria"] == 4 and s.loc["1T49", "all_satisfied"]
    assert sp.evidence_kind == "experimental" and sp.reconstruction


@needs_ptp1b
def test_ptp1b_1pty_c215s_is_nan_with_reason(ptp1b_files):
    f = ptp1b_files
    sp = mol.state_path([f["1SUG"], f["1PTY"]], PTP1B)
    r = sp.checks[(sp.checks.state == "1PTY")
                  & (sp.checks.name == "D181 apart from C215")].iloc[0]
    assert np.isnan(r.value) and pd.isna(r.satisfied)
    assert "substitution" in r.reason and "SER" in r.reason and "CYS" in r.reason
    # the other criteria on the same state are still measured
    others = sp.checks[(sp.checks.state == "1PTY") & (sp.checks.name != r["name"])]
    assert others.value.notna().all()
