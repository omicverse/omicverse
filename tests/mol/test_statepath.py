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


def _fetch_pdb(pid, d):
    """fetch_structure(source='pdb'); same RCSB file via urllib if its optional
    viewer dependency (py3Dmol) is not installed."""
    try:
        mol.fetch_structure(pid, source="pdb", dir=d)
    except ImportError:
        import urllib.request
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.pdb",
                                   os.path.join(d, f"{pid}.pdb"))


@pytest.fixture(scope="module")
def ptp1b_files(tmp_path_factory):
    d = _PTP1B_DIR
    if not d:
        d = str(tmp_path_factory.mktemp("ptp1b"))
        for pid in ("1SUG", "1T49", "1PTY"):
            _fetch_pdb(pid, d)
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


# ---------------------------------------------------------------- part 2
def _het_pdb(path, protein, het, expdta="X-RAY DIFFRACTION"):
    """protein: _chain()-style list; het: [(resname, resnum, {atom: xyz})]."""
    _pdb(path, protein, expdta)
    lines = [ln for ln in path.read_text().splitlines() if ln != "END"]
    n = 1000
    for rn, num, atoms in het:
        for name, (x, y, z) in atoms.items():
            n += 1
            el = "MG" if rn == "MG" else name[0]
            lines.append(f"HETATM{n:5d} {name:<4s} {rn:>3s} A{num:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _atp_like(tmp_path):
    prot = _chain()
    gtp = _het_pdb(tmp_path / "GTP.pdb", prot, [
        ("MG", 201, {"MG": (11.4, 0.0, 2.0)}),
        ("MG", 204, {"MG": (40.0, 40.0, 40.0)}),           # distant decoy
        ("GNP", 202, {"O1G": (11.4, 0.0, 4.0), "O3G": (11.4, 0.0, 5.0)})])
    gdp = _het_pdb(tmp_path / "GDP.pdb", prot, [
        ("MG", 301, {"MG": (11.4, 0.0, 9.0)}),
        ("GDP", 302, {"O1B": (11.4, 0.0, 12.0)})])
    return gtp, gdp


def test_ligand_distance_nearest_and_absent_gamma_phosphate(tmp_path):
    gtp, gdp = _atp_like(tmp_path)
    crit = [{"name": "Mg", "type": "ligand_distance", "a": (3, "CA"),
             "ligand": "MG", "atoms": ["MG"], "op": "<", "limit": 2.6},
            {"name": "gP", "type": "ligand_distance", "a": (3, "CA"),
             "ligand": ["GNP", "GTP"], "atoms": ["O1G", "O2G", "O3G"],
             "op": "<", "limit": 5.0}]
    sp = mol.state_path([gtp, gdp], crit)
    c = sp.checks.set_index(["state", "name"])
    assert c.loc[("GTP", "Mg"), "value"] == pytest.approx(
        np.linalg.norm([11.4 - 11.4, 0, 2.0]), abs=1e-6)       # CA(3) = (11.4,0,0)
    assert c.loc[("GTP", "Mg"), "provenance"]["nearest_ligand_atom"]["res_id"] == 201
    assert c.loc[("GTP", "gP"), "value"] == pytest.approx(4.0, abs=1e-6)
    r = c.loc[("GDP", "gP")]
    assert np.isnan(r.value) and pd.isna(r.satisfied)
    assert "GDP" in r.reason and "no GNP/GTP" in r.reason       # absent, not a 0
    assert c.loc[("GDP", "Mg"), "value"] == pytest.approx(9.0)
    assert not c.loc[("GDP", "Mg"), "satisfied"]


def test_ligand_distance_needs_a_file_with_hetatm(syn):
    ref, _ = syn
    s = _parse_pdb(ref, "pdb")
    s.meta.update(_evidence="simulation", trajectory="t.dcd", frame=0, time_ps=0.0)
    df = mol.geometry_checks(s, [{"name": "x", "type": "ligand_distance",
                                  "a": (3, "CA"), "ligand": "MG"}])
    assert np.isnan(df.value.iloc[0]) and "unavailable" in df.reason.iloc[0]


def test_alternative_atom_names_take_the_minimum(syn):
    ref, _ = syn
    s = mol.geometry_checks(ref, [
        {"name": "alt", "type": "distance", "a": (2, ["CB", "CG"]), "b": (5, "SG")},
        {"name": "cb", "type": "distance", "a": (2, "CB"), "b": (5, "SG")},
        {"name": "cg", "type": "distance", "a": (2, "CG"), "b": (5, "SG")},
        {"name": "alt_missing", "type": "distance", "a": (2, ["XX", "YY"]),
         "b": (5, "SG")}])
    v = s.set_index("name").value
    assert v["alt"] == pytest.approx(min(v["cb"], v["cg"]))
    assert s.set_index("name").provenance["alt"]["alternatives_considered"] == 2
    assert np.isnan(v["alt_missing"])                  # all alternatives missing
    with pytest.raises(ValueError, match="alternative atom names"):
        mol.geometry_checks(ref, [{"name": "a", "type": "angle", "a": (2, ["CB", "CG"]),
                                   "b": (3, "CA"), "c": (4, "CA")}])


def test_chain_dict_gives_each_state_its_own_chain(tmp_path):
    ref = _pdb(tmp_path / "AAA.pdb", _chain())
    other = tmp_path / "BBB.pdb"
    other.write_text("\n".join(
        ln[:21] + "R" + ln[22:] if ln.startswith("ATOM") else ln
        for ln in (tmp_path / "AAA.pdb").read_text().splitlines()) + "\n")
    c = {"name": "d", "type": "distance", "a": (2, "CG"), "b": (5, "SG"),
         "chain": {"AAA": "A", "BBB": "R"}}
    sp = mol.state_path([ref, str(other)], [c])
    assert sp.checks.value.notna().all()
    assert sp.checks.value.nunique() == 1              # same geometry, two chain ids
    sp2 = mol.state_path([ref, str(other)], [dict(c, chain="A")])
    assert sp2.checks.value.isna().sum() == 1          # a plain 'A' cannot express it
    sp3 = mol.state_path([ref, str(other)], [
        {"name": "r", "type": "rmsd", "measure_on": (3, 4), "fit_on": [(1, 2), (6, 9)],
         "chain": {"AAA": "A", "BBB": "R"}}])
    assert sp3.checks.value.notna().all()              # ref chain resolved via ref label


# ------------------------------------------------ real data: KRAS GDP vs GppNHp
_KRAS_DIR = os.environ.get("OV_MOL_TEST_KRAS_DIR")
needs_kras = pytest.mark.skipif(
    not (_KRAS_DIR or _NET),
    reason="KRAS PDBs unavailable — set OV_MOL_TEST_KRAS_DIR or "
           "OMICOS_MD_NETWORK_TESTS=1 (test SKIPPED, not passed)")

KRAS_CRIT = [
    {"name": "T35 in Mg sphere", "type": "ligand_distance", "a": (35, "OG1", "THR"),
     "ligand": "MG", "atoms": ["MG"], "op": "<", "limit": 2.6},
    {"name": "T35 to gamma-P", "type": "ligand_distance", "a": (35, "OG1", "THR"),
     "ligand": ["GNP", "GTP", "GSP", "GCP"], "atoms": ["O1G", "O2G", "O3G"],
     "op": "<", "limit": 3.5},
    {"name": "G60 N to gamma-P", "type": "ligand_distance", "a": (60, "N", "GLY"),
     "ligand": ["GNP", "GTP", "GSP", "GCP"], "atoms": ["O1G", "O2G", "O3G"],
     "op": "<", "limit": 3.5},
]


@pytest.fixture(scope="module")
def kras_files(tmp_path_factory):
    d = _KRAS_DIR
    if not d:
        d = str(tmp_path_factory.mktemp("kras"))
        for pid in ("4OBE", "6GOD"):
            _fetch_pdb(pid, d)
    return {p: os.path.join(d, f"{p}.pdb") for p in ("4OBE", "6GOD")}


@needs_kras
def test_kras_gdp_vs_gppnhp_switch_contacts(kras_files):
    f = kras_files
    sp = mol.state_path([f["4OBE"], f["6GOD"]], KRAS_CRIT, goal="KRAS switch I/II")
    c = sp.checks.set_index(["state", "name"])
    # GppNHp (6GOD): Thr35 coordinates Mg (2.04), H-bonds gamma-P (2.86); G60 NH 2.88
    assert c.loc[("6GOD", "T35 in Mg sphere"), "value"] == pytest.approx(2.04, abs=0.05)
    assert c.loc[("6GOD", "T35 to gamma-P"), "value"] == pytest.approx(2.86, abs=0.05)
    assert c.loc[("6GOD", "G60 N to gamma-P"), "value"] == pytest.approx(2.88, abs=0.05)
    # GDP (4OBE): Thr35 is 8.4 A from the Mg; there is no gamma-phosphate -> NaN + reason
    assert c.loc[("4OBE", "T35 in Mg sphere"), "value"] == pytest.approx(8.43, abs=0.05)
    r = c.loc[("4OBE", "T35 to gamma-P")]
    assert np.isnan(r.value) and pd.isna(r.satisfied) and "GDP" in r.reason
    s = sp.summary().set_index("state")
    assert s.loc["6GOD", "n_satisfied"] == 3 and s.loc["4OBE", "n_satisfied"] == 0
    assert sp.evidence_kind == "experimental" and sp.reconstruction


# ---------------------------------------------------------------- part 3
# MDTrajectory -> frames (_md_frames) and path_progress.
# Tiers: path_progress on DataFrames always runs; _md_frames needs
# openmm-free mdtraj only (a trajectory is written with mdtraj, no dynamics);
# the PTP1B check needs the PDB files; the real MD run is
# benchmarks/mol/statepath_md.py (NOT run by the suite: CPU implicit solvent
# is ~1 step/s here).
_HAS_MDTRAJ = importlib.util.find_spec("mdtraj") is not None
needs_mdtraj = pytest.mark.skipif(
    not _HAS_MDTRAJ, reason="mdtraj not installed - MD frame tests SKIPPED, "
                            "not passed")
OFF = 176                                    # crystal-style numbering 177-188


def _md_case(tmp_path, nframes=6, dt=2.0):
    """A real mdtraj trajectory (dcd + topology pdb) of the synthetic chain,
    with known per-frame rigid translations and a known motion of residue 179."""
    import mdtraj as md
    from omicverse.mol.md._types import MDTrajectory
    res = [(n + OFF, rn, a) for n, rn, a in _chain()]
    src = _pdb(tmp_path / "SRC.pdb", res)
    t0 = md.load_pdb(src)
    xyz = np.stack([t0.xyz[0] + 0.1 * k * np.array([1.0, 0.5, -0.25]) for k in range(nframes)])
    ca3 = t0.topology.select("resSeq 179 and name CA")
    xyz[:, ca3, 1] += 0.02 * np.arange(nframes)[:, None]         # nm
    t = md.Trajectory(xyz, t0.topology)
    top, dcd = str(tmp_path / "top.pdb"), str(tmp_path / "t.dcd")
    t[0].save_pdb(top)
    t.save_dcd(dcd)
    tr = MDTrajectory(dcd, top, n_frames=nframes, dt_ps=dt,
                      provenance={"wrapped": True})
    return src, tr, xyz


@needs_mdtraj
def test_md_frames_numbering_units_stride_and_time(tmp_path):
    from omicverse.mol._statepath import _md_frames
    src, tr, xyz = _md_case(tmp_path)
    fr = _md_frames(tr, stride=2)
    assert len(fr) == 3
    a = fr[0].atoms
    assert a.res_id.min() == 177 and a.res_id.max() == 188     # crystal numbering kept
    assert set(a.chain_id) == {"A"}
    ref = _parse_pdb(src, "pdb")
    assert (ref.atoms.atom_name == a.atom_name).all()
    for j, k in enumerate((0, 2, 4)):                           # stride keeps 0,2,4
        assert np.allclose(fr[j].atoms.coord, xyz[k] * 10.0, atol=2e-3)   # nm -> A
        assert fr[j].meta["frame"] == k
        # frame i of a DCD is written after (i + 1) report intervals
        assert fr[j].meta["time_ps"] == pytest.approx((k + 1) * 2.0)
    assert fr[0].meta["_evidence"] == "simulation"


@needs_mdtraj
def test_md_frame0_criteria_equal_input_pdb(tmp_path):
    src, tr, _ = _md_case(tmp_path)
    crit = [{"name": "D179-C182", "type": "distance", "a": (178, "CG"),
             "b": (181, "SG")},
            {"name": "rmsd", "type": "rmsd", "measure_on": (180, 184),
             "fit_on": [(177, 179), (186, 188)]},
            {"name": "angle", "type": "angle", "a": (177, "CA"),
             "b": (178, "CA"), "c": (179, "CA")}]
    crit[0]["a"], crit[0]["b"] = (178, "CG"), (181, "SG")
    sp = mol.state_path(tr, crit, ref=src)
    pdbv = mol.geometry_checks(src, crit, ref=src).set_index("name")["value"]
    f0 = sp.checks[sp.checks["index"] == 0].set_index("name")["value"]
    assert np.allclose(f0.values, pdbv.loc[f0.index].values, atol=5e-3)
    assert sp.evidence_kind == "simulation" and sp.reconstruction is False
    d = sp.to_json()
    assert d["disclaimer"] is None
    assert "MODEL output" in d["model_note"] and "not observations" in d["model_note"]
    # residue 179 moves 0.2 A per frame: the criterion tracks it, it is not constant
    rm = sp.checks[sp.checks.name == "rmsd"].value.values
    assert rm[-1] > rm[0] + 0.1


@needs_mdtraj
def test_md_frames_variants_chains_and_dropped_atoms(tmp_path):
    import mdtraj as md
    from omicverse.mol._statepath import _md_frames
    from omicverse.mol.md._types import MDTrajectory
    top = md.Topology()
    xyz = []
    for cid, names in enumerate((("ALA", "HID", "ASH"), ("CYX", "ALA"))):
        ch = top.add_chain()
        for i, rn in enumerate(names):
            r = top.add_residue(rn, ch, resSeq=100 * (cid + 1) + i)
            for an in ("N", "CA", "C"):
                top.add_atom(an, md.element.carbon if an != "N" else md.element.nitrogen, r)
                xyz.append([0.38 * len(xyz), 0.0, 0.0])
    w = top.add_chain()
    wr = top.add_residue("HOH", w, resSeq=900)
    top.add_atom("O", md.element.oxygen, wr)
    xyz.append([5.0, 5.0, 5.0])
    t = md.Trajectory(np.array([xyz, xyz]), top)
    tp, dcd = str(tmp_path / "t.pdb"), str(tmp_path / "t.dcd")
    t[0].save_pdb(tp)
    t.save_dcd(dcd)
    tr = MDTrajectory(dcd, tp, n_frames=2, dt_ps=1.0, provenance={"wrapped": True})
    f = _md_frames(tr, 1)[0]
    names = {int(i): n for i, n in zip(f.atoms.res_id, f.atoms.res_name)}
    assert names[101] == "HIS" and names[102] == "ASP" and names[200] == "CYS"
    assert sorted(set(f.atoms.chain_id)) == ["A", "B"]          # chain order, not PDB letter
    assert 900 not in set(f.atoms.res_id)                       # water is not a residue
    assert f.meta["dropped_atoms_by_resname"] == {"HOH": 1}


def _checks(rows):
    return pd.DataFrame(rows, columns=["state", "name", "type", "value", "unit",
                                       "op", "limit", "satisfied", "reason"])


def _row(name, v, typ="distance", op=">", lim=8.0, reason="", state="s"):
    ok = pd.NA if np.isnan(v) or not op else bool({">": v > lim, "<": v < lim}[op])
    return [state, name, typ, v, "A", op, lim, ok, reason]


def _pp(path_rows, s_rows, e_rows):
    p = _checks(path_rows)
    p["satisfied"] = p["satisfied"].astype("boolean")
    return mol.path_progress(p, _checks(s_rows), _checks(e_rows))


def test_path_progress_sign_conventions_and_limit_position():
    # increasing criterion 4 -> 12 ; decreasing criterion 10 -> 4
    up = [_row("up", v, lim=8.0, op=">") for v in (4.0, 5.0, 6.0)]
    dn = [_row("dn", v, lim=6.0, op="<") for v in (10.0, 9.0, 8.0)]
    r = _pp(up + dn, [_row("up", 4.0), _row("dn", 10.0, op="<", lim=6.0)],
            [_row("up", 12.0), _row("dn", 4.0, op="<", lim=6.0)]).set_index("name")
    assert r.loc["up", "gap"] == 8.0 and r.loc["dn", "gap"] == -6.0
    assert r.loc["up", "frac_max"] == pytest.approx(0.25)       # (6-4)/8
    assert r.loc["dn", "frac_max"] == pytest.approx(1 / 3)      # (8-10)/-6
    assert r.loc["up", "frac_mean"] == pytest.approx(0.125)
    assert r.loc["up", "frac_limit"] == pytest.approx(0.5)      # limit 8 is half way
    assert r.loc["dn", "frac_limit"] == pytest.approx(4 / 6)
    assert r.loc["up", "n_satisfied"] == 0 and r.loc["dn", "n_satisfied"] == 0
    assert r.loc["up", "start_satisfied"] == False and r.loc["up", "end_satisfied"] == True  # noqa: E712
    assert r.loc["up", "n_changed_vs_start"] == 0
    assert r.loc["up", "span_over_gap"] == pytest.approx(2 / 8)
    # moving away from the end state is negative, not clipped
    back = _pp([_row("up", 3.0)], [_row("up", 4.0)], [_row("up", 12.0)])
    assert back.loc[0, "frac_max"] == pytest.approx(-0.125)


def test_path_progress_reports_instead_of_inventing():
    path = [_row("res", 17.0, typ="resolved", op="<", lim=9),
            _row("nan_end", 3.0), _row("same", 3.0), _row("ok", 1.0),
            _row("nofr", float("nan"))]
    s = [_row("res", 17.0, typ="resolved", op="<", lim=9), _row("nan_end", 1.0),
         _row("same", 3.0), _row("ok", 0.0), _row("nofr", 0.0)]
    e = [_row("res", 1.0, typ="resolved", op="<", lim=9),
         _row("nan_end", float("nan"), reason="substitution CYS->SER"),
         _row("same", 3.0), _row("ok", 2.0), _row("nofr", 1.0)]
    r = _pp(path, s, e).set_index("name")
    assert "no place on a start->end scale" in r.loc["res", "reason"]
    assert "substitution CYS->SER" in r.loc["nan_end", "reason"]
    assert "do not separate" in r.loc["same", "reason"] or "coincide" in r.loc["same", "reason"]
    assert r.loc["ok", "frac_max"] == pytest.approx(0.5)
    assert "no frame" in r.loc["nofr", "reason"]
    for n in ("res", "nan_end", "same", "nofr"):
        assert np.isnan(r.loc[n, "frac_max"])                  # NaN, never 0


def test_path_progress_rejects_multistate_endpoint():
    two = [_row("a", 1.0, state="x"), _row("a", 2.0, state="y")]
    with pytest.raises(ValueError, match="ONE structure"):
        _pp([_row("a", 1.0)], two, [_row("a", 5.0)])


def test_path_progress_basin_fluctuation_is_not_flagged_as_transition():
    # 10 frames wobbling +-0.3 A around 0 on a 3.18 A gap: no frame satisfies
    # the limit, furthest progress is ~10 %, and span_over_gap says how big
    # the wobble is relative to the gap.
    rng = np.random.default_rng(0)
    v = np.abs(rng.normal(0.0, 0.15, 10))
    r = _pp([_row("wpd", x, typ="rmsd", lim=1.5) for x in v],
            [_row("wpd", 0.0, typ="rmsd", lim=1.5)],
            [_row("wpd", 3.18, typ="rmsd", lim=1.5)]).iloc[0]
    assert r["n_satisfied"] == 0 and r["n_changed_vs_start"] == 0
    assert r["frac_max"] < 0.2 and r["frac_max"] < r["frac_limit"] / 2
    assert r["span_over_gap"] == pytest.approx((v.max() - v.min()) / 3.18)


@needs_ptp1b
def test_path_progress_ptp1b_endpoints_are_zero_and_one(ptp1b_files):
    f = ptp1b_files
    sp = mol.state_path([f["1SUG"], f["1T49"]], PTP1B)
    s = mol.geometry_checks(f["1SUG"], PTP1B, ref=f["1SUG"])
    e = mol.geometry_checks(f["1T49"], PTP1B, ref=f["1SUG"])
    r = mol.path_progress(sp, s, e).set_index("name")
    assert r.loc["WPD loop displaced", "gap"] == pytest.approx(3.18, abs=0.05)
    assert r.loc["D181 apart from C215", "gap"] == pytest.approx(13.5 - 7.7, abs=0.1)
    for n in ("WPD loop displaced", "D181 apart from C215", "D181 near R221"):
        assert r.loc[n, "frac_min"] == pytest.approx(0.0, abs=1e-6)
        assert r.loc[n, "frac_max"] == pytest.approx(1.0, abs=1e-6)
    assert "resolved" in r.loc["alpha7 released", "reason"]
    # the WPD limit (1.5 A) lies at ~47 % of the WPD gap
    assert r.loc["WPD loop displaced", "frac_limit"] == pytest.approx(1.5 / 3.18, abs=0.02)


def test_path_progress_start_state_already_satisfying_is_not_a_flip():
    # a criterion the start basin already satisfies (like "D181 near R221",
    # satisfied by BOTH 1SUG and 1T49): satisfied in every frame, changed in none
    sat = [_row("near", v, op="<", lim=8.0) for v in (3.5, 4.0, 4.5)]
    r = _pp(sat, [_row("near", 3.5, op="<", lim=8.0)],
            [_row("near", 6.1, op="<", lim=8.0)]).iloc[0]
    assert r["n_satisfied"] == 3 and r["n_changed_vs_start"] == 0
    assert r["start_satisfied"] and r["end_satisfied"]
    assert r["frac_limit"] > 1.0          # the limit lies beyond the end state
    # a genuine flip is counted
    flip = [_row("near", v, op="<", lim=8.0) for v in (3.5, 9.0, 9.5)]
    r2 = _pp(flip, [_row("near", 3.5, op="<", lim=8.0)],
             [_row("near", 12.0, op="<", lim=8.0)]).iloc[0]
    assert r2["n_changed_vs_start"] == 2 and not r2["end_satisfied"]
