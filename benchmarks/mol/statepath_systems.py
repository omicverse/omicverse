r"""Declarative state-path criteria for three allosteric systems.

Part 2 of the ov.mol state-path work. One criteria set per system, each written
against *deposited coordinates that were checked* (RCSB metadata + residue
identities read from the files; see results_statepath.md for how), fetched via
``ov.mol.fetch_structure(..., source="pdb")``.

Conventions
-----------
* Thresholds are physical conventions fixed *before* looking at the number
  (salt bridge / H-bond <= 3.5-4.0 A, metal coordination < 2.6 A, a backbone
  phi of opposite sign). Where a quantity has no published or conventional
  threshold the criterion is MEASURE-ONLY (no ``op``/``limit``) and the
  published value, if any, is compared in the results file. Nothing here was
  tuned to make a state satisfy its label.
* ``cite`` / ``published`` are free text carried into the JSON; they are not
  validated by the module (only the measurements are).
* ``chain`` is a dict {state label: chain id} where chain letters differ.

Run:  python statepath_systems.py [--system kras|abl1|b2ar|all] [--json DIR]
Downloads go to a temporary directory that is deleted on exit.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import pandas as pd

import omicverse as ov  # noqa: F401  (registers ov.mol)
from omicverse import mol

EQ = {"OE": ["OE1", "OE2"], "OD": ["OD1", "OD2"], "NH": ["NH1", "NH2"]}

# --------------------------------------------------------------------------
# 1. KRAS switch I / II.  GDP (4OBE) -> GppNHp (6GOD, 3GFT)
# --------------------------------------------------------------------------
# 4OBE  KRAS(1-169) WT, GDP.Mg, 1.24 A         Hunter 2014 PNAS 111:8895
# 6GOD  KRAS(1-172) WT, GppNHp.Mg, 1.71 A      Cruz-Migoni 2019 PNAS 116:2545
# 3GFT  KRAS(1-169) Q61H, GppNHp.Mg, 2.27 A, 6 chains; switch II residues
#       61-64 are unmodelled in chains A and B (-> NaN + reason unless
#       allow_partial); other chains also lack switch I residues
GTP_LIG = ["GNP", "GTP", "GSP", "GCP"]           # gamma-phosphate-bearing
GAMMA_O = ["O1G", "O2G", "O3G"]
KRAS = {
    "goal": "Is KRAS switch I/II closed onto the gamma-phosphate in the "
            "GppNHp state and open in the GDP state?",
    "states": ["4OBE", "6GOD", "3GFT"],
    "chains": [{"*": "A"}, {"*": "A", "3GFT": "B"}],
    "core": [(1, 29), (39, 58), (77, 165)],
    "criteria": [
        {"name": "T35 OG1 in Mg coordination sphere", "type": "ligand_distance",
         "a": (35, "OG1", "THR"), "ligand": "MG", "atoms": ["MG"],
         "op": "<", "limit": 2.6,
         "cite": "Vetter & Wittinghofer 2001 Science 294:1299; Thr35 enters the "
                 "Mg2+ coordination sphere on GTP binding (Chem Sci 2020, "
                 "PMC8161693)"},
        {"name": "T35 OG1 H-bond to gamma-phosphate", "type": "ligand_distance",
         "a": (35, "OG1", "THR"), "ligand": GTP_LIG, "atoms": GAMMA_O,
         "op": "<", "limit": 3.5, "cite": "Vetter & Wittinghofer 2001"},
        {"name": "G60 N H-bond to gamma-phosphate", "type": "ligand_distance",
         "a": (60, "N", "GLY"), "ligand": GTP_LIG, "atoms": GAMMA_O,
         "op": "<", "limit": 3.5, "cite": "Vetter & Wittinghofer 2001"},
        {"name": "Y32 OH to gamma-phosphate", "type": "ligand_distance",
         "a": (32, "OH", "TYR"), "ligand": GTP_LIG, "atoms": GAMMA_O,
         "cite": "Y32 is captured by the gamma-phosphate (PMC8161693); "
                 "measure-only"},
        {"name": "switch I (30-38) RMSD vs ref", "type": "rmsd",
         "measure_on": (30, 38), "fit_on": "core"},
        {"name": "switch II (60-76) RMSD vs ref", "type": "rmsd",
         "measure_on": (60, 76), "fit_on": "core"},
        {"name": "T35 CA - G60 CA", "type": "distance",
         "a": (35, "CA"), "b": (60, "CA")},
    ],
}

# --------------------------------------------------------------------------
# 2. ABL1 kinase: DFG-in/out and the C-helix.  Numbering = ABL1 isoform 1a
#    (as in the PDB files; K271, E286, D381-F382-G383 verified on coordinates)
# --------------------------------------------------------------------------
# 2GQG  human ABL1 + dasatinib, "activated" (pY393), 2.4 A   Tokarski 2006
# 1IEP  mouse c-Abl + imatinib (DFG-out), 2.1 A               Nagar 2002
# 2G1T  human ABL1 WT + ATP-peptide, Src-like inactive (aC-out), 1.8 A,
#       4 molecules; Levinson 2006 PLoS Biol 4:e144
# 2G2I  same paper, H396P, 3.1 A: NOT Src-like (title is shared by the whole
#       2G1T/2G2F/2G2H/2G2I series) -> kept as a negative control
ABL = {
    "goal": "Separate active (DFG-in, aC-in), imatinib-type (DFG-out) and "
            "Src-like inactive (DFG-in, aC-out) Abl by geometry.",
    "states": ["2GQG", "1IEP", "2G1T", "2G2I"],
    "chains": [{"*": "A"}, {"*": "B"}],
    "core": [(320, 380), (410, 480)],           # C-lobe, A-loop excluded
    "criteria": [
        {"name": "K271-E286 salt bridge", "type": "distance",
         "a": (271, "NZ", "LYS"), "b": (286, ["OE1", "OE2"], "GLU"),
         "op": "<", "limit": 4.0,
         "cite": "Levinson 2006: broken in the Src-like structure, intact "
                 "(aC-Glu In) in all other Abl structures"},
        {"name": "K271-D381 salt bridge", "type": "distance",
         "a": (271, "NZ", "LYS"), "b": (381, ["OD1", "OD2"], "ASP"),
         "op": "<", "limit": 4.0,
         "cite": "Levinson 2006: reported for the Src-like molecule B"},
        {"name": "E286-R386 ion pair", "type": "distance",
         "a": (286, ["OE1", "OE2"], "GLU"), "b": (386, ["NH1", "NH2"], "ARG"),
         "op": "<", "limit": 4.0,
         "cite": "Levinson 2006: reported for the Src-like molecule B"},
        {"name": "D381 phi flipped (negative)", "type": "dihedral",
         "a": (380, "C"), "b": (381, "N"), "c": (381, "CA"), "d": (381, "C"),
         "op": "<", "limit": 0,
         "cite": "Levinson 2006: phi = 48.0 active, 49.6 Src-like, -152.9 "
                 "imatinib (DFG-flipped)"},
        {"name": "D381 psi", "type": "dihedral",
         "a": (381, "N"), "b": (381, "CA"), "c": (381, "C"), "d": (382, "N"),
         "cite": "Levinson 2006: psi = 83.2 / 36.4 / 98.6; measure-only"},
        {"name": "F382 CZ - M290 CA", "type": "distance",
         "a": (382, "CZ", "PHE"), "b": (290, "CA", "MET"),
         "cite": "own proxy for the Phe position (in the aC pocket vs out); "
                 "not a published criterion; measure-only"},
        {"name": "aC (280-292) RMSD vs ref, C-lobe fit", "type": "rmsd",
         "measure_on": (280, 292), "fit_on": "core",
         "cite": "Levinson 2006 reports 34 deg rotation + 31 deg pivot (angles, "
                 "not A); measure-only"},
    ],
}

# --------------------------------------------------------------------------
# 3. beta2AR inactive (2RH1) vs Gs-bound active (3SN6)
# --------------------------------------------------------------------------
# 2RH1  receptor with T4L in ICL3 (T4L = residues 1002-1161), carazolol, 2.4 A
#       Cherezov 2007 Science 318:1258      chain A
# 3SN6  receptor with N-terminal T4L, BI-167107, Gs/Nb35, 3.2 A
#       Rasmussen 2011 Nature 477:549       chain R
# Both use UniProt numbering (E268, R131, Y326 verified on coordinates).
_B2_FIT = [(30, 60), (67, 96), (105, 125), (147, 172), (315, 330)]
B2AR = {
    "goal": "beta2AR: TM6 outward movement and the DRY/ionic-lock/NPxxY "
            "rearrangement between the inactive and the Gs-bound state.",
    "states": ["2RH1", "3SN6"],
    "chains": [{"2RH1": "A", "3SN6": "R"}],
    "criteria": [
        {"name": "E268 CA displacement (TM1-4,7 fit)", "type": "rmsd",
         "measure_on": (268, 268), "fit_on": _B2_FIT,
         "cite": "Rasmussen 2011: 14 A at E268 CA (superposition unstated)"},
        {"name": "E268 CA displacement (all 29-230 fit)", "type": "rmsd",
         "measure_on": (268, 268), "fit_on": [(29, 230)],
         "cite": "same quantity, different fit selection"},
        {"name": "E268 CA displacement (TM1-3 fit)", "type": "rmsd",
         "measure_on": (268, 268), "fit_on": [(30, 60), (67, 96), (105, 125)],
         "cite": "same quantity, different fit selection"},
        {"name": "E268 CA displacement (TM1-4,7,H8 fit)", "type": "rmsd",
         "measure_on": (268, 268),
         "fit_on": [(30, 60), (67, 96), (105, 125), (147, 172), (315, 342)],
         "cite": "same quantity, different fit selection"},
        {"name": "R131 CA - E268 CA", "type": "distance",
         "a": (131, "CA", "ARG"), "b": (268, "CA", "GLU"),
         "cite": "frame-independent TM3-TM6 opening; measure-only"},
        {"name": "R131 CA - L272 CA", "type": "distance",
         "a": (131, "CA", "ARG"), "b": (272, "CA", "LEU"),
         "cite": "spec's R131-L272 type distance; measure-only"},
        {"name": "R131 NH1 - E268 OE1 (as published)", "type": "distance",
         "a": (131, "NH1", "ARG"), "b": (268, "OE1", "GLU"),
         "cite": "Cherezov 2007: 10 A in 2RH1 (charged groups, ionic lock "
                 "broken)"},
        {"name": "R131-E268 ionic lock formed", "type": "distance",
         "a": (131, ["NH1", "NH2"], "ARG"), "b": (268, ["OE1", "OE2"], "GLU"),
         "op": "<", "limit": 4.0,
         "cite": "rhodopsin-derived expectation for the INACTIVE state "
                 "(Cherezov 2007: not formed in 2RH1)"},
        {"name": "T4L R8 (1008) - E268 contact", "type": "distance",
         "a": (1008, ["NH1", "NH2"], "ARG"), "b": (268, ["OE1", "OE2"], "GLU"),
         "cite": "Cherezov 2007: T4L-Arg8 salt bridge to E268, 3.2 A "
                 "(fusion/crystal contact)"},
        {"name": "R131 packs on Y326 (NPxxY)", "type": "contact_count",
         "a": 131, "b": 326, "cutoff": 4.5, "op": ">=", "limit": 1,
         "cite": "Rasmussen 2011: R131 packs against the NPxxY Tyr in the "
                 "Gs complex"},
        {"name": "ICL3 236-265 resolved", "type": "resolved",
         "residues": (236, 265),
         "cite": "Rasmussen 2011: 26 ICL3 residues disordered in 3SN6; in "
                 "2RH1 ICL3 is REPLACED by T4L (not disorder)"},
    ],
}

SYSTEMS = {"kras": KRAS, "abl1": ABL, "b2ar": B2AR}


def fetch(pid: str, workdir: str):
    """ov.mol.fetch_structure(source='pdb'); if its optional viewer dependency
    (py3Dmol) is missing, download the identical RCSB file directly."""
    try:
        return mol.fetch_structure(pid, source="pdb", dir=workdir)
    except ImportError:
        import urllib.request
        path = os.path.join(workdir, f"{pid}.pdb")
        if not os.path.exists(path):
            urllib.request.urlretrieve(
                f"https://files.rcsb.org/download/{pid}.pdb", path)
        return path


def _expand(system: dict) -> list:
    out = []
    for c in system["criteria"]:
        c = dict(c)
        if c.get("fit_on") == "core":
            c["fit_on"] = system["core"]
        out.append(c)
    return out


def run(name: str, workdir: str):
    sysd = SYSTEMS[name]
    results = []
    for chains in sysd["chains"]:
        crit = [dict(c, chain=chains) for c in _expand(sysd)]
        states = [fetch(p, workdir) for p in sysd["states"]]
        sp = mol.state_path(states, crit, goal=sysd["goal"], dir=workdir)
        results.append((chains, sp))
    return results


def table(sp) -> pd.DataFrame:
    df = sp.checks
    t = df.pivot(index="name", columns="state", values="value").round(2)
    t = t.loc[list(dict.fromkeys(df["name"]))]
    return t[list(dict.fromkeys(df["state"]))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="all", choices=["all", *SYSTEMS])
    ap.add_argument("--json", default=None, help="directory for the JSON records")
    a = ap.parse_args()
    wd = tempfile.mkdtemp(prefix="statepath_sys_")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 110)
    try:
        for name in (SYSTEMS if a.system == "all" else [a.system]):
            for chains, sp in run(name, wd):
                print(f"\n=== {name}  chains={chains}  evidence={sp.evidence_kind} "
                      f"reconstruction={sp.reconstruction}")
                print(table(sp).to_string())
                print(sp.summary()[["state", "n_satisfied", "n_criteria",
                                    "n_unmeasurable"]].to_string(index=False))
                bad = sp.checks[sp.checks.reason != ""]
                for r in bad.itertuples():
                    print(f"  NaN  {r.state} | {r.name}: {r.reason[:150]}")
                if a.json:
                    os.makedirs(a.json, exist_ok=True)
                    tag = "".join(sorted(set(chains.values())))
                    sp.to_json(os.path.join(a.json, f"{name}_{tag}.json"))
    finally:
        shutil.rmtree(wd, ignore_errors=True)
