"""State path from MD (part 3): does a short implicit-solvent run of PTP1B leave its basin?

Expected and honest answer for a picosecond-nanosecond CPU run started from
1SUG: NO. The WPD loop closing/opening and the alpha7 release are slow
activated events (us-ms); nothing here biases, heats, pulls or interpolates,
and the criteria limits are the part-1 limits, unchanged.

    python statepath_md.py run     --out DIR [--prod-ps 10] ...   # MD (slow)
    python statepath_md.py analyse --out DIR  --pdb-dir DIR_WITH_1SUG_1T49
    python statepath_md.py control --pdb-dir DIR   # frame-0 == input-PDB check

``run`` records every parameter and the wall time of each stage in
``DIR/run.json``. ``analyse`` reads that file; nothing is re-simulated.
Interpreter: an env with openmm + mdtraj + biotite (CPU is enough).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

# the four part-1 criteria, unchanged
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
# extra, measured-only (no op/limit): the simulation analogue of alpha7 order.
# 'resolved' is meaningless on a simulation (every atom has coordinates), so
# alpha7 is followed by the RMSD of its CA atoms to 1SUG after fitting the core.
# 1T49 has alpha7 unmodelled, so it has NO endpoint value and no gap.
EXTRA = [
    {"name": "alpha7 CA RMSD vs 1SUG (measure only)", "type": "rmsd",
     "measure_on": (287, 298), "fit_on": [(30, 176), (191, 279)]},
]


def trimmed_pdb(src, dst, chain="A"):
    """ATOM records of one chain only, no SEQRES / REMARK 465 / HETATM.

    Why: with the deposited header, the vendored PDBFixer builds the 22
    unmodelled C-terminal residues (300-321) and the N-terminal Met1 as
    invented extended coordinates. Those atoms are not in the experiment and
    sit next to alpha7. Atom coordinates of the modelled residues are untouched.
    """
    with open(src) as f, open(dst, "w") as g:
        for ln in f:
            if ln.startswith("ATOM") and ln[21] == chain and ln[16] in " A":
                g.write(ln[:16] + " " + ln[17:])
        g.write("END\n")


def run(a):
    import omicverse as ov
    from omicverse.mol.md._system import prepare_system
    from omicverse.mol.md import _run

    os.makedirs(a.out, exist_ok=True)
    pdb = os.path.join(a.out, "1SUG_chainA_atoms.pdb")
    trimmed_pdb(os.path.join(a.pdb_dir, "1SUG.pdb"), pdb)
    rec = {"system": "PTP1B, 1SUG chain A residues 2-299 (ATOM records only)",
           "script": "benchmarks/mol/statepath_md.py", "args": vars(a),
           "platform": "CPU", "threads_env": os.environ.get("OPENMM_CPU_THREADS"),
           "water": "implicit (GBn2 via ov.mol)", "forcefield": "amber14-all",
           "timestep_fs": a.dt_fs, "equil_timestep_fs": a.eq_dt_fs, "hmr": True, "temperature_K": a.T,
           "seed": a.seed, "bias": "none", "stages": {}}
    t0 = time.time()
    t = time.time()
    m = prepare_system(pdb, water="implicit", hmr=True, ph=7.0, seed=a.seed,
                       verbose=True)
    rec["stages"]["prepare_s"] = time.time() - t
    # frame-0 control input: prepared, not yet moved
    from openmm import app
    ctrl = os.path.join(a.out, "prepared.pdb")
    with open(ctrl, "w") as fh:
        app.PDBFile.writeFile(m.topology, m.positions, fh, keepIds=True)
    t = time.time()
    m = _run.minimize(m, max_iterations=a.min_iter, platform="CPU")
    rec["stages"]["minimize_s"] = time.time() - t
    t = time.time()
    m = _run.equilibrate(m, nvt_ps=a.nvt_ps, npt_ps=0, temperature_K=a.T,
                         timestep_fs=a.eq_dt_fs, platform="CPU", seed=a.seed)
    rec["stages"]["equilibrate_s"] = time.time() - t
    t = time.time()
    tr = _run.production(m, ns=a.prod_ps / 1000.0, timestep_fs=a.dt_fs,
                         ensemble="NVT", temperature_K=a.T,
                         report_ps=a.report_ps,
                         traj=os.path.join(a.out, "prod.dcd"), platform="CPU",
                         seed=a.seed)
    rec["stages"]["production_s"] = time.time() - t
    rec["wall_total_s"] = time.time() - t0
    rec.update(production_ps=a.prod_ps, n_frames=tr.n_frames, dt_ps=tr.dt_ps,
               traj=tr.traj_path, top=tr.top_path,
               traj_provenance=tr.provenance)
    json.dump(rec, open(os.path.join(a.out, "run.json"), "w"), indent=2,
              default=str)
    print("done; wall %.0f s" % rec["wall_total_s"])


def _endpoints(pdb_dir, crit):
    import omicverse as ov
    ref = os.path.join(pdb_dir, "1SUG.pdb")
    s = ov.mol.geometry_checks(ref, crit, ref=ref, label="1SUG")
    e = ov.mol.geometry_checks(os.path.join(pdb_dir, "1T49.pdb"), crit,
                               ref=ref, label="1T49")
    return s, e


def analyse(a):
    import warnings
    import omicverse as ov
    rec = json.load(open(os.path.join(a.out, "run.json")))
    from omicverse.mol.md._types import MDTrajectory
    tr = MDTrajectory(rec["traj"], rec["top"], n_frames=rec["n_frames"],
                      dt_ps=rec["dt_ps"], provenance=rec["traj_provenance"])
    crit = PTP1B + EXTRA
    ref = os.path.join(a.pdb_dir, "1SUG.pdb")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # 'resolved' on MD: noted
        sp = ov.mol.state_path(tr, crit, ref=ref, stride=a.stride,
                               goal="Does a short implicit-solvent MD run "
                                    "from 1SUG leave its basin towards 1T49?")
    s, e = _endpoints(a.pdb_dir, crit)
    prog = ov.mol.path_progress(sp, s, e)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("evidence_kind:", sp.evidence_kind, "reconstruction:",
          sp.reconstruction, "frames:", len(sp.states))
    print(prog[["name", "start", "end", "gap", "n", "mean", "sd", "min", "max",
                "frac_mean", "frac_max", "frac_limit", "n_satisfied",
                "start_satisfied", "end_satisfied", "n_changed_vs_start",
                "span_over_gap", "reason"]].round(3).to_string())
    print(sp.summary()[["n_satisfied", "n_criteria", "n_unmeasurable"]]
          .describe().loc[["min", "max"]])
    flipped = prog[(prog["n_changed_vs_start"].fillna(0) > 0)]
    print("criteria whose verdict changed vs the 1SUG start state in any frame:",
          list(flipped["name"]))
    print("1SUG start-state values:", dict(zip(s["name"], s["value"].round(2))))
    print("1T49 end-state  values:", dict(zip(e["name"], e["value"].round(2))))
    out = os.path.join(a.out, "statepath_md.json")
    doc = sp.to_json(out)
    prog.to_csv(os.path.join(a.out, "progress.csv"), index=False)
    print("model_note present:", bool(doc.get("model_note")), "->", out)
    # per-frame table for the report (time, values)
    ck = sp.checks.pivot(index="index", columns="name", values="value")
    ck.insert(0, "time_ps", [st.meta["time_ps"] for st in sp.states])
    ck.round(3).to_csv(os.path.join(a.out, "frames.csv"))
    # drift: first vs second half, and OLS slope per ps (a random walk in a
    # basin has no preferred direction; a transition would show a trend)
    t = ck["time_ps"].to_numpy()
    h = len(t) // 2
    print("\ndrift (first half mean -> second half mean; slope per ps):")
    for c in ck.columns[1:]:
        v = ck[c].to_numpy(float)
        if np.isfinite(v).all():
            print(f"  {c:40s} {v[:h].mean():7.3f} -> {v[h:].mean():7.3f}   "
                  f"slope {np.polyfit(t, v, 1)[0]:+.3f}/ps")
    # experimental scale: how different are other deposited PTP1B structures
    # from 1SUG on the same criteria (crystal-to-crystal spread)?
    for pid in ("1PTY", "2F70"):
        f = os.path.join(a.pdb_dir, pid + ".pdb")
        if os.path.exists(f):
            x = ov.mol.geometry_checks(f, PTP1B[1:], ref=ref, label=pid)
            print(pid, "vs 1SUG:", {r["name"]: (round(r["value"], 2) if r["value"] == r["value"] else r["reason"][:40])
                                    for _, r in x.iterrows()})


def control(a):
    """Frame 0 of an MD-derived StatePath must equal the input PDB's numbers.

    Uses a real PDBFixer-prepared 1SUG (heavy atoms untouched, hydrogens
    added) written through the same keepIds path production() uses, then read
    back by _md_frames as a one-frame 'trajectory'.
    """
    import omicverse as ov
    from omicverse.mol.md._types import MDTrajectory
    from omicverse.mol.md._system import prepare_system
    from openmm import app
    d = tempfile.mkdtemp(prefix="ctrl_")   # caller may delete; ~3 files
    pdb = os.path.join(d, "in.pdb")
    trimmed_pdb(os.path.join(a.pdb_dir, "1SUG.pdb"), pdb)
    m = prepare_system(pdb, water="implicit", hmr=True, seed=0)
    top = os.path.join(d, "prep.pdb")
    with open(top, "w") as fh:
        app.PDBFile.writeFile(m.topology, m.positions, fh, keepIds=True)
    tr = MDTrajectory(top, top, n_frames=1, dt_ps=1.0)
    ref = os.path.join(a.pdb_dir, "1SUG.pdb")
    crit = [c for c in PTP1B + EXTRA if c["type"] != "resolved"]
    sp = ov.mol.state_path(tr, crit, ref=ref)
    pdbv = ov.mol.geometry_checks(ref, crit, ref=ref)
    f0 = sp.checks[sp.checks["index"] == 0].set_index("name")["value"]
    p0 = pdbv.set_index("name")["value"]
    print(pd.DataFrame({"frame0": f0, "input_pdb": p0,
                        "diff": (f0 - p0).abs()}).round(4).to_string())
    print("max |diff| =", float((f0 - p0).abs().max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "control"])
    ap.add_argument("--out", default="md_ptp1b")
    ap.add_argument("--pdb-dir", required=True,
                    help="directory with 1SUG.pdb and 1T49.pdb")
    ap.add_argument("--prod-ps", type=float, default=4.0)
    ap.add_argument("--nvt-ps", type=float, default=0.5)
    ap.add_argument("--min-iter", type=int, default=200)
    ap.add_argument("--report-ps", type=float, default=0.1)
    ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--eq-dt-fs", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    {"run": run, "analyse": analyse, "control": control}[a.cmd](a)
