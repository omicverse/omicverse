"""Generate the three structure versions of the PTP1B reasoning trajectory.

v1  fold as given            : relaxed 1SUG, no hypotheses imposed
v2  H1 (alpha7 released)     : alpha7 pushed off the alpha3/alpha6 groove
v3  H1 + H2 (WPD loop open)  : plus D181 pushed away from catalytic C215

Every version starts from the same relaxed 1SUG coordinates. Restraints are
flat-bottom harmonic terms; which criteria they impose is recorded so the
data item can separate imposed checks from emergent ones.
"""
import sys, json, time, numpy as np
from openmm import app, unit, CustomBondForce, LangevinMiddleIntegrator, Platform
from openmm.app import PDBFile, ForceField, Modeller, Simulation

src, outdir = sys.argv[1], sys.argv[2]
pdb = PDBFile(src)
ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
mod = Modeller(pdb.topology, pdb.positions); mod.addHydrogens(ff, pH=7.0)
system = ff.createSystem(mod.topology, nonbondedMethod=app.CutoffNonPeriodic,
                         nonbondedCutoff=2.0*unit.nanometer, constraints=app.HBonds)
idx = {(a.residue.id, a.name): a.index for a in mod.topology.atoms()}

def push(pairs, name):
    f = CustomBondForce(f"0.5*k_{name}*max(0, t_{name} - r)^2")
    f.addGlobalParameter(f"k_{name}", 0.0)
    f.addGlobalParameter(f"t_{name}", 1.0)
    for i, j in pairs: f.addBond(i, j, [])
    system.addForce(f)

# H1 = alpha7 unpacked from the alpha3/alpha6 groove. The restraint acts on the
# residue pairs that are actually in contact in the starting structure: the
# helix body 287-298 against alpha3 186-200 and alpha6 264-277. The hinge
# 282-286 is covalently continuous with alpha6 and stays attached.
pos0 = np.array(mod.positions.value_in_unit(unit.angstrom))
heavy = {}
for a in mod.topology.atoms():
    if a.element is not None and a.element.symbol != "H":
        heavy.setdefault(int(a.residue.id), []).append(a.index)
A7  = [r for r in range(287, 299) if r in heavy]
GRV = [r for r in list(range(186, 201)) + list(range(264, 278)) if r in heavy]
h1_pairs = []
for i in A7:
    for j in GRV:
        dmin = np.min(np.linalg.norm(pos0[heavy[i]][:, None] - pos0[heavy[j]][None], axis=-1))
        if dmin < 4.5:
            h1_pairs.append((i, j))
print(f"H1 acts on {len(h1_pairs)} alpha7-groove residue pairs in contact at start", flush=True)
push([(idx[(str(i),"CA")], idx[(str(j),"CA")]) for i, j in h1_pairs], "h1")
push([(idx[("181","CG")], idx[("215","SG")])], "h2")

integ = LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
sim = Simulation(mod.topology, system, integ, Platform.getPlatformByName("CPU"))
sim.context.setPositions(mod.positions)

def setk(h1=0.0, h2=0.0, t2=1.0):
    sim.context.setParameter("k_h1", h1); sim.context.setParameter("t_h1", 1.3)
    sim.context.setParameter("k_h2", h2); sim.context.setParameter("t_h2", t2)

def write(name):
    st = sim.context.getState(getPositions=True, getEnergy=True)
    keep = [a for a in mod.topology.atoms() if a.element is None or a.element.symbol != "H"]
    sub = app.Modeller(mod.topology, st.getPositions()); sub.delete([a for a in mod.topology.atoms() if a not in set(keep)])
    PDBFile.writeFile(sub.topology, sub.positions, open(f"{outdir}/{name}.pdb", "w"), keepIds=True)
    return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

log = {}
t0 = time.time()
setk(); sim.minimizeEnergy(maxIterations=300)
start = sim.context.getState(getPositions=True).getPositions()
log["v1"] = {"imposed": [], "energy_kJmol": write("v1"), "s": round(time.time()-t0)}
print("v1 done", log["v1"], flush=True)

sim.context.setPositions(start); setk(h1=1000.0)
sim.minimizeEnergy(maxIterations=600)
log["v2"] = {"imposed": ["H1"], "energy_kJmol": write("v2"), "s": round(time.time()-t0)}
print("v2 done", log["v2"], flush=True)

sim.context.setPositions(start)
for t in (0.95, 1.10, 1.25, 1.35):
    setk(h1=1000.0, h2=4000.0, t2=t); sim.minimizeEnergy(maxIterations=300)
log["v3"] = {"imposed": ["H1", "H2"], "energy_kJmol": write("v3"), "s": round(time.time()-t0)}
print("v3 done", log["v3"], flush=True)
json.dump(log, open(f"{outdir}/gen_log.json", "w"), indent=1)
