"""v4: H3 - the WPD loop must be opened at the backbone, not via a side chain.

v3 showed the free 'WPD loop displaced' check still failing (0.77 A) even with
D181's carboxylate driven 11.9 A from C215. So the refined hypothesis is that
the loop is held shut by its own packing, like alpha7 was. H3 pushes apart the
residue pairs that hold the loop body (178-184) against the surrounding
structure in the start state -- NOT the RMSD itself, which stays a free check.
"""
import sys, json, numpy as np
from openmm import app, unit, CustomBondForce, LangevinMiddleIntegrator, Platform
from openmm.app import PDBFile, ForceField, Modeller, Simulation

src, outdir = sys.argv[1], sys.argv[2]
pdb = PDBFile(src); ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
mod = Modeller(pdb.topology, pdb.positions); mod.addHydrogens(ff, pH=7.0)
system = ff.createSystem(mod.topology, nonbondedMethod=app.CutoffNonPeriodic,
                         nonbondedCutoff=2.0*unit.nanometer, constraints=app.HBonds)
idx = {(a.residue.id, a.name): a.index for a in mod.topology.atoms()}
pos0 = np.array(mod.positions.value_in_unit(unit.angstrom))
heavy = {}
for a in mod.topology.atoms():
    if a.element is not None and a.element.symbol != "H":
        heavy.setdefault(int(a.residue.id), []).append(a.index)

def push(pairs, name, k, t):
    f = CustomBondForce(f"0.5*k_{name}*max(0, t_{name} - r)^2")
    f.addGlobalParameter(f"k_{name}", k); f.addGlobalParameter(f"t_{name}", t)
    for i, j in pairs: f.addBond(i, j, [])
    system.addForce(f)

def contacting(A, B, cut=4.5, skip=2):
    out = []
    for i in A:
        for j in B:
            if abs(i - j) <= skip or i not in heavy or j not in heavy: continue
            if np.min(np.linalg.norm(pos0[heavy[i]][:, None] - pos0[heavy[j]][None], axis=-1)) < cut:
                out.append((idx[(str(i), "CA")], idx[(str(j), "CA")]))
    return out

A7, GRV = range(287, 299), list(range(186, 201)) + list(range(264, 278))
p1 = contacting(A7, GRV); push(p1, "h1", 1000.0, 1.3)                    # H1
push([(idx[("181","CG")], idx[("215","SG")])], "h2", 4000.0, 1.35)       # H2
LOOP = range(178, 185)
PARTNERS = [r for r in range(30, 300) if not 174 <= r <= 188]
p3 = contacting(LOOP, PARTNERS)
push(p3, "h3", 800.0, 0.95)                                              # H3
print(f"H1 {len(p1)} pairs | H2 1 pair | H3 {len(p3)} WPD-loop contact pairs", flush=True)

integ = LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
sim = Simulation(mod.topology, system, integ, Platform.getPlatformByName("CPU"))
sim.context.setPositions(mod.positions)
for t3 in (0.60, 0.75, 0.95):
    sim.context.setParameter("t_h3", t3)
    sim.minimizeEnergy(maxIterations=350)
    print(f"  h3 target {t3*10:.1f} A done", flush=True)
st = sim.context.getState(getPositions=True, getEnergy=True)
sub = app.Modeller(mod.topology, st.getPositions())
sub.delete([a for a in mod.topology.atoms() if a.element is not None and a.element.symbol == "H"])
PDBFile.writeFile(sub.topology, sub.positions, open(f"{outdir}/v4.pdb", "w"), keepIds=True)
log = json.load(open(f"{outdir}/gen_log.json"))
log["v4"] = {"imposed": ["H1","H2","H3"], "energy_kJmol": st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)}
json.dump(log, open(f"{outdir}/gen_log.json","w"), indent=1)
print("v4 done", log["v4"], flush=True)
