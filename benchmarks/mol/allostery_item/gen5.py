"""v5: H4 - alpha7 must VACATE the groove, not merely loosen against it.

The ligand test on v4 refused: the real allosteric inhibitor (892, from 1T49),
placed by core superposition, has 18 heavy atoms within 2.2 A of v4 protein.
1T49 itself is modelled only to residue 282 -- alpha7 is DISORDERED in the
inhibited state. So H1's "fewer than 6 contacts" was too weak a proxy: alpha7
slid, it did not leave.

H4 restrains every alpha7 CA away from the alpha3/alpha6 groove CAs, ramped far.
It is stated in terms of the PROTEIN only. The ligand position is never used to
drive the structure, so "the inhibitor fits" stays a free check.
"""
import sys, numpy as np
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
    return [(idx[(str(i),"CA")], idx[(str(j),"CA")]) for i in A for j in B
            if abs(i-j) > skip and i in heavy and j in heavy
            and np.min(np.linalg.norm(pos0[heavy[i]][:,None]-pos0[heavy[j]][None],axis=-1)) < cut]

# H4: every alpha7 CA vs every groove CA within 12 A at the start -- a whole-helix eviction
A7  = [r for r in range(287, 299) if r in heavy]
GRV = [r for r in list(range(186, 201)) + list(range(264, 283)) if r in heavy]
p4 = []
for i in A7:
    for j in GRV:
        d = np.linalg.norm(pos0[idx[(str(i),"CA")]] - pos0[idx[(str(j),"CA")]])
        if d < 12.0: p4.append((idx[(str(i),"CA")], idx[(str(j),"CA")]))
push(p4, "h4", 1200.0, 1.4)
# keep H2 and H3 so the WPD result is not thrown away
push([(idx[("181","CG")], idx[("215","SG")])], "h2", 4000.0, 1.35)
LOOP = range(178, 185); PART = [r for r in range(30,300) if not 174 <= r <= 188]
push(contacting(LOOP, PART), "h3", 800.0, 0.95)
print(f"H4 {len(p4)} alpha7-groove CA pairs | H2 1 | H3 {len(contacting(LOOP,PART))}", flush=True)

integ = LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
sim = Simulation(mod.topology, system, integ, Platform.getPlatformByName("CPU"))
sim.context.setPositions(mod.positions)
for t4 in (1.4, 1.8, 2.2, 2.6, 3.0):
    sim.context.setParameter("t_h4", t4)
    sim.minimizeEnergy(maxIterations=400)
    print(f"  h4 target {t4*10:.0f} A done", flush=True)
st = sim.context.getState(getPositions=True, getEnergy=True)
print("energy", st.getPotentialEnergy())
sub = app.Modeller(mod.topology, st.getPositions())
sub.delete([a for a in mod.topology.atoms() if a.element is not None and a.element.symbol == "H"])
PDBFile.writeFile(sub.topology, sub.positions, open(f"{outdir}/v5.pdb", "w"), keepIds=True)
print("wrote v5.pdb")
