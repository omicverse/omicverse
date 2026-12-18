"""MDFF refinement into HALF MAP 1 ONLY.

half2 is never opened by this module. That is the whole design: the model is
fitted to one half of the data and scored against the other, so overfitting
shows up as a gap no amount of weight tuning can hide.
"""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fsc, mdff
from openmm import app, unit, LangevinMiddleIntegrator, Platform
from openmm.app import PDBFile, ForceField, Modeller, Simulation

def crop(d, vx, org, coords, pad=20.0, rim=8):
    """Crop to the model plus a pad, then surround it with a zero rim.

    The rim matters: Continuous3DFunction is undefined outside its range, and a
    minimiser that pushes one atom past the edge returns NaN for the whole
    system. A flat zero border means the map force simply stops there.
    """
    lo = np.floor((coords.min(0) - pad - org) / vx).astype(int)
    hi = np.ceil((coords.max(0) + pad - org) / vx).astype(int)
    lo = np.maximum(lo, 0); hi = np.minimum(hi, np.array(d.shape)[::-1])
    sub = d[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    sub = np.pad(sub, rim, mode="constant", constant_values=0.0)
    return sub, org + (lo - rim) * vx

def _fix_terminals(pdb_path):
    """Add the terminal atoms a trimmed chain lacks (OXT), nothing else.

    missingResidues is forced empty: an unmodelled stretch must stay unmodelled,
    not be invented as an extended coil that the map will then be asked to
    explain.
    """
    import sys as _s
    _s.path.insert(0, "/scratch/users/steorra/analysis/omicverse_dev/ovfast/omicverse")
    from omicverse.external.pdbfixer import PDBFixer
    fx = PDBFixer(filename=str(pdb_path))
    fx.findMissingResidues(); fx.missingResidues = {}
    fx.findMissingAtoms(); fx.addMissingAtoms()
    return fx

def build(pdb_path, dens, vx, org, weight, ss_restraints, platform="CPU"):
    fx = _fix_terminals(pdb_path)
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    mod = Modeller(fx.topology, fx.positions)
    mod.addHydrogens(ff, pH=7.0)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.CutoffNonPeriodic,
                             nonbondedCutoff=2.0*unit.nanometer, constraints=app.HBonds)
    pos_A = np.array(mod.positions.value_in_unit(unit.angstrom))
    nss = mdff.restrain_secondary(system, mod.topology, pos_A) if ss_restraints else 0
    _, natom = mdff.add_mdff(system, mod.topology, dens, vx, org, weight)
    integ = LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
    try: plat = Platform.getPlatformByName(platform)
    except Exception: plat = Platform.getPlatformByName("CPU")
    sim = Simulation(mod.topology, system, integ, plat)
    sim.context.setPositions(mod.positions)
    return sim, mod, natom, nss, plat.getName()

def run(tag, src, dens, vx, org, weight, ss, steps, out, md_ps=0.0, platform="CPU"):
    sim, mod, natom, nss, pname = build(src, dens, vx, org, weight, ss, platform)
    # settle the stereochemistry before the map is allowed to pull, otherwise a
    # clash in the starting model and a strong map force together give NaN
    sim.context.setParameter("mdff_w", 0.0)
    sim.minimizeEnergy(maxIterations=400)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy()
    for frac in (0.25, 0.5, 1.0):
        sim.context.setParameter("mdff_w", weight * frac)
        sim.minimizeEnergy(maxIterations=max(steps // 3, 200))
        p = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
        if not np.isfinite(np.asarray(p._value)).all():
            raise RuntimeError(f"{tag}: NaN at map weight {weight*frac} -- the map term has "
                               f"overpowered the force field")
    print(f"    [{tag}] after force-field only: {e0.value_in_unit(unit.kilojoule_per_mole):.0f} kJ/mol",
          flush=True)
    if md_ps > 0:
        sim.step(int(md_ps * 500))
        sim.minimizeEnergy(maxIterations=300)
    st = sim.context.getState(getPositions=True, getEnergy=True)
    sub = app.Modeller(mod.topology, st.getPositions())
    sub.delete([a for a in mod.topology.atoms()
                if a.element is not None and a.element.symbol == "H"])
    PDBFile.writeFile(sub.topology, sub.positions, open(out, "w"), keepIds=True)
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    print(f"  {tag}: w={weight} ss={nss} atoms={natom} platform={pname} E={e:.0f}", flush=True)
    return {"weight": weight, "ss_restraints": nss, "steps": steps, "md_ps": md_ps,
            "energy_kJmol": round(float(e), 1), "platform": pname}
