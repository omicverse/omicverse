"""MDFF: refine a model into a cryo-EM map with OpenMM.

The map becomes a grid potential, U = -w * sum_i m_i * phi(r_i), with phi the
density clamped and normalised to [0,1]. Standard MDFF (Trabuco 2008). The
physics comes from the force field; the map only biases it, and `w` is the one
knob -- which is exactly the knob that overfits.
"""
import numpy as np
from openmm import (Continuous3DFunction, CustomCompoundBondForce, unit,
                    LangevinMiddleIntegrator, Platform)
from openmm import app

def grid_force(dens, vx, origin, weight, name="mdff", clamp=(0.0, None)):
    """A Continuous3DFunction over the map, as an attractive potential.

    OpenMM works in nm. Coordinates are absolute (the map's own frame), so the
    function spans [origin, origin + n*vx] in each direction.
    """
    d = np.array(dens, dtype=np.float64)
    lo = clamp[0] if clamp[0] is not None else d.min()
    hi = clamp[1] if clamp[1] is not None else np.percentile(d, 99.9)
    phi = np.clip((d - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    nz, ny, nx = phi.shape
    # Continuous3DFunction wants x fastest; our array is [z,y,x] so ravel is already x-fastest
    vals = phi.ravel(order="C").astype(np.float64)
    o = np.asarray(origin, float) / 10.0            # A -> nm
    s = vx / 10.0
    fn = Continuous3DFunction(nx, ny, nz, vals,
                              o[0], o[0] + (nx - 1) * s,
                              o[1], o[1] + (ny - 1) * s,
                              o[2], o[2] + (nz - 1) * s)
    f = CustomCompoundBondForce(1, f"-{name}_w*m*phi_{name}(x1,y1,z1)")
    f.addTabulatedFunction(f"phi_{name}", fn)
    f.addGlobalParameter(f"{name}_w", weight)
    f.addPerBondParameter("m")
    return f

def add_mdff(system, topology, dens, vx, origin, weight, name="mdff"):
    """Attach the grid force to every heavy atom, weighted by mass."""
    f = grid_force(dens, vx, origin, weight, name)
    n = 0
    for a in topology.atoms():
        if a.element is None or a.element.symbol == "H": continue
        f.addBond([a.index], [a.element.mass.value_in_unit(unit.dalton)])
        n += 1
    system.addForce(f)
    return f, n

def restrain_secondary(system, topology, positions_A, k=500.0, cut=3.6):
    """Hold backbone H-bonds, so pushing on the map cannot melt the fold.

    Not a map restraint: it is stereochemistry, and it is what distinguishes a
    refinement from a map-shaped blob.
    """
    from openmm import HarmonicBondForce
    P = np.asarray(positions_A, float)
    N = {}; O = {}
    for a in topology.atoms():
        r = int(a.residue.id)
        if a.name == "N": N[r] = a.index
        if a.name == "O": O[r] = a.index
    f = HarmonicBondForce(); n = 0
    for ri, oi in O.items():
        for rj, ni in N.items():
            if abs(ri - rj) < 3: continue
            d = np.linalg.norm(P[oi] - P[ni])
            if d < cut:
                f.addBond(oi, ni, d / 10.0 * unit.nanometer,
                          k * unit.kilojoule_per_mole / unit.nanometer**2)
                n += 1
    system.addForce(f)
    return n
