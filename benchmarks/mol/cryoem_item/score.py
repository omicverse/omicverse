"""Score a model: FSC against the map it saw (work) and the one it did not (free).

Plus the second free check -- RMSD to the deposited model, which no stage of
generation ever reads.
"""
import sys, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fsc

def heavy(p):
    ls=[l for l in open(p) if l.startswith("ATOM") and l[76:78].strip()!="H"]
    X=np.array([[float(l[30+8*i:38+8*i]) for i in range(3)] for l in ls])
    R=np.array([int(l[22:26]) for l in ls]); N=[l[12:16].strip() for l in ls]
    M={"C":12.0,"N":14.0,"O":16.0,"S":32.1}
    w=np.array([M.get(l[76:78].strip(),12.0) for l in ls])
    return X,R,N,w

def score(model_pdb, h1, h2, vx, org, bfac=50.0, band=(10.0, 3.0)):
    X,_,_,w = heavy(model_pdb)
    calc = fsc.model_map(X, w, h1.shape, vx, org, bfac)
    out={}
    for tag, mp in (("work", h1), ("free", h2)):
        r,c = fsc.fsc(calc, mp, vx)
        m = (r <= band[0]) & (r >= band[1])
        out[f"fsc_{tag}_0.5_A"] = round(fsc.cutoff(r, c, 0.5), 2)
        out[f"fsc_{tag}_mean"]  = round(float(c[m].mean()), 4) if m.any() else None
        out[f"_curve_{tag}"] = [[round(float(a),2), round(float(b),4)] for a,b in zip(r,c)]
    out["work_free_gap"] = round(out["fsc_work_mean"] - out["fsc_free_mean"], 4)
    return out

def rmsd_to(model_pdb, ref_pdb):
    """CA RMSD over residues present in both. No superposition: both are in the
    map's frame already, which is the only comparison that means anything here."""
    Xa,Ra,Na,_ = heavy(model_pdb); Xb,Rb,Nb,_ = heavy(ref_pdb)
    a = {r: x for r, n, x in zip(Ra, Na, Xa) if n == "CA"}
    b = {r: x for r, n, x in zip(Rb, Nb, Xb) if n == "CA"}
    com = sorted(set(a) & set(b))
    if not com: return None, 0
    d = np.array([a[r] - b[r] for r in com])
    return float(np.sqrt((d**2).sum(1).mean())), len(com)
