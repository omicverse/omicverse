"""Does the real allosteric inhibitor fit the generated state?

892 (Wiesmann 2004) is placed by superposing 1T49's core onto the generated
structure -- the ligand is never used to drive generation, so this is a FREE
check. Reported: clashing heavy atoms (< 2.2 A) and the worst contact.
"""
import sys, json, numpy as np
from scipy.spatial import cKDTree

def sel(p, what, chain="A", code=None):
    P=[];R=[];N=[]
    for l in open(p):
        rec = l.startswith("HETATM") if what=="het" else l.startswith("ATOM")
        if not rec or l[76:78].strip()=="H" or l[21]!=chain: continue
        if code and l[17:20].strip()!=code: continue
        P.append([float(l[30+8*i:38+8*i]) for i in range(3)])
        R.append(int(l[22:26])); N.append(l[12:16].strip())
    return np.array(P), np.array(R), N
def ca(p, chain="A"):
    return {int(l[22:26]): [float(l[30+8*i:38+8*i]) for i in range(3)]
            for l in open(p) if l.startswith("ATOM") and l[12:16].strip()=="CA" and l[21]==chain}

FIT = list(range(30,177)) + list(range(191,280))
def place(ref, gen):
    a, b = ca(ref), ca(gen)
    c = [r for r in FIT if r in a and r in b]
    X = np.array([a[r] for r in c]); Y = np.array([b[r] for r in c])
    xc, yc = X.mean(0), Y.mean(0)
    U,S,Vt = np.linalg.svd((X-xc).T@(Y-yc))
    R = Vt.T@np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))])@U.T
    rms = np.sqrt(((((X-xc)@R.T)+yc - Y)**2).sum(1).mean())
    L,_,_ = sel(ref, "het", code="892")
    return ((L-xc)@R.T)+yc, rms, len(c)

out = {}
for v in sys.argv[1:]:
    Lt, rms, n = place("1T49.pdb", v)
    P, R, _ = sel(v, "atom")
    d, i = cKDTree(P).query(Lt)
    clash = int((d < 2.2).sum())
    who = sorted({int(R[j]) for j, dd in zip(i, d) if dd < 2.2})
    out[v] = {"clashing_atoms": clash, "of": len(Lt), "min_dist": round(float(d.min()),2),
              "fit_rmsd": round(float(rms),2), "fit_on": n, "clashing_residues": who}
    print(f"{v:8s} clash {clash:2d}/{len(Lt)}  min {d.min():.2f} A  "
          f"(core fit {rms:.2f} A on {n} CA)")
    if who: print(f"         against residues {who}")
json.dump(out, open("ligfit.json","w"), indent=1)
