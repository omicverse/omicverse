"""Re-measure v1..v5 with the ligand test added, rebuild the morph, write data.js.

The fifth criterion -- "allosteric inhibitor fits" -- is the only one that asks
a question the four geometric ones cannot: can the real molecule actually be
there? It is free in every round: 892's position comes from superposing 1T49's
core, and no restraint in any generation script ever referred to it.
"""
import json, numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

VS = ["v1","v2","v3","v4","v5"]

def lines(p):
    return [l for l in open(p) if l.startswith("ATOM") and l[76:78].strip()!="H"]
def coords(ls): return np.array([[float(l[30+8*i:38+8*i]) for i in range(3)] for l in ls])
L1 = lines("v1.pdb")
AT = {}
for n,l in enumerate(L1): AT[(int(l[22:26]), l[12:16].strip())] = n
RES = np.array([int(l[22:26]) for l in L1])
HEAVY = defaultdict(list)
for n,r in enumerate(RES): HEAVY[int(r)].append(n)
X = {v: coords(lines(f"{v}.pdb")) for v in VS}
for v in VS: assert len(X[v]) == len(L1), f"{v} topology differs"

# ---- ligand, placed once by core superposition (shifts < 0.25 A between versions) ----
ns={}; exec(open("ligtest.py").read().split('out = {}')[0].replace('import sys, json','import json'), ns)
LIG, FITRMS, NFIT = ns["place"]("1T49.pdb", "v1.pdb")
print(f"892 placed by core superposition: {len(LIG)} heavy atoms, fit {FITRMS:.2f} A on {NFIT} CA")

def dist(P,a,b): return float(np.linalg.norm(P[AT[a]]-P[AT[b]]))
def contacts(P, cut=4.5):
    n=0
    for i in range(287,299):
        for j in list(range(186,201))+list(range(264,278)):
            if i in HEAVY and j in HEAVY and np.min(np.linalg.norm(
               P[HEAVY[i]][:,None]-P[HEAVY[j]][None],axis=-1))<cut: n+=1
    return n
FITR = [r for r in list(range(30,177))+list(range(191,280))]
def wpd_rmsd(P, ref):
    fi=[AT[(r,"CA")] for r in FITR if (r,"CA") in AT]
    mi=[AT[(r,"CA")] for r in range(177,186) if (r,"CA") in AT]
    A,B=ref[fi],P[fi]; ac,bc=A.mean(0),B.mean(0)
    U,S,Vt=np.linalg.svd((A-ac).T@(B-bc))
    R=Vt.T@np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))])@U.T
    return float(np.sqrt((((P[mi]-bc)@R.T+ac - ref[mi])**2).sum(1).mean()))
def clashes(P): return int((cKDTree(P).query(LIG)[0] < 2.2).sum())

CRIT = [("alpha7 unpacked",      contacts,                        "<", 6,   "contacts"),
        ("WPD loop displaced",   lambda P: wpd_rmsd(P, X["v1"]),  ">", 1.5, "A"),
        ("D181 away from C215",  lambda P: dist(P,(181,"CG"),(215,"SG")), ">", 10, "A"),
        ("D181 held in the core",lambda P: dist(P,(181,"CA"),(221,"CZ")), "<", 8,  "A"),
        ("inhibitor 892 fits",   clashes,                         "<", 1,   "clashes")]
IMPOSED = {"v1":[], "v2":["alpha7 unpacked"],
           "v3":["alpha7 unpacked","D181 away from C215"],
           "v4":["alpha7 unpacked","D181 away from C215"],
           "v5":["alpha7 unpacked","D181 away from C215"]}
# No script ever restrained the WPD RMSD or the ligand: both stay free everywhere.

rep={}
hdr = " ".join(f"{n[:20]:>22}" for n,*_ in CRIT)
print(f"{'':4} {hdr}")
for v in VS:
    P=X[v]; row=[]; out=[]
    for name,fn,op,lim,u in CRIT:
        val=fn(P); ok = val<lim if op=="<" else val>lim
        row.append(f"{val:7.2f} {u:<8}{'ok ' if ok else 'FAIL'}"[:22].rjust(22))
        out.append({"criterion":name,"value":round(float(val),3),"unit":u,"operator":op,
                    "limit":lim,"satisfied":bool(ok),
                    "imposed_by_restraint":name in IMPOSED[v]})
    rep[v]=out; print(f"{v:4} "+" ".join(row))

# ---- morph over 5 versions ----
K=12; frames=[]
for a,b in zip(VS, VS[1:]):
    for i in range(K):
        t=i/K; frames.append((f"{a}->{b}", X[a]*(1-t)+X[b]*t))
frames.append((VS[-1], X[VS[-1]]))
LIGLINES=["HETATM%5d %-4s 892 L 901    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n"
          % (9000+i, f"X{i}", q[0], q[1], q[2], "C") for i,q in enumerate(LIG)]
with open("morph5.pdb","w") as fh:
    for n,(_,P) in enumerate(frames,1):
        fh.write(f"MODEL     {n:>4}\n")
        for l,xyz in zip(L1,P): fh.write(l[:30]+"".join(f"{c:8.3f}" for c in xyz)+l[54:])
        fh.writelines(LIGLINES); fh.write("ENDMDL\n")
track=[{"frame":n,"leg":leg,
        "d181_c215":round(dist(P,(181,"CG"),(215,"SG")),2),
        "wpd_rmsd":round(wpd_rmsd(P,X["v1"]),2),
        "clashes":clashes(P)} for n,(leg,P) in enumerate(frames)]
json.dump({"criteria":rep,"imposed":IMPOSED,"frames":track,
           "ligand":{"code":"892","from":"1T49","atoms":len(LIG),
                     "fit_rmsd":round(float(FITRMS),2),"fit_on":NFIT,
                     "coords":[[round(float(x),2) for x in q] for q in LIG]}},
          open("measured5.json","w"), indent=1)
print(f"\nmorph5.pdb: {len(frames)} frames, {len(L1)} protein + {len(LIG)} ligand atoms")
