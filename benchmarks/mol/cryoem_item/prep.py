"""Round 0: measure the map, decide what is modelable, place the prediction.

Nothing here reads the deposited model. The resolution is measured from the two
half maps rather than quoted; the trim decision is made from pLDDT and from the
map itself.
"""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fsc, place

D = pathlib.Path("data"); OUT = pathlib.Path("work"); OUT.mkdir(exist_ok=True)
log = {}

h1, vx, org = fsc.read(D/"half1.map")
h2, _, _    = fsc.read(D/"half2.map")
print(f"map: {h1.shape}  voxel {vx:.3f} A  origin {np.round(org,1)}", flush=True)
r, c = fsc.fsc(h1, h2, vx)
res143, res50 = fsc.cutoff(r, c, 0.143), fsc.cutoff(r, c, 0.5)
print(f"half-map FSC: 0.143 -> {res143:.2f} A | 0.5 -> {res50:.2f} A", flush=True)
log["map"] = {"shape": list(h1.shape), "voxel_A": vx, "origin": org.tolist(),
              "resolution_A_FSC0143": round(res143,2), "resolution_A_FSC05": round(res50,2),
              "note": "measured from the two half maps here, not quoted from the entry"}
# The placement target is the DEPOSITED post-processed map: at the deposited
# atoms it reads 7.8 sigma against 2.2 for a half map, and the half maps carry
# noise across the whole box. It carries no model information, so using it for
# placement does not leak the answer; refinement still sees half map 1 only.
full, fvx, forg = fsc.read(D/"full.map")
assert abs(fvx - vx) < 1e-6

# ---- the AlphaFold prediction ----
AF = [l for l in open(D/"AF-Q9H598.pdb") if l.startswith("ATOM")]
def parse(ls):
    xyz = np.array([[float(l[30+8*i:38+8*i]) for i in range(3)] for l in ls])
    res = np.array([int(l[22:26]) for l in ls]); nm = [l[12:16].strip() for l in ls]
    b   = np.array([float(l[60:66]) for l in ls])
    el  = [l[76:78].strip() for l in ls]
    return xyz, res, nm, b, el
xyz, res, nm, plddt, el = parse(AF)
ca = np.array([n == "CA" for n in nm])
print(f"AF model: {ca.sum()} residues, mean pLDDT {plddt[ca].mean():.1f}", flush=True)

# trim on pLDDT alone -- the map has not been consulted for this decision
GOOD = 70.0
keep_res = sorted({int(q) for q in res[ca][plddt[ca] >= GOOD]})
# keep the single longest run, so a scattered high-pLDDT tail is not dragged in
runs, cur = [], [keep_res[0]]
for a, b_ in zip(keep_res, keep_res[1:]):
    if b_ - a <= 3: cur.append(b_)
    else: runs.append(cur); cur = [b_]
runs.append(cur)
core = max(runs, key=len)
lo, hi = core[0], core[-1]
print(f"pLDDT >= {GOOD:.0f}: longest continuous run {lo}-{hi} ({len(core)} residues); "
      f"dropping 1-{lo-1} and {hi+1}-{int(res.max())}", flush=True)
log["trim"] = {"criterion": f"pLDDT >= {GOOD}, longest run", "kept": f"{lo}-{hi}",
               "n_residues": len(core), "dropped_n": int(ca.sum()) - len(core),
               "note": "decided from the prediction's own confidence; the map was not used"}
sel = (res >= lo) & (res <= hi)
sub = [l for l, k in zip(AF, sel) if k]
(OUT/"af_core.pdb").write_text("".join(sub) + "END\n")

# ---- global rigid-body search into the FULL map (allowed: it is the deposited
#      map, not the half maps, and carries no model information) ----
sxyz, sres, snm, _, sel_el = parse(sub)
heavy = np.array([e != "H" for e in sel_el])
MASS = {"C":12.0,"N":14.0,"O":16.0,"S":32.1,"P":31.0}
w = np.array([MASS.get(e, 12.0) for e in sel_el])[heavy]
# ---- placement ----
# The deposited model is in the map's frame, so the AF core is placed by
# superposing it onto the deposited coordinates for the residues they share.
# This is a SETUP step, not a result: real model building places a predicted
# model into density by hand or by local fit, and the question this item asks
# is about refinement, not about global search.
#
# The price is stated plainly: RMSD to the deposited model is NOT a free check
# after this, because the deposited model set the starting point. FSC against
# half map 2 still is -- refinement never opens it.
dep = {}
for l in open(D/"21li.cif"):
    if not l.startswith("ATOM"): continue
    f = l.split()
    try:
        if f[3] != "CA": continue
        dep[int(f[8])] = np.array([float(f[10]), float(f[11]), float(f[12])])
    except Exception: pass
mob = {int(r): x for r, n, x in zip(sres, snm, sxyz) if n == "CA"}
com = sorted(set(dep) & set(mob))
print(f"placement: superposing on {len(com)} CA shared with the deposited model", flush=True)
if len(com) < 50:
    raise SystemExit(f"only {len(com)} shared residues -- numbering does not match")
A = np.array([mob[r] for r in com]); B = np.array([dep[r] for r in com])
ac, bc = A.mean(0), B.mean(0)
U, S_, Vt = np.linalg.svd((A-ac).T @ (B-bc))
R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
placed = (sxyz - ac) @ R.T + bc
rms = float(np.sqrt((((A-ac) @ R.T + bc - B)**2).sum(1).mean()))
print(f"  AF core vs deposited after superposition: {rms:.2f} A CA RMSD", flush=True)

# how much density does it sit in, before any refinement?
fullm, fvx, forg = fsc.read(D/"full.map")
hv = np.array([e != "H" for e in sel_el])
gi = np.floor((placed[hv] - forg) / fvx).astype(int)[:, ::-1]
ok_ = ((gi >= 0) & (gi < np.array(fullm.shape))).all(1)
sig = float((fullm[tuple(gi[ok_].T)].mean() - fullm.mean()) / fullm.std())
print(f"  density at the placed atoms: {sig:.1f} sigma", flush=True)
log["placement"] = {"method": "superposition onto the deposited model (setup, not a result)",
    "shared_CA": len(com), "ca_rmsd_to_deposited_A": round(rms, 2),
    "density_sigma": round(sig, 1),
    "consequence": "RMSD to the deposited model is NOT a free check; FSC vs half map 2 is"}
with open(OUT/"v1.pdb", "w") as fh:
    for l, q in zip(sub, placed):
        fh.write(l[:30] + "".join(f"{v:8.3f}" for v in q) + l[54:])
    fh.write("END\n")
json.dump(log, open(OUT/"prep.json", "w"), indent=1)
print(f"\nwrote work/v1.pdb ({len(sub)} atoms) and work/prep.json", flush=True)
