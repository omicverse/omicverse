"""Build the cryo-EM item's page data: the map as a cube, the model as frames,
the FSC curves, and the per-round record."""
import sys, json, pathlib, numpy as np
sys.path.insert(0, '.')
import fsc, score

W = pathlib.Path("work"); D = pathlib.Path("data")
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("page")
OUT.mkdir(exist_ok=True)
def _iso(sub, n_res, vx, per_res_A3=110.0):
    """The level whose enclosed volume matches the protein's own volume."""
    want = n_res * per_res_A3 / vx**3
    frac = min(0.45, want / sub.size)
    lo  = float(np.quantile(sub, 1 - frac))
    hi  = float(np.quantile(sub, 1 - frac * 0.45))
    print(f"iso by volume: {want:.0f} voxels = {100*frac:.1f}% of the box -> "
          f"{lo:.4f} (tight {hi:.4f})")
    return [round(lo, 4), round(hi, 4)]

R = json.load(open(W/"rounds.json"))
VS = list(R["scores"])

h1, vx, org = fsc.read(D/"half1.map")
X0, _, _, _ = score.heavy(W/f"{VS[0]}.pdb")

# ---- the map, cropped to the model and coarsened, as a Gaussian cube ----
BIN, PAD = 2, 6.0
lo = np.maximum(np.floor((X0.min(0)-PAD-org)/vx).astype(int), 0)
hi = np.minimum(np.ceil((X0.max(0)+PAD-org)/vx).astype(int), np.array(h1.shape)[::-1])
sub = h1[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
nz, ny, nx = (np.array(sub.shape)//BIN)*BIN
sub = sub[:nz,:ny,:nx].reshape(nz//BIN,BIN,ny//BIN,BIN,nx//BIN,BIN).mean(axis=(1,3,5))
corg = org + lo*vx; cvx = vx*BIN
B = 1/0.529177        # A -> bohr, the cube format's unit
lines = ["half map 1, cropped and binned", "cryo-EM density"]
lines.append(f"{1:5d}{corg[0]*B:12.6f}{corg[1]*B:12.6f}{corg[2]*B:12.6f}")
for k, n in zip(range(3), sub.shape[::-1]):      # cube axes are x,y,z fastest-last
    v = [0.0,0.0,0.0]; v[k] = cvx*B
    lines.append(f"{n:5d}{v[0]:12.6f}{v[1]:12.6f}{v[2]:12.6f}")
lines.append(f"{1:5d}{0.0:12.6f}{corg[0]*B:12.6f}{corg[1]*B:12.6f}{corg[2]*B:12.6f}")
vals = np.transpose(sub, (2,1,0)).ravel()        # cube order: x slowest, z fastest
lines += ["".join(f"{v:13.5e}" for v in vals[i:i+6]) for i in range(0, len(vals), 6)]
(OUT/"map.cube").write_text("\n".join(lines) + "\n")
print(f"map.cube {sub.shape} voxel {cvx:.2f} A  {(OUT/'map.cube').stat().st_size/1e6:.1f} MB")

# ---- the model through the rounds, as frames ----
# v1 is the placed model; the refined ones carry the terminal OXT PDBFixer added,
# so the frames are built on the atoms every version has, keyed by residue+name.
def keyed(v):
    X, R, N, _ = score.heavy(W/f"{v}.pdb")
    return {(int(r), n): x for r, n, x in zip(R, N, X)}
KY = {v: keyed(v) for v in VS}
common = sorted(set.intersection(*(set(KY[v]) for v in VS)))
print(f"frames built on {len(common)} atoms common to all {len(VS)} versions "
      f"(v1 has {len(KY[VS[0]])}, v4 has {len(KY[VS[-1]])})")
L1 = []
for l in open(W/f"{VS[-1]}.pdb"):
    if l.startswith("ATOM") and l[76:78].strip()!="H" and (int(l[22:26]), l[12:16].strip()) in set(common):
        L1.append(l)
order = [(int(l[22:26]), l[12:16].strip()) for l in L1]
K = 10; frames = []
Xs = {v: np.array([KY[v][k] for k in order]) for v in VS}
for a, b in zip(VS, VS[1:]):
    for i in range(K):
        t = i/K; frames.append(Xs[a]*(1-t) + Xs[b]*t)
frames.append(Xs[VS[-1]])
with open(OUT/"model.pdb", "w") as fh:
    for n, P in enumerate(frames, 1):
        fh.write(f"MODEL     {n:>4}\n")
        for l, q in zip(L1, P): fh.write(l[:30]+"".join(f"{c:8.3f}" for c in q)+l[54:])
        fh.write("ENDMDL\n")
print(f"model.pdb {len(frames)} frames x {len(L1)} atoms")

# the FSC 0.5 crossing lands near 75 A for every version: a model-vs-map FSC over
# the whole 272 A box is dominated by empty space, so the crossing says nothing.
# The mean over 10-3 A is the number that moves, and it is the one shown.
for v in VS:
    for t in ("work", "free"):
        R["scores"][v].pop(f"fsc_{t}_0.5_A", None)
d = {"versions": VS, "scores": R["scores"], "meta": R["meta"], "prep": R["prep"],
     "n_frames": len(frames), "per_leg": K,
     # Contour by VOLUME, not by percentile-of-everything. 293 residues occupy
     # about 110 A^3 each, so the molecular envelope is ~9% of this cropped box.
     # The previous level (99.4th percentile) enclosed 0.6% and showed almost
     # nothing -- fragments of the strongest density, not a surface.
     "iso": _iso(sub, 293, cvx)}
(OUT/"data.js").write_text("window.__CRYO__ = " + json.dumps(d, separators=(",",":")) + ";\n")
print(f"data.js {(OUT/'data.js').stat().st_size/1e3:.0f} KB  iso {d['iso']}")
for v in VS:
    s = R["scores"][v]
    print(f'  {v}: work {s["fsc_work_mean"]:.4f} free {s["fsc_free_mean"]:.4f} '
          f'gap {s["work_free_gap"]:+.4f}  CA-RMSD {s["ca_rmsd_to_deposited_A"]}')
