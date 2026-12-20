"""Measure the four criteria on v1/v2/v3 and build the morph frames.

All three versions share one topology (same atoms, same order), so the morph
is an exact per-atom interpolation: no superposition, no atom matching.
"""
import sys, json, numpy as np, pathlib
V = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(exist_ok=True)

def read(f):
    lines, xyz = [], []
    for l in open(f):
        if l.startswith("ATOM"):
            lines.append(l); xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return lines, np.array(xyz)

def index(lines):
    at, heavy = {}, {}
    for n, l in enumerate(lines):
        r, name = int(l[22:26]), l[12:16].strip()
        at[(r, name)] = n
        if not name.startswith("H"): heavy.setdefault(r, []).append(n)
    return at, heavy

L1, X1 = read(V/"v1.pdb"); AT, HV = index(L1)
X = {"v1": X1}
for v in ("v2","v3","v4"):
    if (V/f"{v}.pdb").exists(): X[v] = read(V/f"{v}.pdb")[1]
assert all(len(v) == len(X1) for v in X.values()), "topologies differ"

A7  = [r for r in range(287, 299) if r in HV]
GRV = [r for r in list(range(186, 201)) + list(range(264, 278)) if r in HV]
WPD = [r for r in range(177, 186) if (r, "CA") in AT]
CORE = [r for r in range(30, 280) if (r, "CA") in AT and not 176 <= r <= 190]

def dist(P, a, b): return float(np.linalg.norm(P[AT[a]] - P[AT[b]]))

def contacts(P, cut=4.5):
    n = 0
    for i in A7:
        for j in GRV:
            if abs(i - j) > 1 and np.min(np.linalg.norm(P[HV[i]][:, None] - P[HV[j]][None], axis=-1)) < cut:
                n += 1
    return n

def wpd_rmsd(P, ref):
    f = [AT[(r, "CA")] for r in CORE]
    p, q = P[f], ref[f]
    pc, qc = p.mean(0), q.mean(0)
    U, _, W = np.linalg.svd((p - pc).T @ (q - qc))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ W))]) @ W
    m = [AT[(r, "CA")] for r in WPD]
    return float(np.sqrt((((P[m] - pc) @ R - (ref[m] - qc)) ** 2).sum() / len(m)))

CRIT = [
    ("alpha7 unpacked",        lambda P: contacts(P),                          "<", 6,   "contacts"),
    ("WPD loop displaced",     lambda P: wpd_rmsd(P, X1),                      ">", 1.5, "A"),
    ("D181 away from C215",    lambda P: dist(P, (181,"CG"), (215,"SG")),      ">", 10,  "A"),
    ("D181 held in the core",  lambda P: dist(P, (181,"CA"), (221,"CZ")),      "<", 8,   "A"),
]
IMPOSED = {"v1": [], "v2": ["alpha7 unpacked"],
           "v3": ["alpha7 unpacked", "D181 away from C215"],
           "v4": ["alpha7 unpacked", "D181 away from C215"]}
# v4 restrains the pairs that hold the WPD loop shut, NOT its RMSD: that check stays free.

report = {}
print(f"{'':4} " + " ".join(f"{n[:22]:>24}" for n, *_ in CRIT))
for v, P in X.items():
    row, out = [], []
    for name, fn, op, lim, unit in CRIT:
        val = fn(P); ok = val < lim if op == "<" else val > lim
        row.append(f"{val:8.2f} {unit:<9}{'ok ' if ok else 'FAIL'}"[:24].rjust(24))
        out.append({"criterion": name, "value": round(val, 3), "unit": unit,
                    "operator": op, "limit": lim, "satisfied": bool(ok),
                    "imposed_by_restraint": name in IMPOSED[v]})
    report[v] = out
    print(f"{v:4} " + " ".join(row))

# morph: v1 -> v2 -> v3, exact per-atom interpolation, 12 frames per leg
K = 12
frames = []
legs = [(a, b) for a, b in zip(list(X), list(X)[1:])]
for a, b in legs:
    for i in range(K):
        t = i / K
        frames.append((f"{a}->{b}", X[a] * (1 - t) + X[b] * t))
frames.append((list(X)[-1], X[list(X)[-1]]))
with open(OUT/"morph3.pdb", "w") as fh:
    for n, (_, P) in enumerate(frames, 1):
        fh.write(f"MODEL     {n:>4}\n")
        for l, xyz in zip(L1, P):
            fh.write(l[:30] + "".join(f"{c:8.3f}" for c in xyz) + l[54:])
        fh.write("ENDMDL\n")
track = [{"frame": n, "leg": leg,
          "d181_c215": round(dist(P, (181,"CG"), (215,"SG")), 2),
          "d181_r221": round(dist(P, (181,"CA"), (221,"CZ")), 2),
          "wpd_rmsd":  round(wpd_rmsd(P, X1), 2)}
         for n, (leg, P) in enumerate(frames)]
json.dump({"criteria": report, "imposed": IMPOSED, "frames": track},
          open(OUT/"measured.json", "w"), indent=1)
print(f"\nmorph3.pdb: {len(frames)} frames, {len(L1)} atoms each")
