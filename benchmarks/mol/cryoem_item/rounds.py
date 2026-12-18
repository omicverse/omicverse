"""The four rounds, run end to end.

H1  place the prediction rigid-body                  -> baseline
H2  MDFF will fit it better, so push the map weight   -> expect overfitting
H3  back the weight off and restrain the fold         -> expect the gap to close
Scoring is identical in every round and half2 is only ever read by score.py.
"""
import sys, json, time, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fsc, refine, score

D=pathlib.Path("data"); W=pathlib.Path("work"); W.mkdir(exist_ok=True)
PLAT = sys.argv[1] if len(sys.argv)>1 else "CPU"
t0=time.time()

h1, vx, org = fsc.read(D/"half1.map")
h2, _, _    = fsc.read(D/"half2.map")
prep = json.load(open(W/"prep.json"))
X,_,_,_ = score.heavy(W/"v1.pdb")
# the refinement target: HALF MAP 1, cropped to the model. half2 is untouched here.
c1, corg = refine.crop(h1, vx, org, X, pad=12.0)
print(f"refinement target = half map 1, cropped to {c1.shape} at {np.round(corg,1)}", flush=True)

# Weights are in kJ/mol per amu of density, the MDFF convention. The literature
# scale is xi ~ 0.3 kcal/mol/amu = 1.25 kJ/mol/amu; at w=400 the map term was
# 250x the force field and the minimiser returned NaN. Calibrated here against
# this system's own force-field energy (-32657 kJ/mol, 31700 amu of heavy atoms).
ROUNDS = [
 dict(v="v2", hyp="H2", w=0.5, ss=False, steps=1500, md=0.0,
      why="MDFF at half the literature weight: let the density pull the prediction into register "
          "without overpowering the force field."),
 dict(v="v3", hyp="H2'", w=5.0, ss=False, steps=2500, md=2.0,
      why="The fit improved, so push the weight ten-fold -- the move a refinement protocol makes "
          "when it is scored only on the map it can see."),
 dict(v="v4", hyp="H3", w=1.0, ss=True, steps=2500, md=2.0,
      why="Back the weight off to the literature scale and restrain the backbone H-bonds, so the "
          "map cannot melt the fold it is supposed to be improving."),
]
res={}; meta={}
res["v1"]=score.score(W/"v1.pdb", h1, h2, vx, org)
meta["v1"]={"weight":0.0,"ss_restraints":0,"note":"rigid-body placement only, no refinement",
            "placement":prep["placement"]}
print(f'  v1: work {res["v1"]["fsc_work_mean"]:.4f}  free {res["v1"]["fsc_free_mean"]:.4f}  '
      f'gap {res["v1"]["work_free_gap"]:+.4f}', flush=True)
src=W/"v1.pdb"
for r in ROUNDS:
    meta[r["v"]] = refine.run(r["v"], src, c1, vx, corg, r["w"], r["ss"], r["steps"],
                              W/f'{r["v"]}.pdb', r["md"], PLAT)
    meta[r["v"]].update(hypothesis=r["hyp"], why=r["why"])
    res[r["v"]] = score.score(W/f'{r["v"]}.pdb', h1, h2, vx, org)
    print(f'  {r["v"]}: work {res[r["v"]]["fsc_work_mean"]:.4f}  '
          f'free {res[r["v"]]["fsc_free_mean"]:.4f}  '
          f'gap {res[r["v"]]["work_free_gap"]:+.4f}', flush=True)
    src = W/f'{r["v"]}.pdb'     # each round continues from the last

# ---- the second free check: the deposited model, read here and nowhere else ----
dep = W/"deposited.pdb"
if not dep.exists():
    import gzip
    cif=(D/"21li.cif").read_text()
    out=[]
    for l in cif.splitlines():
        if not l.startswith("ATOM"): continue
        f=l.split()
        try:
            nm,resn,ch,ri = f[3],f[5],f[6],int(f[8]); x,y,z=map(float,f[10:13])
        except Exception: continue
        out.append(f"ATOM  {len(out)+1:5d} {nm:<4}{resn:>3} {ch[0]}{ri:4d}    "
                   f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {f[2]:>2}\n")
    dep.write_text("".join(out)+"END\n")
for v in res:
    rm, n = score.rmsd_to(W/f"{v}.pdb", dep)
    res[v]["ca_rmsd_to_deposited_A"] = None if rm is None else round(rm,2)
    res[v]["ca_pairs"] = n

json.dump({"prep":prep,"meta":meta,"scores":res,"wall_s":round(time.time()-t0,1)},
          open(W/"rounds.json","w"), indent=1)
print(f'\n{"":4} {"work":>8} {"free":>8} {"gap":>8} {"work0.5":>8} {"free0.5":>8} {"CA RMSD":>9}')
for v in res:
    s=res[v]
    print(f'{v:4} {s["fsc_work_mean"]:8.4f} {s["fsc_free_mean"]:8.4f} {s["work_free_gap"]:+8.4f} '
          f'{s["fsc_work_0.5_A"]:8.2f} {s["fsc_free_0.5_A"]:8.2f} '
          f'{str(s["ca_rmsd_to_deposited_A"]):>9}')
print(f'\nwall {time.time()-t0:.0f} s')
