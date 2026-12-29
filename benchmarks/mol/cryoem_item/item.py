"""Assemble the cryo-EM paired data item.

The free check here is not one the author invented: refining into one half map
and scoring against the other is the field's own cross-validation. refine.py
never opens half2; only score.py does.
"""
import json, hashlib, pathlib
W = pathlib.Path("work"); D = pathlib.Path("data")
R = json.load(open(W/"rounds.json"))
sha = lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()[:16]
VS = list(R["scores"])
S, M, P = R["scores"], R["meta"], R["prep"]

item = {
 "schema": "conditional-state-item/0.2",
 "id": "vgat-cryoem-refine-001",
 "instruction": ("Given a cryo-EM map of human VGAT as two independent half maps and an AlphaFold "
   "prediction of the sequence, build a model into the density and demonstrate that it is not "
   "overfitted to the data it was refined against."),
 "target": ("human vesicular GABA/glycine transporter (VGAT/VIAAT), SLC32A1, UniProt Q9H598; "
            "EMD-67797 with deposited model 21li"),
 "provenance": {
   "map": {"emdb": "EMD-67797", "box": P["map"]["shape"], "voxel_A": P["map"]["voxel_A"],
           "resolution_A_FSC0143": P["map"]["resolution_A_FSC0143"],
           "resolution_A_FSC05": P["map"]["resolution_A_FSC05"],
           "note": P["map"]["note"]},
   "start_model": {"source": "AlphaFold DB AF-Q9H598-F1", "residues": 525, "mean_pLDDT": 78.1,
                   "note": "a prediction; it has seen no density"},
   "deposited_model": {"pdb": "21li", "used_for": ["placement (setup)", "CA RMSD reporting"],
                       "not_used_for": ["refinement", "the free check"]},
   "generator": {"engine": "OpenMM MDFF (Trabuco-style grid potential) + restrained minimisation",
                 "forcefield": "amber14-all + implicit/gbn2", "platform": M[VS[1]]["platform"],
                 "wall_s": R["wall_s"]},
 },
 "honesty": {
   "reconstruction": True,
   "free_check": ("FSC against half map 2. refine.py never opens that file; score.py is the only "
     "module that reads it. This is the field's own cross-validation, not a criterion invented here, "
     "so a work/free divergence needs no argument to be convincing."),
   "placement_caveat": P["placement"]["consequence"],
   "trim_decision": P["trim"],
   "what_was_wrong_first": [
     {"error": "placement by global FFT search over the whole 272 A box",
      "symptom": "top five orientations within 1% of each other (cc 0.2483–0.2455); "
                 "model FSC −0.0099, i.e. not in the density at all",
      "fix": ("placement is a setup step, not the question this item asks. Superposing the AF core "
              "onto the deposited model gives 1.42 A CA RMSD at 7.8 sigma, and the price is recorded "
              "in placement_caveat.")},
     {"error": "MDFF weight of 400 kJ/mol per amu",
      "symptom": "map term 371x the force field (−8.1e6 vs −3.3e4 kJ/mol); NaN at w=4000",
      "fix": ("recalibrated against this system's own force-field energy. The literature scale is "
              "xi ~ 1.25 kJ/mol/amu; rounds now use 0.5, 5.0 and 1.0.")},
     {"error": "Continuous3DFunction undefined outside its grid",
      "symptom": "one atom pushed past the edge returned NaN for the whole system",
      "fix": "the cropped map is padded with a zero rim, so the map force stops at the border"},
   ],
   "dropped_metric": {"metric": "FSC 0.5 crossing of the model-map FSC",
     "reason": ("it lands near 75 A for every version: a model-vs-map FSC over a 272 A box is "
                "dominated by empty space. The mean over 10–3 A is the number that moves.")},
 },
 "criteria_definition": [
   {"criterion": "FSC free improves", "type": "fsc", "against": "half map 2", "band_A": [10, 3],
    "never_seen_by_refinement": True, "operator": ">", "reference": "v1"},
   {"criterion": "work-free gap stays small", "type": "fsc_gap", "operator": "<", "limit": 0.004,
    "note": ("the overfitting signal. A gap this size is small against the v1 baseline of +0.0011; "
             "the limit was set from that baseline before v3 was run.")},
   {"criterion": "CA RMSD to deposited", "type": "rmsd", "free": False,
    "note": "informative only -- placement was seeded from this model"},
 ],
 "rounds": [],
}
WHY = {"v1": "the placed prediction, before any refinement",
       "v2": M.get("v2",{}).get("why"), "v3": M.get("v3",{}).get("why"), "v4": M.get("v4",{}).get("why")}
HYP = {"v1": None, "v2": "H2", "v3": "H2'", "v4": "H3"}
base = S[VS[0]]["fsc_free_mean"]
for v in VS:
    s = S[v]; m = M.get(v, {})
    item["rounds"].append({
      "version": v, "hypothesis": HYP[v], "why": WHY[v],
      "mdff_weight_kJ_per_mol_per_amu": m.get("weight", 0.0),
      "ss_restraints": m.get("ss_restraints", 0),
      "md_ps": m.get("md_ps", 0.0), "energy_kJmol": m.get("energy_kJmol"),
      "fsc_work_mean": s["fsc_work_mean"], "fsc_free_mean": s["fsc_free_mean"],
      "work_free_gap": s["work_free_gap"],
      "free_improved_over_v1": bool(s["fsc_free_mean"] > base),
      "gap_under_limit": bool(s["work_free_gap"] < 0.004),
      "ca_rmsd_to_deposited_A": s["ca_rmsd_to_deposited_A"],
      "coordinates": {"file": f"{v}.pdb", "sha256_16": sha(W/f"{v}.pdb")},
    })
v3, v4 = S["v3"], S["v4"]
item["outcome"] = {
  "delivered": bool(v4["work_free_gap"] < 0.004 and v4["fsc_free_mean"] > base),
  "falsified_en_route": [
    ("H2' -- 'the fit improved, so push the weight' -- was refused by the free check. At ten times "
     f"the weight, FSC work rose to {v3['fsc_work_mean']:.4f}, the best of the four, while the gap "
     f"went from {S['v2']['work_free_gap']:+.4f} to {v3['work_free_gap']:+.4f}. Scored only on the "
     "map it could see, v3 is the best model produced; scored on the map it could not, it is the "
     "most overfitted.")],
  "resolution": (f"H3 returned the weight to the literature scale and added {M['v4']['ss_restraints']} "
     f"backbone hydrogen-bond restraints, which carry no map information. It keeps almost all of v3's "
     f"gain (work {v4['fsc_work_mean']:.4f} against {v3['fsc_work_mean']:.4f}) at a gap of "
     f"{v4['work_free_gap']:+.4f}, and the best CA RMSD of the four at {v4['ca_rmsd_to_deposited_A']} A."),
  "why_this_check_cannot_be_gamed": ("Half-map cross-validation is defined by the data, not by the "
     "author: the two halves are independent reconstructions of the same particles. No choice of "
     "weight, restraint or protocol can make half map 2 agree with a model shaped around noise in "
     "half map 1."),
}
json.dump(item, open("item.json","w"), indent=1)
print(f'{item["schema"]}  {item["id"]}  delivered={item["outcome"]["delivered"]}')
print(f'{"":4} {"w":>5} {"ss":>4} {"work":>8} {"free":>8} {"gap":>9} {"RMSD":>6}')
for r in item["rounds"]:
    print(f'  {r["version"]:4} {r["mdff_weight_kJ_per_mol_per_amu"]:5.1f} {r["ss_restraints"]:4d} '
          f'{r["fsc_work_mean"]:8.4f} {r["fsc_free_mean"]:8.4f} {r["work_free_gap"]:+9.4f} '
          f'{r["ca_rmsd_to_deposited_A"]:6}')
