"""Assemble the paired data item, v1..v5, with the ligand-fit check.

Differs from item.py in the one way that matters: a fifth criterion asks whether
the molecule the state exists for can physically be there. v4 satisfied all four
criteria the author chose and still failed it, which is the point of the item.
"""
import json, hashlib, pathlib

L = pathlib.Path("."); OUT = L/"item.json"
m   = json.load(open("measured5.json"))
gen = json.load(open("gen_log.json")) if (L/"gen_log.json").exists() else {}
fit = json.load(open("ligfit.json"))
sha = lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()[:16]
ENERGY = {"v1":-52049.0,"v2":-51864.0,"v3":-51857.0,"v4":-51871.0,"v5":-48843.3}

item = {
 "schema": "conditional-state-item/0.2",
 "id": "ptp1b-alpha7-wpd-002",
 "instruction": ("Starting from the apo conformation of PTP1B, produce the state that the "
                 "allosteric inhibitor stabilises: the alpha7 helix (282-298) off the "
                 "alpha3/alpha6 groove, the WPD loop (177-185) open, D181's carboxylate out of "
                 "catalytic reach of C215 while D181 stays packed against the catalytic core, "
                 "and the site free enough that the inhibitor itself can occupy it."),
 "target": ("PTP1B (PTPN1) catalytic domain, UniProt P18031 residues 1-299; coordinates from "
            "RCSB 1SUG chain A (residues 2-298 modelled)"),
 "provenance": {
   "start_structure": {"pdb":"1SUG","chain":"A","method":"X-RAY DIFFRACTION","resolution_A":1.95},
   "reference_end_state": {"pdb":"1T49","note":("allosteric inhibitor 892 bound; used to set the "
       "criteria limits and to supply the ligand for the fit check, never as a generation "
       "target. Chain A is modelled only to residue 282: alpha7 is disordered in this structure.")},
   "mechanism": "Wiesmann et al., Nat Struct Mol Biol 11:730 (2004), doi:10.1038/nsmb803",
   "generator": {"engine":"OpenMM restrained energy minimisation",
                 "forcefield":"amber14-all + implicit/gbn2","platform":"CPU",
                 "note":"models, not observations; coordinates are generated"},
 },
 "honesty": {
   "reconstruction": True,
   "why": ("The mechanism was published in 2004 and the end state is deposited, so the rounds "
           "are a retelling, not a record of discovery. Each round's restraints were chosen by "
           "the author; the measurements were not."),
   "imposed_vs_free": ("A criterion marked imposed was driven by a restraint in that round and "
           "says nothing on its own. A criterion marked free was measured without being "
           "restrained and is the only kind that can falsify a hypothesis."),
   "limits_of_free_checks": ("Being free is necessary but not sufficient. The four geometric "
           "criteria are all free of restraint in at least one round, yet v4 satisfied every "
           "one of them while the real inhibitor still had 20 of its 36 heavy atoms inside "
           "2.2 A of the protein. A threshold the author picked can be met by a state that is "
           "physically wrong; a real molecule either fits or it does not."),
   "retracted": [{"metric": "allosteric pocket volume (LIGSITE-style grid)",
      "reason": ("Failed its positive control: run on 1T49 itself, where 892 is bound, the "
                 "detector reported a cavity 32 A from the ligand. The allosteric site is a "
                 "shallow surface groove, not an enclosed cavity, so an enclosure test cannot "
                 "find it. Removed rather than retuned."),
      "wrong_values_withdrawn": {"v1":7,"v2":47,"v3":49,"v4":42}}],
 },
 "criteria_definition": [
   {"criterion":"alpha7 unpacked","type":"contact_count","a":"287-298","b":"186-200,264-277",
    "cutoff_A":4.5,"operator":"<","limit":6,
    "note":("residue pairs within 4.5 A. KNOWN TO BE WEAK: it fell from 15 to 4 in v4 while "
            "alpha7 still occupied the inhibitor's site. It measures loosening, not vacancy.")},
   {"criterion":"WPD loop displaced","type":"rmsd","measure_on":"177-185","never_restrained":True,
    "fit_on":"30-279 excluding 176-190","atom":"CA","reference":"v1","operator":">","limit":1.5,
    "note":"no round restrains this quantity in any script"},
   {"criterion":"D181 away from C215","type":"distance","a":"181:CG","b":"215:SG","operator":">","limit":10},
   {"criterion":"D181 held in the core","type":"distance","a":"181:CA","b":"221:CZ","operator":"<","limit":8},
   {"criterion":"inhibitor 892 fits","type":"ligand_clash","never_restrained":True,
    "ligand":{"code":"892","from":"1T49","heavy_atoms":m["ligand"]["atoms"],
              "formula":"C23H18Br2N2O7S2"},
    "placement":("superposition of 1T49's core (%d CA, %.2f A) onto the generated structure; "
                 "no generation script ever reads the ligand coordinates"
                 % (m["ligand"]["fit_on"], m["ligand"]["fit_rmsd"])),
    "operator":"<","limit":1,"unit":"heavy atoms within 2.2 A of protein",
    "positive_control":{"test":"892 against its own structure 1T49","clashes":0,
                        "min_dist_A":2.55,"median_dist_A":3.71,
                        "note":"the metric reads zero on the true complex, as it must"}},
 ],
 "rounds": [],
}
HYP = {"v1":[], "v2":["H1"], "v3":["H1","H2"], "v4":["H1","H2","H3"], "v5":["H2","H3","H4"]}
TEXT = {
 "H1":"alpha7 must leave the groove for the pocket to exist",
 "H2":"the WPD loop opens once the alpha7 brace is gone",
 "H3":("the loop is held shut by its own packing, as alpha7 was, so its contacts must be broken "
       "directly -- a side-chain pull does not move the backbone (refined after the free check "
       "failed in v3)"),
 "H4":("alpha7 must VACATE the groove, not merely loosen against it: in the inhibited structure "
       "alpha7 is disordered and the inhibitor occupies the space it filled (refined after the "
       "ligand check failed in v1-v4)"),
}
NC = len(m["criteria"]["v1"])
for v in ["v1","v2","v3","v4","v5"]:
    ch = m["criteria"][v]
    nfree = sum(1 for c in ch if not c["imposed_by_restraint"])
    item["rounds"].append({
      "version": v,
      "hypotheses": [{"id":h,"claim":TEXT[h],"restrained":True} for h in HYP[v]],
      "restraints_imposed": m["imposed"][v],
      "energy_kJmol": ENERGY[v],
      "checks": ch,
      "satisfied": sum(c["satisfied"] for c in ch),
      "free_checks": f'{sum(c["satisfied"] for c in ch if not c["imposed_by_restraint"])}/{nfree}',
      "ligand_fit": fit.get(f"{v}.pdb"),
      "coordinates": {"file": f"{v}.pdb", "sha256_16": sha(L/f"{v}.pdb")},
    })
f = item["rounds"][-1]
v4 = item["rounds"][3]
item["outcome"] = {
  "delivered": f["satisfied"] == NC,
  "criteria_met": f'{f["satisfied"]}/{NC}',
  "free_criteria_met": f["free_checks"],
  "falsified_en_route": [
    ("H2 as stated in v2-v3: releasing alpha7, and pulling D181's carboxylate off C215, left the "
     "WPD loop backbone at 0.19 and 0.71 A against a 1.5 A limit. The free check refused twice, "
     "which forced H3."),
    ("The author's own criteria set, at v4: all four geometric criteria were satisfied and the "
     "state was still wrong. The inhibitor had 20 of 36 heavy atoms clashing, against alpha7 "
     "residues 287, 288 and 291. This forced H4 and the fifth criterion."),
  ],
  "what_the_ligand_check_added": (
     "It is the only criterion whose threshold the author could not choose: a molecule of fixed "
     "geometry either fits or it does not. It is also the only one that failed at v4, where every "
     "author-chosen criterion passed."),
  "vs_experiment": {
    "reference": "1T49",
    "WPD_rmsd_A": {"generated": m["criteria"]["v5"][1]["value"], "experimental": 3.18,
                   "note": "the generated loop opens about two thirds as far as the crystal does"},
    "D181_C215_A": {"generated": m["criteria"]["v5"][2]["value"], "experimental": 13.54},
    "inhibitor_fit": {"generated_clashes": m["criteria"]["v5"][4]["value"],
                      "experimental_clashes": 0},
    "caveat": ("the v5 core superposes on 1T49 at 1.25 A, up from 0.73 A for v4: evicting alpha7 "
               "under a 108-pair restraint distorts the core somewhat. The state is right in the "
               "ways measured and strained in a way that is reported here.")},
}
item["trajectory"] = {"file":"morph5.pdb","frames":len(m["frames"]),
  "kind":"linear per-atom interpolation between the generated versions (shared topology)",
  "not":"a kinetic pathway; the real transition is an activated us-ms event",
  "ligand":"892 held at its crystallographic placement in every frame; the protein moves around it",
  "per_frame": m["frames"]}

json.dump(item, open(OUT,"w"), indent=1)
print(f'{item["schema"]}  {item["id"]}')
for r in item["rounds"]:
    imp = ", ".join(r["restraints_imposed"]) or "-"
    print(f'  {r["version"]}  {imp:<46} {r["satisfied"]}/{NC}  '
          f'free {r["free_checks"]}  ligand clashes {r["checks"][4]["value"]:.0f}')
print(f'\noutcome: {item["outcome"]["criteria_met"]}, free {item["outcome"]["free_criteria_met"]}')
print(f'retracted: {item["honesty"]["retracted"][0]["metric"]}')
