# ov.mol state paths, part 2: KRAS, ABL1, beta2AR

Reproduce: `python benchmarks/mol/statepath_systems.py [--system kras|abl1|b2ar] [--json DIR]`
(RCSB downloads go to a temp dir that is deleted). All numbers below are from that script.
`evidence_kind` is `experimental` / `reconstruction=True` for every path: the order of
deposited structures is ours, not a physical pathway.

## How entries and residues were verified (nothing taken from memory)

* Entry identity: RCSB core API (title, method, resolution, entities, mutation counts,
  ligands, primary citation) for every candidate, then the deposited `.pdb` itself.
* Residue numbers: residue names read from the CA records of each file for every residue
  used (KRAS 32/35/60/61, ABL1 271/286/381-383/386, beta2AR 130-132/268/272/326/1008) and the
  DBREF/SEQADV/REMARK 465 records (numbering scheme, mutations, unmodelled stretches).
* Published claims: full text from Europe PMC / PMC (open access) searched for the quantity.
  Read: Levinson 2006 PLoS Biol (ABL1), Rasmussen 2011 Nature (3SN6), Cherezov 2007 Science
  (2RH1, PMC author manuscript), Cruz-Migoni 2019 PNAS (6GOD), Chem Sci 2020 PMC8161693 and
  RSC Chem Biol 2025 PMC11629925 (KRAS state 1/2, Thr35 in the Mg sphere).
  NOT readable (paywalled): Vetter & Wittinghofer 2001 (the T35/G60 gamma-phosphate
  canon), Nagar 2002, Tokarski 2006 (2GQG), Hunter 2014 (4OBE). Claims from those are
  marked "unverified here".
* Entry choices that turned out wrong and were caught by this process: 2G2I carries the
  title "A Src-like inactive conformation..." but so do 2G1T/2G2F/2G2H; the paper's crystal
  parameters (WT, 1.8 A, 4 molecules) identify **2G1T** as the Src-like structure; 2G2I
  (H396P, 3.1 A, CRYST1 88.46 88.46 235.63 = paper's structure 2) measures as aC-in.
  Kept as a negative control. 3SN6's receptor chain is R, 2RH1's is A.

## 1. KRAS switch I/II: 4OBE (GDP) vs 6GOD (GppNHp), 3GFT (Q61H GppNHp)

4OBE: WT 1-169, GDP.Mg, 1.24 A. 6GOD: WT 1-172, GNP.Mg, 1.71 A. 3GFT: Q61H, 2.27 A,
6 chains (switch II 61-64 unmodelled in chains A/B). Numbering is standard (G12, Y32, T35,
G60, Q61 confirmed on coordinates).

| criterion (chain A; ligand atoms via new `ligand_distance`) | 4OBE GDP | 6GOD GNP | 3GFT A | 3GFT B |
|---|---|---|---|---|
| T35 OG1 - Mg (< 2.6 A, coordination) | 8.43 | 2.04 | 2.12 | 2.19 |
| T35 OG1 - gamma-P oxygen (< 3.5 A) | NaN (no gamma-P) | 2.86 | 2.84 | 2.99 |
| G60 N - gamma-P oxygen (< 3.5 A) | NaN | 2.88 | 2.76 | 2.64 |
| Y32 OH - gamma-P oxygen (measure only) | NaN | 4.23 | 2.60 | 3.63 |
| switch I 30-38 RMSD vs 4OBE (C-core fit) | 0 | 2.36 | 2.58 | 2.40 |
| switch II 60-76 RMSD vs 4OBE | 0 | 3.05 | 3.82 | NaN (4 residues unresolved) |
| T35 CA - G60 CA | 8.05 | 7.27 | 7.48 | 7.30 |

Verdict: **reproduces the qualitative published claim** (T35 enters the Mg2+ coordination
sphere and, with G60 NH, binds the gamma-phosphate in the GTP-analogue state; Thr35 in the Mg sphere
verified in PMC8161693; the gamma-phosphate H-bond statement is Vetter & Wittinghofer 2001,
unverified here). Mg-T35 2.04 A is a normal O-Mg bond; H-bonds 2.9 A. Not a numeric
reproduction: no published value exists to compare. Findings:
* The GDP state cannot satisfy or violate a gamma-phosphate criterion; it returns NaN with
  the reason "no GNP/GTP/GSP/GCP atoms ... hetero residues there: GDP, MG". The openness
  of GDP-KRAS is expressible only through the Mg criterion (8.4 A).
* The CA-CA proxy (T35-G60) barely moves (8.05 -> 7.27); protein-only "closing" is weak,
  contact to the ligand is the real signal. Y32 differs across entries of the same state
  (4.2 / 2.6 / 3.6 A): Y32-gamma-P capture (PMC8161693) is not a stable crystal criterion,
  which agrees with PMC11629925 (GppNHp-KRAS is a state-1/state-2 equilibrium).
* 3GFT chain A vs B differ in switch-II completeness: the verdict depends on the chain.

## 2. ABL1 kinase: 2GQG (dasatinib, "activated"), 1IEP (imatinib), 2G1T (Src-like), 2G2I

All four use ABL1 isoform-1a numbering in the files (K271, E286, D381-F382-G383, R386
checked). C-lobe fit 320-380 + 410-480 (A-loop excluded). Chains A / B reported where
they differ.

| criterion | 2GQG | 1IEP | 2G1T | 2G2I | published (Levinson 2006) |
|---|---|---|---|---|---|
| K271 NZ - E286 OE (<4.0) A / B | 3.34 / 2.90 | 3.10 / 4.37 | 14.45 / 14.41 | 3.25 / 2.87 | broken only in Src-like: **reproduced** except 1IEP-B 4.37 |
| K271 NZ - D381 OD (<4.0) A / B | 5.56 / 5.68 | 7.54 / 7.22 | 3.29 / 3.22 | 3.95 / 3.24 | present in Src-like: reproduced; **also present in 2G2I** |
| E286 - R386 (<4.0) A / B | 14.6 / 8.8 | 14.0 / 4.8 | 3.79 / 4.61 | 13.5 / 13.3 | ion pair in Src-like: chain A yes, chain B 4.61 |
| D381 phi, deg A / B | 50.1 / 57.8 | -154.0 / -148.1 | 49.7 / 52.1 | 80.3 / 58.6 | 48.0 active, -152.9 imatinib, 49.6 Src-like |
| D381 psi, deg A / B | 80.2 / 75.2 | 97.6 / 93.7 | 38.8 / 35.1 | 76.2 / 49.5 | 83.2, 98.6, 36.4 |
| F382 CZ - M290 CA (measure only) | 6.6 / 6.7 | 13.6 / 13.5 | 5.5 / 5.6 | 6.6 / 6.6 | no published number |
| aC 280-292 CA RMSD vs 2GQG | 0 | 1.9 / 1.1 | 6.2 / 5.2 | 1.3 / 1.2 | 34 deg rotation + 31 deg pivot (angles) |

Verdict: **phi/psi of Asp381 reproduce the paper to within 1-4 degrees** (imatinib -154/-148
vs -152.9; Src-like 49.7-52.1 vs 49.6; psi 35-39 vs 36.4), so the DFG flip is cleanly
expressible (`phi < 0` is satisfied only by 1IEP, both chains). The Src-like state is identified
by a broken K271-E286 bridge (14.4 A, both chains) and a displaced aC (5.2-6.2 A vs <= 1.9).
Where the data disagrees with, or is coarser than, a reading of the claims:
* 1IEP chain B K271-E286 is 4.37 A (OE1) / 4.79: fails the 4.0 A salt-bridge convention although
  the paper calls all non-Src-like structures aC-Glu In. Cause: a 2.1 A structure and a 4 A
  cutoff; not tuned.
* E286-R386 ion pair is 3.79 A in chain A of 2G1T but 4.61 A in chain B; 1IEP chain B has
  4.77 A with aC-in. The "ion pair" is chain-dependent and not a discriminating criterion.
* K271-D381 is also near-formed in the aC-in 2G2I (3.24 A chain B). So the paper's
  Src-like salt bridge does not exclusively mark that state; only K271-E286 + aC displacement does.
* 1IEP chains A and B differ (E286-R386 14.0 vs 4.8): one entry, two answers.
* 2G2I chain A phi = 80.3 matches no published torsion; 3.1 A data, chain mapping to the
  paper's "molecule C" could not be established (2GQG A gives 50.1/80.2 vs 48.0/83.2).
* "DFG-in/out" of Phe: no published numeric criterion; F382 CZ - M290 CA (5.5-6.7 vs 13.5 A)
  is our own proxy, therefore measure-only.

## 3. beta2AR: 2RH1 (carazolol, T4L in ICL3, chain A) vs 3SN6 (Gs complex, chain R)

2RH1: 2.4 A, receptor 1-230 + T4L 1002-1161 + 263-365 (ICL3 231-262 replaced). 3SN6: 3.2 A,
T4L at the N terminus (1002-1161), receptor 29-365, 240-264 unmodelled. Both use UniProt
receptor numbering; the T4L numbering (1002+) is identical in both entries, which is a trap
for any criterion that names "residue 1008".

| criterion | 2RH1 | 3SN6 | published |
|---|---|---|---|
| E268 CA displacement, fit TM1-4,7 / all 29-230 / TM1-3 / TM1-4,7,H8 | 0 | 15.9 / 14.6 / 16.4 / 16.2 | **14 A** (Rasmussen 2011) |
| R131 CA - E268 CA | 11.15 | 18.97 | frame-independent; none |
| R131 CA - L272 CA | 8.40 | 15.41 | none |
| R131 NH1 - E268 OE1 | 9.94 | 19.96 | **10 A in 2RH1** (Cherezov 2007): reproduced |
| ionic lock formed (min over NH/OE < 4.0) | no (9.94) | no (19.96) | not formed in 2RH1 (Cherezov 2007) |
| T4L R8 (1008) - E268 contact | 3.28 | 61.7 | **3.2 A** salt bridge (Cherezov 2007): reproduced |
| R131 packs on Y326 (NPxxY), contacts < 4.5 A | 0 | 1 | R131 packs on NPxxY Tyr in the Gs complex (Rasmussen 2011): reproduced |
| ICL3 236-265 resolved | 3 (T4L replaces the loop) | 5 (240-264 absent) | "26 residues disordered" |

Verdict:
* **Ionic lock, T4L contact and NPxxY packing reproduce.** The ionic-lock criterion
  ("lock formed" < 4 A, the rhodopsin expectation for an inactive state) is **false in the inactive
  state**, exactly as Cherezov 2007 report. It cannot separate the two states for beta2AR.
  E268 is also salt-bridged to the T4L fusion partner in 2RH1 (3.28 A), so this residue's
  environment in the inactive reference is partly a construct artefact.
* **14 A is not reproduced exactly: 14.6-16.4 A.** Cause: the paper does not state the
  superposition; the value moves 1.8 A with the choice of fit residues, and it is a CA
  displacement of a single residue at the tip of a mobile helix. We report the range; we
  did not pick the fit that gives 14. Only the all-29-230 fit (14.6) is close.
  The frame-independent R131-E268 CA distance grows by 7.8 A and is not comparable.
  The paper's "inactive carazolol structure" is ref 3 (Rosenbaum 2007, companion of the
  2RH1 report); that it is the 2RH1 coordinate set is assumed, not verified in the text.
* ICL3: the deposited 3SN6 lacks 25 residues (240-264); the paper says 26. Off by one
  (counting convention); in 2RH1 the same stretch is absent for an unrelated reason (T4L
  replacement), so `resolved` would read as "disordered" for the wrong cause.

## What the format could not express (and what was done)

1. **Ligand/ion contacts** (T35/G60 to gamma-P, Mg): amino-acid atoms only were loaded.
   Implemented `ligand_distance` (nearest atom of named hetero residue(s); NaN + reason when
   the ligand/atom is absent, e.g. GDP has no gamma-phosphate). It reads HETATM from the
   state's own file, so it is unavailable (NaN + reason) for simulation frames.
2. **Equivalent-atom labels** (Glu OE1/OE2, Arg NH1/NH2, Asp OD1/OD2): a salt bridge
   cannot be written with one atom pair without depending on arbitrary labelling. Atom names
   may now be lists; the distance is the minimum, the chosen atoms are in the provenance.
3. **Different chain ids per entry** (2RH1 A vs 3SN6 R): `chain` may be a dict
   `{state label: chain, '*': default}`; before this a single `chain` measured nothing or the wrong atoms.
4. **Not implemented, not expressible:** helix-axis rotation/pivot angles (the published
   aC 34 deg / 31 deg; needs a helix-axis definition, so only a CA RMSD proxy is given);
   "any chain / majority of chains" over multi-copy entries (criteria are per chain, and the
   verdict flips with the chain for 1IEP, 2G1T, 3GFT, so results are shown per chain);
   a per-criterion validity flag for "unresolved because engineered" (2RH1 ICL3).
5. `pocket_volume` is not exercised (fpocket-rs absent); only its missing-backend NaN path exists.
6. HIV protease (optional 4th system) was not attempted.

## Module changes (`omicverse/mol/_statepath.py`, tests in `tests/mol/test_statepath.py`)

New type `ligand_distance`; atom-name alternatives for `distance` / `ligand_distance`
(other types raise); dict form of `chain`. Tests: 4 synthetic (always run) + KRAS 4OBE vs
6GOD (network-gated, `OMICOS_MD_NETWORK_TESTS=1` or `OV_MOL_TEST_KRAS_DIR`). Suite: 20 passed
with network (incl. PTP1B numbers), 17 passed + 3 skipped without. `fetch_structure` needs
py3Dmol (absent here); the script and the test fixtures fall back to the identical RCSB file.
