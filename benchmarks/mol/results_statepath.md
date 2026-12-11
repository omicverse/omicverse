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


# Part 3: state path from MD (PTP1B, 1SUG, implicit solvent, CPU)

Reproduce: `python benchmarks/mol/statepath_md.py run --out DIR --pdb-dir D` then `analyse` /
`control` (env: openmm 8.2 + mdtraj 1.11 + biotite; `/scratch/users/steorra/env/ovmd-min2`,
into which biotite 1.4.0 and pytest were pip-installed, wheels only, existing pip cache, numpy untouched).

## Result in one sentence

**Nothing flipped, and the run is far too short to say anything about whether it could.** 4 ps of
production (not nanoseconds) from 1SUG stayed in the 1SUG basin on every criterion; the verdict of
no criterion differs from the 1SUG start state in any of 40 frames. The WPD-loop / alpha7 transition is
a us-ms activated event; this run is ~6 orders of magnitude short of that and was never expected to
cross. No temperature raise, bias, pull, interpolation or limit change was used; the four part-1 criteria
and limits are unchanged.

## What was actually run (executed, not planned)

| item | value |
|---|---|
| system | 1SUG chain A residues 2-299, ATOM records only (heterogens, waters and SEQRES/REMARK 465 removed so that PDBFixer does not invent 22 unmodelled C-terminal residues and Met1; coordinates of modelled residues untouched). 4830 atoms after hydrogens |
| model | amber14-all + GBn2 implicit solvent (the ov.mol default for `water='implicit'`), pH 7, HMR |
| platform | OpenMM CPU, 4 threads on a node with load average ~200 |
| stages | minimise capped at 200 iterations (E -2517.7 -> -51455.2 kJ/mol; **not converged**), NVT 0.5 ps at 1 fs with heavy-atom restraints k=1000 (released afterwards), production NVT 300 K, 2 fs, Langevin-middle, seed 0 |
| production length | **4.0 ps** (2000 steps), 40 frames at 0.1 ps. Not ns. |
| wall time | 2916 s total = prepare 2 s, minimise 1066 s, equilibrate 372 s, production 1476 s (0.23-0.24 ns/day) |
| earlier attempts | (a) 4 fs + 10 ps plan: the same capped minimisation ended at +4394 kJ/mol (higher than the start of -2512) and the NVT stage returned NaN; nothing from that attempt is used. (b) the run above, identical inputs, minimised to -51455. Same arguments, different outcome; I did not find the cause |

Not run: any nanosecond simulation, any replica, any explicit-solvent run, task 4 (a system with a reachable
transition). The budget went into one run that finished.

## Per-criterion numbers vs the two experimental endpoints (`ov.mol.path_progress`)

Endpoints measured separately with `geometry_checks` against `ref=1SUG` (never added to the path).
`frac` = (value - 1SUG) / (1T49 - 1SUG): 0 = 1SUG, 1 = 1T49.

| criterion (limit) | 1SUG | 1T49 | gap | MD mean +- sd (40 frames) | MD min..max | furthest frac | limit at frac | frames changed vs 1SUG |
|---|---|---|---|---|---|---|---|---|
| WPD loop RMSD vs 1SUG, 177-185 (> 1.5 A) | 0.00 | 3.18 | 3.18 A | 0.85 +- 0.18 | 0.31..1.08 | 0.34 | 0.47 | 0 |
| D181 CG - C215 SG (> 10 A) | 7.73 | 13.54 | 5.81 A | 8.25 +- 0.60 | 7.13..9.21 | 0.26 | 0.39 | 0 |
| D181 CA - R221 CZ (< 8 A) | 3.53 | 6.11 | 2.58 A | 4.08 +- 0.31 | 3.51..4.55 | 0.40 | **1.73** | 0 |
| alpha7 released (resolved 282-298 < 9) | 17 | 1 | - | 17 in all frames | - | not applicable | - | - |
| alpha7 CA RMSD vs 1SUG 287-298 (measure only) | 0 | NaN (unmodelled in 1T49) | none | 0.91 +- 0.22 | 0.30..1.21 | no endpoint | - | - |

How to read it:
* The "criteria satisfied" count in every frame is 1 of 4 - the same 1 of 4 as 1SUG. It is
  `D181 near R221`, which 1SUG *already* satisfies, and which 1T49 also satisfies (limit is at 1.73 of the gap,
  beyond the end state): it does not separate the two states and is not progress. `n_satisfied` alone would
  have been misleading here, hence `start_satisfied` / `n_changed_vs_start` in `path_progress`.
* `alpha7 released` is not measurable on a simulation (every atom has coordinates; alpha7 stayed 17/17 by
  construction). Its MD analogue (alpha7 CA RMSD to 1SUG, 0.9 +- 0.2 A) has no endpoint because 1T49 has
  alpha7 unmodelled, so how far alpha7 got along the path cannot be put in units of the gap. No
  statement about alpha7 release is supported.
* **Amplitude vs the gap.** The WPD loop moved up to 1.08 A = 34 % of the 3.18 A endpoint gap (mean 27 %), 0.4 A short
  of its own 1.5 A limit. D181-C215 reached 9.2 A, 0.8 A short of its 10 A limit (26 % of its gap).
  These are motions of 0.3-1.1 A in a loop; they are **not** partial opening and must not be described
  as such. Two deposited closed-state PTP1B structures differ from 1SUG on the same WPD criterion by 0.52 (1PTY, C215S)
  and 0.34 A (2F70), so crystal-to-crystal spread inside the closed basin is of the same order as the MD amplitude.
* **Not equilibrated.** All four quantities trend upward over the 4 ps (OLS slope per ps: WPD +0.13 A, D181-C215 +0.27 A,
  D181-R221 +0.21 A, alpha7 RMSD +0.11 A; first-half -> second-half means 0.70 -> 1.00, 8.04 -> 8.45, 3.81 -> 4.34).
  This is the expected relaxation away from a crystal geometry after a partial minimisation, but 4 ps cannot
  distinguish relaxation from the start of anything else. The run says nothing about where these would plateau.
* The state: 1 trajectory, 1 seed, a force field and a solvent model. It is a model, not an observation; the JSON
  carries a `model_note` saying so (see below).

## `_md_frames` (previously untested) - what was right and what was wrong

Right (tests `test_md_*`, plus the real-PDBFixer control): crystal residue numbering survives
(`prepare_system` -> `PDBFile.writeFile(keepIds=True)` -> mdtraj `resSeq`: residues 2-299 stay 2-299, 181/215/221
are Asp/Cys/Arg); nm -> A (compared to the source coordinates, atol 2e-3 A, DCD float32); stride keeps frames
0, s, 2s...; evidence/reconstruction flags. `control`: criteria on a PDBFixer-prepared 1SUG read back
through `_md_frames` equal the input PDB to 3e-6 A (WPD 0.0000, D181-C215 7.7282, D181-R221 3.5266, alpha7 RMSD 0.0000).

Wrong or fragile, fixed in `_statepath.py`:
1. `time_ps` was `k*stride*dt`; DCD frame i is written after (i+1) report intervals (production never saves t=0), so every
   time was one interval too early (first frame 0 ps instead of 0.1 ps). Fixed to `(k*stride+1)*dt`.
2. Protonation/disulfide residue names (HID/HIE/HIP/HSD/HSE/HSP, CYX/CYM, ASH, GLH, LYN) were silently dropped by
   `filter_amino_acids`, i.e. those residues vanished and criteria on them returned "unresolved". They are now mapped to
   the parent residue. Dropped atoms (water, ions, ligand) are counted in `meta["dropped_atoms_by_resname"]`.
3. mdtraj keeps no PDB chain letter: chains are reported A, B, ... by order (a source chain `R` becomes `A`). Documented, not fixable
   from the trajectory alone. Insertion codes are not preserved either.
Not a `_md_frames` bug but found on the way: `ov.mol.simulate` / `prepare_system` builds the unmodelled N-/C-terminal residues listed in
SEQRES/REMARK 465 (1SUG: Met1 and 300-321, 22 residues next to alpha7) as invented extended coordinates. The run here avoids it by passing only the
modelled ATOM records. Also: `water='implicit'` on CPU costs ~1 s per force evaluation (CustomGBForce, 4830 atoms); `implicit/obc2.xml` is
the same kind of force and not faster. A converged minimisation (~10^3 iterations) alone would cost an hour here.

## Module changes

* `ov.mol.path_progress(path, start, end)` (new, lazy-exported): per criterion, the trajectory values as a fraction of the start->end gap
  with sign handled (`frac_mean/sd/min/max`), `frac_limit` (where the criterion's own limit sits on that scale), `span_over_gap` (sampled range in units of the gap),
  `start_satisfied`, `end_satisfied`, `n_satisfied`, `n_changed_vs_start` (the number of flips). `resolved` criteria, endpoints that cannot be measured, equal
  endpoints, and missing frames give NaN + reason, never 0. A fraction is a projection on one criterion, not a reaction coordinate; the docstring says so.
* `StatePath.to_json()` carries `model_note` for any path containing simulation frames: frames are model output, `reconstruction=False` refers only to
  the ordering (physical time), an unsatisfied criterion means the run did not reach the state within its length, in-basin amplitude is not progress. `disclaimer` stays `None`
  for a pure simulation (deviation from "extend the disclaimer": existing consumers read `disclaimer is None` as "ordering is physical"; a separate key avoids
  changing that).
* Tests (`tests/mol/test_statepath.py`, 28 passed, 1 skipped (fpocket-rs path) with the PTP1B dir): 3 `_md_frames` tests (need mdtraj only, skip loudly), 6 `path_progress` tests
  incl. start-already-satisfied-is-not-a-flip, in-basin fluctuation not flagged as transition, PTP1B endpoints 0/1.

## Could not verify

Whether the criteria would flip at any reachable length (unknown; 4 ps is no evidence either way); convergence/equilibration; the minimisation nondeterminism
noted above; chain letters and insertion codes for MD frames; GPU/explicit-solvent behaviour; anything for alpha7 (no end-state value exists).
