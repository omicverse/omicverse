# PTP1B allosteric state — a paired data item

An instruction in text, a sequence of generated structures, and the checks that
decide whether the state was reached. Built with `ov.mol.state_path`'s idea of
criteria, on coordinates generated here rather than deposited.

    item.json       the item itself (schema conditional-state-item/0.2)
    v1..v5.pdb      the generated structures, one per round
    gen.py gen4.py gen5.py      generation (OpenMM restrained minimisation)
    measure.py finish5.py       measurement and the morph
    ligtest.py                  the ligand-fit check
    item5.py                    assembles item.json

Reproduce: `python gen.py 1sug_fixed.pdb .` then `gen4.py`, `gen5.py`,
`finish5.py`, `item5.py`. `1T49.pdb` is fetched from RCSB; `1sug_fixed.pdb` is
1SUG chain A, protein only, through PDBFixer with `missingResidues = {}`.

## What the item is for

Every round states a hypothesis, imposes restraints that follow from it, and
then measures five criteria. A criterion **imposed** by that round's restraint
proves nothing — it was arranged. Only a **free** criterion can falsify.

|    | α7 contacts | WPD RMSD Å | D181–C215 Å | D181 core Å | 892 clashes |
|----|------------:|-----------:|------------:|------------:|------------:|
| v1 | 15 ✗ | 0.00 ✗ | 7.59 ✗ | 3.73 ✓ | 23 ✗ |
| v2 | 5 ✓ *imposed* | 0.19 ✗ | 7.63 ✗ | 3.79 ✓ | 24 ✗ |
| v3 | 5 ✓ *imposed* | 0.71 ✗ | 11.86 ✓ *imposed* | 4.88 ✓ | 22 ✗ |
| v4 | 4 ✓ *imposed* | 1.52 ✓ | 13.18 ✓ *imposed* | 6.16 ✓ | **20 ✗** |
| v5 | 0 ✓ *imposed* | 2.09 ✓ | 12.86 ✓ *imposed* | 6.02 ✓ | **0 ✓** |

Two falsifications drive the trajectory.

**H2 refused twice.** Releasing α7, then pulling D181's carboxylate 11.9 Å off
C215, left the WPD loop backbone at 0.19 and 0.71 Å against a 1.5 Å limit. No
restraint touched that number in any round. A side chain was pulled; a backbone
did not follow. H3 restrains the 21 pairs that hold the loop shut instead — not
the RMSD, which stays free — and the loop moves 1.52 Å.

**v4 passed every criterion the author chose and was still wrong.** The real
allosteric inhibitor 892, placed by superposing 1T49's core, had 20 of its 36
heavy atoms within 2.2 Å of the protein — against α7 residues 287, 288, 291.
1T49 is modelled only to residue 282: α7 is *disordered* in the inhibited
structure, and the inhibitor occupies the space it filled. "Fewer than 6
contacts" measured loosening, not vacancy. H4 evicts α7 outright (108 CA pairs
ramped to 30 Å), stated in protein terms only, so the fit stays free.

## Why the ligand check matters

It is the only criterion whose threshold the author could not choose. A molecule
of fixed geometry either fits or it does not. Positive control: 892 against its
own structure 1T49 gives 0 clashes, min 2.55 Å.

## One metric was retracted

A LIGSITE-style pocket-volume detector was built, reported (7/47/49/42 points
for v1–v4) and then removed. Run on 1T49 itself, where 892 is bound, it found a
cavity 32 Å from the ligand: the allosteric site is a shallow surface groove,
not an enclosed cavity, so an enclosure test cannot find it. It failed its
positive control and was dropped rather than retuned. `item.json` records this
under `honesty.retracted`.

## Caveats

The coordinates are generated models, not observations; `item.json` carries
`reconstruction: true`. The mechanism was published in 2004 (Wiesmann et al.,
*Nat Struct Mol Biol* 11:730) and 1T49 is deposited, so the rounds are a
retelling, not a record of discovery. The morph is linear interpolation between
versions, not a kinetic pathway. v5's core superposes on 1T49 at 1.25 Å against
v4's 0.73 Å — evicting α7 under a 108-pair restraint strains the core, and the
WPD loop opens 2.09 Å where the crystal opens 3.18 Å.
