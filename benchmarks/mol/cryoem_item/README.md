# VGAT cryo-EM refinement — a paired data item

A map, a prediction, and four rounds of refinement in which the third is
deliberately overfitted and the free check catches it.

    item.json          the item (schema conditional-state-item/0.2)
    v1..v4.pdb         the model after each round
    fsc.py             FSC, map I/O, calculated maps
    mdff.py            the MDFF grid potential as an OpenMM force
    place.py           rigid-body search (kept; see "what was wrong first")
    prep.py            resolution, trimming, placement
    refine.py          MDFF refinement — opens half map 1 only
    score.py           FSC work/free — the only module that opens half map 2
    rounds.py          the four rounds
    item.py            assembles item.json
    mkpage.py bundle.py  the page

Reproduce: `python fetch2.py` then `prep.py`, `rounds.py`, `item.py`.
Inputs are EMD-67797 (two half maps + the deposited map), AlphaFold AF-Q9H598,
and the deposited model 21li. Wall time 2332 s on four CPU cores.

## The free check is not one I invented

Refining into one half map and scoring against the other is the field's own
cross-validation. The two halves are independent reconstructions of the same
particles, so no choice of weight, restraint or protocol can make half map 2
agree with a model shaped around noise in half map 1. `refine.py` never opens
that file; `score.py` is the only module that does.

Resolution is measured here from the two half maps (3.96 Å at FSC 0.143), not
quoted from the entry.

## The rounds

| | MDFF w | restraints | FSC work | FSC free | gap | CA RMSD |
|---|---:|---:|---:|---:|---:|---:|
| v1 placed | — | — | 0.2353 | 0.2342 | +0.0011 | 1.42 |
| v2 H2 | 0.5 | — | 0.2884 | 0.2879 | +0.0005 | 1.06 |
| **v3 H2′** | **5.0** | — | **0.3400** | 0.3347 | **+0.0053** | 0.55 |
| v4 H3 | 1.0 | 285 H-bonds | 0.3322 | 0.3303 | +0.0019 | 0.50 |

FSC values are means over the 10–3 Å band. The 0.5 crossing was dropped: it
lands near 75 Å for every version, because a model-vs-map FSC over a 272 Å box
is dominated by empty space.

**H2′ was refused.** "The fit improved, so push the weight" gives the best FSC
work of the four — scored only on the map it can see, v3 is the best model
produced. Scored on the map it cannot, it is the most overfitted: the gap goes
from +0.0005 to +0.0053, five times the v1 baseline. H3 returns the weight to
the literature scale and adds 285 backbone hydrogen-bond restraints, which
carry no map information. It keeps almost all of v3's gain at a gap of +0.0019.

## What was wrong first

Three errors, all recorded in `item.json` under `honesty.what_was_wrong_first`:

**Placement by global search.** A 1800-orientation FFT search over the whole
272 Å box returned five orientations within 1% of each other and a model FSC of
−0.0099 — not in the density at all. The mistake was treating a setup step as
the question. Real model building places a predicted model into density by hand
or by local fit. Superposing the AF core onto the deposited model gives 1.42 Å
CA RMSD at 7.8 σ. The price is recorded: **CA RMSD to the deposited model is no
longer a free check.** FSC against half map 2 still is.

**MDFF weight off by 371×.** The MDFF weight is kJ/mol per amu and the
literature scale is ξ ≈ 1.25. At 400 the map term was −8.1×10⁶ against a
force-field energy of −3.3×10⁴, and at 4000 the minimiser returned NaN. That is
not fitting a model into density, it is tearing it apart with density. Weights
are now calibrated against this system's own force-field energy.

**Grid edges.** `Continuous3DFunction` is undefined outside its range, so one
atom pushed past the edge returned NaN for the whole system. The cropped map is
padded with a zero rim.

## Caveats

The model is a prediction refined into density, not a deposition. The
N-terminal 113 residues were dropped on pLDDT alone, before the map was
consulted — left in, the map would be asked to explain density that is not
there. The morph between rounds is linear interpolation, not a trajectory.
