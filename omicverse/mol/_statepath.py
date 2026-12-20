r"""State paths for :mod:`omicverse.mol` — geometric criteria across states.

A *state path* is a set of conformational states of one protein (deposited
structures, or frames of one MD trajectory) together with a list of
**geometric criteria** evaluated on every state. Each criterion is a
measurement recomputed from coordinates; each emitted number carries the atoms
/ residues, reference state, fit selection and method it came from, so a
consumer can recompute it without trusting this module.

Honesty contract
----------------
* ``StatePath.evidence_kind`` and ``.reconstruction`` are **derived** from how
  the states were obtained; there is no setter and no constructor argument.
  Deposited structures are ordered by the *caller*, so the path is a
  post-hoc reconstruction (``reconstruction=True`` and the JSON carries a
  ``disclaimer``). Frames of one MD trajectory are ordered by physical time
  (``reconstruction=False``). Mixed sources raise unless ``allow_mixed=True``.
* A criterion that cannot be measured on a state (missing atom, unresolved
  residue, residue substitution, missing optional backend) yields ``NaN`` and
  a human-readable ``reason`` — never a 0, a guess, or a dropped row.
  ``satisfied`` is then ``<NA>``, not ``False``.
* Nothing here invents a measurement, an intermediate state or a hypothesis.
  Hypotheses are caller-supplied free text, stored as unvalidated claims.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._registry import register_function
from ._check import _need

SCHEMA = "ov.mol.statepath/0.1"

_BACKBONE = frozenset({"N", "CA", "C", "O"})
_OPS = {
    ">": lambda v, l: v > l, "<": lambda v, l: v < l,
    ">=": lambda v, l: v >= l, "<=": lambda v, l: v <= l,
}
_UNITS = {"distance": "A", "rmsd": "A", "resolved": "residues",
          "angle": "deg", "dihedral": "deg", "contact_count": "residue pairs",
          "sasa": "A^2", "pocket_volume": "A^3", "ligand_distance": "A"}
_REQUIRED = {
    "distance": ("a", "b"),
    "rmsd": ("measure_on", "fit_on"),
    "resolved": ("residues",),
    "angle": ("a", "b", "c"),
    "dihedral": ("a", "b", "c", "d"),
    "contact_count": ("a", "b"),
    "sasa": ("residues",),
    "pocket_volume": ("near",),
    "ligand_distance": ("a", "ligand"),
}
_COLUMNS = ["state", "name", "type", "value", "unit", "op", "limit",
            "satisfied", "reason", "note", "provenance"]
_PDB_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")

_MODEL_NOTE = (
    "Simulation frames are MODEL output (a force field, a solvent model and a "
    "finite run), not observations. reconstruction=False says only that the "
    "ordering is physical simulation time rather than caller-imposed; it does "
    "not make a frame an experimental structure. A criterion that stays "
    "unsatisfied for the whole run means the run did not reach that state "
    "within its length; a criterion that is satisfied is a property of the "
    "model, to be compared with experiment before it is believed. Amplitude "
    "of motion inside the starting basin is not progress towards another state.")

_DISCLAIMER = (
    "Reconstruction. The states are {what}; their ORDER and any narrative or "
    "hypotheses attached to them were imposed by the caller after the fact and "
    "are not a record of a discovery process or of a physical pathway. Only "
    "the numeric checks are computed (from the coordinates, with provenance); "
    "hypotheses are unvalidated free text.")


# ------------------------------------------------------------------ #
# criteria validation / selector normalisation                        #
# ------------------------------------------------------------------ #


def _validate(criteria: Sequence[dict]) -> List[dict]:
    if isinstance(criteria, dict):
        criteria = [criteria]
    out = []
    for i, c in enumerate(criteria):
        if not isinstance(c, dict):
            raise TypeError(f"criterion {i} must be a dict, got {type(c).__name__}")
        t = c.get("type")
        if t not in _REQUIRED:
            raise ValueError(f"criterion {i} ({c.get('name')!r}): unknown type "
                             f"{t!r}; expected one of {sorted(_REQUIRED)}")
        if not c.get("name"):
            raise ValueError(f"criterion {i} (type {t!r}) needs a 'name'")
        missing = [k for k in _REQUIRED[t] if k not in c]
        if missing:
            raise ValueError(f"criterion {c['name']!r} ({t}) is missing {missing}")
        if c.get("op") is not None and c["op"] not in _OPS:
            raise ValueError(f"criterion {c['name']!r}: op must be one of "
                             f"{sorted(_OPS)}, got {c['op']!r}")
        if (c.get("op") is None) != (c.get("limit") is None):
            raise ValueError(f"criterion {c['name']!r}: give both 'op' and "
                             "'limit', or neither (measure only)")
        out.append(dict(c))
    return out


def _res(x) -> Tuple[int, str]:
    """``181`` -> (181, ''); ``'181A'`` -> (181, 'A')."""
    if isinstance(x, (int, np.integer)):
        return int(x), ""
    m = re.fullmatch(r"(-?\d+)([A-Za-z]?)", str(x).strip())
    if not m:
        raise ValueError(f"cannot parse residue {x!r}; use 181 or '181A'")
    return int(m.group(1)), m.group(2)


def _atom_spec(spec, default_chain: Optional[str]) -> dict:
    """(res, name[, expected_resname]) or dict -> normalised dict."""
    if isinstance(spec, dict):
        rid, ins = _res(spec["res"])
        return {"res_id": rid, "ins": ins, "name": spec["atom"],
                "resname": spec.get("resname"), "chain": spec.get("chain")}
    if not isinstance(spec, (tuple, list)) or len(spec) not in (2, 3):
        raise ValueError(f"atom spec {spec!r} must be (residue, 'ATOM'[, 'RES'])")
    rid, ins = _res(spec[0])
    nm = [str(x) for x in spec[1]] if isinstance(spec[1], (list, tuple)) \
        else str(spec[1])
    return {"res_id": rid, "ins": ins, "name": nm,
            "resname": spec[2] if len(spec) == 3 else None, "chain": None}


def _expand(spec: dict) -> List[dict]:
    """An atom spec whose name is a list of alternatives -> one spec each.

    Used for chemically equivalent atoms whose PDB labels are arbitrary
    (Glu OE1/OE2, Asp OD1/OD2, Arg NH1/NH2): the measurement is then the
    minimum over the alternatives, and the provenance records the one used.
    """
    if isinstance(spec["name"], list):
        return [{**spec, "name": n} for n in spec["name"]]
    return [spec]


def _single(specs: List[dict], what: str) -> List[dict]:
    for sp in specs:
        if isinstance(sp["name"], list):
            raise ValueError(f"{what}: a list of alternative atom names is "
                             "only supported by 'distance' and "
                             "'ligand_distance'")
    return specs


def _pick_chain(ch, label: Optional[str]):
    """``chain`` may be one id, or ``{state label: id, '*': default}``."""
    if isinstance(ch, dict):
        return ch.get(label, ch.get("*"))
    return ch


def _ranges(spec) -> List[Tuple[int, int]]:
    """int | (lo, hi) | [int, ...] | [(lo, hi), ...] -> [(lo, hi), ...]."""
    if isinstance(spec, (int, np.integer)):
        return [(int(spec), int(spec))]
    if isinstance(spec, tuple) and len(spec) == 2 and all(
            isinstance(v, (int, np.integer)) for v in spec):
        return [(int(spec[0]), int(spec[1]))]
    out = []
    for s in spec:
        out.extend(_ranges(s))
    return out


def _ins_ord(ins: np.ndarray) -> np.ndarray:
    return np.array([ord(s) if s else 0 for s in ins], dtype=np.int64) \
        if len(ins) else np.zeros(0, dtype=np.int64)


# ------------------------------------------------------------------ #
# per-state context                                                   #
# ------------------------------------------------------------------ #


class _Ctx:
    """One state prepared for measuring (arrays, hash, labels)."""

    def __init__(self, s, label: str):
        self.s, self.label = s, label
        a = s.atoms
        self.atoms = a
        self.chain = np.asarray(a.chain_id)
        self.res_id = np.asarray(a.res_id)
        self.ins = np.asarray(a.ins_code)
        self.resname = np.asarray(a.res_name)
        self.name = np.asarray(a.atom_name)
        self.coord = np.asarray(a.coord, dtype=float)
        self.key = self.res_id.astype(np.int64) * 256 + _ins_ord(self.ins)
        self.kind = s.meta.get("_evidence")
        self._sha = None
        self._sasa = {}
        self._het = False

    def het(self):
        """Hetero-atom array (ligands, ions, waters; no H) read lazily from
        the structure's own file, or None when there is no such file.
        Protein atoms are all that is loaded into ``self.atoms``."""
        if self._het is False:
            self._het = None
            p = self.s.path
            if p and os.path.isfile(p) and self.kind != "simulation":
                bpdb = _need("biotite.structure.io.pdb", "mol", "ov.mol ligand_distance")
                a = bpdb.PDBFile.read(p).get_structure(model=1)
                self._het = a[np.asarray(a.hetero) & (np.asarray(a.element) != "H")]
        return self._het

    def default_chain(self) -> Optional[str]:
        ch = np.unique(self.chain)
        if not len(ch):
            return None
        return "A" if "A" in ch else str(ch[0])

    def sha(self) -> Optional[str]:
        if self._sha is None:
            p = self.s.path
            if p and os.path.isfile(p):
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for blk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(blk)
                self._sha = h.hexdigest()
            else:
                self._sha = ""
        return self._sha or None

    def structure_info(self) -> dict:
        m = self.s.meta
        info = {"label": self.label, "source": self.s.source,
                "path": self.s.path or None, "sha256": self.sha(),
                "pdb_id": m.get("pdb_id"), "model": 1,
                "altloc": "first (biotite default)",
                "loaded": "amino-acid atoms only (ligands/waters/ions not loaded)",
                "coordinate_unit": "A"}
        for k in ("trajectory", "frame", "time_ps", "numbering"):
            if k in m:
                info[k] = m[k]
        return info


def _label_of(s, fallback: str) -> str:
    m = s.meta
    if m.get("_label"):
        return str(m["_label"])
    if m.get("pdb_id"):
        return str(m["pdb_id"])
    if s.path:
        return os.path.splitext(os.path.basename(s.path))[0]
    return fallback


def _rows_in(ctx: _Ctx, chain: str, ranges) -> np.ndarray:
    m = ctx.chain == chain
    sel = np.zeros_like(m)
    for lo, hi in ranges:
        sel |= (ctx.res_id >= lo) & (ctx.res_id <= hi)
    return m & sel


def _find_atom(ctx: _Ctx, ref: Optional[_Ctx], spec: dict, chain: str,
               ref_chain: str):
    """Locate one atom -> (xyz | None, reason | None, info dict)."""
    ch = spec["chain"] or chain
    info = {"chain": ch, "res_id": spec["res_id"], "ins_code": spec["ins"],
            "atom": spec["name"]}
    if ch not in set(ctx.chain):
        return None, f"chain {ch!r} not present in this state", info
    rmask = ((ctx.chain == ch) & (ctx.res_id == spec["res_id"])
             & (ctx.ins == spec["ins"]))
    if not rmask.any():
        return None, (f"residue {spec['res_id']}{spec['ins']} is unresolved in "
                      "this state (no atoms with coordinates)"), info
    resname = str(ctx.resname[rmask][0])
    info["res_name"] = resname
    expected, exp_src = spec["resname"], "the criterion"
    if expected is None and ref is not None and ref is not ctx:
        rm = ((ref.chain == (spec["chain"] or ref_chain))
              & (ref.res_id == spec["res_id"]) & (ref.ins == spec["ins"]))
        if rm.any():
            expected, exp_src = str(ref.resname[rm][0]), f"reference state {ref.label}"
    subst = expected is not None and resname != expected
    amask = rmask & (ctx.name == spec["name"])
    if subst:
        info["expected_res_name"] = expected
    if not amask.any():
        if subst:
            return None, (f"residue substitution: position {spec['res_id']}"
                          f"{spec['ins']} is {resname} here but {expected} in "
                          f"{exp_src}; atom {spec['name']} does not exist in "
                          f"{resname} (not measured to a different atom)"), info
        return None, (f"atom {spec['name']} missing from {resname}"
                      f"{spec['res_id']}{spec['ins']} (residue resolved, atom "
                      "has no coordinates)"), info
    if subst and spec["name"] not in _BACKBONE:
        return None, (f"residue substitution: position {spec['res_id']}"
                      f"{spec['ins']} is {resname} here but {expected} in "
                      f"{exp_src}; side-chain atom {spec['name']} is not "
                      "comparable across the substitution"), info
    if subst:
        info["note"] = (f"backbone atom measured across substitution "
                        f"{expected}->{resname}")
    xyz = ctx.coord[np.nonzero(amask)[0][0]]
    info["coord"] = [round(float(v), 3) for v in xyz]
    return xyz, None, info


def _find_atoms(ctx, ref, specs, chain, ref_chain):
    xyz, infos = [], []
    for sp in specs:
        x, why, info = _find_atom(ctx, ref, sp, chain, ref_chain)
        infos.append(info)
        if why:
            return None, why, infos
        xyz.append(x)
    return np.asarray(xyz), None, infos


# ------------------------------------------------------------------ #
# measurements — each returns (value, reason, provenance-extras, note) #
# ------------------------------------------------------------------ #

_NAN = float("nan")


def _m_distance(ctx, ref, c, chain, ref_chain):
    sp = [_atom_spec(c["a"], chain), _atom_spec(c["b"], chain)]
    alts = [_expand(x) for x in sp]
    prov = {"method": "euclidean distance between two atoms (minimum over "
                      "alternative atom names, if a list was given)"}
    best, why0, last = None, None, None
    for sa in alts[0]:
        for sb in alts[1]:
            xyz, why, infos = _find_atoms(ctx, ref, [sa, sb], chain, ref_chain)
            last = infos
            if why:
                why0 = why0 or why
                continue
            d = float(np.linalg.norm(xyz[0] - xyz[1]))
            if best is None or d < best[0]:
                best = (d, infos)
    n_alt = len(alts[0]) * len(alts[1])
    if n_alt > 1:
        prov["alternatives_considered"] = n_alt
    if best is None:
        prov["atoms"] = last
        return _NAN, why0, prov
    prov["atoms"] = best[1]
    return best[0], None, prov


def _m_ligand_distance(ctx, ref, c, chain, ref_chain):
    sp = _atom_spec(c["a"], chain)
    ligs = [c["ligand"]] if isinstance(c["ligand"], str) else list(c["ligand"])
    lig = "/".join(str(x) for x in ligs)
    names = c.get("atoms")
    names = None if names is None else ([names] if isinstance(names, str)
                                        else [str(n) for n in names])
    lch = c.get("ligand_chain") or chain
    prov = {"method": "minimum distance from the protein atom to any atom of "
                      f"the hetero residue(s) named {lig!r} (atoms "
                      f"{names or 'any'}) in chain {lch!r}; the nearest "
                      "ligand residue/atom is recorded",
            "ligand": lig, "ligand_atoms": names, "ligand_chain": lch}
    het = ctx.het()
    if het is None:
        return _NAN, ("ligand coordinates unavailable: this state has no "
                      "source file with HETATM records (e.g. a simulation "
                      "frame)"), prov
    m = np.isin(het.res_name, ligs) & (het.chain_id == lch)
    if names is not None:
        m &= np.isin(het.atom_name, names)
    if not m.any():
        present = sorted({str(r) for r in het.res_name[het.chain_id == lch]}
                         - {"HOH"})
        return _NAN, (f"no {lig} atoms {names or ''} in chain {lch!r} of this "
                      f"state (hetero residues there: {present or 'none'}); "
                      "the contact cannot exist or cannot be measured"), prov
    best, why0, last = None, None, None
    cand = np.nonzero(m)[0]
    for sa in _expand(sp):
        xyz, why, infos = _find_atoms(ctx, ref, [sa], chain, ref_chain)
        last = infos
        if why:
            why0 = why0 or why
            continue
        dd = np.linalg.norm(het.coord[cand] - xyz[0], axis=1)
        k = int(np.argmin(dd))
        if best is None or dd[k] < best[0]:
            best = (float(dd[k]), infos, int(cand[k]))
    if best is None:
        prov["atoms"] = last
        return _NAN, why0, prov
    h = best[2]
    prov["atoms"] = best[1]
    prov["nearest_ligand_atom"] = {
        "chain": str(het.chain_id[h]), "res_name": str(het.res_name[h]),
        "res_id": int(het.res_id[h]), "atom": str(het.atom_name[h]),
        "coord": [round(float(v), 3) for v in het.coord[h]]}
    prov["n_candidate_ligand_atoms"] = int(len(cand))
    return best[0], None, prov


def _m_angle(ctx, ref, c, chain, ref_chain):
    sp = _single([_atom_spec(c[k], chain) for k in ("a", "b", "c")], "angle")
    xyz, why, infos = _find_atoms(ctx, ref, sp, chain, ref_chain)
    prov = {"method": "angle a-b-c at b (biotite.structure.angle)",
            "atoms": infos}
    if why:
        return _NAN, why, prov
    bs = _need("biotite.structure", "mol", "ov.mol angle")
    return float(np.degrees(bs.angle(*xyz))), None, prov


def _m_dihedral(ctx, ref, c, chain, ref_chain):
    sp = _single([_atom_spec(c[k], chain) for k in ("a", "b", "c", "d")], "dihedral")
    xyz, why, infos = _find_atoms(ctx, ref, sp, chain, ref_chain)
    prov = {"method": "dihedral a-b-c-d, IUPAC sign, range (-180,180] "
                      "(biotite.structure.dihedral)", "atoms": infos}
    if why:
        return _NAN, why, prov
    bs = _need("biotite.structure", "mol", "ov.mol dihedral")
    return float(np.degrees(bs.dihedral(*xyz))), None, prov


def _ca_table(ctx: _Ctx, chain: str, atom: str):
    m = (ctx.chain == chain) & (ctx.name == atom)
    idx = np.nonzero(m)[0]
    keys, first = np.unique(ctx.key[idx], return_index=True)
    return keys, idx[first]


def _kabsch(P, Q):
    """Rotation/translation superposing P onto Q (both centred inside)."""
    Pm, Qm = P.mean(0), Q.mean(0)
    V, _, W = np.linalg.svd((P - Pm).T @ (Q - Qm))
    R = V @ np.diag([1.0, 1.0, np.sign(np.linalg.det(V @ W))]) @ W
    return Pm, Qm, R


def _m_rmsd(ctx, ref, c, chain, ref_chain):
    if ref is None:
        raise ValueError(f"criterion {c['name']!r}: rmsd needs a reference "
                         "state (pass ref=, or use state_path whose ref "
                         "defaults to the first state)")
    atom = c.get("atom", "CA")
    rch = c.get("ref_chain", ref_chain)
    fit_r, meas_r = _ranges(c["fit_on"]), _ranges(c["measure_on"])
    prov = {"method": f"Kabsch superposition on {atom} atoms of the fit "
                      "selection; RMSD over the measured selection (no "
                      "refit, no residue renumbering)",
            "reference": ref.label, "reference_chain": rch, "atom": atom,
            "fit_on": [list(r) for r in fit_r],
            "measure_on": [list(r) for r in meas_r]}
    if chain not in set(ctx.chain) or rch not in set(ref.chain):
        return _NAN, f"chain {chain!r} (state) / {rch!r} (reference) not present", prov
    mk, mi = _ca_table(ctx, chain, atom)
    rk, ri = _ca_table(ref, rch, atom)

    def in_ranges(keys, ranges):
        rid = keys // 256
        m = np.zeros(len(keys), bool)
        for lo, hi in ranges:
            m |= (rid >= lo) & (rid <= hi)
        return m

    # what the measured selection *should* contain = what the reference has
    want = rk[in_ranges(rk, meas_r)]
    if not len(want):
        return _NAN, (f"measured selection {meas_r} has no {atom} atoms in the "
                      f"reference {ref.label}"), prov
    absent = np.setdiff1d(want, mk)
    prov["measured_requested"] = int(len(want))
    if len(absent) and not c.get("allow_partial", False):
        prov["measured_missing_residues"] = [int(k // 256) for k in absent]
        return _NAN, (f"{len(absent)} of {len(want)} measured residues have no "
                      f"{atom} in this state (unresolved): "
                      f"{[int(k // 256) for k in absent][:12]}; set "
                      "allow_partial=True to measure the rest"), prov
    meas, im, ir = np.intersect1d(mk, rk, return_indices=True)
    keep = in_ranges(meas, meas_r)
    meas, im, ir = meas[keep], im[keep], ir[keep]
    fk = np.intersect1d(mk[in_ranges(mk, fit_r)], rk[in_ranges(rk, fit_r)])
    prov["fit_residues_used"] = int(len(fk))
    prov["fit_residues_requested"] = int(in_ranges(rk, fit_r).sum())
    if len(fk) < 3:
        return _NAN, (f"only {len(fk)} common {atom} atoms in the fit selection "
                      "(need >= 3 for a superposition)"), prov
    fm = mi[np.searchsorted(mk, fk)]
    fr = ri[np.searchsorted(rk, fk)]
    Pm, Qm, R = _kabsch(ctx.coord[fm], ref.coord[fr])
    A = (ctx.coord[mi[np.searchsorted(mk, meas)]] - Pm) @ R
    B = ref.coord[ri[np.searchsorted(rk, meas)]] - Qm
    prov["measured_residues_used"] = int(len(meas))
    prov["measured_residue_ids"] = [int(k // 256) for k in meas]
    sub = int((ctx.resname[mi[np.searchsorted(mk, meas)]]
               != ref.resname[ri[np.searchsorted(rk, meas)]]).sum())
    if sub:
        prov["measured_residues_substituted_vs_reference"] = sub
    if len(absent):
        prov["measured_missing_residues"] = [int(k // 256) for k in absent]
    return float(np.sqrt(((A - B) ** 2).sum() / len(meas))), None, prov


def _m_resolved(ctx, ref, c, chain, ref_chain):
    atom = c.get("atom", "CA")
    rng = _ranges(c["residues"])
    prov = {"method": f"count of residue positions with a {atom} coordinate "
                      "(no coordinates = disordered/unmodelled)",
            "atom": atom, "residues": [list(r) for r in rng]}
    if chain not in set(ctx.chain):
        return _NAN, f"chain {chain!r} not present in this state", prov
    keys, _ = _ca_table(ctx, chain, atom)
    rid = keys // 256
    m = np.zeros(len(keys), bool)
    for lo, hi in rng:
        m |= (rid >= lo) & (rid <= hi)
    prov["of"] = int(sum(hi - lo + 1 for lo, hi in rng))
    prov["resolved_residue_ids"] = [int(k) for k in rid[m]]
    return float(m.sum()), None, prov


def _heavy_mask(ctx):
    return np.asarray(ctx.atoms.element) != "H"


def _selection(ctx, ref, ranges, chain, ref_chain, allow_partial, what):
    """Atoms of the selected residues + completeness vs the reference."""
    m = _rows_in(ctx, chain, ranges)
    info = {"chain": chain, "residues": [list(r) for r in ranges]}
    why = None
    if ref is not None and ref is not ctx:
        want = np.unique(ref.key[_rows_in(ref, ref_chain, ranges)])
        absent = np.setdiff1d(want, np.unique(ctx.key[m]))
        info["completeness_checked_against"] = ref.label
        if len(absent):
            info["missing_residues"] = [int(k // 256) for k in absent]
            if not allow_partial:
                why = (f"{len(absent)} of {len(want)} residues of {what} are "
                       f"unresolved in this state: "
                       f"{[int(k // 256) for k in absent][:12]}; set "
                       "allow_partial=True to measure the rest")
    else:
        info["completeness_checked_against"] = None
    if not m.any() and why is None:
        why = f"{what} selects no atoms in this state"
    return m, why, info


def _m_contact(ctx, ref, c, chain, ref_chain):
    cutoff = float(c.get("cutoff", 4.5))
    ap = bool(c.get("allow_partial", False))
    ra, rb = _ranges(c["a"]), _ranges(c["b"])
    prov = {"method": f"residue pairs (a x b) whose minimum heavy-atom "
                      f"distance < {cutoff} A (same residue excluded)",
            "cutoff_A": cutoff}
    ma, why, ia = _selection(ctx, ref, ra, chain, ref_chain, ap, "selection a")
    mb, why2, ib = _selection(ctx, ref, rb, chain, ref_chain, ap, "selection b")
    prov["a"], prov["b"] = ia, ib
    if why or why2:
        return _NAN, why or why2, prov
    h = _heavy_mask(ctx)
    ia_, ib_ = np.nonzero(ma & h)[0], np.nonzero(mb & h)[0]
    D = np.linalg.norm(ctx.coord[ia_][:, None, :] - ctx.coord[ib_][None, :, :],
                       axis=-1)
    i, j = np.nonzero(D < cutoff)
    ka, kb = ctx.key[ia_][i], ctx.key[ib_][j]
    keep = ka != kb
    pairs = np.unique(np.stack([ka[keep], kb[keep]], 1), axis=0)
    prov["pairs"] = [[int(p[0] // 256), int(p[1] // 256)] for p in pairs]
    return float(len(pairs)), None, prov


def _m_sasa(ctx, ref, c, chain, ref_chain):
    probe = float(c.get("probe", 1.4))
    ap = bool(c.get("allow_partial", False))
    rng = _ranges(c["residues"])
    prov = {"method": f"Shrake-Rupley SASA, probe {probe} A "
                      "(biotite.structure.sasa, ProtOr radii) over ALL loaded "
                      "atoms of the state, summed over the selection",
            "probe_A": probe}
    m, why, info = _selection(ctx, ref, rng, chain, ref_chain, ap, "the SASA selection")
    prov["selection"] = info
    if why:
        return _NAN, why, prov
    bs = _need("biotite.structure", "mol", "ov.mol sasa")
    if probe not in ctx._sasa:
        ctx._sasa[probe] = np.asarray(bs.sasa(ctx.atoms, probe_radius=probe,
                                              vdw_radii="ProtOr"))
    v = ctx._sasa[probe][m]
    nn = int(np.isnan(v).sum())
    if nn == len(v):
        return _NAN, "no SASA radii available for any selected atom", prov
    if nn:
        prov["atoms_without_radius_excluded"] = nn
    return float(np.nansum(v)), None, prov


def _m_pocket(ctx, ref, c, chain, ref_chain):
    maxd = float(c.get("max_dist", 6.0))
    prov = {"method": "volume of the fpocket pocket (ov.mol.pockets) whose "
                      f"alpha-sphere centres come within {maxd} A of the "
                      "'near' atom; 0 means fpocket found no pocket there",
            "max_dist_A": maxd}
    from ._check import check_pocket
    try:
        check_pocket()
    except ImportError as exc:
        return _NAN, ("missing backend: fpocket-rs is not installed "
                      "(pip install fpocket-rs); pocket_volume was NOT measured"), \
            {**prov, "backend_error": str(exc).splitlines()[0]}
    xyz, why, infos = _find_atoms(ctx, ref, _single([_atom_spec(c["near"], chain)], "pocket_volume"),
                                  chain, ref_chain)
    prov["near"] = infos[0]
    if why:
        return _NAN, why, prov
    from ._pocket import pockets
    s = ctx.s.copy()
    if ctx.kind == "simulation":
        s.path = ""            # force pockets() to fpocket THIS frame, not the topology file
    df = pockets(s)
    prov["fpocket_on"] = "frame coordinates" if ctx.kind == "simulation" \
        else f"structure file {ctx.s.path} (ligands kept, as fpocket needs them)"
    spheres = s.meta.get("_pocket_spheres", {})
    best, bd = None, np.inf
    for pid, sp in spheres.items():
        if len(sp):
            d = float(np.linalg.norm(np.asarray(sp) - xyz[0], axis=1).min())
            if d < bd:
                best, bd = pid, d
    if best is None or bd > maxd:
        prov["nearest_pocket_distance_A"] = None if best is None else round(bd, 2)
        return 0.0, None, prov
    row = df[df["pocket_id"] == best].iloc[0]
    prov.update(pocket_id=int(best), nearest_sphere_distance_A=round(bd, 2),
                n_alpha_spheres=int(row["n_alpha_spheres"]),
                drug_score=float(row["drug_score"]))
    return float(row["volume"]), None, prov


_MEASURE = {"distance": _m_distance, "angle": _m_angle, "dihedral": _m_dihedral,
            "rmsd": _m_rmsd, "resolved": _m_resolved,
            "contact_count": _m_contact, "sasa": _m_sasa,
            "ligand_distance": _m_ligand_distance,
            "pocket_volume": _m_pocket}


def _evaluate(ctx: _Ctx, criteria: List[dict], ref: Optional[_Ctx]) -> pd.DataFrame:
    rows = []
    for c in criteria:
        chain = _pick_chain(c.get("chain"), ctx.label) or ctx.default_chain()
        rchain = c.get("ref_chain") or \
            (_pick_chain(c.get("chain"), ref.label) if ref is not None else None) \
            or (ref.default_chain() if ref is not None else None)
        note = ""
        if c["type"] == "resolved" and ctx.kind == "simulation":
            note = ("'resolved' counts residues with crystal coordinates; every "
                    "residue of a simulation frame has coordinates, so this "
                    "number is not evidence of order/disorder")
            warnings.warn(f"criterion {c['name']!r}: {note}", UserWarning,
                          stacklevel=3)
        val, why, prov = _MEASURE[c["type"]](ctx, ref, c, chain, rchain)
        prov = {"type": c["type"], "chain": chain, **prov,
                "structure": ctx.structure_info()}
        if ref is not None and c["type"] != "rmsd":
            prov.setdefault("reference", ref.label)
        ok = pd.NA
        if why is None and not (isinstance(val, float) and math.isnan(val)) \
                and c.get("op"):
            ok = bool(_OPS[c["op"]](val, c["limit"]))
        rows.append({"state": ctx.label, "name": c["name"], "type": c["type"],
                     "value": val, "unit": _UNITS[c["type"]],
                     "op": c.get("op"), "limit": c.get("limit"),
                     "satisfied": ok, "reason": why or "", "note": note,
                     "provenance": prov})
    df = pd.DataFrame(rows, columns=_COLUMNS)
    df["satisfied"] = df["satisfied"].astype("boolean")
    return df


# ------------------------------------------------------------------ #
# state resolution & provenance of origin                             #
# ------------------------------------------------------------------ #


def _expdta(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("EXPDTA"):
                return line[10:].strip().rstrip(";") or None
            if line.startswith(("ATOM", "HETATM", "MODEL")):
                break
    return None


def _origin(s) -> dict:
    """How was this structure obtained? Derived, never caller-declared.

    A ``source="pdb"`` file without an ``EXPDTA`` record (any cleaning step -
    a biotite round trip, PDBFixer, a PyMOL save - drops it) is reported as
    ``kind="unknown"`` and treated as a reconstruction, not refused. This
    module's job is to make the origin *visible*, not to gatekeep: a refusal
    is defeated by prepending one text line (``EXPDTA    X-RAY DIFFRACTION``)
    and would trade a visible "unknown" for an invisible forgery.
    """
    m = s.meta
    if m.get("_evidence") == "simulation":
        return {"kind": "simulation", "group": m.get("trajectory"),
                "source": "MD trajectory frame"}
    if s.source in ("alphafold", "esmfold"):
        return {"kind": "predicted", "group": s.source,
                "source": f"{s.source} model", "method": s.source}
    if s.source == "pdb":
        meth = _expdta(s.path)
        if meth is None:
            return {"kind": "unknown", "group": "unrecorded",
                    "source": "origin not recorded in the file",
                    "method": None}
        if "THEORETICAL" in meth.upper():
            return {"kind": "predicted", "group": "theoretical model",
                    "source": "theoretical model (EXPDTA)", "method": meth}
        return {"kind": "experimental", "group": "deposited",
                "source": "deposited structure", "method": meth}
    raise ValueError(f"unsupported structure source {s.source!r}")


def _load(x, *, dir: str = "./data"):
    from ._structure import MolStructure, _parse_pdb, fetch_structure
    if isinstance(x, MolStructure):
        return x
    if isinstance(x, str):
        if os.path.isfile(x):
            return _parse_pdb(x, "pdb", meta={"pdb_id": None})
        if _PDB_RE.match(x):
            return fetch_structure(x, source="pdb", dir=dir)
        raise ValueError(f"{x!r} is neither an existing file nor a PDB id")
    raise TypeError(f"state must be a MolStructure, PDB id or path, got "
                    f"{type(x).__name__}")


_VARIANTS = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS",
             "HSE": "HIS", "HSP": "HIS", "CYX": "CYS", "CYM": "CYS",
             "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}


def _md_frames(traj, stride: int):
    """MDTrajectory -> list of MolStructure frames (Angstrom, time-ordered)."""
    from .md._analysis import load_trajectory
    from ._structure import MolStructure
    bs = _need("biotite.structure", "mol", "ov.mol state_path")
    t = load_trajectory(traj, stride=stride, wrap=True)
    df = t.topology.to_dataframe()[0]
    n = len(df)
    # mdtraj keeps no PDB chain letter, only the chain order: chain k is
    # reported as 'A', 'B', ... (a source chain 'R' becomes 'A').
    chain_letters = np.array([chr(ord("A") + int(i) % 26) for i in df["chainID"]])
    atoms = bs.AtomArray(n)
    atoms.chain_id = chain_letters
    atoms.res_id = df["resSeq"].to_numpy().astype(int)
    atoms.ins_code = np.full(n, "", dtype="U1")
    rn = df["resName"].to_numpy().astype("U4")
    # protonation / disulfide variants written by force-field tools are the
    # same residue for a geometric criterion; map them to the parent name so
    # they are neither dropped nor reported as a substitution
    rn = np.array([_VARIANTS.get(x, x) for x in rn])
    atoms.res_name = rn.astype("U3")
    atoms.atom_name = df["name"].to_numpy().astype("U6")
    atoms.element = df["element"].fillna("").to_numpy().astype("U2")
    atoms.element = np.char.upper(atoms.element)
    atoms.hetero = np.zeros(n, bool)
    aa = bs.filter_amino_acids(atoms)
    dropped = {k: int(v) for k, v in zip(*np.unique(
        rn[~aa], return_counts=True))}          # atoms, by residue name
    atoms = atoms[aa]
    tag = os.path.abspath(traj.traj_path)
    dt = float(getattr(traj, "dt_ps", 0.0))
    frames = []
    for k in range(t.n_frames):
        a = atoms.copy()
        a.coord = (t.xyz[k][aa] * 10.0).astype(np.float32)     # nm -> A
        # DCD/XTC frame i (0-based) is written after (i + 1) reporting
        # intervals: production never saves t = 0. `stride` keeps frames
        # 0, stride, 2*stride, ... of the file.
        tps = (k * stride + 1) * dt
        frames.append(MolStructure(
            a, source="md", path="", meta={
                "_evidence": "simulation", "trajectory": tag,
                "frame": k * stride, "time_ps": tps,
                "dropped_atoms_by_resname": dropped,
                "_label": f"frame {k * stride} ({tps:.1f} ps)",
                "numbering": "trajectory topology residue numbers (may differ "
                             "from the crystal numbering if the system was "
                             "renumbered by preparation)"}))
    return frames


def _resolve_states(states, stride: int, dir: str):
    from .md._types import MDTrajectory
    if isinstance(states, MDTrajectory):
        return _md_frames(states, stride)
    if isinstance(states, (str, bytes)) or not hasattr(states, "__iter__"):
        states = [states]
    out = []
    for x in states:
        if isinstance(x, MDTrajectory):
            raise ValueError(
                "an MDTrajectory must be passed on its own (it defines the "
                "ordering by physical time); mixing it with other states "
                "would make the order a reconstruction")
        out.append(_load(x, dir=dir))
    if not out:
        raise ValueError("no states given")
    return out


def _sat(x):
    return None if x is pd.NA or x is None or (isinstance(x, float) and math.isnan(x)) else bool(x)


def _endpoint_values(x, what: str) -> pd.DataFrame:
    """name -> (value, type, unit, op, limit) from a checks frame / StatePath."""
    if isinstance(x, StatePath):
        x = x.checks
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"{what} must be a checks DataFrame (geometry_checks) "
                        f"or a StatePath, got {type(x).__name__}")
    if x["name"].duplicated().any():
        raise ValueError(f"{what} has several rows per criterion — pass the "
                         "result for ONE structure (geometry_checks), not a "
                         "multi-state path")
    return x.set_index("name")


@register_function(
    aliases=["path_progress", "path_fraction", "状态进度", "endpoint_fraction"],
    category="mol",
    description=(
        "How far along the start->end gap each criterion got along a "
        "StatePath. Each criterion's per-frame values are expressed as "
        "(value - start) / (end - start) from two separately measured "
        "endpoint structures, so the sign convention (criteria that increase "
        "or decrease) is handled and 0 = start basin, 1 = end state. Reports "
        "mean/sd/min/max, the fraction reached at the furthest frame, where "
        "the pass/fail limit lies on that scale, and whether any frame "
        "satisfied the criterion."),
    examples=[
        "a = ov.mol.geometry_checks('1SUG.pdb', crit, ref='1SUG.pdb'); "
        "b = ov.mol.geometry_checks('1T49.pdb', crit, ref='1SUG.pdb')",
        "ov.mol.path_progress(sp, start=a, end=b)",
    ],
    related=["mol.state_path", "mol.geometry_checks"],
)
def path_progress(path, start, end, *, min_gap_fraction: float = 0.0
                  ) -> pd.DataFrame:
    r"""Express each criterion along ``path`` as a fraction of the start->end gap.

    Parameters
    ----------
    path : StatePath | pandas.DataFrame
        A path (typically of one MD trajectory) or its ``checks`` frame.
    start, end : pandas.DataFrame | StatePath
        The two endpoint structures measured **separately** with the same
        criteria and the same ``ref`` as ``path`` (``geometry_checks(...)``).
        They are never added to the path and never interpolated between.
    min_gap_fraction : float
        A criterion whose endpoint gap is smaller than this fraction of
        ``max(|start|, |end|)`` is reported as not informative (default 0:
        only an exactly zero gap is rejected).

    Returns
    -------
    pandas.DataFrame
        One row per criterion: ``start``, ``end``, ``gap`` (end - start),
        ``n``, ``mean``, ``sd``, ``min``, ``max`` (raw units), ``frac_mean``,
        ``frac_sd``, ``frac_min``, ``frac_max`` (fraction of the gap; 0 =
        start, 1 = end, negative = moved away from the end state),
        ``frac_limit`` (where the criterion's own
        limit sits on the same scale), ``n_satisfied`` (frames that satisfy
        the criterion), ``start_satisfied`` / ``end_satisfied`` (does each
        endpoint satisfy it - a criterion the START state already satisfies
        is not evidence of leaving it), ``n_changed_vs_start`` (frames whose
        verdict differs from the start state's: the number of "flips"),
        ``span_over_gap`` ((max - min) / |gap|: amplitude of
        the sampled range in units of the gap) and ``reason``. Criteria that
        cannot be placed on the scale have NaN fractions and a reason.

    Notes
    -----
    A fraction is a *projection onto one criterion*, not a reaction
    coordinate: 0.3 on one criterion does not mean the transition is 30 %
    done, and fluctuation within the start basin also gives non-zero
    fractions. Read ``span_over_gap`` and ``frac_limit`` together with
    ``n_satisfied`` before calling anything progress.
    """
    ck = path.checks if isinstance(path, StatePath) else path
    a = _endpoint_values(start, "start")
    b = _endpoint_values(end, "end")
    rows = []
    for name in dict.fromkeys(ck["name"]):
        sub = ck[ck["name"] == name]
        v = sub["value"].to_numpy(float)
        typ, op, lim = sub["type"].iloc[0], sub["op"].iloc[0], sub["limit"].iloc[0]
        r = {"name": name, "type": typ, "unit": _UNITS.get(typ, ""),
             "op": op, "limit": lim, "n": int(np.isfinite(v).sum())}
        why = None
        if name not in a.index or name not in b.index:
            why = "criterion missing from an endpoint result"
        elif typ == "resolved":
            why = ("'resolved' counts residues with coordinates; a simulation "
                   "frame has all of them, so it has no place on a "
                   "start->end scale")
        else:
            s0, e0 = float(a.loc[name, "value"]), float(b.loc[name, "value"])
            r["start"], r["end"] = s0, e0
            if not (np.isfinite(s0) and np.isfinite(e0)):
                why = ("endpoint not measurable: "
                       + "; ".join(x for x in (a.loc[name, "reason"],
                                               b.loc[name, "reason"]) if x))
            elif abs(e0 - s0) <= max(min_gap_fraction * max(abs(s0), abs(e0)), 0.0) \
                    or e0 == s0:
                why = "start and end values coincide: criterion does not separate the states"
            elif r["n"] == 0:
                why = "no frame could be measured"
        if why is not None:
            r["reason"] = why
            rows.append(r)
            continue
        gap = e0 - s0
        f = (v[np.isfinite(v)] - s0) / gap
        sat = sub["satisfied"].astype("boolean")
        r.update({
            "gap": gap, "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if r["n"] > 1 else float("nan"),
            "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
            "frac_mean": float(f.mean()),
            "frac_sd": float(f.std(ddof=1)) if len(f) > 1 else float("nan"),
            "frac_min": float(f.min()), "frac_max": float(f.max()),
            "frac_limit": float((lim - s0) / gap) if lim is not None and not pd.isna(lim) else float("nan"),
            "n_satisfied": int(sat.fillna(False).sum()) if op else None,
            "start_satisfied": _sat(a.loc[name, "satisfied"]) if op else None,
            "end_satisfied": _sat(b.loc[name, "satisfied"]) if op else None,
            "n_changed_vs_start": (
                int((sat.fillna(False).astype(bool)
                     != bool(_sat(a.loc[name, "satisfied"]))).sum())
                if op else None),
            "span_over_gap": float((np.nanmax(v) - np.nanmin(v)) / abs(gap)),
            "reason": ""})
        rows.append(r)
    cols = ["name", "type", "unit", "start", "end", "gap", "n", "mean", "sd",
            "min", "max", "frac_mean", "frac_sd", "frac_min", "frac_max",
            "frac_limit", "op", "limit", "n_satisfied",
            "start_satisfied", "end_satisfied", "n_changed_vs_start",
            "span_over_gap", "reason"]
    return pd.DataFrame(rows).reindex(columns=cols)


# ------------------------------------------------------------------ #
# public                                                              #
# ------------------------------------------------------------------ #


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if o is pd.NA or o is None:
        return None
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


class StatePath:
    """Conformational states + geometric checks, with derived honesty flags.

    Build with :func:`state_path`. ``evidence_kind`` and ``reconstruction``
    are read-only properties computed from how the states were obtained.

    Attributes
    ----------
    states : list of MolStructure
    labels : list of str
    origins : list of dict       derived origin of each state
    criteria : list of dict
    hypotheses : list of dict    caller text, ``validated`` is always False
    goal : str or None
    checks : pandas.DataFrame    one row per (state, criterion)
    """

    def __init__(self, states, labels, origins, criteria, checks, ref_label,
                 hypotheses, goal, allow_mixed):
        self.states, self.labels, self.origins = states, labels, origins
        self.criteria, self.checks, self.ref = criteria, checks, ref_label
        self.hypotheses, self.goal = hypotheses, goal
        kinds = {o["kind"] for o in origins}
        groups = {o.get("group") for o in origins}
        if len(kinds) > 1 or (kinds == {"simulation"} and len(groups) > 1):
            k = "mixed"
        else:
            k = next(iter(kinds))
        if k == "mixed" and not allow_mixed:      # defence in depth
            raise ValueError("mixed evidence requires allow_mixed=True")
        self._kind = k

    @property
    def evidence_kind(self) -> str:
        """``'experimental'`` | ``'simulation'`` | ``'predicted'`` | ``'unknown'`` |
        ``'mixed'`` (``unknown`` mixed with anything else is ``mixed``)."""
        return self._kind

    @property
    def reconstruction(self) -> bool:
        """True unless the ordering is physical time of one MD trajectory."""
        return self._kind != "simulation"

    @property
    def disclaimer(self) -> Optional[str]:
        if not self.reconstruction:
            return None
        what = {"experimental": "deposited experimental structures",
                "predicted": "predicted models",
                "unknown": "of UNKNOWN origin (no EXPDTA record in the "
                           "file, so the origin could not be established from "
                           "the coordinates)",
                "mixed": "of MIXED origin (" + ", ".join(
                    sorted({o['kind'] for o in self.origins})) + ")"}[self._kind]
        return _DISCLAIMER.format(what=what)

    def summary(self) -> pd.DataFrame:
        """One row per state: satisfied / measurable / total criteria."""
        rows = []
        for i, (lab, o) in enumerate(zip(self.labels, self.origins)):
            c = self.checks[self.checks["index"] == i]
            judged = c[c["op"].notna()]
            ns = int(judged["satisfied"].fillna(False).astype(bool).sum())
            nu = int(((judged["value"].isna())).sum())
            if (judged["satisfied"] == False).any():       # noqa: E712
                allok = False
            elif nu:
                allok = pd.NA
            else:
                allok = True
            rows.append({"index": i, "state": lab, "kind": o["kind"],
                         "n_satisfied": ns, "n_criteria": len(judged),
                         "n_unmeasurable": nu, "all_satisfied": allok})
        df = pd.DataFrame(rows)
        df["all_satisfied"] = df["all_satisfied"].astype("boolean")
        return df

    def to_json(self, path: Optional[str] = None) -> dict:
        """Serialisable record; writes ``path`` if given. NaN becomes null."""
        ck = self.checks.copy()
        recs = []
        for r in ck.to_dict("records"):
            recs.append({
                "state_index": r["index"], "state": r["state"], "check": r["name"],
                "type": r["type"], "measured": r["value"], "unit": r["unit"],
                "operator": r["op"], "limit": r["limit"],
                "satisfied": r["satisfied"], "reason": r["reason"] or None,
                "note": r["note"] or None, "provenance": r["provenance"]})
        if self.reconstruction:
            ordering = "imposed by the caller (list order); not a physical pathway"
        else:
            ordering = "physical time of one MD trajectory"
        doc = {
            "schema": SCHEMA,
            "evidence_kind": self._kind,
            "reconstruction": self.reconstruction,
            "disclaimer": self.disclaimer,
            "ordering": ordering,
            "model_note": (_MODEL_NOTE if any(
                o["kind"] == "simulation" for o in self.origins) else None),
            "goal": self.goal,
            "reference_state": self.ref,
            "states": [{"index": i, "label": lab, "origin": o}
                       for i, (lab, o) in enumerate(zip(self.labels, self.origins))],
            "criteria": self.criteria,
            "hypotheses": self.hypotheses,
            "hypotheses_note": "free text supplied by the caller; NOT validated "
                               "by this module — only 'checks' are computed",
            "checks": recs,
        }
        doc = _jsonable(doc)
        if path is not None:
            with open(path, "w") as fh:
                json.dump(doc, fh, indent=2)
        return doc

    def __repr__(self) -> str:
        return (f"StatePath({len(self.states)} states, {self._kind}, "
                f"reconstruction={self.reconstruction}, "
                f"{len(self.criteria)} criteria)")


@register_function(
    aliases=["geometry_checks", "几何判据", "structure_criteria", "state_checks"],
    category="mol",
    description=(
        "Evaluate declarative geometric criteria (distance, rmsd, resolved, "
        "angle, dihedral, contact_count, sasa, pocket_volume, ligand_distance) on one "
        "structure. Returns one row per criterion with value, pass/fail and "
        "provenance (atoms, reference, fit selection, method). A criterion "
        "that cannot be measured (missing atom, unresolved residue, residue "
        "substitution, missing backend) gives NaN plus a reason — never a "
        "silent 0."),
    examples=[
        "df = ov.mol.geometry_checks(s, [{'name': 'D181-C215', 'type': 'distance', "
        "'a': (181, 'CG'), 'b': (215, 'SG'), 'op': '>', 'limit': 10}], ref=s0)",
    ],
    related=["mol.state_path", "mol.fetch_structure", "mol.pockets"],
)
def geometry_checks(structure, criteria: Sequence[dict], ref=None, *,
                    label: Optional[str] = None) -> pd.DataFrame:
    r"""Measure ``criteria`` on one structure.

    Parameters
    ----------
    structure : MolStructure | str
        A structure, a PDB id (fetched) or a file path.
    criteria : list of dict
        Declarative criteria. Common keys: ``name``, ``type``, ``op`` and
        ``limit`` (``> < >= <=``; omit both to only measure), ``chain``
        (default ``'A'`` else the first chain), ``allow_partial`` (measure
        the residues that are present instead of returning NaN).
        Types: ``distance`` (``a``, ``b`` = ``(res, 'ATOM'[, 'RES'])``),
        ``angle`` (a, b, c), ``dihedral`` (a, b, c, d), ``rmsd``
        (``measure_on``, ``fit_on`` residue ranges; ``atom`` default CA),
        ``resolved`` (``residues``), ``contact_count`` (``a``, ``b`` residue
        ranges, ``cutoff`` 4.5), ``sasa`` (``residues``, ``probe`` 1.4),
        ``pocket_volume`` (``near`` atom, ``max_dist`` 6; needs fpocket-rs),
        ``ligand_distance`` (protein atom ``a`` to the nearest atom of hetero
        residue ``ligand`` (e.g. ``'MG'``, or a list of residue names such as
        ``['GNP', 'GTP', 'GSP']``), optionally restricted
        to ``atoms``; NaN + reason when that ligand/atom is absent from the
        state, as for a GDP structure asked about a gamma-phosphate).
        An atom name may be a list of equivalent alternatives
        (``(286, ['OE1', 'OE2'])``) in ``distance`` / ``ligand_distance``:
        the minimum is taken. ``chain`` may be one id or a dict
        ``{state label: id, '*': default}`` when the chain letters differ
        between entries (e.g. 2RH1 chain A vs 3SN6 chain R).
        Residues are ``181`` or ``'181A'`` (insertion code); a range is
        ``(lo, hi)`` inclusive. A 3rd element in an atom spec fixes the
        expected residue name.
    ref : MolStructure | str, optional
        Reference state (required by ``rmsd``; also used to detect residue
        substitutions and to know which residues *should* be present).

    Returns
    -------
    pandas.DataFrame
        ``state, name, type, value, unit, op, limit, satisfied, reason,
        note, provenance``. ``satisfied`` is ``<NA>`` when ``value`` is NaN.
    """
    crit = _validate(criteria)
    s = _load(structure)
    c = _Ctx(s, label or _label_of(s, "structure"))
    r = None
    if ref is not None:
        rs = _load(ref)
        r = c if rs is s else _Ctx(rs, _label_of(rs, "reference"))
    return _evaluate(c, crit, r)


@register_function(
    aliases=["state_path", "构象路径", "conformational_path", "statepath"],
    category="mol",
    description=(
        "Evaluate geometric criteria across conformational states (deposited "
        "structures, or the frames of one MD trajectory) and return a "
        "StatePath whose evidence_kind / reconstruction flags are DERIVED "
        "from how the states were obtained (deposited structures with a "
        "caller-imposed order are marked as a post-hoc reconstruction; mixed "
        "sources are refused unless allow_mixed=True). Every check carries "
        "provenance sufficient to recompute it."),
    examples=[
        "sp = ov.mol.state_path(['1SUG', '1T49'], criteria, goal='...')",
        "sp.summary(); sp.checks; sp.to_json('path.json')",
    ],
    related=["mol.geometry_checks", "mol.simulate", "mol.fetch_structure"],
)
def state_path(states, criteria: Sequence[dict], *, ref=None,
               hypotheses: Optional[Sequence] = None,
               goal: Optional[str] = None, stride: int = 1,
               allow_mixed: bool = False, dir: str = "./data") -> StatePath:
    r"""Measure ``criteria`` on every state and keep the evidence honest.

    Parameters
    ----------
    states
        List of ``MolStructure`` / PDB id / path, or one ``MDTrajectory``
        (``stride`` subsamples frames). The origin of each state is read from
        the data (RCSB ``EXPDTA``, source, trajectory) — it cannot be declared.
    criteria
        See :func:`geometry_checks`.
    ref
        Reference state for ``rmsd`` / substitution checks; default the first
        state.
    hypotheses
        Free-text claims (``str`` or ``{'id', 'claim'}``); stored, never
        validated.
    goal
        Free-text question the path is meant to address.
    allow_mixed
        Permit experimental + simulation (+ predicted) states; the result is
        then a reconstruction.

    Returns
    -------
    StatePath
    """
    crit = _validate(criteria)
    sts = _resolve_states(states, stride, dir)
    origins = [_origin(s) for s in sts]
    kinds = {o["kind"] for o in origins}
    groups = {o.get("group") for o in origins}
    if (len(kinds) > 1 or (kinds == {"simulation"} and len(groups) > 1)) \
            and not allow_mixed:
        raise ValueError(
            f"states have mixed origins ({sorted(kinds)}"
            f"{'; frames of several trajectories' if kinds == {'simulation'} else ''}"
            "): their ordering is not one physical time axis, so the path can "
            "only be a caller-imposed reconstruction. Pass allow_mixed=True to "
            "accept that (reconstruction will be True).")
    labels, seen = [], {}
    for i, s in enumerate(sts):
        lab = _label_of(s, f"state{i}")
        if lab in seen:
            lab = f"{lab}#{i}"
        seen[lab] = i
        labels.append(lab)
    ctxs = [_Ctx(s, lab) for s, lab in zip(sts, labels)]
    for c, o in zip(ctxs, origins):
        c.kind = o["kind"]
    if ref is None:
        rc = ctxs[0]
    else:
        rs = _load(ref, dir=dir)
        rc = next((c for c in ctxs if c.s is rs), None) or \
            _Ctx(rs, _label_of(rs, "reference"))
    frames = []
    for i, c in enumerate(ctxs):
        d = _evaluate(c, crit, rc)
        d.insert(0, "index", i)
        frames.append(d)
    checks = pd.concat(frames, ignore_index=True)
    checks["satisfied"] = checks["satisfied"].astype("boolean")
    hyp = []
    for i, h in enumerate(hypotheses or []):
        if isinstance(h, dict):
            hyp.append({"id": h.get("id", f"H{i + 1}"), "claim": h["claim"],
                        "validated": False})
        else:
            hyp.append({"id": f"H{i + 1}", "claim": str(h), "validated": False})
    for o, lab, s in zip(origins, labels, sts):
        o["label"] = lab
        o["path"] = s.path or None
        o["pdb_id"] = s.meta.get("pdb_id")
        for k in ("frame", "time_ps"):
            if k in s.meta:
                o[k] = s.meta[k]
    return StatePath(sts, labels, origins, crit, checks, rc.label, hyp, goal,
                     allow_mixed)
