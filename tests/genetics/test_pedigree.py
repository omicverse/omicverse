"""Tests for the family haplotype core (ov.genetics._pedigree_core) on simulated pedigrees."""
import importlib.util
import itertools
import math

import numpy as np
import pytest

from omicverse.genetics import _pedigree_core as pc


@pytest.fixture(scope="module")
def cohort():
    return pc.simulate_family_cohort(n_families=3000, n_loci=10, n_haplotypes=30, seed=3)


def _validated(sim):
    fam = {f["family_id"]: f for f in sim["families"]}
    rows = [p for p in sim["people"] if fam[p["family_id"]]["validated"]]
    w = pc.two_phase_weights([fam[p["family_id"]]["first_phase_prob"] for p in rows],
                             [fam[p["family_id"]]["second_phase_prob"] for p in rows])
    return rows, w


def test_two_phase_weights():
    w = pc.two_phase_weights([0.5, 0.25, 1.0], [0.5, 0.5, 0.5], normalize=False)
    assert np.allclose(w, [4.0, 8.0, 2.0])
    wn = pc.two_phase_weights([0.5, 0.25, 1.0], [0.5, 0.5, 0.5])
    assert math.isclose(wn.mean(), 1.0)
    wt = pc.two_phase_weights([0.5, 0.25, 1.0], trim_quantile=0.5, normalize=False)
    assert wt.max() == pytest.approx(2.0)
    with pytest.raises(ValueError):
        pc.two_phase_weights([0.0, 0.5])


def test_weighted_frequencies_undo_ascertainment(cohort):
    rows, w = _validated(cohort)
    truth = dict(zip(cohort["catalog"], cohort["true_population_freq"]))

    def tv(cat, freq):
        est = dict(zip(cat, freq))
        return 0.5 * sum(abs(truth.get(h, 0) - est.get(h, 0)) for h in set(truth) | set(est))

    a = [p["hap_a"] for p in rows]
    b = [p["hap_b"] for p in rows]
    cat_w, f_w = pc.haplotype_frequencies(a, b, w)
    cat_u, f_u = pc.haplotype_frequencies(a, b)
    assert math.isclose(f_w.sum(), 1.0)
    assert tv(cat_w, f_w) < tv(cat_u, f_u) - 0.02


def test_prior_learns_covariates_and_shared_class(cohort):
    rows, w = _validated(cohort)
    x = np.array([p["x"] for p in rows])
    model = pc.fit_haplotype_prior([p["hap_a"] for p in rows], [p["hap_b"] for p in rows], x,
                                   [p["family_id"] for p in rows], [p["group"] for p in rows], w,
                                   penalties=(1.0, 0.1), random_state=1)
    assert model.n_components >= 2
    assert model.selection["basis"] != "constant"
    rng = np.random.default_rng(7)
    xs = rng.dirichlet(np.ones(3), size=200)
    groups = [f"G{1 + i % 3}" for i in range(200)]
    idx = [cohort["catalog"].index(h) for h in model.catalog]
    err_model, err_flat = [], []
    flat = dict(zip(*pc.haplotype_frequencies([p["hap_a"] for p in rows], [p["hap_b"] for p in rows], w)))
    flat_vec = np.array([flat[h] for h in model.catalog])
    for xi, g in zip(xs, groups):
        true = cohort["true_haplotype_probs"](xi[None], g)[0][idx]
        err_model.append(model.haplotype_probs(xi[None], g)[0] - true)
        err_flat.append(flat_vec - true)
    rmse_model = float(np.sqrt(np.mean(np.square(err_model))))
    rmse_flat = float(np.sqrt(np.mean(np.square(err_flat))))
    assert rmse_model < 0.6 * rmse_flat

    # probabilities are normalised; conditional diplotype prior sums to one
    p = model.haplotype_probs(xs[:3], "G1")
    assert np.allclose(p.sum(axis=1), 1.0)
    H = len(model.catalog)
    given = (model.catalog[0], model.catalog[1])
    total = sum(model.conditional_diplotype_prob((model.catalog[i], model.catalog[j]), xs[0], given, xs[1], "G2")
                for i in range(H) for j in range(i, H))
    assert total == pytest.approx(1.0, abs=1e-8)
    dm = model.diplotype_matrix(xs[0], "G2")
    assert dm.sum() == pytest.approx(1.0, abs=1e-8)
    # with the shared class, the father's prior depends on the mother's diplotype
    fam = rows[0]["family_id"]
    mother = [r for r in rows if r["family_id"] == fam and r["role"] == "maternal"][0]
    post = model.class_posterior([(mother["x"], (mother["hap_a"], mother["hap_b"]))], mother["group"])
    assert post.sum() == pytest.approx(1.0)
    pop = model.population_average(xs, groups)
    assert pop.sum() == pytest.approx(1.0)


def test_gamete_sequences():
    g = pc.gamete_sequences("0000", "1111", 1)
    assert len(g) == 2 + 2 * 3
    assert set(pc.gamete_sequences("0101", "0101", 1)) == {"0101"}
    assert len(pc.gamete_sequences("00000", "11111", 2)) == 2 + 2 * 4 + 2 * 6


def test_crossover_intervals_recovered(cohort):
    fam = {f["family_id"]: f for f in cohort["families"]}
    by_fam = {}
    for p in cohort["people"]:
        by_fam.setdefault(p["family_id"], {})[p["role"]] = (p["hap_a"], p["hap_b"])
    pairs, trans, fids = [], [], []
    for c in cohort["children"]:
        pairs.append(by_fam[c["family_id"]]["maternal"])
        trans.append(c["maternal_transmitted"])
        fids.append(c["family_id"])
        pairs.append(by_fam[c["family_id"]]["paternal"])
        trans.append(c["paternal_transmitted"])
        fids.append(c["family_id"])
    rec = pc.fit_crossover_intervals(pairs, trans, fids)
    truth = cohort["crossover"]
    assert rec["no_crossover"] == pytest.approx(truth["no_crossover"], abs=0.04)
    assert np.max(np.abs(rec["interval_masses"] - truth["interval_masses"])) < 0.03
    assert rec["no_crossover"] + rec["interval_masses"].sum() == pytest.approx(1.0)


def test_confident_copy_calls():
    lik = np.array([[0.9, 0.1, 0.0], [0.5, 0.4, 0.1], [np.nan] * 3, [0.0, 0.2, 0.8], [0.0, 0.25, 0.75]])
    cc = pc.confident_copy_calls(lik, [True, True, False, True, True], min_probability=0.72, min_ratio=3.0)
    assert cc.tolist() == [0, -1, -1, 2, 2]
    cc = pc.confident_copy_calls(lik, None, min_probability=0.8, min_ratio=3.5)
    assert cc.tolist() == [0, -1, -1, 2, -1]


def _brute_force_count(catalog, mc, pc_, kids):
    def ok_parent(pair, cc):
        return all(int(pair[0][l]) + int(pair[1][l]) == cc[l] for l in range(len(cc)) if cc[l] >= 0)

    dips = [(a, b) for a, b in itertools.combinations_with_replacement(catalog, 2)]
    n = 0
    for m in dips:
        if not ok_parent(m, mc):
            continue
        for p in dips:
            if not ok_parent(p, pc_):
                continue
            good = True
            for k in kids:
                if not any(all(int(gm[l]) + int(gp[l]) == k[l] for l in range(len(k)) if k[l] >= 0)
                           for gm in pc.gamete_sequences(*m, 1) for gp in pc.gamete_sequences(*p, 1)):
                    good = False
                    break
            n += good
    return n


def test_structural_identifiability_matches_brute_force():
    rng = np.random.default_rng(11)
    L = 6
    catalog = sorted({"".join(rng.choice(["0", "1"], size=L)) for _ in range(12)})
    n_ident = n_amb = 0
    for trial in range(60):
        m = tuple(sorted(rng.choice(catalog, size=2)))
        p = tuple(sorted(rng.choice(catalog, size=2)))

        def obs(copy):
            copy = np.array(copy)
            mask = rng.random(L) < 0.3
            copy[mask] = -1
            return copy

        mc = obs([int(m[0][l]) + int(m[1][l]) for l in range(L)])
        pcc = obs([int(p[0][l]) + int(p[1][l]) for l in range(L)])
        kids = []
        for _ in range(int(rng.integers(0, 3))):
            gm = pc.gamete_sequences(*m, 1)[int(rng.integers(0, len(pc.gamete_sequences(*m, 1))))]
            gp = pc.gamete_sequences(*p, 1)[int(rng.integers(0, len(pc.gamete_sequences(*p, 1))))]
            kids.append(obs([int(a) + int(b) for a, b in zip(gm, gp)]))
        expected = _brute_force_count(catalog, mc, pcc, kids)
        label, n, states = pc.structural_identifiability(catalog, mc, pcc, kids, return_states=True)
        assert n == expected
        assert label == ("IDENTIFIABLE" if expected == 1 else "AMBIGUOUS")
        lab2, n2 = pc.structural_identifiability(catalog, mc, pcc, kids)
        assert lab2 == label and n2 == min(expected, 2)
        n_ident += label == "IDENTIFIABLE"
        n_amb += label == "AMBIGUOUS"
    assert n_ident > 0 and n_amb > 0


def test_core_source_is_standalone(tmp_path):
    from omicverse.genetics._pedigree import pedigree_core_source

    path = tmp_path / "pedigree_core.py"
    text = pedigree_core_source(path)
    assert "import omicverse" not in text and "from omicverse" not in text and "from ." not in text
    spec = importlib.util.spec_from_file_location("vendored_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.structural_identifiability(["00", "11"], np.array([0, 0]), np.array([2, 2]))[0] == "IDENTIFIABLE"


def test_gamete_distribution():
    seqs, p = pc.gamete_distribution("000", "111", 0.6, [0.3, 0.1])
    d = dict(zip(seqs, p))
    assert d["000"] == pytest.approx(0.3) and d["111"] == pytest.approx(0.3)
    assert d["011"] == pytest.approx(0.15) and d["100"] == pytest.approx(0.15)
    assert d["001"] == pytest.approx(0.05) and d["110"] == pytest.approx(0.05)
    assert p.sum() == pytest.approx(1.0)
    # identical homologues: everything merges; sequences outside any catalog work
    seqs, p = pc.gamete_distribution("0101", "0101", 0.5, [0.2, 0.2, 0.1])
    assert seqs == ["0101"] and p[0] == pytest.approx(1.0)
    # consistent with the EM model of fit_crossover_intervals
    sim_rng = np.random.default_rng(0)
    m = np.array([0.5, 0.2, 0.2, 0.1])
    pairs, trans = [], []
    for _ in range(4000):
        h1, h2 = "0000", "1111"
        seqs, p = pc.gamete_distribution(h1, h2, m[0], m[1:])
        trans.append(seqs[sim_rng.choice(len(seqs), p=p)])
        pairs.append((h1, h2))
    rec = pc.fit_crossover_intervals(pairs, trans, concentrations=(0.01,))
    assert rec["no_crossover"] == pytest.approx(0.5, abs=0.03)
    assert np.allclose(rec["interval_masses"], m[1:], atol=0.03)


def test_genotype_likelihood_arrays():
    rows = [("s1", "L1", "CALLED", "0.9", "0.1", "0"), ("s1", "L2", "NO_CALL", "", "", ""),
            ("c1", "L2", "CALLED", "0", "0.2", "0.8")]
    out = pc.genotype_likelihood_arrays(*zip(*rows), loci_order=["L1", "L2"])
    lik, called = out["s1"]
    assert called.tolist() == [True, False] and np.isnan(lik[1]).all()
    lik, called = out["c1"]
    assert called.tolist() == [False, True] and lik[1].tolist() == [0.0, 0.2, 0.8]
    cc = pc.confident_copy_calls(lik, called, min_probability=0.72, min_ratio=3.0)
    assert cc.tolist() == [-1, 2]


def test_offspring_outcome_probability():
    rec = {"no_crossover": 0.6, "interval_masses": np.array([0.3, 0.1])}
    # outcome = child receives allele at locus 0 from both parents
    f = lambda gm, gp: float(gm[0] == "1" and gp[0] == "1")
    q = pc.offspring_outcome_probability(("100", "000"), ("111", "011"), f, rec, rec)
    assert q == pytest.approx(0.25)
    # brute-force Monte Carlo agreement for a logistic penetrance and sequences outside any catalog
    expit = lambda z: 1 / (1 + math.exp(-z))
    pen = lambda gm, gp: expit(-2 + 1.5 * int(gm[2]) + 0.7 * int(gp[1]) + 1.0 * int(gm[0]) * int(gp[2]))
    m, p = ("101", "010"), ("011", "110")
    exact = pc.offspring_outcome_probability(m, p, pen, rec, rec)
    gm, wm = pc.gamete_distribution(*m, rec["no_crossover"], rec["interval_masses"])
    gp, wp = pc.gamete_distribution(*p, rec["no_crossover"], rec["interval_masses"])
    brute = sum(a * b * pen(x, y) for x, a in zip(gm, wm) for y, b in zip(gp, wp))
    assert exact == pytest.approx(brute)
    assert 0 < exact < 1


# ---------------------------------------------------------------------------
# unphased founders: diplotype EM over genotype likelihoods + NO_CALL model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mnar_cohort():
    return pc.simulate_family_cohort(n_families=2000, n_loci=8, n_haplotypes=16, seed=11,
                                     second_phase_prob=0.06, no_call_rate=0.12,
                                     no_call_mechanism="genotype")


def _tv_truth(sim, cat, freq):
    truth = dict(zip(sim["catalog"], sim["true_population_freq"]))
    est = dict(zip(cat, freq))
    return 0.5 * sum(abs(truth.get(h, 0) - est.get(h, 0)) for h in set(truth) | set(est))


def test_em_phased_only_matches_counting(cohort):
    rows, w = _validated(cohort)
    cat, f = pc.haplotype_frequencies([p["hap_a"] for p in rows], [p["hap_b"] for p in rows], w)
    em = pc.haplotype_frequencies_em([None] * len(rows), w, catalog=cat,
                                     phased=[(p["hap_a"], p["hap_b"]) for p in rows])
    assert np.allclose(em["frequencies"], f, atol=1e-10)


def test_simulator_assay_defaults(cohort):
    p = cohort["people"][0]
    assert p["called"].all() and (p["dosage"] >= 0).all()
    assert p["genotype_likelihood"].shape == (10, 3)


def test_em_unphased_founders_beat_anchor_counting(mnar_cohort):
    sim = mnar_cohort
    fam = {f["family_id"]: f for f in sim["families"]}
    people = sim["people"]
    anchors = [p for p in people if fam[p["family_id"]]["validated"]]
    w12 = pc.two_phase_weights([fam[p["family_id"]]["first_phase_prob"] for p in anchors],
                               [fam[p["family_id"]]["second_phase_prob"] for p in anchors])
    cat, f_anchor = pc.haplotype_frequencies([p["hap_a"] for p in anchors], [p["hap_b"] for p in anchors], w12)
    w1 = pc.two_phase_weights([fam[p["family_id"]]["first_phase_prob"] for p in people])
    phased = [(p["hap_a"], p["hap_b"]) if fam[p["family_id"]]["validated"] else None for p in people]
    gl = [p["genotype_likelihood"] for p in people]
    em_mcar = pc.haplotype_frequencies_em(gl, w1, catalog=cat, phased=phased, missingness="mcar")
    em_mnar = pc.haplotype_frequencies_em(gl, w1, catalog=cat, phased=phased, missingness="genotype")
    tv_anchor = _tv_truth(sim, cat, f_anchor)
    tv_mcar = _tv_truth(sim, cat, em_mcar["frequencies"])
    tv_mnar = _tv_truth(sim, cat, em_mnar["frequencies"])
    assert tv_mcar < 0.8 * tv_anchor
    assert tv_mnar < tv_mcar
    par = em_mnar["missingness"].params
    assert par["het"] == pytest.approx(1.5, abs=0.4)       # simulated heterozygote log-odds
    assert par["neighbour"] == pytest.approx(1.0, abs=0.4)  # simulated neighbour log-odds
    assert np.isclose(em_mnar["frequencies"].sum(), 1.0)
    assert em_mnar["posterior"].shape[0] == len(em_mnar["unphased_index"])
    assert np.allclose(em_mnar["posterior"].sum(axis=1), 1.0)


def test_genotype_input_formats_agree():
    cat = ["000", "011", "101", "110"]
    dosage = [np.array([0, 1, 1]), np.array([1, -1, 1]), np.array([0, 2, 2])]
    lik_rows = []
    for d in dosage:
        lk = np.full((3, 3), 0.0)
        lk[np.arange(3), np.maximum(d, 0)] = 1.0
        lk[d < 0] = np.nan
        lik_rows.append(lk)
    tuples = [(lk, np.isfinite(lk).all(axis=1)) for lk in lik_rows]
    a = pc.haplotype_frequencies_em(dosage, catalog=cat, missingness="mcar")
    b = pc.haplotype_frequencies_em(lik_rows, catalog=cat, missingness="mcar")
    c = pc.haplotype_frequencies_em(tuples, catalog=cat, missingness="mcar")
    assert np.allclose(a["frequencies"], b["frequencies"]) and np.allclose(b["frequencies"], c["frequencies"])
    # a genotype no catalog diplotype can explain is reported, not silently used
    bad = pc.haplotype_frequencies_em([np.array([2, 0, 0])] + dosage, catalog=cat, missingness="mcar")
    assert bad["unresolved"] == [0]


def test_no_call_model_mcar_vs_genotype():
    m = pc.NoCallModel(4, features=("genotype",))
    assert m.n_params == 3
    called = np.array([[True, False, True, True]])
    le = m.log_evidence(called)
    assert le.shape == (1, 4, 3)
    assert np.allclose(np.exp(le[0, 1]), 0.5) and np.allclose(np.exp(le[0, 0]), 0.5)
    with pytest.raises(ValueError):
        pc.NoCallModel(4, features=("depth",))


def test_fit_prior_with_unphased_founders(mnar_cohort):
    sim = mnar_cohort
    fam = {f["family_id"]: f for f in sim["families"]}
    people = sim["people"]
    val = [fam[p["family_id"]]["validated"] for p in people]
    w1 = pc.two_phase_weights([fam[p["family_id"]]["first_phase_prob"] for p in people])
    model = pc.fit_haplotype_prior([p["hap_a"] if v else None for p, v in zip(people, val)],
                                   [p["hap_b"] if v else None for p, v in zip(people, val)],
                                   np.array([p["x"] for p in people]), [p["family_id"] for p in people],
                                   [p["group"] for p in people], w1,
                                   genotypes=[(p["genotype_likelihood"], p["called"]) for p in people],
                                   max_components=2, bases=("constant", "linear"), penalties=(1.0,),
                                   concentrations=(1.0,), n_starts=2)
    sel = model.selection
    assert sel["n_unphased"] == sum(not v for v in val)
    assert sel["n_phased"] == sum(val)
    assert model.missingness is not None
    assert np.isclose(model.population_frequencies.sum(), 1.0)
    p = model.haplotype_probs(np.array([[0.3, 0.3, 0.4]]), "G1")
    assert np.allclose(p.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# combining phased anchors (two-phase weights) with unphased founders
# (first-phase weights): EM checked against the design-based anchors
# ---------------------------------------------------------------------------
def _combined_inputs(sim, corrupt_unphased=False):
    fam = {f["family_id"]: f for f in sim["families"]}
    people = sim["people"]
    val = np.array([fam[p["family_id"]]["validated"] for p in people])
    pi1 = [fam[p["family_id"]]["first_phase_prob"] for p in people]
    pi2 = [fam[p["family_id"]]["second_phase_prob"] for p in people]
    w1 = pc.two_phase_weights(pi1)
    w12 = np.where(val, pc.two_phase_weights(pi1, pi2, normalize=False), np.nan)
    gl = []
    for p, v in zip(people, val):
        g = p["genotype_likelihood"].copy()
        if corrupt_unphased and not v:
            g[:4] = g[:4, ::-1]          # the unphased founders' assay reports the other allele
        gl.append((g, p["called"]))
    args = ([p["hap_a"] if v else None for p, v in zip(people, val)],
            [p["hap_b"] if v else None for p, v in zip(people, val)],
            np.array([p["x"] for p in people]), [p["family_id"] for p in people],
            [p["group"] for p in people], w1)
    kw = dict(genotypes=gl, anchor_weights=w12, max_components=2, bases=("constant",),
              penalties=(1.0,), concentrations=(1.0,), n_starts=1, em_rounds=0)
    return args, kw, val, people, w12


def test_combine_auto_keeps_em_when_consistent_and_falls_back_when_not(mnar_cohort):
    sim = mnar_cohort
    args, kw, val, people, w12 = _combined_inputs(sim)
    m = pc.fit_haplotype_prior(*args, **kw)
    c = m.selection["combine"]
    assert c["used"] == "em" and not c["reject_em"]
    tv_em = _tv_truth(sim, m.catalog, m.population_frequencies)
    # anchors-only (design-based) reference
    ref = pc.fit_haplotype_prior(*args, **dict(kw, combine="anchors"))
    assert ref.selection["combine"]["used"] == "anchors"
    tv_anchor = _tv_truth(sim, ref.catalog, ref.population_frequencies)
    assert tv_em < tv_anchor
    # anchors-only equals the phased-only path with the two-phase weights
    idx = np.flatnonzero(val)
    old = pc.fit_haplotype_prior([people[i]["hap_a"] for i in idx], [people[i]["hap_b"] for i in idx],
                                 args[2][idx], [args[3][i] for i in idx], [args[4][i] for i in idx], w12[idx],
                                 max_components=2, bases=("constant",), penalties=(1.0,),
                                 concentrations=(1.0,), n_starts=1)
    assert np.allclose(old.population_frequencies, ref.population_frequencies)
    # biased evidence for the unphased founders: the EM is rejected, anchors are used
    args_b, kw_b, *_ = _combined_inputs(sim, corrupt_unphased=True)
    mb = pc.fit_haplotype_prior(*args_b, **kw_b)
    cb = mb.selection["combine"]
    assert cb["used"] == "anchors" and cb["reject_em"]
    assert cb["tv_em_vs_anchors"] > cb["tv_anchor_bootstrap_crit"]
    assert np.allclose(mb.population_frequencies, ref.population_frequencies)
    with pytest.raises(ValueError):
        pc.fit_haplotype_prior(*args, **dict(kw, combine="nope"))


def test_mixed_founders_without_anchor_weights_warn(mnar_cohort):
    args, kw, *_ = _combined_inputs(mnar_cohort)
    kw = dict(kw); kw.pop("anchor_weights")
    with pytest.warns(UserWarning, match="anchor_weights"):
        m = pc.fit_haplotype_prior(*args, **kw)
    assert m.selection["combine"]["used"] == "em"
