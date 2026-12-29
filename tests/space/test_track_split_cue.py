"""Divisions without a mitotic cue (rod-shaped bacteria) and the growth QC report.

A synthetic micro-colony: rods elongate to twice their birth length and split in
the middle into two touching daughters, with no rounding and no brightening, so
the mammalian mitotic cue is absent. Ground truth is built, not borrowed.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from omicverse.space.track import track_lineage


def _capsule(lab, cx, cy, ang, length, width, lid):
    H, W = lab.shape
    r = width / 2.0
    half = max(length / 2.0 - r, 0.0)
    yy, xx = np.mgrid[0:H, 0:W]
    u = np.clip((xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang), -half, half)
    m = (xx - cx - u * np.cos(ang)) ** 2 + (yy - cy - u * np.sin(ang)) ** 2 <= r * r
    lab[m & (lab == 0)] = lid


def _colony(seed=0, T=100, H=260, W=260, L0=22.0, width=10.0):
    rng = np.random.default_rng(seed)
    cells, truth = [], []
    for k, (x, y) in enumerate([(70, 70), (190, 80), (80, 190), (190, 190)]):
        cyc = int(rng.integers(38, 46))
        cells.append(dict(x=x, y=y, ang=rng.uniform(0, np.pi), born=-int(rng.integers(0, cyc - 4)),
                          cyc=cyc, gen=0, alive=True))
    labels = np.zeros((T, H, W), np.int32)
    movie = np.full((T, H, W), 120.0, np.float32)
    for t in range(T):
        for c in [c for c in cells if c["alive"]]:
            age = t - c["born"]
            c["L"] = L0 * 2 ** (min(age, c["cyc"]) / c["cyc"])
            if age >= c["cyc"]:
                truth.append(dict(frame=t - 1, x=c["x"], y=c["y"], generation=c["gen"]))
                c["alive"] = False
                for s in (-1, 1):
                    off = s * c["L"] / 4.0
                    cells.append(dict(x=c["x"] + off * np.cos(c["ang"]),
                                      y=c["y"] + off * np.sin(c["ang"]),
                                      ang=c["ang"] + s * 0.1, born=t, gen=c["gen"] + 1,
                                      cyc=int(rng.integers(38, 46)), alive=True, L=L0,
                                      dirx=s * np.cos(c["ang"]), diry=s * np.sin(c["ang"])))
        lid = 1
        for c in cells:
            if not c["alive"]:
                continue
            if t - c["born"] < 6 and "dirx" in c:     # daughters slide apart
                c["x"] += 0.8 * c["dirx"]
                c["y"] += 0.8 * c["diry"]
            c["x"] = float(np.clip(c["x"] + rng.normal(0, 0.2), 15, W - 15))
            c["y"] = float(np.clip(c["y"] + rng.normal(0, 0.2), 15, H - 15))
            _capsule(labels[t], c["x"], c["y"], c["ang"], c["L"], width, lid)
            lid += 1
        movie[t][labels[t] > 0] = 60.0                 # phase-dark, no mitotic brightening
    movie += rng.normal(0, 3, movie.shape).astype(np.float32)
    return movie, labels, pd.DataFrame(truth)


def _hits(pred, truth, ft=5, dx=20.0):
    P = pred[["frame", "x", "y"]].values.astype(float)
    Q = truth[["frame", "x", "y"]].values.astype(float)
    if len(P) == 0 or len(Q) == 0:
        return 0
    dt = np.abs(P[:, None, 0] - Q[None, :, 0])
    dd = np.hypot(P[:, None, 1] - Q[None, :, 1], P[:, None, 2] - Q[None, :, 2])
    C = np.where((dt <= ft) & (dd <= dx), dd / dx + dt / ft, 1e6)
    r, c = linear_sum_assignment(C)
    return int((C[r, c] < 1e6).sum())


@pytest.fixture(scope="module")
def colony():
    return _colony()


def test_mitotic_cue_alone_underdetects_and_is_flagged(colony):
    movie, labels, truth = colony
    res = track_lineage(labels, movie, signal=None, verbose=False, division_cue="mitotic")
    rep = res["report"]
    assert rep["division_cue"] == "mitotic"
    assert rep["expected_divisions_from_growth"] >= 0.8 * len(truth)
    # without a brightness cue the daughters are explained as new cells instead
    if len(res["divisions"]) < 0.7 * rep["expected_divisions_from_growth"]:
        assert any("under-detection" in w for w in rep["warnings"])
        assert rep["split_events_not_called"] > 0


def test_auto_cue_recovers_divisions_from_split_topology(colony):
    movie, labels, truth = colony
    res = track_lineage(labels, movie, signal=None, verbose=False)
    dv, rep = res["divisions"], res["report"]
    hits = _hits(dv, truth)
    assert hits >= 0.85 * len(truth), (hits, len(truth), rep)
    assert len(dv) <= len(truth) + 2
    assert rep["division_ratio"] is not None and 0.8 <= rep["division_ratio"] <= 1.25
    assert not any("under-detection" in w for w in rep["warnings"])
    assert len(res["founders"]) == 4


def test_division_cue_validation(colony):
    movie, labels, _ = colony
    with pytest.raises(ValueError):
        track_lineage(labels[:20], movie[:20], signal=None, verbose=False, division_cue="x")
