"""``ov.space.geom.match_cells`` on synthetic two-round imaging of one section.

Ground truth is built, not borrowed: cells are placed with a minimum spacing,
the second round sees them through a similarity transform, a smooth
non-rigid deformation, centroid noise, partial overlap, and independent
segmentation dropout plus spurious detections on both sides.
"""
from __future__ import annotations

import numpy as np
import pytest

from omicverse.space._cellmatch import hematoxylin_channel, match_cells


def _cells(n, size, min_dist, rng):
    pts = []
    while len(pts) < n:
        p = rng.uniform(0, size, 2)
        if all(np.hypot(*(p - q)) >= min_dist for q in pts):
            pts.append(p)
    return np.array(pts)


def _scene(seed, *, theta=17.0, scale=1.04, flip=False, warp=6.0, noise=1.0,
           drop=0.08, extra=0.08):
    rng = np.random.default_rng(seed)
    tissue = _cells(700, 520, 12.0, rng)                       # the physical cells
    # round 1 (fixed): a 340 x 340 field
    in_f = np.all((tissue > 60) & (tissue < 400), axis=1)
    # round 2 (moving): an offset, larger field -> partial overlap
    in_m = np.all((tissue > 120) & (tissue < 520), axis=1)
    t = np.deg2rad(theta)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * scale
    if flip:
        R = R @ np.diag([1.0, -1.0])
    def to_moving(p):
        q = p @ R.T + np.array([-40.0, 25.0])
        # smooth deformation: low-frequency sinusoidal field
        q = q + warp * np.c_[np.sin(q[:, 1] / 90.0), np.cos(q[:, 0] / 110.0)]
        return q + rng.normal(0, noise, q.shape)
    keep_f = in_f & (rng.random(len(tissue)) > drop)
    keep_m = in_m & (rng.random(len(tissue)) > drop)
    fixed = tissue[keep_f] + rng.normal(0, noise, (keep_f.sum(), 2))
    moving = to_moving(tissue[keep_m])
    # spurious detections on each side
    fixed = np.vstack([fixed, rng.uniform(60, 400, (int(extra * len(fixed)), 2))])
    moving = np.vstack([moving, to_moving(rng.uniform(120, 520, (int(extra * len(moving)), 2)))])
    f_ids = np.r_[np.where(keep_f)[0], -1 - np.arange(len(fixed) - keep_f.sum())]
    m_ids = np.r_[np.where(keep_m)[0], -100000 - np.arange(len(moving) - keep_m.sum())]
    truth = set(np.where(keep_f & keep_m)[0])
    return fixed, moving, f_ids, m_ids, truth


def _prf(pairs, truth):
    correct = int((pairs.moving_id == pairs.fixed_id).sum())
    precision = correct / max(len(pairs), 1)
    recall = correct / max(len(truth), 1)
    return precision, recall


@pytest.mark.parametrize("seed,kw,floor", [
    (0, {}, (0.95, 0.90)),
    (1, {"theta": -63.0, "scale": 0.93}, (0.95, 0.90)),
    (2, {"flip": True, "theta": 140.0}, (0.95, 0.90)),
    # warp ~0.8 x the cell spacing: the documented limit of the point-only path
    # (centroids alone carry little; pass the images when the warp is large)
    (3, {"warp": 10.0, "noise": 1.5}, (0.85, 0.80)),
])
def test_recovers_correspondence(seed, kw, floor):
    fixed, moving, f_ids, m_ids, truth = _scene(seed, **kw)
    pairs = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids)
    p, r = _prf(pairs, truth)
    assert p >= floor[0] and r >= floor[1], (p, r)


def test_one_to_one_and_capped():
    fixed, moving, f_ids, m_ids, _ = _scene(4)
    pairs, info = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids,
                              return_info=True)
    assert pairs.moving_id.is_unique and pairs.fixed_id.is_unique
    assert (pairs.distance <= info["max_distance"]).all()


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        match_cells(np.zeros((5, 3)), np.zeros((5, 2)))


def test_hematoxylin_channel_marks_nuclei():
    img = np.full((20, 20, 3), 235, dtype=np.uint8)           # pale background
    img[5:10, 5:10] = (60, 40, 140)                           # haematoxylin-blue nucleus
    h = hematoxylin_channel(img)
    assert h.shape == (20, 20)
    assert h[7, 7] > 0.8 and h[15, 15] < 0.2


def _tissue_images(seed=0, theta=33.0, warp=12.0):
    """A nuclear-like image pair: fixed crop of a 'section', moving = rotated,
    shifted, smoothly warped, larger field. Returns images and a ground-truth
    fixed->moving mapping."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    S = 520
    nuc = np.zeros((S, S))
    pts = _cells(1100, S, 12.0, rng)
    nuc[pts[:, 1].astype(int), pts[:, 0].astype(int)] = 1.0
    nuc = ndimage.gaussian_filter(nuc, 2.5)
    nuc *= 0.5 + ndimage.gaussian_filter(rng.random((S, S)), 30) * 2  # tissue density
    t = np.deg2rad(theta)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def fixed_to_section(p):                  # fixed crop origin (90, 90)
        return p + 90.0

    def section_to_moving(p):                 # rotate about centre, shift, warp
        q = (p - S / 2) @ R.T + np.array([230.0, 230.0])
        return q + warp * np.c_[np.sin(q[:, 1] / 80.0), np.cos(q[:, 0] / 95.0)]

    fixed = nuc[90:430, 90:430]
    # moving image by inverse sampling on a dense grid
    yy, xx = np.mgrid[0:S, 0:S]
    sec = np.c_[xx.ravel(), yy.ravel()].astype(float)
    mov_pts = section_to_moving(sec)
    moving = np.zeros((460, 460))
    ok = (mov_pts[:, 0] >= 0) & (mov_pts[:, 0] < 459) & (mov_pts[:, 1] >= 0) & (mov_pts[:, 1] < 459)
    mi = np.round(mov_pts[ok]).astype(int)
    np.maximum.at(moving, (mi[:, 1], mi[:, 0]), nuc.ravel()[ok])
    moving = ndimage.grey_closing(moving, size=3)
    truth = lambda p: section_to_moving(fixed_to_section(np.asarray(p, float)))  # noqa: E731
    return fixed, moving, truth


def test_register_images_recovers_rotation_and_warp():
    from omicverse.space._imreg import register_images

    fixed, moving, truth = _tissue_images()
    mapping, info = register_images(fixed, moving, return_info=True)
    rng = np.random.default_rng(1)
    p = rng.uniform(40, 300, (200, 2))
    err = np.linalg.norm(mapping(p) - truth(p), axis=1)
    assert np.median(err) < 2.0, (np.median(err), info["rotation"])
    assert np.mean(err < 5.0) > 0.9


def test_report_points_path():
    fixed, moving, f_ids, m_ids, truth = _scene(5)
    pairs, info = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids,
                              return_info=True)
    rep = info["report"]
    assert rep["path"] == "points"
    assert rep["n_matched"] == len(pairs)
    assert rep["n_candidates"] >= rep["n_matched"] * 0.9
    assert 0.8 <= rep["matched_fraction"] <= 1.05
    assert rep["residual_quantiles"]["p90"] <= info["max_distance"] + 1e-9
    assert set(rep["timing"]) >= {"register", "assign", "total"}
    assert rep["warnings"] == []


def test_report_warns_when_the_cap_binds():
    """A cap far below the residual scale cuts true pairs: the report says so."""
    fixed, moving, f_ids, m_ids, truth = _scene(6, noise=2.0)
    pairs, info = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids,
                              max_distance=1.2, return_info=True)
    rep = info["report"]
    assert rep["n_gated_out"] > 0
    assert any("low recall" in w or "crowd the cap" in w for w in rep["warnings"]), rep


def _cells_and_images(seed=0, theta=33.0, warp=12.0, zoom=1.0):
    """Images of _tissue_images plus their cell centroids (ground truth by index)."""
    from scipy import ndimage

    fixed, moving, truth = _tissue_images(seed=seed, theta=theta, warp=warp)
    rng = np.random.default_rng(seed)
    S = 520
    pts = _cells(1100, S, 12.0, rng)            # same draw as inside _tissue_images
    f = pts - 90.0
    in_f = np.all((f > 3) & (f < 337), axis=1)
    m = truth(f)
    in_m = np.all((m > 3) & (m < 457), axis=1)
    keep = in_f & in_m
    fx, mx = f[in_f], m[in_m]
    f_ids, m_ids = np.where(in_f)[0], np.where(in_m)[0]
    if zoom != 1.0:
        fixed = ndimage.zoom(fixed, zoom, order=1)
        moving = ndimage.zoom(moving, zoom, order=1)
        fx, mx = fx * zoom, mx * zoom
    return fixed, moving, fx, mx, f_ids, m_ids, set(np.where(keep)[0])


def test_images_at_fine_sampling_use_working_resolution():
    """Twice-finer pixels (nuclei ~2x farther apart in px): registration runs at the
    working resolution, keeps accuracy, and reports in input units."""
    import time

    fixed, moving, fx, mx, f_ids, m_ids, truth = _cells_and_images(zoom=2.0)
    t = time.time()
    pairs, info = match_cells(fx, mx, fixed_ids=f_ids, moving_ids=m_ids, fixed_image=fixed,
                              moving_image=moving, return_info=True,
                              image_kwargs={"rotations": np.arange(0, 360, 8.0),
                                            "scales": [1.0], "allow_flip": False})
    dt = time.time() - t
    p, r = _prf(pairs, truth)
    assert p >= 0.95 and r >= 0.9, (p, r)
    assert info["work_scale"] > 1.4
    rep = info["report"]
    assert rep["path"] == "images" and rep["work_scale"] > 1.4
    # distances and the cap are in input pixels
    assert abs(rep["max_distance"] - info["max_distance"]) < 1e-6
    assert (pairs.distance <= info["max_distance"] + 1e-6).all()
    assert rep["timing"]["total"] <= dt + 1.0


# --- binding distance cap: adaptive gate, structured flag, overlap -------------
def test_adaptive_gate_recovers_pairs_cut_by_a_binding_cap():
    """Noisy centroids put residuals near the default cap (0.5 x spacing): the
    gate adapts to the residual scale of confident pairs and recovers true
    pairs without adding wrong ones."""
    fixed, moving, f_ids, m_ids, truth = _scene(7, noise=2.0)
    off, info_off = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids,
                                adaptive_gate=False, return_info=True)
    on, info_on = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids,
                              return_info=True)
    p0, r0 = _prf(off, truth)
    p1, r1 = _prf(on, truth)
    assert r1 >= r0 + 0.03, (r0, r1)
    assert p1 >= p0 - 0.01, (p0, p1)
    rep = info_on["report"]
    (b,) = rep["binding"]
    assert b["parameter"] == "max_distance" and b["action"] == "adapted"
    assert b["n_matched_after"] > b["n_matched_before"]
    assert rep["gate"]["adapted"] and rep["gate"]["final"] > rep["gate"]["initial"]
    assert rep["gate"]["final"] <= 0.75 * rep["spacing"] + 1e-9
    assert (on.distance <= info_on["max_distance"] + 1e-9).all()
    assert on.moving_id.is_unique and on.fixed_id.is_unique
    # with the gate off the same binding is reported, as kept
    (b0,) = info_off["report"]["binding"]
    assert b0["action"] == "kept" and b0["suggestion"]


def test_binding_flag_kept_for_an_explicit_cap():
    fixed, moving, f_ids, m_ids, _ = _scene(6, noise=2.0)
    pairs, info = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids,
                              max_distance=1.2, return_info=True)
    rep = info["report"]
    assert [b["action"] for b in rep["binding"]] == ["kept"]
    assert not rep["gate"]["adapted"] and info["max_distance"] == 1.2
    assert any("binding parameter max_distance" in w for w in rep["warnings"])


def test_no_binding_on_clean_data():
    fixed, moving, f_ids, m_ids, _ = _scene(0)
    _, info = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids, return_info=True)
    assert info["report"]["binding"] == [] and not info["report"]["gate"]["adapted"]


def test_overlap_counts_cells_without_a_partner():
    """In-overlap counts come from the other side's footprint, so cells whose
    partner was not segmented (20% dropout) are still counted."""
    fixed, moving, f_ids, m_ids, truth = _scene(1, drop=0.2)
    _, info = match_cells(fixed, moving, fixed_ids=f_ids, moving_ids=m_ids, return_info=True)
    rep = info["report"]
    rng = np.random.default_rng(1)
    tissue = _cells(700, 520, 12.0, rng)
    # real moving cells inside the fixed field (fixed field: 60..400 in tissue);
    # the report also counts the spurious detections there (8% of all cells)
    real = m_ids[m_ids >= 0]
    n_true = int(np.all((tissue[real] > 60) & (tissue[real] < 400), axis=1).sum())
    assert n_true <= rep["n_moving_in_overlap"] <= 1.15 * n_true, (rep["n_moving_in_overlap"], n_true)
    assert rep["n_moving_in_overlap"] > len(truth)


def test_work_scale_is_continuous():
    """A spacing 1.2x work_spacing is resampled (a step at 1.4x used to leave
    such fields at full resolution, several times slower)."""
    from omicverse.space._cellmatch import nn_spacing

    fixed, moving, fx, mx, f_ids, m_ids, truth = _cells_and_images()
    ws = nn_spacing(fx) / 1.2
    pairs, info = match_cells(fx, mx, fixed_ids=f_ids, moving_ids=m_ids, fixed_image=fixed,
                              moving_image=moving, return_info=True, work_spacing=ws,
                              image_kwargs={"rotations": np.arange(0, 360, 8.0),
                                            "scales": [1.0], "allow_flip": False,
                                            "local_affine": False})
    assert abs(info["work_scale"] - 1.2) < 1e-6
    p, r = _prf(pairs, truth)
    assert p >= 0.95 and r >= 0.85, (p, r)
