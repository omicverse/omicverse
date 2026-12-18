"""FSC between two maps, and between a model's calculated map and a half map.

This is the whole point of the item: the model is refined into half map 1 and
scored against half map 2. FSC_work (vs the map it saw) rising while FSC_free
(vs the map it did not) falls is overfitting, and it is the field's own
cross-validation, not a threshold anyone here chose.
"""
import numpy as np, mrcfile

def read(p):
    with mrcfile.open(p, permissive=True) as m:
        d = np.asarray(m.data, dtype=np.float32)
        vx = float(m.voxel_size.x)
        org = np.array([m.header.origin.x, m.header.origin.y, m.header.origin.z], float)
        # nstart matters when origin is zero, as it usually is for EMDB maps
        ns = np.array([m.header.nxstart, m.header.nystart, m.header.nzstart], float)
        if not org.any(): org = ns * vx
    return d, vx, org

def shells(shape, vx):
    """|s| in 1/A for each voxel of an rfft grid, and integer shell indices."""
    nz, ny, nx = shape
    fz = np.fft.fftfreq(nz, d=vx)[:, None, None]
    fy = np.fft.fftfreq(ny, d=vx)[None, :, None]
    fx = np.fft.rfftfreq(nx, d=vx)[None, None, :]
    s = np.sqrt(fz**2 + fy**2 + fx**2)
    step = 1.0 / (max(shape) * vx)
    return s, np.minimum((s / step).astype(np.int32), max(shape) // 2)

def fsc(a, b, vx, nbins=None):
    """Fourier shell correlation. Returns (resolution_A, fsc) per shell."""
    A = np.fft.rfftn(a); B = np.fft.rfftn(b)
    s, idx = shells(a.shape, vx)
    n = idx.max() + 1
    num = np.bincount(idx.ravel(), weights=(A * np.conj(B)).real.ravel(), minlength=n)
    da  = np.bincount(idx.ravel(), weights=(np.abs(A)**2).ravel(), minlength=n)
    db  = np.bincount(idx.ravel(), weights=(np.abs(B)**2).ravel(), minlength=n)
    cnt = np.bincount(idx.ravel(), minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / np.sqrt(da * db)
    smean = np.bincount(idx.ravel(), weights=s.ravel(), minlength=n) / np.maximum(cnt, 1)
    keep = (cnt > 0) & (smean > 0)
    return 1.0 / smean[keep], np.nan_to_num(c[keep])

def cutoff(res, c, level):
    """First resolution at which fsc drops below `level`, linearly interpolated."""
    o = np.argsort(-res)                      # low resolution first
    r, y = res[o], c[o]
    for i in range(1, len(r)):
        if y[i] < level <= y[i-1]:
            t = (y[i-1] - level) / max(y[i-1] - y[i], 1e-9)
            return float(r[i-1] + t * (r[i] - r[i-1]))
    return float(r[-1])

def model_map(coords, weights, shape, vx, origin, bfac=50.0):
    """A calculated map from atom positions: Gaussian smearing on the grid.

    Not a crystallographic structure factor calculation -- a real-space
    Gaussian of width set by `bfac`, which is what a map-model FSC needs and
    what MDFF's own force uses. Vectorised: no per-atom Python loop.
    """
    sig = np.sqrt(bfac / (8 * np.pi**2)) + 0.6 * vx
    g = np.zeros(shape, np.float32)
    rad = int(np.ceil(3 * sig / vx))
    ijk = np.round((coords - origin) / vx).astype(np.int64)[:, ::-1]   # xyz -> zyx
    off = np.arange(-rad, rad + 1)
    OZ, OY, OX = np.meshgrid(off, off, off, indexing="ij")
    d2 = (OZ**2 + OY**2 + OX**2).astype(np.float32) * vx**2
    kern = np.exp(-d2 / (2 * sig**2)).ravel()
    oz, oy, ox = OZ.ravel(), OY.ravel(), OX.ravel()
    nz, ny, nx = shape
    for k in range(len(kern)):                 # ~(2r+1)^3 vector ops, not per atom
        z = ijk[:, 0] + oz[k]; y = ijk[:, 1] + oy[k]; x = ijk[:, 2] + ox[k]
        m = (z >= 0) & (z < nz) & (y >= 0) & (y < ny) & (x >= 0) & (x < nx)
        if m.any():
            np.add.at(g, (z[m], y[m], x[m]), (weights[m] * kern[k]).astype(np.float32))
    return g
