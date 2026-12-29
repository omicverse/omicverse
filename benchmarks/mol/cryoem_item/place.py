"""Global rigid-body placement of a model into a map, by exhaustive search.

No deposited coordinates are used. Rotations are sampled on a quasi-uniform
SO(3) grid; for each one the model's calculated map is cross-correlated with
the target by FFT, which searches every translation at once. The search runs on
a downsampled map, then the best few orientations are rescored finer.

This matters for the item: if v1's placement came from the answer, every later
round would be measuring a circle.
"""
import numpy as np

def downsample(d, f):
    nz, ny, nx = (np.array(d.shape) // f) * f
    return d[:nz, :ny, :nx].reshape(nz//f, f, ny//f, f, nx//f, f).mean(axis=(1, 3, 5))

def so3_grid(n):
    """n quasi-uniform rotation matrices (Shoemake, via a golden-ratio spiral)."""
    i = np.arange(n) + 0.5
    u1 = i / n
    gr = (np.sqrt(5) - 1) / 2
    u2 = (i * gr) % 1.0
    u3 = (i * gr * gr) % 1.0
    q = np.stack([np.sqrt(1-u1)*np.sin(2*np.pi*u2), np.sqrt(1-u1)*np.cos(2*np.pi*u2),
                  np.sqrt(u1)*np.sin(2*np.pi*u3),  np.sqrt(u1)*np.cos(2*np.pi*u3)], -1)
    w, x, y, z = q[:,3], q[:,0], q[:,1], q[:,2]
    R = np.empty((n,3,3))
    R[:,0,0]=1-2*(y*y+z*z); R[:,0,1]=2*(x*y-z*w); R[:,0,2]=2*(x*z+y*w)
    R[:,1,0]=2*(x*y+z*w);   R[:,1,1]=1-2*(x*x+z*z); R[:,1,2]=2*(y*z-x*w)
    R[:,2,0]=2*(x*z-y*w);   R[:,2,1]=2*(y*z+x*w); R[:,2,2]=1-2*(x*x+y*y)
    return R

def splat(coords, w, shape, vx, origin, sig):
    """Calculated map, vectorised over atoms (no per-atom Python loop)."""
    g = np.zeros(shape, np.float32)
    rad = max(1, int(np.ceil(2.5*sig/vx)))
    ijk = np.round((coords-origin)/vx).astype(np.int64)[:, ::-1]
    off = np.arange(-rad, rad+1)
    OZ,OY,OX = np.meshgrid(off,off,off,indexing="ij")
    kern = np.exp(-((OZ**2+OY**2+OX**2)*vx**2)/(2*sig**2)).ravel()
    oz,oy,ox = OZ.ravel(),OY.ravel(),OX.ravel()
    nz,ny,nx = shape
    for k in np.argsort(-kern):
        if kern[k] < 0.02: break
        z,y,x = ijk[:,0]+oz[k], ijk[:,1]+oy[k], ijk[:,2]+ox[k]
        m = (z>=0)&(z<nz)&(y>=0)&(y<ny)&(x>=0)&(x<nx)
        if m.any(): np.add.at(g,(z[m],y[m],x[m]),(w[m]*kern[k]).astype(np.float32))
    return g

def _norm(a):
    a = a - a.mean()
    s = a.std()
    return a/s if s > 0 else a

def search(target, vx, origin, coords, weights, n_rot=600, bin_f=4, sig=3.0, top=8):
    """Returns (R, t, score) best-first. t is the translation in A, applied after
    rotating about the model's own centroid."""
    T = downsample(target, bin_f); bv = vx*bin_f
    Tn = _norm(T.astype(np.float64))
    FT = np.fft.rfftn(Tn)
    cen = coords.mean(0)
    C = coords - cen
    out = []
    for R in so3_grid(n_rot):
        m = splat(C@R.T + (np.array(T.shape)[::-1]*bv/2.0), weights, T.shape, bv,
                  np.zeros(3), sig)
        if m.max() <= 0: continue
        cc = np.fft.irfftn(FT*np.conj(np.fft.rfftn(_norm(m.astype(np.float64)))), T.shape)
        k = int(np.argmax(cc)); z,y,x = np.unravel_index(k, T.shape)
        # a peak at (z,y,x) means shifting the model by +(x,y,z)*bv
        sh = np.array([x,y,z], float)*bv
        sh -= np.round(sh/(np.array(T.shape)[::-1]*bv))*(np.array(T.shape)[::-1]*bv)
        t = origin + np.array(T.shape)[::-1]*bv/2.0 + sh - cen@R.T - cen + cen
        out.append((float(cc.flat[k]/cc.size), R, origin + np.array(T.shape)[::-1]*bv/2.0 + sh))
    out.sort(key=lambda q: -q[0])
    return [(R, t, s) for s, R, t in out[:top]], cen
