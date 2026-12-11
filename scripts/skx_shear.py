"""Can a skyrmion lattice lower its energy by aligning the internal directors (A-C core shift = axis of the zero pair) and shearing?
Box: T1 = L a1, T2 = L a2 + m a1 (L = 54, 3 x 3 skyrmions of spacing 18; m a multiple of 3 keeps the three sublattices periodic).
m = 0 is the hexagonal skyrmion lattice; m != 0 is a simple shear of the same area, gamma = m / (L sqrt3/2), whose traceless part is a pure shear
of size gamma/2 (an E2 strain).  For each m and P the lowest of several seeds is kept: symmetric start, three-sublattice pattern (rot120),
and uniform shift along 0, 60, ..., 300 degrees (ferro).
  E_ferro(gamma) = E0 - sigma gamma + C gamma^2 / 2   ->   gain from shearing  sigma^2 / 2C,   compared with  E_ferro(0) - E_rot(0).
Run from scripts/ ; writes data/skx_shear.csv"""
import numpy as np, os, sys, csv
from multiprocessing import Pool
from dmi_relax import a1, a2, NB
import skx_lattice as sl
sl.K = 3
from skx_lattice import RectModel, measure, D
os.makedirs('data', exist_ok=True)
L = 54
FIELDS = {0.25: (0.0, -0.04, -0.08), 0.35: (0.0, -0.04, -0.08, -0.10)}
MS = (-6, -3, 0, 3, 6)
SEEDS = ['symmetric', 'rot120'] + [f'ferro{a}' for a in (0, 60, 120, 180, 240, 300)]


class ShearModel(RectModel):
    def __init__(self, m, J, d, h):
        super().__init__(L, L, J, d, h)
        self.m = m; I, Jx = np.meshgrid(np.arange(L), np.arange(L), indexing='ij'); self.B = np.array([L * a1, L * a2 + m * a1])
        nbr = []
        for di, dj in NB:
            j2 = Jx + dj; wrap = np.floor_divide(j2, L); i2 = (I + di - m * wrap) % L; j2 = j2 % L; nbr.append((i2 * L + j2).ravel())
        self.nbr = nbr

    def grad(self, S):
        Sf = S.reshape(-1, 3); g = np.zeros_like(Sf)
        for nb, Jb, Db in zip(self.nbr, self.Jn, self.Dn):
            Sn = Sf[nb]; g += Jb.reshape(-1, 1) * Sn + np.cross(Sn, Db.reshape(-1, 3))
        g = g.reshape(S.shape); g[..., 2] -= self.h; return g

    def centres(self):
        return np.array([(i + 0.5) / 3 * self.B[0] + (j + 0.5) / 3 * self.B[1] for i in range(3) for j in range(3)])


def build(M, kind):
    """seed: skyrmions at the centres; A and C cores displaced by +-shift/2"""
    sig = np.array([1., -1., 1.])[M.sub][..., None]; S = np.zeros(M.pos.shape[:2] + (3,)); cen = M.centres(); idx = [(i, j) for i in range(3) for j in range(3)]
    for s, w in ((0, 0.5), (1, 0.0), (2, -0.5)):
        best = np.full(M.pos.shape[:2], 1e9); vec = np.zeros(M.pos.shape)
        for (i, j), cc in zip(idx, cen):
            if kind == 'symmetric': off = np.zeros(2)
            elif kind == 'rot120': a = np.radians(120 * ((i - j) % 3)); off = w * np.array([np.cos(a), np.sin(a)])
            else: a = np.radians(float(kind[5:])); off = w * np.array([np.cos(a), np.sin(a)])
            dp = M.minimg(M.pos - cc - off); r = np.hypot(dp[..., 0], dp[..., 1]); mm = r < best; best[mm] = r[mm]; vec[mm] = dp[mm]
        th = 2 * np.arctan2(4.5, best) * np.clip(1.6 - best / 9.0, 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); mm = M.sub == s; S[mm] = (sig * n)[mm]
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def chain(a):
    h, m, kind = a; S = None; out = []
    for P in FIELDS[h]:
        M = ShearModel(m, (1., 1., (1 - P) / 2), D, h)
        if S is None: S = build(M, kind)
        S = M.relax(S, sweeps=15000, tol=1e-12); sk = measure(M, S); sh = np.array([x['shift'] for x in sk]); ang = np.degrees(np.arctan2(sh[:, 1], sh[:, 0]))
        net = np.abs(np.mean(np.exp(2j * np.radians(ang))))                       # E2-like net alignment of the shift axes (1 = all parallel)
        out.append(dict(h=h, m=m, gamma=m / (L * np.sqrt(3) / 2), seed=kind, P=P, E_per_skyrmion=M.energy(S) / 9, shift_abs=np.linalg.norm(sh, axis=1).mean(),
                        net_alignment=net, angles=' '.join(f'{x:.0f}' for x in ang)))
    print(f'done h={h} m={m} {kind}', flush=True); return out


if __name__ == '__main__':
    jobs = [(h, m, k) for h in FIELDS for m in MS for k in SEEDS]
    with Pool(2) as pool: rows = sum(pool.map(chain, jobs), [])
    with open('data/skx_shear.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
