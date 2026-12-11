"""Skyrmion LATTICE of the three-coupling model on the mirror line (J_AB = J_BC = 1, J_CA = (1 - P)/2), d = 0.4.
Questions:  (1) does the internal E2 director of each skyrmion (ellipse axis = A-C shift = axis of the zero pair) couple to the
shear of the skyrmion lattice (coupling lambda), and  (2) past the bulk transition, do the canting zeros (2 per skyrmion) stay
paired inside each skyrmion (C2 per site: anisotropic) or move to the interstitial points of the skyrmion lattice (honeycomb: C6 kept)?
Box: L1 x L2 sites (multiples of 3) with k x k skyrmions; L1 = L2 = 72 is a hexagonal skyrmion lattice of spacing 18,
L2 = 69 / 75 strains it along a2 (60 degrees): a uniaxial strain e = L2/72 - 1, whose E2 part is (e/2) exp(2i*60deg).
Per skyrmion (sites assigned to the nearest skyrmion centre):  q = (Ixx - Iyy + 2i Ixy)/(Ixx + Iyy) of the region n_z(B) < 0 (ellipse),
s = c_A - c_C (A-C core shift); canting zeros = local minima of kappa = |n_A x n_C| on up triangles, below half the bulk value.
Run from scripts/ :  python3 skx_lattice.py run | analyse ; writes data/skx_lattice*.csv, data/skx_lattice_states.npz"""
import numpy as np, os, sys, csv
from multiprocessing import Pool
from dmi_relax import Model, NB, a1, a2, Acell
os.makedirs('data', exist_ok=True)
D, K = 0.4, 4
PS = (0.12, 0.09, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0, -0.02, -0.04, -0.06, -0.08, -0.10, -0.12, -0.15)
BULK = {0.25: -0.083, 0.35: -0.117}


class RectModel(Model):
    def __init__(self, L1, L2, J, d, h):
        self.L, self.L1, self.L2, self.J, self.d, self.h = L1, L1, L2, J, d, h
        I, Jx = np.meshgrid(np.arange(L1), np.arange(L2), indexing='ij')
        self.sub = (I - Jx) % 3; self.pos = I[..., None] * a1 + Jx[..., None] * a2
        Jm = np.zeros((3, 3)); Jm[0, 1] = Jm[1, 0] = J[0]; Jm[1, 2] = Jm[2, 1] = J[1]; Jm[2, 0] = Jm[0, 2] = J[2]
        self.Jn, self.Dn = [], []
        for (di, dj) in NB:
            dl = di * a1 + dj * a2; dl = dl / np.linalg.norm(dl); Jb = Jm[self.sub, (self.sub + di - dj) % 3]
            self.Jn.append(Jb[..., None]); self.Dn.append(d * Jb[..., None] * np.array([-dl[1], dl[0], 0.]))
        self.B = np.array([L1 * a1, L2 * a2])

    def centres(self):
        return np.array([(i + 0.5) * self.L1 / K * a1 + (j + 0.5) * self.L2 / K * a2 for i in range(K) for j in range(K)])

    def minimg(self, dp):
        fr = dp @ np.linalg.inv(self.B); fr -= np.round(fr); return fr @ self.B

    def init_lattice(self, R=4.5):
        c = self.centres(); best = np.full(self.pos.shape[:2], 1e9); vec = np.zeros(self.pos.shape)
        for cc in c:
            dp = self.minimg(self.pos - cc); r = np.hypot(dp[..., 0], dp[..., 1]); m = r < best; best[m] = r[m]; vec[m] = dp[m]
        th = 2 * np.arctan2(R, best) * np.clip(1.6 - best / (0.5 * self.L1 / K), 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        S = np.array([1., -1., 1.])[self.sub][..., None] * n + 1e-3 * np.random.default_rng(1).normal(size=n.shape)
        return S / np.linalg.norm(S, axis=-1, keepdims=True)


def measure(M, S):
    n = M.directors(S); pos = M.pos; out = []
    # actual skyrmion centres: B-director minima near the nominal ones
    for cc in M.centres():
        dp = M.minimg(pos - cc); r = np.hypot(dp[..., 0], dp[..., 1]); w = (r < 0.5 * M.L1 / K) & (M.sub == 1)
        i = np.argmin(np.where(w, n[..., 2], 9)); c0 = pos.reshape(-1, 2)[i]
        dp = M.minimg(pos - c0); r = np.hypot(dp[..., 0], dp[..., 1]); cell = r < 0.45 * M.L1 / K
        res = {}
        for s, nm in enumerate('ABC'):
            m = cell & (M.sub == s); wt = np.clip(1 - n[m][:, 2], 0, None); res['c' + nm] = (wt[:, None] * dp[m]).sum(0) / wt.sum()
        m = cell & (M.sub == 1) & (n[..., 2] < 0); x = dp[m] - res['cB']
        Ixx, Iyy, Ixy = (x[:, 0] ** 2).mean(), (x[:, 1] ** 2).mean(), (x[:, 0] * x[:, 1]).mean()
        out.append(dict(centre=c0 + res['cB'], q=(Ixx - Iyy + 2j * Ixy) / (Ixx + Iyy), shift=res['cA'] - res['cC'], R=np.sqrt(m.sum() * Acell / np.pi)))
    return out


def zeros(M, S):
    o = M.analyse(S); kap = o['kappa']; tp = o['tri_pos']; bulk = np.percentile(kap, 90)
    nb = [np.roll(kap, s, (0, 1)) for s in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))]
    mins = (kap <= np.minimum.reduce(nb)) & (kap < 0.5 * bulk)
    pts = tp[mins]; cen = np.array([x['centre'] for x in measure(M, S)]); res = []
    nB = M.directors(S)[..., 2]
    for p in pts:
        dmin = np.min(np.linalg.norm(M.minimg(cen - p), axis=-1)); res.append((p, dmin, kap[mins][len(res)]))
    return res, bulk


def scan(a):
    h, L2 = a; S = None; rows = []; states = {}
    for P in PS:
        if P < BULK[h] - 0.075: break
        M = RectModel(72, L2, (1., 1., (1 - P) / 2), D, h)
        if S is None: S = M.init_lattice()
        S = M.relax(S, sweeps=10000, tol=1e-12); sk = measure(M, S); q = np.array([x['q'] for x in sk]); sh = np.array([x['shift'] for x in sk])
        ang = np.mod(np.angle(q) / 2 * 180 / np.pi, 180); zs, kb = zeros(M, S)
        dz = np.array([z[1] for z in zs]) if zs else np.array([])
        rows.append(dict(h=h, L2=L2, P=P, E_per_site=M.energy(S) / (72 * L2), q_mean_re=q.mean().real, q_mean_im=q.mean().imag, q_abs_mean=np.abs(q).mean(),
                         q_axis_spread_deg=np.std(ang), shift_abs_mean=np.linalg.norm(sh, axis=1).mean(), shift_mean_x=sh[:, 0].mean(), shift_mean_y=sh[:, 1].mean(),
                         R_mean=np.mean([x['R'] for x in sk]), n_zeros=len(zs), zeros_inside=int((dz < 0.33 * 72 / K).sum()), zeros_interstitial=int((dz > 0.45 * 72 / K).sum()),
                         kappa_bulk=kb, nskyrmion=int((np.array([x['R'] for x in sk]) > 1).sum())))
        r = rows[-1]; states[f'P{P:+.3f}'] = S.astype(np.float32)
        print(f"h={h} L2={L2} P={P:+.3f}: |q|={r['q_abs_mean']:.3f} <q>=({r['q_mean_re']:+.3f},{r['q_mean_im']:+.3f}) axis spread {r['q_axis_spread_deg']:.0f} deg  |shift|={r['shift_abs_mean']:.3f}  R={r['R_mean']:.2f}  zeros {r['n_zeros']} (in {r['zeros_inside']}, interstitial {r['zeros_interstitial']})  kappa_bulk={kb:.3f}", flush=True)
    np.savez_compressed(f'data/skx_states_h{h}_L{L2}.npz', **states)
    return rows


def init_shifted(M, shift, R=4.5):
    """skyrmion lattice whose A and C sublattice skyrmions are displaced by +shift/2 and -shift/2 (all skyrmions alike: a uniform director)"""
    sig = np.array([1., -1., 1.])[M.sub][..., None]; S = np.zeros(M.pos.shape[:2] + (3,))
    for s, off in ((0, 0.5 * np.asarray(shift)), (1, 0 * np.asarray(shift)), (2, -0.5 * np.asarray(shift))):
        best = np.full(M.pos.shape[:2], 1e9); vec = np.zeros(M.pos.shape)
        for cc in M.centres():
            dp = M.minimg(M.pos - cc - off); r = np.hypot(dp[..., 0], dp[..., 1]); m = r < best; best[m] = r[m]; vec[m] = dp[m]
        th = 2 * np.arctan2(R, best) * np.clip(1.6 - best / (0.5 * M.L1 / K), 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); m = M.sub == s; S[m] = (sig * n)[m]
    return S


def _aligned(a):
    h, ang = a; out = []; S = None
    for P in (0.0, -0.04, -0.08, -0.12, -0.15):
        M = RectModel(72, 72, (1., 1., (1 - P) / 2), D, h)
        if S is None: S = init_shifted(M, 1.0 * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]))
        S = M.relax(S, sweeps=15000, tol=1e-13); Sd = np.load(f'data/skx_states_h{h}_L72.npz')[f'P{P:+.3f}'].astype(float); Sd /= np.linalg.norm(Sd, axis=-1, keepdims=True)
        Sd = M.relax(Sd, sweeps=15000, tol=1e-13)                                                   # the state found from the symmetric start, relaxed further
        sk = measure(M, S); ang_s = np.degrees([np.arctan2(x['shift'][1], x['shift'][0]) for x in sk])
        out.append(dict(h=h, seed_angle=ang, P=P, E_aligned=M.energy(S), E_from_symmetric=M.energy(Sd), dE_per_skyrmion=(M.energy(S) - M.energy(Sd)) / K ** 2,
                        shift_angle_spread=np.std(ang_s), shift_angle_mean=np.mean(ang_s)))
        r = out[-1]; print(f"h={h} seed {ang} P={P:+.3f}: E_aligned - E_symmetric-start = {r['dE_per_skyrmion']:+.5f} per skyrmion; aligned shifts: mean {r['shift_angle_mean']:.0f} deg, spread {r['shift_angle_spread']:.1f}", flush=True)
    return out


def aligned():
    with Pool(2) as pool: rows = sum(pool.map(_aligned, [(0.25, 0.0), (0.35, 0.0), (0.25, 30.0), (0.35, 30.0)]), [])
    with open('data/skx_lattice_aligned.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        jobs = [(h, L2) for h in (0.25, 0.35) for L2 in (72, 75, 69)]
        with Pool(2) as pool: rows = sum(pool.map(scan, jobs), [])
        with open('data/skx_lattice.csv', 'w', newline='') as f:
            wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
            for r in rows: wr.writerow(list(r.values()))
    if sys.argv[1] == 'aligned': aligned()
