"""Director pattern of a skyrmion lattice that cannot strain (hexagonal box), with room for three-sublattice patterns:
L = 54, 3 x 3 skyrmions (spacing 18, the same as skx_lattice.py).  Seeds: symmetric (no shift), ferro (all A-C shifts along 0 or 30 deg),
and 'rot120' (shift direction 0, 120, 240 deg on the three sublattices (i - j) mod 3 of the skyrmion lattice), continued in P from 0 down.
Run from scripts/ ; writes data/skx_patterns.csv"""
import numpy as np, csv, os
from multiprocessing import Pool
import skx_lattice as sl
sl.K = 3
from skx_lattice import RectModel, measure, init_shifted, D


def seed(M, kind):
    if kind == 'symmetric': return M.init_lattice()
    if kind.startswith('ferro'):
        a = np.radians(float(kind[5:])); return init_shifted(M, np.array([np.cos(a), np.sin(a)]))
    # rot120: one skyrmion at a time
    sig = np.array([1., -1., 1.])[M.sub][..., None]; S = np.zeros(M.pos.shape[:2] + (3,)); cen = M.centres(); idx = [(i, j) for i in range(3) for j in range(3)]
    for s, w in ((0, 0.5), (1, 0.0), (2, -0.5)):
        best = np.full(M.pos.shape[:2], 1e9); vec = np.zeros(M.pos.shape)
        for (i, j), cc in zip(idx, cen):
            a = np.radians(120 * ((i - j) % 3) + float(kind[6:] or 0)); off = w * np.array([np.cos(a), np.sin(a)])
            dp = M.minimg(M.pos - cc - off); r = np.hypot(dp[..., 0], dp[..., 1]); m = r < best; best[m] = r[m]; vec[m] = dp[m]
        th = 2 * np.arctan2(4.5, best) * np.clip(1.6 - best / (0.5 * M.L1 / 3), 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); m = M.sub == s; S[m] = (sig * n)[m]
    return S


def run(a):
    h, kind = a; S = None; out = []
    for P in (0.0, -0.04, -0.08, -0.12, -0.15):
        M = RectModel(54, 54, (1., 1., (1 - P) / 2), D, h)
        if S is None: S = seed(M, kind)
        S = M.relax(S, sweeps=20000, tol=1e-13); sk = measure(M, S); sh = np.array([x['shift'] for x in sk])
        ang = np.degrees(np.arctan2(sh[:, 1], sh[:, 0])); out.append(dict(h=h, seed=kind, P=P, E_per_skyrmion=M.energy(S) / 9, shift_abs=np.linalg.norm(sh, axis=1).mean(),
                                                                           angles=' '.join(f'{x:.0f}' for x in ang)))
        print(f"h={h} {kind:10s} P={P:+.3f}: E/skyrmion={out[-1]['E_per_skyrmion']:.5f} |s|={out[-1]['shift_abs']:.2f} angles {out[-1]['angles']}", flush=True)
    return out


if __name__ == '__main__':
    jobs = [(h, k) for h in (0.25, 0.35) for k in ('symmetric', 'ferro0', 'ferro30', 'ferro90', 'rot120', 'rot12030')]
    with Pool(2) as pool: rows = sum(pool.map(run, jobs), [])
    with open('data/skx_patterns.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
    import collections
    best = collections.defaultdict(list)
    for r in rows: best[(r['h'], r['P'])].append((r['E_per_skyrmion'], r['seed']))
    for k in sorted(best): print(k, ' '.join(f'{s}:{e - min(best[k])[0]:+.4f}' for e, s in sorted(best[k])))
