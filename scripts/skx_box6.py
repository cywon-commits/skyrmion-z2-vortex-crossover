"""Box-size check of sections 16-1/16-2: is rot120 still the lowest rigid state of the hexagonal skyrmion lattice in a 6 x 6 box (L = 108,
same spacing 18 as the 3 x 3 box of skx_shear.py), or does a pattern that the 3 x 3 box forbids win?
Seeds (A and C cores displaced by +-shift/2 along the director of each skyrmion i, j = 0..5):
  symmetric; rot120 (120 * ((i - j) mod 3), fits both boxes); ferro0, ferro90 (uniform); rows0_180 and rows60_240 (antiparallel rows, period 2);
  zig (directors +-60 deg alternating along rows, period 2); random1, random2.
Each seed is followed down P = 0.02, 0, -0.02, -0.04 at h = 0.25 (d = 0.4). Uniform states per skyrmion must equal the 3 x 3 values (size check).
Run from scripts/ ; writes data/skx_box6.csv"""
import numpy as np, os, csv
from multiprocessing import Pool
import skx_lattice as sl
sl.K = 6
from skx_lattice import RectModel, measure, D
os.makedirs('data', exist_ok=True)
L, H, PS = 108, 0.25, (0.02, 0.0, -0.02, -0.04)
SEEDS = ['symmetric', 'rot120', 'ferro0', 'ferro90', 'rows0_180', 'rows60_240', 'zig', 'random1', 'random2']


def angle(kind, i, j):
    if kind == 'rot120': return 120 * ((i - j) % 3)
    if kind.startswith('ferro'): return float(kind[5:])
    if kind == 'rows0_180': return 180 * (j % 2)
    if kind == 'rows60_240': return 60 + 180 * (j % 2)
    if kind == 'zig': return 60 if i % 2 else -60
    return float(np.random.default_rng(int(kind[-1]) * 7919 + 13 * i + j).uniform(0, 360))


def build(M, kind):
    sig = np.array([1., -1., 1.])[M.sub][..., None]; S = np.zeros(M.pos.shape[:2] + (3,)); cen = M.centres(); idx = [(i, j) for i in range(6) for j in range(6)]
    for s, w in ((0, 0.5), (1, 0.0), (2, -0.5)):
        best = np.full(M.pos.shape[:2], 1e9); vec = np.zeros(M.pos.shape)
        for (i, j), cc in zip(idx, cen):
            off = np.zeros(2) if kind == 'symmetric' else w * np.array([np.cos(np.radians(angle(kind, i, j))), np.sin(np.radians(angle(kind, i, j)))])
            dp = M.minimg(M.pos - cc - off); r = np.hypot(dp[..., 0], dp[..., 1]); mm = r < best; best[mm] = r[mm]; vec[mm] = dp[mm]
        th = 2 * np.arctan2(4.5, best) * np.clip(1.6 - best / 9.0, 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); mm = M.sub == s; S[mm] = (sig * n)[mm]
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def chain(kind):
    S = None; out = []
    for P in PS:
        M = RectModel(L, L, (1., 1., (1 - P) / 2), D, H)
        if S is None: S = build(M, kind)
        S = M.relax(S, sweeps=30000, tol=1e-12); sk = measure(M, S); sh = np.array([x['shift'] for x in sk]); ang = np.degrees(np.arctan2(sh[:, 1], sh[:, 0]))
        out.append(dict(seed=kind, P=P, E_per_skyrmion=M.energy(S) / 36, shift_abs=np.linalg.norm(sh, axis=1).mean(),
                        net_alignment=np.abs(np.mean(np.exp(2j * np.radians(ang)))), net_vector=np.abs(np.mean(np.exp(1j * np.radians(ang)))),
                        angles=' '.join(f'{x:.0f}' for x in ang)))
        print(f'{kind} P={P:+.2f}: E/sk={out[-1]["E_per_skyrmion"]:.6f} |s|={out[-1]["shift_abs"]:.3f} align={out[-1]["net_alignment"]:.2f}', flush=True)
    return out


if __name__ == '__main__':
    with Pool(2) as pool: rows = sum(pool.map(chain, SEEDS, chunksize=1), [])
    with open('data/skx_box6.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
