"""Locating the ferroelastic transition of the skyrmion lattice (continuation of skx_shear.py): finer P near P*, shears m = 0, 3, 6
(m -> -m is a mirror image), and m = 9 at the deepest point of h = 0.25 to check the range of the optimum.
Run from scripts/ ; writes data/skx_shear_fine.csv"""
import numpy as np, os, sys, csv
from multiprocessing import Pool
import skx_shear as ss
os.makedirs('data', exist_ok=True)
PF = {0.25: (0.02, 0.01, 0.0, -0.01, -0.02, -0.03), 0.35: (0.02, 0.0, -0.02, -0.03, -0.05, -0.06)}
FERRO = [f'ferro{a}' for a in (0, 60, 120, 180, 240, 300)]


def run(a):
    h, m, kind, Ps = a; ss.FIELDS[h] = Ps; return ss.chain((h, m, kind))


if __name__ == '__main__':
    jobs = [(h, m, k, PF[h]) for h in PF for m, seeds in ((0, ['symmetric', 'rot120'] + FERRO), (3, FERRO), (6, FERRO)) for k in seeds]
    jobs += [(0.25, 9, k, (0.0, -0.04, -0.08)) for k in FERRO]
    with Pool(2) as pool: rows = sum(pool.map(run, jobs), [])
    with open('data/skx_shear_fine.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
