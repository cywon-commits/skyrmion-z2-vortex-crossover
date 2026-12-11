"""First-order line at the edge of the strip, d = 0.4, h = 0.25 (bulk transition P_b = -0.083).
For each P the separated state is grown at delta = 0.07 (inside the strip) by stepping P down, then continued to larger delta and
compared with the symmetric state relaxed from scratch. dE = E_continued - E_fresh < 0: separated state stable.
Extends generic_followup.py line (delta = 0.08 - 0.09, P = 0, -0.03, -0.06).
Run from scripts/ ; writes data/strip_edge_line.csv"""
import numpy as np, os, csv
from multiprocessing import Pool
import generic_onset as go
from dmi_relax import Model
from dmi_scan import measure
os.makedirs('data', exist_ok=True)
d, h = 0.4, 0.25
DELTAS = (0.07, 0.075, 0.08, 0.085)


def model(delta, P):
    return Model(go.L, (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2), d, h)


def chain(P):
    S = None; out = []
    for Pq in [0.03, 0.0] + list(np.arange(-0.02, P - 1e-9, -0.02)) + [P]:
        M = model(0.07, Pq); S = M.relax(M.init(R=5.) if S is None else S, sweeps=15000, tol=1e-14)
    for delta in DELTAS:
        M = model(delta, P); S = M.relax(S, sweeps=20000, tol=1e-14); rb, _ = measure(M, S)
        Sf = M.relax(M.init(R=5.), sweeps=20000, tol=1e-14); rf, _ = measure(M, Sf)
        out.append(dict(delta=delta, P=P, sep_continued=rb['sep_AC'], sep_fresh=rf['sep_AC'], dE=M.energy(S) - M.energy(Sf)))
        q = out[-1]; print(f'P={P:+.3f} delta={delta}: continued sep={q["sep_continued"]:.3f} fresh sep={q["sep_fresh"]:.3f} dE={q["dE"]:+.2e}', flush=True)
    return out


if __name__ == '__main__':
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(chain, [-0.02, -0.04, -0.06, -0.075], chunksize=1), [])
    with open('data/strip_edge_line.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
