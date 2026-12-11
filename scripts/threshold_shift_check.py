"""Why the continuum (radial_effective.py) gives a 1.3-1.5x larger threshold shift dP*(delta) than the lattice.
Hypothesis: the lattice raises the doublet threshold by a hybrid correction dP_hyb that the continuum lacks, while the m = 0 canting
mode is not raised by the same amount. At the continuum threshold the m = 0 mode is therefore softer, phi_1 is larger, and the
mass 3 u phi_1^2 that shifts the doublet is larger.
Test: add the lattice offset to the doublet only,  lambda_1 + 3 (P - dP_hyb) = 0,  keep K0 + 3P as it is, and recompute dP*(delta).
Run from scripts/ ; writes data/threshold_shift_check.csv"""
import numpy as np, csv
from scipy.optimize import brentq
import radial_effective as re

d, h = 0.4, 0.25
P_LAT0 = 0.0330                                             # lattice onset at delta = 0 (README, section on the lattice comparison)
LAT = {0.02: (-0.0013, 2.26), 0.04: (-0.0063, 2.40), 0.06: (-0.0178, 2.73)}


def onset(delta, off):
    f = lambda P: re.doublet(re.setup(d, h, delta, P))[0] + 3 * (P - off)
    Ps = np.linspace(0.08, -0.04, 25); prev = f(Ps[0])
    for a, b in zip(Ps[:-1], Ps[1:]):
        cur = f(b)
        if prev > 0 >= cur: return brentq(f, b, a, xtol=1e-6)
        prev = cur
    return np.nan


rows = []
P0 = onset(0.0, 0.0); off = P_LAT0 - P0
print(f'continuum onset {P0:.4f}, lattice {P_LAT0:.4f}, offset dP_hyb = {off:.4f};  m=0 soft point {re.m0_onset(d, h):.4f}')
for label, o in (('continuum', 0.0), ('continuum + doublet offset', off)):
    base = onset(0.0, o)
    for dl, (lat, latphi) in LAT.items():
        P = onset(dl, o); s = re.setup(d, h, dl, P); i = np.argmax(np.abs(s['phi1'])); ph = s['phi1'][i] / dl
        rows.append(dict(model=label, delta=dl, P_star=P, dP=P - base, dP_lattice=lat, ratio=(P - base) / lat, phi1_over_delta=ph, phi1_lattice=latphi))
        print(f'{label:28s} delta={dl}: dP*={P - base:+.4f} (lattice {lat:+.4f}, ratio {(P - base) / lat:.2f}), phi1/delta={ph:.2f} (lattice {latphi})')
with open('data/threshold_shift_check.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
