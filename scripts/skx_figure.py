"""fig15: (a) strained skyrmion lattice past the bulk transition: canting magnitude, the two zeros of each skyrmion (x) and the A-C core shift (arrows);
(b) the three-sublattice shift pattern that wins in a rigid hexagonal lattice between P* and the bulk transition;  (c) strain stiffness of the
skyrmion lattice (uniaxial strain along a2) against P.  Run from scripts/ after skx_lattice.py run and skx_patterns.py."""
import numpy as np, matplotlib, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import skx_analyse as sa
plt.rcParams.update({'font.size': 11, 'savefig.dpi': 160, 'savefig.bbox': 'tight'})
fig, axs = plt.subplots(1, 3, figsize=(17, 5.4), constrained_layout=True)
ax = axs[0]; M, S = sa.load(0.25, 75, -0.15); mag, n = sa.canting(M, S); A = M.sub == 0
sc = ax.scatter(M.pos[A][:, 0], M.pos[A][:, 1], c=mag[A], s=9, cmap='viridis', vmin=0, vmax=1); B = M.sub == 1
ax.tricontour(M.pos[B][:, 0], M.pos[B][:, 1], n[B][:, 2], levels=[0], colors='w', linewidths=1)
pts, _, _ = sa.zeros(M, S); w = np.array([sa.winding(M, S, p)[0] for p in pts]); pts = pts[w != 0]; ax.plot(pts[:, 0], pts[:, 1], 'x', color='#ff4d4d', ms=8, mew=2.2)
for x in sa.directors(M, S): c, s = x['centre'], x['shift']; ax.annotate('', xy=c + 1.6 * s, xytext=c - 1.6 * s, arrowprops=dict(arrowstyle='->', color='#ffb000', lw=2))
ax.set_aspect('equal'); ax.axis('off'); fig.colorbar(sc, ax=ax, shrink=0.7, label='canting |φ|')
ax.set_title('(a) h = 0.25, P = −0.15, strained (L2 = 75):\neach skyrmion keeps its two zeros on opposite sides', fontsize=11)
ax = axs[1]
import skx_lattice as sl; sl.K = 3
from skx_patterns import seed
from skx_lattice import RectModel, measure, D
S2 = None
for P in (0.0, -0.04):
    M2 = RectModel(54, 54, (1., 1., (1 - P) / 2), D, 0.25); S2 = seed(M2, 'rot120') if S2 is None else S2; S2 = M2.relax(S2, sweeps=20000, tol=1e-13)
n2 = M2.directors(S2); B = M2.sub == 1
for img in [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]:
    off = img[0] * M2.B[0] + img[1] * M2.B[1]
    ax.tricontour(M2.pos[B][:, 0] + off[0], M2.pos[B][:, 1] + off[1], n2[B][:, 2], levels=[0], colors='0.6', linewidths=0.8)
    for x in measure(M2, S2):
        c = x['centre'] + off; s = x['shift']; ax.annotate('', xy=c + 2.5 * s, xytext=c - 2.5 * s, arrowprops=dict(arrowstyle='->', color='#d9782d', lw=2.2))
ax.set_xlim(10, 80); ax.set_ylim(5, 60); ax.set_aspect('equal'); ax.axis('off')
ax.set_title('(b) rigid hexagonal lattice, h = 0.25, P = −0.04:\nshift directions 120° apart on three sublattices (no net anisotropy)', fontsize=11)
ax = axs[2]; d = pd.read_csv('data/skx_stiffness.csv')
for (h, c) in ((0.25, '#2f6fb0'), (0.35, '#d9782d')):
    g = d[d.h == h]; ax.plot(g.P, g.C, 'o-', color=c, label=f'h = {h}'); ax.axvline({0.25: -0.083, 0.35: -0.117}[h], color=c, ls=':', lw=1)
ax.axvline(0.025, color='0.4', ls='--', lw=1); ax.text(0.027, 11, 'P*', color='0.4'); ax.axhline(0, color='0.5', lw=0.8)
ax.set_xlim(0.13, -0.16); ax.set_ylim(-8, 13); ax.set_xlabel('P'); ax.set_ylabel('strain stiffness of the skyrmion lattice (per skyrmion)'); ax.legend()
ax.set_title('(c) the lattice softens below P* (dotted: bulk transition)', fontsize=11)
fig.savefig('fig15_skyrmion_lattice.png')
