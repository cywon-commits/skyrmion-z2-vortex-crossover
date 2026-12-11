"""Analysis of data/skx_shear.csv.  The aligned branch is even in gamma (the director turns to follow the sign of the shear), so it is
fitted in |gamma|:  E_al(gamma) = a - sigma |gamma| + C gamma^2 / 2  through gamma = 0, 0.064, 0.128  (exact through three points),
minimum at gamma* = sigma / C, E* = a - sigma^2 / 2C.  Reference: the lowest state of the rigid hexagonal lattice (m = 0, any seed).
Writes data/skx_shear_summary.csv and fig16_skyrmion_lattice_shear.png"""
import numpy as np, pandas as pd, csv, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('data/skx_shear.csv'); out = []
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
for ax, h in zip(axs, (0.25, 0.35)):
    for P, c in zip(sorted(d[d.h == h].P.unique(), reverse=True), ('#9ecae1', '#4292c6', '#08519c', '#08306b')):
        g = d[(d.h == h) & np.isclose(d.P, P)]; ref = g[g.m == 0].E_per_skyrmion.min(); refseed = g.loc[g[g.m == 0].E_per_skyrmion.idxmin()].seed
        al = g[g.net_alignment > 0.9]; pts = [(abs(gm), al[al.gamma == gm].E_per_skyrmion.min() - ref) for gm in sorted(al.gamma.unique())]
        G = np.array(sorted(set(p[0] for p in pts))); E = np.array([min(p[1] for p in pts if p[0] == x) for x in G])
        a, b, cc = np.linalg.solve(np.stack([np.ones(3), G, G ** 2], 1), E); sigma, C = -b, 2 * cc; gs = sigma / C; Es = a - sigma ** 2 / (2 * C)
        out.append(dict(h=h, P=P, rigid_ground_state=refseed, E_aligned_rigid=a, sigma=sigma, C=C, gamma_opt=gs, E_aligned_sheared=Es, aligned_wins=Es < 0))
        print(f"h={h} P={P:+.3f}: rigid lattice ground state '{refseed}'; aligned at gamma = 0: {a:+.5f}; sigma = {sigma:.4f}, C = {C:.3f}; "
              f"optimum gamma* = {gs:.3f}, E* = {Es:+.5f} per skyrmion -> {'aligned + sheared' if Es < 0 else 'rigid pattern'} wins")
        x = np.linspace(-0.14, 0.14, 200); ax.plot(x, a - sigma * np.abs(x) + C * x ** 2 / 2, '-', color=c, lw=1.5)
        gg = al.groupby('gamma').E_per_skyrmion.min() - ref; ax.plot(gg.index, gg.values, 'o', color=c, label=f'P = {P:+.2f}')
        ax.plot([0], [0], 's', color=c, mfc='white', ms=8)
    ax.axhline(0, color='0.5', lw=0.8); ax.set_xlabel('simple shear γ of the skyrmion lattice'); ax.set_ylabel('E − E(rigid hexagonal ground state) per skyrmion')
    ax.set_title(f'h = {h}: aligned directors (dots) vs rigid lattice (open square)'); ax.legend(fontsize=9); ax.set_ylim(-0.025, 0.016)
fig.savefig('fig16_skyrmion_lattice_shear.png', dpi=160)
with open('data/skx_shear_summary.csv', 'w', newline='') as f:
    wr = csv.writer(f); wr.writerow(list(out[0].keys()))
    for r in out: wr.writerow(list(r.values()))
