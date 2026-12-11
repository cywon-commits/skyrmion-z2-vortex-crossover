"""Ferroelastic transition of the skyrmion lattice from data/skx_shear_fine.csv (plus data/skx_shear.csv for the coarse points).
At each (h, P): reference = lowest rigid (m = 0) state over all seeds; aligned branch = lowest state with net alignment > 0.9 at each |gamma|;
fit E_al(gamma) = a - sigma |gamma| + C gamma^2 / 2 (least squares when more than three shears), E* = a - sigma^2 / 2C at gamma* = sigma / C.
Where the aligned state was lost at gamma = 0 (h = 0.35, P <= -0.03: the ferro seeds disorder on the way down), C is fixed to the mean
of the full fits at that h and a, sigma come from the two sheared points ('fixed_C').
P_fe: where E* changes sign (linear interpolation). Also the mean shift |s| of the rigid ground state, for the onset P_s of the shift itself.
Run from scripts/ ; writes data/skx_shear_fine_summary.csv and fig17_skyrmion_lattice_ferroelastic.png"""
import numpy as np, pandas as pd, csv, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
dd = pd.concat([pd.read_csv('data/skx_shear_fine.csv'), pd.read_csv('data/skx_shear.csv')]); dd['g'] = dd.gamma.abs().round(3); dd['P'] = dd.P.round(3)
out = []
for (h, P), g in dd.groupby(['h', 'P']):
    rig = g[g.m == 0]; ref = rig.E_per_skyrmion.min(); best = rig.loc[rig.E_per_skyrmion.idxmin()]
    al = g[g.net_alignment > 0.9].groupby('g').E_per_skyrmion.min() - ref
    G, E = al.index.values, al.values
    if len(al) >= 3 and 0.0 in al.index:
        a, b, c = np.linalg.lstsq(np.stack([np.ones_like(G), G, G ** 2], 1), E, rcond=None)[0]; sigma, C = -b, 2 * c; how = 'full'
    elif len(al) == 2: C = np.nan; a, sigma = E, G; how = 'fixed_C'                                     # filled in below
    else: continue
    gs, Es = (sigma / C, a - sigma ** 2 / (2 * C)) if how == 'full' and sigma > 0 and C > 0 else (np.nan, np.nan)
    out.append(dict(h=h, P=P, n_shears=len(G), rigid_ground_state=best.seed, shift_rigid=best.shift_abs, E_aligned_rigid=a, sigma=sigma, C=C, gamma_opt=gs, E_star=Es, fit=how, E_min_sampled=E.min()))
for r in out:
    if r['fit'] == 'fixed_C':
        C = np.mean([q['C'] for q in out if q['h'] == r['h'] and q['fit'] == 'full']); (E1, E2), (g1, g2) = r['E_aligned_rigid'], r['sigma']
        sigma = ((E1 - C * g1 ** 2 / 2) - (E2 - C * g2 ** 2 / 2)) / (g2 - g1); a = E1 - C * g1 ** 2 / 2 + sigma * g1
        r.update(E_aligned_rigid=a, sigma=sigma, C=C, gamma_opt=sigma / C, E_star=a - sigma ** 2 / (2 * C))
S = pd.DataFrame(out).sort_values(['h', 'P'], ascending=[True, False]); S.to_csv('data/skx_shear_fine_summary.csv', index=False)
print(S.to_string(index=False, float_format=lambda x: f'{x:.5f}'))
for h, g in S.groupby('h'):
    g = g.sort_values('P', ascending=False); s = np.sign(g.E_star.values); i = np.where((s[:-1] > 0) & (s[1:] < 0))[0]
    for k in i:
        p1, p2, e1, e2 = g.P.values[k], g.P.values[k + 1], g.E_star.values[k], g.E_star.values[k + 1]
        print(f'h={h}: E* changes sign between P = {p1:+.3f} and {p2:+.3f}, P_fe ~ {p1 - e1 * (p2 - p1) / (e2 - e1):+.4f}')
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
for h, c in zip((0.25, 0.35), ('#2166ac', '#b2182b')):
    g = S[S.h == h]; axs[0].plot(g.P, g.E_star * 1e3, 'o-', color=c, label=f'h = {h}'); axs[1].plot(g.P, g.gamma_opt, 'o-', color=c, label=f'h = {h}')
    axs[1].plot(g.P, g.shift_rigid / 10, 's--', color=c, mfc='white', label=f'h = {h}: |s|/10, rigid lattice')
axs[0].axhline(0, color='0.5', lw=0.8); axs[0].set_xlabel('P'); axs[0].set_ylabel('E* (aligned + sheared) − E(rigid), 10⁻³ per skyrmion'); axs[0].legend()
axs[1].set_xlabel('P'); axs[1].set_ylabel('optimal shear γ*'); axs[1].legend(fontsize=8)
for ax in axs: ax.invert_xaxis()
fig.savefig('fig17_skyrmion_lattice_ferroelastic.png', dpi=160)
