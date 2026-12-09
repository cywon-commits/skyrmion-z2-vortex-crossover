"""Scan of J_CA across the collinear / non-collinear boundary for one DMI-stabilised skyrmion.
Outputs: data/dmi_scan_<case>.csv, data/dmi_states_<case>.npz, fig8_dmi_scan.png"""
import numpy as np, os, csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from dmi_relax import Model, a1, a2, Acell, NB
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('data', exist_ok=True)
L, d, h = 72, 0.4, 0.25


def hminus(J):
    Js = sorted(J); return 3 * (Js[0] - np.sqrt((Js[1] - Js[0]) * (Js[2] - Js[0])))


def common_point_fields(M, S):
    """directors of the A and C sublattices interpolated onto the B sites (mean of the three neighbours)"""
    dd = M.directors(S); acc = {0: np.zeros_like(dd), 2: np.zeros_like(dd)}
    for (di, dj) in NB:
        ns = (M.sub + di - dj) % 3; Sn = np.roll(dd, (-di, -dj), axis=(0, 1))
        for s in (0, 2):
            acc[s] += np.where((ns == s)[..., None], Sn, 0)
    mB = M.sub == 1
    abar = acc[0][mB]; cbar = acc[2][mB]
    abar /= np.linalg.norm(abar, axis=-1, keepdims=True); cbar /= np.linalg.norm(cbar, axis=-1, keepdims=True)
    return M.pos[mB], dd[mB], abar, cbar


def measure(M, S):
    o = M.analyse(S); pB, n, ab, cb = common_point_fields(M, S)
    q = ab - cb; kap = np.linalg.norm(np.cross(ab, cb), axis=-1)
    cen = o['c_B']; dp = pB - cen; fr = dp @ np.linalg.inv(M.B); fr -= np.round(fr); dp = fr @ M.B; r = np.hypot(*dp.T)
    far = r > 0.36 * L
    res = dict(R_A=o['R_A'], R_B=o['R_B'], R_C=o['R_C'], nz_far=o['dz_far_B'], nz_min=o['dzmin_B'],
               kappa_bg=np.median(kap[far]), kappa_max=kap.max(), kappa_core=kap[np.argmin(r)],
               sep_AC=np.linalg.norm(o['c_A'] - o['c_C']), sep_AB=np.linalg.norm(o['c_A'] - o['c_B']))
    # skyrmion number of the hub director from the solid-angle sum on the B triangular lattice is omitted; nz_min tracks the core
    near = r < 2.2 * max(o['R_B'], 2.)
    if res['kappa_bg'] > 0.02 and near.sum() > 10:
        # zeros of the canting amplitude near the skyrmion: the two deepest separated minima
        idx = np.where(near)[0]; order = idx[np.argsort(kap[idx])]; zs = [order[0]]
        for k in order[1:]:
            if np.hypot(*(dp[k] - dp[zs[0]])) > 0.8 * o['R_B']: zs.append(k); break
        res['zero1_r'] = r[zs[0]] / o['R_B']; res['zero1_kappa'] = kap[zs[0]] / res['kappa_bg']
        if len(zs) > 1:
            res['zero2_r'] = r[zs[1]] / o['R_B']; res['zero2_kappa'] = kap[zs[1]] / res['kappa_bg']
            res['zero_angle'] = np.degrees(np.arccos(np.clip(dp[zs[0]] @ dp[zs[1]] / (r[zs[0]] * r[zs[1]] + 1e-12), -1, 1)))
    return res, dict(pos=dp, kappa=kap, n=n, q=q)


def main():
    cases = {'mirror': dict(JAB=1.0, JBC=1.0, grid=[0.40, 0.45, 0.50, 0.52, 0.535, 0.545, 0.555, 0.57, 0.585, 0.60]),
             'generic': dict(JAB=1.0, JBC=0.7, grid=None)}
    jc_g = brentq(lambda x: hminus((1.0, 0.7, x)) - h, 0.3, 0.69)
    cases['generic']['grid'] = [round(jc_g + dx, 4) for dx in (-0.12, -0.08, -0.04, -0.02, -0.008, 0.004, 0.012, 0.022, 0.035, 0.05)]
    results, maps = {}, {}
    CACHE = 'data/_scan_cache.pkl'
    import pickle
    if os.environ.get('REPLOT') and os.path.exists(CACHE):
        results, maps = pickle.load(open(CACHE, 'rb')); cases = {}
    for name, cs in cases.items():
        jc = brentq(lambda x: hminus((cs['JAB'], cs['JBC'], x)) - h, 0.3, min(cs['JAB'], cs['JBC']) - 0.01)
        print(f'== {name}: J_AB={cs["JAB"]} J_BC={cs["JBC"]}  d={d} h={h} ;  bulk up-up-down state unstable for J_CA > {jc:.4f}  (P=0 at {cs["JAB"]*cs["JBC"]/(cs["JAB"]+cs["JBC"]):.4f})')
        S = None; rows = []; keep = {}
        for JCA in cs['grid']:
            M = Model(L, (cs['JAB'], cs['JBC'], JCA), d, h)
            if S is None: S = M.init(R=5.)
            S = M.relax(S, sweeps=30000 if abs(JCA - jc) < 0.03 else 8000, tol=1e-11)
            res, mp = measure(M, S); res.update(J_CA=JCA, E=M.energy(S), h_minus=hminus(M.J)); rows.append(res); keep[JCA] = (S.copy(), mp)
            print('  J_CA=%.4f  R_A,B,C=%.2f %.2f %.2f  nz_far=%.3f nz_min=%.3f  kappa_bg=%.4f max=%.4f  sepAC=%.3f' % (JCA, res['R_A'], res['R_B'], res['R_C'], res['nz_far'], res['nz_min'], res['kappa_bg'], res['kappa_max'], res['sep_AC'])
                  + ('  zeros at r/R=%.2f, %.2f angle=%.0f deg' % (res.get('zero1_r', np.nan), res.get('zero2_r', np.nan), res.get('zero_angle', np.nan)) if 'zero1_r' in res else ''))
        results[name] = (rows, jc); maps[name] = keep
        keys = ['J_CA', 'h_minus', 'E', 'R_A', 'R_B', 'R_C', 'nz_far', 'nz_min', 'kappa_bg', 'kappa_max', 'kappa_core', 'sep_AC', 'sep_AB', 'zero1_r', 'zero2_r', 'zero_angle', 'zero1_kappa', 'zero2_kappa']
        with open(f'data/dmi_scan_{name}.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['# L=%d d=%.2f h=%.2f J_AB=%.2f J_BC=%.2f S=1' % (L, d, h, cs['JAB'], cs['JBC'])]); w.writerow(keys)
            for r_ in rows: w.writerow([r_.get(k, '') for k in keys])
        np.savez_compressed(f'data/dmi_states_{name}.npz', J_CA=np.array(list(keep)), spins=np.array([keep[k][0] for k in keep]).astype(np.float32))

    if cases: pickle.dump((results, maps), open(CACHE, 'wb'))
    # ---------------- figure
    fig = plt.figure(figsize=(17, 12.5), constrained_layout=True); gs = fig.add_gridspec(3, 4)
    for row, name in enumerate(('mirror', 'generic')):
        rows, jc = results[name]; x = np.array([r_['J_CA'] for r_ in rows]); keep = maps[name]
        sel = [cs for cs in keep][1], min(keep, key=lambda k: abs(k - (jc - 0.01))), min(keep, key=lambda k: abs(k - (jc + 0.015))), list(keep)[-1]
        for col, k in enumerate(sel):
            ax = fig.add_subplot(gs[row, col]); S, mp = keep[k]; p = mp['pos']
            sc = ax.scatter(p[:, 0], p[:, 1], c=mp['kappa'], s=22, cmap='magma', vmin=0, vmax=max(0.05, np.percentile(mp['kappa'], 99.5)), marker='h')
            ax.tricontour(p[:, 0], p[:, 1], mp['n'][:, 2], levels=[0.], colors='c', linewidths=1.2)
            st = 2; ax.quiver(p[::st, 0], p[::st, 1], mp['q'][::st, 0], mp['q'][::st, 1], color='w', pivot='mid', scale=None, width=.003, alpha=.8)
            ax.set_xlim(-16, 16); ax.set_ylim(-16, 16); ax.set_aspect('equal'); fig.colorbar(sc, ax=ax, shrink=.7)
            ax.set_title(f'{name}: $J_{{CA}}$ = {k:.3f}  ($h_- - h$ = {results[name][0][list(keep).index(k)]["h_minus"] - h:+.3f})', fontsize=10)
            if col == 0: ax.set_ylabel('y  (lattice units)')
    axA = fig.add_subplot(gs[2, 0:2]); axB = fig.add_subplot(gs[2, 2:4])
    for name, ls in (('mirror', '-'), ('generic', '--')):
        rows, jc = results[name]; x = np.array([r_['J_CA'] for r_ in rows]) - jc
        for key, col in (('R_A', '#2a6fbb'), ('R_B', '#e07b1a'), ('R_C', '#2e9e4f')):
            axA.plot(x, [r_[key] for r_ in rows], ls, marker='o', color=col, label=f'{key[2]} ({name})')
        axB.plot(x, [r_['kappa_bg'] for r_ in rows], ls, marker='s', color='k', label=f'background ({name})')
        axB.plot(x, [r_['kappa_max'] for r_ in rows], ls, marker='^', color='#b2182b', label=f'maximum ({name})')
        mcol = x < 0; axB.plot(x[mcol], np.array([r_['sep_AC'] for r_ in rows])[mcol], ls, marker='d', color='#2166ac', label=f'A–C core separation ({name}), collinear side only')
    for ax in (axA, axB):
        ax.axvline(0, color='0.5', ls=':'); ax.set_xlabel(r'$J_{CA}-J_{CA}^{c}(h)$   (bulk up-up-down state unstable to the right)'); ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=2)
    axA.set_ylabel('sublattice skyrmion radius'); axA.set_title('radius of the $d_z<0$ region per sublattice')
    axB.set_ylim(-0.1, 2.6); axB.set_ylabel(r'$\kappa=|\bar{a}\times\bar{c}|$,  separation (lattice units)'); axB.set_title('non-collinearity of the A and C moments (interpolated to the hub sites)')
    fig.suptitle(f'One DMI-stabilised skyrmion across the collinear/non-collinear boundary  ($D_{{ij}}={d}\\,J_{{ij}}$, $h={h}$, $S=1$, $L={L}$);  colour: $\\kappa$, arrows: $\\bar{{a}}-\\bar{{c}}$ (in-plane part), cyan: $n_z=0$ of the hub', fontsize=11)
    fig.savefig('fig8_dmi_scan.png')


if __name__ == '__main__':
    main()
