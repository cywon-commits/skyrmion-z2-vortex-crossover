"""Follow-ups to generic_onset.py (J_AB = 1 + delta, J_BC = 1 - delta).
  width  : half-width delta_0 of the strip where the onset lies at P > 0, for d = 0.3 and 0.6 at fixed b = h/d^2 = 1.56
  edge   : delta = 0.08, d = 0.4, h = 0.25 -- is the small core separation a converged state?
  expand : delta = 0.12 -- expansion of the skyrmion before the bulk transition, L = 72 versus L = 108, with shape anisotropy
Run from scripts/ :  python3 generic_followup.py width|edge|expand ; writes data/generic_followup_*.csv"""
import numpy as np, os, csv, sys
from multiprocessing import Pool
from scipy.optimize import brentq
import generic_onset as go
from dmi_relax import Model
from dmi_scan import hminus, measure
from mirror_onset import hessian_modes
os.makedirs('data', exist_ok=True)


def save(name, rows):
    with open('data/' + name, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))


def _w(a):
    d, h, dl, P0 = a; return go.scan(d, h, dl, [], P_start=P0, P_stop=-0.021)[1]


def width():
    jobs = [(0.6, 0.5625, dl, 0.16) for dl in (0.0, 0.04, 0.07, 0.09, 0.11, 0.13)] + [(0.3, 0.14, dl, 0.06) for dl in (0.0, 0.02, 0.03, 0.04, 0.05, 0.06)]
    with Pool(os.cpu_count()) as pool: rows = list(pool.imap(_w, jobs))
    save('generic_followup_width.csv', rows)


def _e(a):
    delta, P = a; d, h = 0.4, 0.25; M = Model(go.L, (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2), d, h); S = M.init(R=5.); out = []
    for chunk in range(6):
        S = M.relax(S, sweeps=10000, tol=0); res, _ = measure(M, S); w, ch = hessian_modes(M, S)
        g = M.grad(S); tq = np.linalg.norm(np.cross(S, g), axis=-1).max()
        out.append(dict(delta=delta, P=P, sweeps=10000 * (chunk + 1), sep_AC=res['sep_AC'], lam2=w[2], lam3=w[3], max_torque=tq, E=M.energy(S), R_A=res['R_A'], R_C=res['R_C']))
        q = out[-1]; print(f'delta={delta} P={P:+.3f} sweeps={q["sweeps"]}: sep_AC={q["sep_AC"]:.5f} lam2={w[2]:+.5f} lam3={w[3]:+.5f} torque={tq:.1e} E={q["E"]:.8f}', flush=True)
    return out


def edge():
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(_e, [(0.08, -0.04), (0.08, 0.0), (0.07, 0.0), (0.075, -0.02)]), [])
    save('generic_followup_edge.csv', rows)


def shape(M, S):
    """radius and aspect ratio of the region n_z < 0 of the hub (B) director"""
    dd = M.directors(S); m = (M.sub == 1) & (dd[..., 2] < 0); p = M.pos[m]; p0 = p[0]
    dp = p - p0; fr = dp @ np.linalg.inv(M.B); fr -= np.round(fr); dp = fr @ M.B; dp -= dp.mean(0)
    ev = np.linalg.eigvalsh(dp.T @ dp / len(dp)); return np.sqrt(m.sum() * 3 * np.sqrt(3) / 2 / np.pi), np.sqrt(ev[1] / ev[0])


def _x(a):
    L, delta = a; d, h = 0.4, 0.25; P0 = 1 - delta ** 2; Pb = P0 - 2 * brentq(lambda x: hminus((1 + delta, 1 - delta, x)) - h, 0.2, 1 - delta - 1e-6); S = None; out = []
    for P in (-0.03, -0.05, -0.06, -0.066, -0.072, -0.078):
        M = Model(L, (1 + delta, 1 - delta, (P0 - P) / 2), d, h)
        if S is None: S = M.init(R=5.)
        S = M.relax(S, sweeps=15000, tol=1e-12); res, _ = measure(M, S); R, asp = shape(M, S)
        out.append(dict(L=L, delta=delta, P=P, P_bulk=Pb, R_B=R, aspect=asp, R_A=res['R_A'], R_C=res['R_C'], sep_AC=res['sep_AC'], kappa_max=res['kappa_max'], E=M.energy(S)))
        print(f'L={L} delta={delta} P={P:+.3f} (bulk {Pb:+.3f}): R_B={R:.2f} aspect={asp:.2f} R_A={res["R_A"]:.2f} R_C={res["R_C"]:.2f} sep_AC={res["sep_AC"]:.3f} kappa_max={res["kappa_max"]:.3f}', flush=True)
    return out


def expand():
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(_x, [(72, 0.12), (108, 0.12), (72, 0.0), (108, 0.0)]), [])
    save('generic_followup_expand.csv', rows)


def _r(delta):
    d, h = 0.4, 0.25; S = None; out = []
    for P in (0.03, 0.02, 0.01, 0.0, -0.01, -0.02, -0.03, -0.04, -0.05, -0.06):
        M = Model(go.L, (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2), d, h)
        if S is None: S = M.init(R=5.)
        S = M.relax(S, sweeps=25000, tol=1e-14); res, _ = measure(M, S); w, ch = hessian_modes(M, S)
        out.append(dict(delta=delta, P=P, sep_AC=res['sep_AC'], lam2=w[2], lam3=w[3], R_A=res['R_A'], R_C=res['R_C'], kappa_max=res['kappa_max']))
        print(f'delta={delta} P={P:+.3f}: sep_AC={res["sep_AC"]:.4f} lam2={w[2]:+.5f} lam3={w[3]:+.5f} R_A={res["R_A"]:.2f} R_C={res["R_C"]:.2f}', flush=True)
    return out


def reentry():
    """inside the strip: does the core separation persist down to the bulk transition, or close again?"""
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(_r, [0.04, 0.07]), [])
    save('generic_followup_reentry.csv', rows)


def branch():
    """outside the strip: continue the separated state from delta = 0.07 to larger delta at P = -0.04 and compare with the symmetric state"""
    d, h, P = 0.4, 0.25, -0.04; rows = []; Sb = None
    for delta in (0.07, 0.08, 0.09, 0.10, 0.12):
        M = Model(go.L, (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2), d, h)
        if Sb is None:
            for Pq in (0.03, 0.0, -0.02, -0.04):      # reach the separated state as in reentry()
                Mq = Model(go.L, (1 + delta, 1 - delta, (1 - delta ** 2 - Pq) / 2), d, h); Sb = Mq.relax(Mq.init(R=5.) if Sb is None else Sb, sweeps=25000, tol=1e-14)
        Sb = M.relax(Sb, sweeps=40000, tol=1e-14); rb, _ = measure(M, Sb); Ss = M.relax(M.init(R=5.), sweeps=40000, tol=1e-14); rs, _ = measure(M, Ss)
        rows.append(dict(delta=delta, P=P, sep_continued=rb['sep_AC'], E_continued=M.energy(Sb), sep_fresh=rs['sep_AC'], E_fresh=M.energy(Ss)))
        q = rows[-1]; print(f'delta={delta}: continued sep_AC={q["sep_continued"]:.4f} E={q["E_continued"]:.7f} | fresh sep_AC={q["sep_fresh"]:.4f} E={q["E_fresh"]:.7f} | dE={q["E_continued"] - q["E_fresh"]:+.2e}', flush=True)
    save('generic_followup_branch.csv', rows)


def _line(P):
    d, h = 0.4, 0.25; Sb = None; out = []
    for Pq in [0.03, 0.0] + list(np.arange(-0.03, P - 1e-9, -0.03)):          # separated branch at delta = 0.07
        Mq = Model(go.L, (1.07, 0.93, (1 - 0.07 ** 2 - Pq) / 2), d, h); Sb = Mq.relax(Mq.init(R=5.) if Sb is None else Sb, sweeps=15000, tol=1e-14)
    for delta in (0.08, 0.085, 0.09):
        M = Model(go.L, (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2), d, h)
        Sb = M.relax(Sb, sweeps=20000, tol=1e-14); rb, _ = measure(M, Sb); Ss = M.relax(M.init(R=5.), sweeps=20000, tol=1e-14); rs, _ = measure(M, Ss)
        out.append(dict(delta=delta, P=P, sep_continued=rb['sep_AC'], E_continued=M.energy(Sb), sep_fresh=rs['sep_AC'], E_fresh=M.energy(Ss)))
        q = out[-1]; print(f'P={P:+.2f} delta={delta}: continued sep={q["sep_continued"]:.4f} | fresh sep={q["sep_fresh"]:.4f} | dE={q["E_continued"] - q["E_fresh"]:+.2e}', flush=True)
    return out


def line():
    """edge of the strip, d = 0.4, h = 0.25: separated branch continued from delta = 0.07 versus the symmetric state"""
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(_line, [0.0, -0.03, -0.06]), [])
    save('generic_followup_line.csv', rows)


def _s(a):
    delta, h = a; d = 0.4; P0 = 1 - delta ** 2; Pb = P0 - 2 * brentq(lambda x: hminus((1 + delta, 1 - delta, x)) - h, 0.2, 1 - delta - 1e-6); S = None; out = []
    for P in [0.03, 0.0] + list(np.arange(Pb + 0.048, Pb - 1e-9, -0.006)):
        M = Model(go.L, (1 + delta, 1 - delta, (P0 - P) / 2), d, h)
        if S is None: S = M.init(R=5.)
        S = M.relax(S, sweeps=15000, tol=1e-12); res, _ = measure(M, S); R, asp = shape(M, S)
        out.append(dict(delta=delta, h=h, P=P, P_bulk=Pb, R_B=R, aspect=asp, sep_AC=res['sep_AC'], kappa_max=res['kappa_max']))
        print(f'delta={delta} h={h} P={P:+.3f} (bulk {Pb:+.3f}): R_B={R:.2f} aspect={asp:.2f} sep_AC={res["sep_AC"]:.3f}', flush=True)
        if asp > 2 or R > 10: break
    return out


def stripout():
    """inside the strip: where does the separated skyrmion elongate into a stripe, relative to the bulk transition?"""
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(_s, [(0.0, 0.25), (0.06, 0.25), (0.0, 0.35), (0.06, 0.35)]), [])
    save('generic_followup_stripout.csv', rows)


def figure():
    """fig14: onset versus asymmetry for five (d, h), scaled by d, and the separation inside the strip (reads ../data when run after filing)"""
    import pandas as pd, matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
    D = 'data/' if os.path.exists('data/generic_onset_summary.csv') else '../data/'
    s = pd.concat([pd.read_csv(D + 'generic_onset_summary.csv', skiprows=1), pd.read_csv(D + 'generic_followup_width.csv')]); s = s[s.status == 'onset']
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True); mk = {0.14: 'v', 0.25: 'o', 0.35: 's', 0.39: '^', 0.5625: 'D'}
    for (d, h), g in s.groupby(['d', 'h']):
        g = g.sort_values('delta'); P0 = g.P_star.iloc[0]
        axs[0].plot(g.delta, g.P_star, mk[h] + '-', color='k', mfc='w', ms=7, label=f'd = {d}, h = {h:.2f}'); axs[1].plot(g.delta / d, g.P_star / P0, mk[h], color='k', mfc='w', ms=7, label=f'd = {d}, h = {h:.2f}')
    x = np.linspace(0, 0.27, 50); axs[1].plot(x, 1 - (x / 0.2) ** 2, '-', color='0.6', lw=1, label=r'$1-(\delta/0.2d)^2$'); axs[1].set_ylim(-0.05, 1.1)
    for ax, xl, yl, t in ((axs[0], r'$\delta$', '$P^*$', '(a) continuous onset of the core separation'), (axs[1], r'$\delta/d$', r'$P^*(\delta)/P^*(0)$', '(b) scaled by the DMI strength')):
        ax.axhline(0, color='0.5', lw=.8); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title(t)
    r = pd.read_csv(D + 'generic_followup_reentry.csv')
    for dl, c in ((0.04, '#2166ac'), (0.07, '#b2182b')):
        q = r[r.delta == dl]; axs[2].plot(q.P, q.sep_AC, 'o-', color=c, label=rf'$\delta$ = {dl}')
    axs[2].invert_xaxis(); axs[2].set_xlabel('$P$   (d = 0.4, h = 0.25)'); axs[2].set_ylabel('A–C core separation (lattice units)'); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3); axs[2].set_title('(c) the separation persists down to the bulk transition')
    fig.suptitle(r'Strip of spontaneous core separation around the mirror line, $J_{AB}=1+\delta,\ J_{BC}=1-\delta$', fontsize=12); fig.savefig('fig14_strip_width.png')


if __name__ == '__main__':
    {'width': width, 'edge': edge, 'expand': expand, 'reentry': reentry, 'branch': branch, 'line': line, 'stripout': stripout, 'fig': figure}[sys.argv[1]]()
