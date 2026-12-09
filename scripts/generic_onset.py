"""Off the mirror line: J_AB = 1 + delta, J_BC = 1 - delta.  Where does the E doublet (relative displacement of the
A and C sublattice skyrmions) of the relaxed skyrmion go soft, as a function of the asymmetry delta?
P = J_AB J_BC - J_CA (J_AB + J_BC) = 1 - delta^2 - 2 J_CA ;  delta -> -delta exchanges A and C, so P*(delta) is even.
Run from scripts/ ; writes data/generic_onset.csv, data/generic_onset_summary.csv and fig13_generic_onset.png"""
import numpy as np, os, csv, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from dmi_relax import Model
from dmi_scan import hminus, measure
from mirror_onset import hessian_modes
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('data', exist_ok=True)
L = 72
DELTAS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24)
CASES = ((0.4, 0.25), (0.4, 0.35), (0.5, 0.39))


def point(d, h, delta, JCA, S):
    M = Model(L, (1 + delta, 1 - delta, JCA), d, h)
    if S is None: S = M.init(R=5.)
    S = M.relax(S, sweeps=8000, tol=1e-12); res, _ = measure(M, S)
    w, ch = hessian_modes(M, S)
    cant = [wi for wi, ci in zip(w, ch) if ci < -0.5]
    return S, res, (cant[0] if cant else np.nan), w


def scan(d, h, delta, rows, P_start=0.10, P_stop=-1.0):
    P0 = 1 - delta ** 2; Jb = brentq(lambda x: hminus((1 + delta, 1 - delta, x)) - h, 0.2, 1 - delta - 1e-6)   # bulk transition
    Pb = P0 - 2 * Jb; S = None; pts = []; step = 0.02; P = P_start; fine = False; status = 'no onset down to P_last'
    while P > max(Pb + 0.004, P_stop):
        Sprev = None if S is None else S.copy()
        S, res, lam, w = point(d, h, delta, (P0 - P) / 2, S)
        broken = res['sep_AC'] > 0.03 or not np.isfinite(lam) or lam < 0
        if res['nz_min'] > -0.5: status = 'skyrmion lost'; break
        if broken:
            if fine or Sprev is None: status = 'onset'; break
            fine = True; S = Sprev; P += step; step = 0.002; P -= step; continue
        pts.append((P, lam, res['R_A'], res['R_B'], res['R_C']))
        rows.append(dict(d=d, h=h, delta=delta, J_CA=(P0 - P) / 2, P=P, P_bulk=Pb, lam_E=lam, R_A=res['R_A'], R_B=res['R_B'], R_C=res['R_C'], lam0=w[0], lam1=w[1], lam2=w[2], lam3=w[3]))
        P -= step
    p = np.array(pts); Pstar = np.nan
    if status == 'onset' and len(p) >= 3:
        c = np.polyfit(p[-3:, 0], p[-3:, 1], 1); Pstar = -c[1] / c[0]
        if not (p[-1, 0] - 0.004 < Pstar < p[-1, 0] + 1e-9): Pstar = p[-1, 0] - 0.001
    last = p[-1] if len(p) else [np.nan] * 5
    if status == 'onset' and last[1] > 0.005: status, Pstar = 'antiphase character lost', np.nan      # not a zero crossing of the doublet
    print(f'd={d} h={h} delta={delta:.2f}: bulk at P={Pb:+.4f} ; {status} ; P*={Pstar:+.4f} ; last symmetric P={last[0]:+.4f} lam_E={last[1]:+.5f}  R_A={last[2]:.2f} R_B={last[3]:.2f} R_C={last[4]:.2f}', flush=True)
    return rows, dict(d=d, h=h, delta=delta, P_bulk=Pb, status=status, P_star=Pstar, P_last=last[0], lam_last=last[1], R_A=last[2], R_B=last[3], R_C=last[4])


def _job(a): return scan(a[0], a[1], a[2], [])


def run():
    from multiprocessing import Pool
    rows, summ = [], []
    with Pool(os.cpu_count()) as pool:
        for r, sm in pool.imap(_job, [(d, h, dl) for d, h in CASES for dl in DELTAS]): rows += r; summ.append(sm)
    for name, data in (('generic_onset.csv', rows), ('generic_onset_summary.csv', summ)):
        with open('data/' + name, 'w', newline='') as f:
            wr = csv.writer(f); wr.writerow([f'# J_AB=1+delta, J_BC=1-delta, L={L}, S=1; lam_E = Hessian eigenvalue of the A-C relative-displacement doublet; P_bulk = bulk transition at this field']); wr.writerow(list(data[0].keys()))
            for r in data: wr.writerow(list(r.values()))


def figure():
    import pandas as pd
    s = pd.read_csv('data/generic_onset_summary.csv', skiprows=1); r = pd.read_csv('data/generic_onset.csv', skiprows=1)
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True); cols = ['#2166ac', '#b2182b', '#1b7837']
    ax = axs[0]
    for c, ((d, h), g) in zip(cols, s.groupby(['d', 'h'], sort=False)):
        ok = g.status == 'onset'; x = g.delta[ok] ** 2; y = g.P_star[ok]
        ax.plot(x, y, 'o', color=c, ms=7, label=f'd = {d}, h = {h}')
        k = np.polyfit(x, y, 2); xx = np.linspace(0, x.max(), 50); ax.plot(xx, np.polyval(k, xx), '-', color=c, lw=1)
        ax.plot(g.delta ** 2, g.P_bulk, '--', color=c, lw=1); ax.set_xlim(-0.0003, 0.0125)
        print(f'd={d} h={h}:  P* = {k[2]:+.4f} {k[1]:+.2f} delta^2 {k[0]:+.0f} delta^4')
    ax.axhline(0, color='0.5', lw=.8); ax.set_xlabel(r'$\delta^2$,   $J_{AB}=1+\delta,\ J_{BC}=1-\delta$'); ax.set_ylabel('$P$'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title('(a) onset $P^*$ (symbols), bulk transition (dashed)')
    ax = axs[1]; g = r[(r.d == 0.4) & (r.h == 0.25)]; cm = plt.get_cmap('viridis')
    for dl in sorted(g.delta.unique()):
        q = g[g.delta == dl]; ax.plot(q.P, q.lam2, '-', color=cm(dl / 0.26), lw=1.3, label=f'{dl:.2f}' if round(dl * 100) % 4 == 0 else None)
    ax.axhline(0, color='0.4', lw=.8); ax.set_xlabel('$P$'); ax.set_ylabel('lowest non-zero Hessian eigenvalue (doublet)'); ax.invert_xaxis(); ax.legend(title=r'$\delta$', fontsize=7.5); ax.grid(alpha=.3)
    ax.set_title('(b) softening of the doublet, d = 0.4, h = 0.25')
    ax = axs[2]; g = s[(s.d == 0.4) & (s.h == 0.25)]
    ax.plot(g.delta, g.R_A, 'o-', color='#2166ac', label='$R_A$'); ax.plot(g.delta, g.R_B, 's-', color='0.3', label='$R_B$'); ax.plot(g.delta, g.R_C, '^-', color='#b2182b', label='$R_C$')
    ax.set_xlabel(r'$\delta$'); ax.set_ylabel('sublattice skyrmion radius at the last symmetric point'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title('(c) radii at the last point before the onset or the expansion')
    fig.suptitle('Off the mirror line: the onset of the spontaneous core separation exists only in a narrow strip', fontsize=12)
    fig.savefig('fig13_generic_onset.png')


def _deep(a):
    """large asymmetry, down to the bulk transition: lowest non-zero doublet and core separation, no mode classification"""
    d, h, delta = a; P0 = 1 - delta ** 2; Jb = brentq(lambda x: hminus((1 + delta, 1 - delta, x)) - h, 0.2, 1 - delta - 1e-6); Pb = P0 - 2 * Jb
    out = []; S = None
    for P in np.arange(-0.02, Pb + 0.002, -0.006):
        M = Model(L, (1 + delta, 1 - delta, (P0 - P) / 2), d, h)
        if S is None: S = M.init(R=5.)
        S = M.relax(S, sweeps=12000, tol=1e-12); res, _ = measure(M, S); w, ch = hessian_modes(M, S)
        out.append(dict(d=d, h=h, delta=delta, P=P, P_bulk=Pb, sep_AC=res['sep_AC'], lam2=w[2], lam3=w[3], char2=ch[2], R_A=res['R_A'], R_B=res['R_B'], R_C=res['R_C'], nz_min=res['nz_min'], kappa_bg=res['kappa_bg']))
        q = out[-1]; print(f'delta={delta:.2f} P={P:+.3f} (bulk {Pb:+.3f}): sep_AC={q["sep_AC"]:.4f} lam2={w[2]:+.5f} lam3={w[3]:+.5f} char={ch[2]:+.2f}  R_A={q["R_A"]:.2f} R_C={q["R_C"]:.2f} nz_min={q["nz_min"]:+.2f}', flush=True)
    return out


def deep():
    from multiprocessing import Pool
    with Pool(os.cpu_count()) as pool: rows = sum(pool.map(_deep, [(0.4, 0.25, dl) for dl in (0.08, 0.12, 0.16, 0.20)]), [])
    with open('data/generic_onset_deep.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('run', 'all'): run()
    if what in ('fig', 'all'): figure()
    if what == 'deep': deep()
