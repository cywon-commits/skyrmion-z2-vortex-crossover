"""Radial eigenvalue problem for the A<->C antisymmetric block on an axisymmetric skyrmion (mirror line J_AB = J_BC = 1).

Background: the hub director n = (s sin(theta) r^, cos(theta) z^), s = -1, solves the chiral-magnet equation with
    A = 3/4,  D = (3/2) d,  H = h / (2 - J_CA)        (collinear chiral magnet per unit J_Sigma = 2 - J_CA; the O(h) canting of A, C against B does not change it)
Reduced operator on tangent fields eta = p(r) cos(phi) e1 + q(r) sin(phi) e2  (e1 = d n/d theta, e2 = s phi^):
    H_- = 3P - P rho + J_CA G + gamma h cos(theta),   G = K - rho + (H/2) cos(theta) >= 0,   gamma = 1 - J_CA / (2 (2 - J_CA))
    K = -(3/4) lap - (3/2) d DMI,   rho = (3/4)(theta'^2 + sin^2/r^2) - (3/2) d s (theta' + sin cos / r)
G annihilates the translation mode p = theta', q = -sin(theta)/r (checked numerically below).
The onset is 3 P* = -min eig [ J_CA G + gamma h cos(theta) - P rho ].  Lengths scale as 1/d, energies as d^2: P* = d^2 F(b)/3, b = h/d^2.
Run from scripts/ ; writes data/radial_mode.csv, data/radial_mode_profiles.npz and fig12_radial_mode.png"""
import numpy as np, os, csv, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp
from scipy.linalg import eigh
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('data', exist_ok=True)
S_HEL = -1.0


def profile(d, H, n=1400):
    A, D = 0.75, 1.5 * d; Rmax = min(16.0 / d, 14.0 * np.sqrt(2 * A / H)); eps = 1e-5 * Rmax
    def rhs(r, y):
        th, tp = y; return np.vstack([tp, -tp / r + np.sin(th) * np.cos(th) / r ** 2 + (D * S_HEL / A) * np.sin(th) ** 2 / r + (H / (2 * A)) * np.sin(th)])
    def bc(ya, yb): return np.array([ya[0] - np.pi, yb[0]])
    best = None
    for R0 in np.array([0.6, 1.0, 1.5, 2.2, 3.0, 0.3, 0.15, 0.08, 0.04]) / d:
        r = np.linspace(eps, Rmax, 4000); kap = np.sqrt(H / (2 * A)); th0 = 2 * np.arctan2(R0 * np.exp(-kap * (r - R0) * (r > R0)), r)
        sol = solve_bvp(rhs, bc, r, np.vstack([th0, np.gradient(th0, r)]), tol=1e-7, max_nodes=200000)
        if not sol.success: continue
        rr = np.linspace(eps, Rmax, 20000); th = sol.sol(rr)[0]
        if th.max() > np.pi + 1e-3 or th.min() < -1e-3 or abs(th[len(th) // 3]) > 3.0: continue      # monotone skyrmion only
        Rs = rr[np.argmin(np.abs(th - np.pi / 2))]
        if Rs < 12 * Rmax / n: continue
        best = sol; break
    if best is None: raise RuntimeError('no skyrmion profile')
    dr = Rmax / n; r = (np.arange(n) + 0.5) * dr; y = best.sol(r)
    return r, dr, y[0], y[1]


def matrices(r, dr, th, tp, d, coefJ, V, stiff=1.0):
    """quadratic form  int r dr { coefJ * [ (3/4)|grad eta|^2 - (3/2) d Lambda(eta,eta) ] + V(r) |eta|^2 } for (p cos, q sin); returns K, N"""
    n = len(r); c, sn = np.cos(th), np.sin(th); K = np.zeros((2 * n, 2 * n)); w = r * dr
    rm = 0.5 * (r[1:] + r[:-1]); kk = coefJ * 0.75 * rm / dr                       # derivative terms on intervals
    for off in (0, n):
        i = np.arange(n - 1) + off
        K[i, i] += kk; K[i + 1, i + 1] += kk; K[i, i + 1] -= kk; K[i + 1, i] -= kk
    Mpp = coefJ * (0.75 * (tp ** 2 + (1 + c ** 2) / r ** 2) - 1.5 * d * S_HEL * (tp - sn * c / r)) + V
    Mqq = coefJ * 0.75 * 2 / r ** 2 + V
    Mpq = coefJ * (0.75 * 2 * c / r ** 2 + 1.5 * d * S_HEL * sn / r)
    i = np.arange(n); K[i, i] += w * Mpp; K[i + n, i + n] += w * Mqq; K[i, i + n] += w * Mpq; K[i + n, i] += w * Mpq
    N = np.diag(np.concatenate([w, w]))
    return K, N


def solve(d, b, JCA=None, verbose=False):
    h = b * d * d; P = 0.0; out = None
    for it in range(6):
        J2 = 0.5 * (1 - P) if JCA is None else JCA; H = h / (2 - J2); gam = 1 - J2 / (2 * (2 - J2))
        r, dr, th, tp = profile(d, H); c, sn = np.cos(th), np.sin(th)
        rho = 0.75 * (tp ** 2 + sn ** 2 / r ** 2) - 1.5 * d * S_HEL * (tp + sn * c / r)
        # check: G annihilates the translation mode
        KG, N = matrices(r, dr, th, tp, d, 1.0, -rho + 0.5 * H * c); t = np.concatenate([tp, -sn / r]); zero = (t @ KG @ t) / (t @ N @ t)
        Kop, _ = matrices(r, dr, th, tp, d, J2, -(1 - J2) * rho + h * c)          # H_- - 3P  (exact form: -J2 w + (1-J2)(3-rho) + h cos)
        w_, v_ = eigh(Kop, N, subset_by_index=[0, 2]); lam = w_[0]; Pn = -lam / 3
        if verbose: print(f'   it {it}: J_CA={J2:.5f} H={H:.4f}  translation check <t|G|t>/<t|t>={zero:+.2e}  lowest={lam:+.5f}  P*={Pn:.5f}')
        v = v_[:, 0]; nrm = v @ N @ v; n = len(r); p, q = v[:n], v[n:]
        tr = t / np.sqrt(t @ N @ t); wgt = lambda f, vec: (vec @ (N * np.concatenate([f, f])) @ vec) / (vec @ N @ vec)
        out = dict(d=d, b=b, h=h, J_CA=J2, P_star=Pn, P_star_over_d2=Pn / d ** 2, radius=r[np.argmin(np.abs(th - np.pi / 2))], translation_check=zero,
                   rigid_value=(tr @ Kop @ tr) / 3 * -1, mean_nz_true=wgt(c, v), mean_nz_rigid=wgt(c, tr), overlap_with_rigid=(v @ N @ tr) ** 2 / nrm,
                   second=w_[1], continuum_edge=J2 * 0.5 * H + gam * h)
        prof = dict(r=r, theta=th, p=p / np.sqrt(nrm), q=q / np.sqrt(nrm), p_rigid=tr[:n], q_rigid=tr[n:])
        if JCA is not None or abs(Pn - P) < 1e-6: break
        P = Pn
    return out, prof


def scalar_bound(d, b, J2=0.5):
    """restricted class eta = f(r) * (translation mode): <f t|G|f t> = (3/4) int |grad f|^2 |t|^2 exactly, so
    3 P >= -min_f int r dr w [ (3/4) J2 f'^2 + gamma h cos(theta) f^2 ] / int r dr w f^2,  w = (theta'^2 + sin^2/r^2)/2"""
    h = b * d * d; H = h / (2 - J2); gam = 1 - J2 / (2 * (2 - J2)); r, dr, th, tp = profile(d, H); n = len(r)
    w = 0.5 * (tp ** 2 + np.sin(th) ** 2 / r ** 2); K = np.zeros((n, n)); i = np.arange(n - 1)
    kk = 0.75 * J2 * 0.5 * (r[1:] * w[1:] + r[:-1] * w[:-1]) / dr
    K[i, i] += kk; K[i + 1, i + 1] += kk; K[i, i + 1] -= kk; K[i + 1, i] -= kk
    K[np.arange(n), np.arange(n)] += r * dr * w * gam * h * np.cos(th); N = np.diag(r * dr * w)
    lam = eigh(K, N, eigvals_only=True, subset_by_index=[0, 0])[0]
    Rs = r[np.argmin(np.abs(th - np.pi / 2))]
    return -lam / 3 / d ** 2, Rs * d, np.sqrt(1.5 / H) * d


def asymptotics():
    rows = []
    print('     b     R*d    L_H*d   L_H/R   P*/d^2 exact   scalar class   ratio')
    for b in (1.3, 1.5625, 2.1875, 3.2, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        try: o, _ = solve(0.05, b, JCA=0.5); ps, Rd, LH = scalar_bound(0.05, b)
        except RuntimeError: print(f'{b:8.3f}  no profile on this grid'); continue
        rows.append(dict(b=b, R_d=Rd, LH_d=LH, P_exact_over_d2=o['P_star_over_d2'], P_scalar_over_d2=ps, mean_nz_true=o['mean_nz_true'], overlap_with_rigid=o['overlap_with_rigid']))
        print(f'{b:8.3f} {Rd:7.4f} {LH:7.4f} {LH / Rd:7.2f}   {o["P_star_over_d2"]:.4f}         {ps:.4f}         {ps / o["P_star_over_d2"]:.3f}', flush=True)
    with open('data/radial_mode_asymptotics.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['# d -> 0 limit (J_CA = 1/2): exact radial eigenvalue vs the scalar class eta = f(r) x translation mode']); wr.writerow(list(rows[0].keys()))
        for r_ in rows: wr.writerow(list(r_.values()))


def run():
    rows = []; profs = {}
    print('universal function (d -> 0: J_CA = 1/2 fixed), evaluated with d = 0.05')
    for b in (1.3, 1.4, 1.5625, 1.875, 2.1875, 2.6, 3.2, 4.0, 5.0, 6.5, 8.0):
        try:
            o, pr = solve(0.05, b, JCA=0.5); o['kind'] = 'universal'; rows.append(o)
            print(f'  b={b:6.4f}  R*d={o["radius"] * 0.05:.3f}  P*/d^2={o["P_star_over_d2"]:.4f}  rigid-shift estimate/d^2={o["rigid_value"] / 0.05 ** 2:+.4f}  <n_z> true/rigid={o["mean_nz_true"]:+.3f}/{o["mean_nz_rigid"]:+.3f}  overlap={o["overlap_with_rigid"]:.3f}  check={o["translation_check"]:+.1e}', flush=True)
            if b in (1.5625, 2.1875): profs[b] = pr
        except RuntimeError as e: print(f'  b={b}: {e}')
    print('self-consistent J_CA = (1 - P*)/2 at the lattice parameters')
    for d, h in ((0.4, 0.25), (0.4, 0.30), (0.4, 0.35), (0.5, 0.39), (0.3, 0.14)):
        o, pr = solve(d, h / d ** 2, verbose=False); o['kind'] = 'self-consistent'; rows.append(o)
        print(f'  d={d} h={h}: R={o["radius"]:.2f}  J_CA*={o["J_CA"]:.4f}  P*={o["P_star"]:.4f}  P*/d^2={o["P_star_over_d2"]:.4f}', flush=True)
    keys = ['kind'] + [k for k in rows[0] if k != 'kind']
    with open('data/radial_mode.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['# radial eigenproblem of the reduced antisymmetric operator, mirror line J_AB=J_BC=1; lengths in lattice units']); wr.writerow(keys)
        for r_ in rows: wr.writerow([r_[k] for k in keys])
    np.savez_compressed('data/radial_mode_profiles.npz', **{f'{k}_b{b}': v for b, pr in profs.items() for k, v in pr.items()})


def figure():
    A = np.genfromtxt('data/radial_mode.csv', delimiter=',', skip_header=1, names=True, dtype=None, encoding=None); F = np.load('data/radial_mode_profiles.npz')
    u = A[A['kind'] == 'universal']; sc = A[A['kind'] == 'selfconsistent'] if 'selfconsistent' in A['kind'] else A[A['kind'] == 'self-consistent']
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True); ax = axs[0]
    ax.plot(u['b'], u['P_star_over_d2'], 'k-o', ms=5, label=r'continuum theory, $d\to0$')
    ax.plot(sc['b'], sc['P_star_over_d2'], 's', color='0.45', ms=8, label='continuum theory at the lattice parameters')
    tri = np.array([(0.25 / 0.16, 0.0326 / 0.16), (0.30 / 0.16, 0.0330 / 0.16), (0.35 / 0.16, 0.0334 / 0.16)]); ax.plot(tri[:, 0], tri[:, 1], '^', color='#2166ac', ms=9, label='triangular lattice, d = 0.4')
    ax.plot([0.39 / 0.25], [0.0564 / 0.25], 'v', color='#b2182b', ms=9, label='triangular lattice, d = 0.5'); ax.errorbar([0.14 / 0.09], [0.025 / 0.09], yerr=[[0.05], [0]], uplims=True, fmt='_', color='#1b7837', ms=12, capsize=4, label='triangular lattice, d = 0.3 (upper bound)')
    ax.axhline(0.125, color='0.5', ls=':', label=r'local wall estimate $d^2/8$'); ax.set_xlabel(r'reduced field $b=h/d^2$'); ax.set_ylabel(r'$P^*/d^2$'); ax.set_ylim(0, None); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title(r'(a) onset of the non-collinear interior: $P^*=d^2F(b)/3$')
    ax = axs[1]; ax.plot(u['b'], u['mean_nz_rigid'], 'o--', color='#2166ac', label='rigid relative shift'); ax.plot(u['b'], u['mean_nz_true'], 'o-', color='#b2182b', label='soft mode')
    ax2 = ax.twinx(); ax2.plot(u['b'], u['overlap_with_rigid'], 'k:', label='overlap$^2$ with the rigid shift'); ax2.set_ylim(0, 1.05); ax2.set_ylabel('overlap$^2$')
    ax.axhline(0, color='0.4', lw=.8); ax.set_xlabel(r'$b=h/d^2$'); ax.set_ylabel(r'$\langle n_z\rangle$ weighted by the mode'); ax.legend(fontsize=8, loc='lower left'); ax2.legend(fontsize=8, loc='upper right'); ax.grid(alpha=.3)
    ax.set_title('(b) the soft mode sits in the core')
    ax = axs[2]; bkey = 2.1875; r = F[f'r_b{bkey}'] * 0.05; th = F[f'theta_b{bkey}']
    sg = np.sign(F[f'p_b{bkey}'][np.argmax(np.abs(F[f'p_b{bkey}']))] * F[f'p_rigid_b{bkey}'][np.argmax(np.abs(F[f'p_rigid_b{bkey}']))])
    ax.plot(r, sg * F[f'p_b{bkey}'], '-', color='#b2182b', label='soft mode, polar part $p$'); ax.plot(r, sg * F[f'q_b{bkey}'], '--', color='#b2182b', label='soft mode, azimuthal part $q$')
    ax.plot(r, F[f'p_rigid_b{bkey}'], '-', color='#2166ac', label="rigid shift, $p=\\theta'$"); ax.plot(r, F[f'q_rigid_b{bkey}'], '--', color='#2166ac', label=r'rigid shift, $q=-\sin\theta/r$')
    ax3 = ax.twinx(); ax3.plot(r, np.cos(th), color='0.6', lw=1); ax3.set_ylabel(r'$n_z=\cos\theta$ (grey)'); ax.set_xlim(0, 6); ax.set_xlabel(r'$r\,d$'); ax.set_ylabel('mode amplitude (unit norm)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title(f'(c) radial shape of the modes at $b={bkey}$')
    fig.suptitle('Mirror line, continuum theory: radial eigenproblem of the antisymmetric (A–C) block on the skyrmion', fontsize=12)
    fig.savefig('fig12_radial_mode.png')


def bp_comparison():
    """the scalar problem on a Belavin-Polyakov profile of the same radius R: with u = cos(theta),
    -3 P = (3 J_CA / 4 R^2) min_f int du [ (1-u)^3 (1+u) f_u^2 + g u f^2 ] / int du f^2,   g = gamma h R^2 / (3 J_CA / 4)
    compared with the scalar problem on the true profile (same code, same grid)."""
    def scal(r, dr, th, tp, J2, gh):
        w = 0.5 * (tp ** 2 + np.sin(th) ** 2 / r ** 2); n = len(r); K = np.zeros((n, n)); i = np.arange(n - 1)
        kk = 0.75 * J2 * 0.5 * (r[1:] * w[1:] + r[:-1] * w[:-1]) / dr
        K[i, i] += kk; K[i + 1, i + 1] += kk; K[i, i + 1] -= kk; K[i + 1, i] -= kk
        K[np.arange(n), np.arange(n)] += r * dr * w * gh * np.cos(th)
        return eigh(K, np.diag(r * dr * w), eigvals_only=True, subset_by_index=[0, 0])[0], (r * w * np.cos(th)).sum() / (r * w).sum()
    d, J2 = 0.05, 0.5; gam = 1 - J2 / (2 * (2 - J2)); rows = []
    print('     b     R*d      g     true profile   BP same R   ratio   <cos theta>_w true   rigid shift alone')
    for b in (1.3, 1.5625, 2.1875, 3.2, 4.0, 8.0, 16.0):
        h = b * d * d; r, dr, th, tp = profile(d, h / (2 - J2)); R = r[np.argmin(np.abs(th - np.pi / 2))]
        l1, c1 = scal(r, dr, th, tp, J2, gam * h); l2, _ = scal(r, dr, 2 * np.arctan2(R, r), -2 * R / (r ** 2 + R ** 2), J2, gam * h)
        rows.append(dict(b=b, R_d=R * d, g=gam * h * R * R / (0.75 * J2), P_true_profile=-l1 / 3 / d ** 2, P_BP=-l2 / 3 / d ** 2, mean_cos_true=c1, P_rigid_only=-gam * b * c1 / 3))
        q = rows[-1]; print(f'{b:8.3f} {q["R_d"]:7.4f} {q["g"]:7.3f}   {q["P_true_profile"]:.4f}        {q["P_BP"]:.4f}     {q["P_BP"] / q["P_true_profile"]:.2f}      {c1:+.4f}             {q["P_rigid_only"]:+.4f}')
    x = np.log([q['b'] for q in rows[:-1]]); k = np.polyfit(x, [q['P_true_profile'] for q in rows[:-1]], 1)
    print(f'interpolation for 1.3 <= b <= 8 (scalar class):  P*/d^2 = {k[1]:.3f} + {k[0]:.3f} ln b')
    with open('data/radial_mode_bp.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['# d -> 0 limit (J_CA = 1/2), scalar class: true skyrmion profile versus Belavin-Polyakov profile of the same radius; P in units of d^2']); wr.writerow(list(rows[0].keys()))
        for q in rows: wr.writerow(list(q.values()))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('run', 'all'): run()
    if what in ('fig', 'all'): figure()
    if what == 'asym': asymptotics()
    if what == 'bp': bp_comparison()
