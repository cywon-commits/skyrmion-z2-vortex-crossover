"""Mirror line J_AB = J_BC = 1: is the soft mode a rigid relative shift of the sublattice skyrmions?
For each relaxed skyrmion:
  - reduced Hessian in the 6-dimensional space of rigid sublattice shifts (prediction: soft eigenvalue ~ mu * P, zero at J_CA = 1/2)
  - the true soft doublet of the full Hessian and its weight inside the rigid-shift space
  - linearised Landau-Lifshitz frequencies: the relative-gyration mode versus the three-sublattice Thiele prediction 3(1 - 2 J_CA)
Run from scripts/ ; writes data/internal_modes.csv and fig10_internal_modes.png"""
import numpy as np, os, csv, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.sparse as sp, scipy.linalg as sla
from scipy.sparse.linalg import eigsh, eigs
from dmi_relax import Model, NB
from dmi_scan import measure
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('data', exist_ok=True)
L, d = 72, 0.4


def build(M, S):
    L = M.L; N = L * L; idx = np.arange(N).reshape(L, L); rows, cols, vals = [], [], []
    for (di, dj), Jb, Db in zip(NB, M.Jn, M.Dn):
        nb = np.roll(idx, (-di, -dj), axis=(0, 1)).ravel(); Jf = Jb.reshape(N); Df = Db.reshape(N, 3)
        for a in range(3):
            rows.append(3 * idx.ravel() + a); cols.append(3 * nb + a); vals.append(Jf)
        for (a, b, c, sgn) in ((0, 1, 2, +1), (0, 2, 1, -1), (1, 2, 0, +1), (1, 0, 2, -1), (2, 0, 1, +1), (2, 1, 0, -1)):
            rows.append(3 * idx.ravel() + a); cols.append(3 * nb + b); vals.append(sgn * Df[:, c])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, 3 * N))
    g = M.grad(S).reshape(N, 3); Sf = S.reshape(N, 3); lam = np.linalg.norm(g, axis=1)
    ref = np.where(np.abs(Sf[:, 2:3]) < 0.9, np.array([0, 0, 1.]), np.array([1., 0, 0]))
    e1 = np.cross(ref, Sf); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(Sf, e1)
    r = np.repeat(np.arange(N), 3) * 3 + np.tile(np.arange(3), N)
    E = sp.csr_matrix((np.concatenate([e1.ravel(), e2.ravel()]), (np.concatenate([r, r]), np.concatenate([np.repeat(2 * np.arange(N), 3), np.repeat(2 * np.arange(N) + 1, 3)]))), shape=(3 * N, 2 * N))
    H = (E.T @ (A + sp.diags(np.repeat(lam, 3))) @ E).tocsc(); H = (H + H.T) / 2
    return H, E


def rigid_basis(M, S, E):
    """tangent-space vectors of rigid shifts of each sublattice texture along two lattice directions"""
    V = []
    for s in range(3):
        for sh in ((1, 1), (2, -1)):
            dS = np.roll(S, (-sh[0], -sh[1]), (0, 1)) - np.roll(S, (sh[0], sh[1]), (0, 1))
            dS = np.where((M.sub == s)[..., None], dS, 0.)
            V.append(E.T @ dS.ravel())
    return np.array(V).T          # (2N, 6): columns A1 A2 B1 B2 C1 C2


def analyse(JCA, h, S=None):
    M = Model(L, (1., 1., JCA), d, h)
    if S is None: S = M.init(R=5.)
    S = M.relax(S, sweeps=14000, tol=1e-12); res, _ = measure(M, S)
    H, E = build(M, S); V = rigid_basis(M, S, E)
    Hr = V.T @ (H @ V); O = V.T @ V; wr, cr = sla.eigh(Hr, O)                 # generalised eigenvalues = Rayleigh quotients
    # classify reduced modes: uniform (all sublattices together) / relative A-C (canting) / hub against rim
    def kind(c):
        cA, cB, cC = c[0:2], c[2:4], c[4:6]
        if cA @ cC < 0: return 'AC'
        return 'uniform' if cA @ cB > 0 else 'hub'
    kinds = [kind(cr[:, k]) for k in range(6)]
    lam_rigid = np.mean([w_ for w_, k_ in zip(wr, kinds) if k_ == 'AC'])
    # full Hessian
    w, v = eigsh(H, k=8, sigma=-0.05, which='LM'); o = np.argsort(w); w = w[o]; v = v[:, o]
    Oi = np.linalg.inv(O); best = None
    for m_ in range(8):
        c = Oi @ (V.T @ v[:, m_]); wgt = (V.T @ v[:, m_]) @ c
        if kind(c) == 'AC' and (best is None): best = (w[m_], wgt)
    lam_full, weight = best if best else (np.nan, np.nan)
    # dynamics: d/dt (u1,u2) = (+(Hu)_2, -(Hu)_1)
    n2 = H.shape[0]; ii = np.arange(0, n2, 2)
    Jm = sp.csr_matrix((np.concatenate([np.ones(len(ii)), -np.ones(len(ii))]), (np.concatenate([ii, ii + 1]), np.concatenate([ii + 1, ii]))), shape=(n2, n2))
    Mdyn = (Jm @ H).tocsc(); om_pred = 3 * (1 - 2 * JCA)
    ev, evec = eigs(Mdyn, k=40, sigma=1j * max(0.6 * om_pred, 0.02), which='LM')
    cand = []
    for k in range(len(ev)):
        if ev[k].imag <= 1e-4: continue
        x = evec[:, k]; c = Oi @ (V.T @ x); wgt = np.real(np.conj(V.T @ x) @ c) / np.real(np.vdot(x, x))
        cA, cC = c[0:2], c[4:6]; rel = np.real(np.vdot(cA, cC)) < 0
        cand.append((wgt if rel else 0., ev[k].imag))
    cand.sort(reverse=True); om, om_w = (cand[0][1], cand[0][0]) if cand else (np.nan, np.nan)
    out = dict(h=h, J_CA=JCA, R_B=res['R_B'], lam_rigid=lam_rigid, lam_full=lam_full, weight_in_rigid=weight, omega=om, omega_weight=om_w, omega_thiele=om_pred, bulk_optical=om_pred + h)
    print(f'h={h} J_CA={JCA:.4f} R={res["R_B"]:.2f} | reduced rigid-shift eigenvalues {np.round(wr, 4)} kinds {kinds}\n    lam_rigid(AC)={lam_rigid:+.5f}  lam_full(AC)={lam_full:+.5f}  weight of true mode in rigid space={weight:.3f} | omega={om:.4f} (rigid weight {om_w:.2f})  Thiele 3(1-2J_CA)={om_pred:.4f}  bulk optical edge={om_pred + h:.4f}', flush=True)
    return out, S


def run():
    rows = []
    for h in (0.25, 0.35):
        S = None
        for JCA in (0.40, 0.44, 0.46, 0.47, 0.478, 0.482):
            o, S = analyse(JCA, h, S); rows.append(o)
    keys = list(rows[0].keys())
    with open('data/internal_modes.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow([f'# mirror line J_AB=J_BC=1, d={d}, L={L}, S=1; Hessian eigenvalues are Rayleigh quotients (per unit norm)']); wr.writerow(keys)
        for r_ in rows: wr.writerow([r_[k] for k in keys])


def figure(Jstar=0.4835):
    A = np.genfromtxt('data/internal_modes.csv', delimiter=',', skip_header=2)
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True); Ps = 1 - 2 * Jstar
    for h, c in ((0.25, '#2166ac'), (0.35, '#b2182b')):
        m = A[:, 0] == h; x = A[m, 1]
        axs[0].plot(x, A[m, 3], 's', color=c, ms=7, label=f'rigid relative shift, h = {h}')
        p = np.polyfit(x, A[m, 3], 1); xx = np.linspace(0.4, 0.515, 10); axs[0].plot(xx, np.polyval(p, xx), ':', color=c, lw=1.2)
        print(f'h={h}: rigid-shift estimate extrapolates to zero at J_CA = {-p[1] / p[0]:.4f}')
        axs[1].plot(x, A[m, 5], 'o-', color=c, label=f'h = {h}')
        ok = (A[m, 7] > 0.3) & (A[m, 6] < A[m, 8])         # mode identified and below the rigid estimate
        axs[2].plot(x[ok], A[m, 6][ok], 'o', color=c, ms=8, label=f'lattice Landau–Lifshitz, h = {h}'); axs[2].plot(x, A[m, 9], ':', color=c, label=f'bulk optical edge $3P+h$, h = {h}')
    xx = np.linspace(0.40, 0.5, 50)
    axs[2].plot(xx, 3 * (1 - 2 * xx), 'k--', label=r'rigid three-sublattice Thiele: $3P$'); axs[2].plot(xx[xx < Jstar], 3 * (1 - 2 * xx[xx < Jstar] - Ps), 'k-', label=r'$3(P-P^*)$, $P^*=%.3f$' % Ps)
    axs[0].axhline(0, color='0.4', lw=.8); axs[0].axvline(0.5, color='0.5', ls='-.', label='$P=0$'); axs[0].axvline(Jstar, color='k', ls=':', label='true onset (full Hessian)')
    axs[0].set_xlabel('$J_{CA}$'); axs[0].set_ylabel('Hessian Rayleigh quotient'); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3); axs[0].set_title('(a) rigid relative shift softens at $P\\approx0$, for any field')
    axs[1].axvline(Jstar, color='k', ls=':'); axs[1].set_xlabel('$J_{CA}$'); axs[1].set_ylabel('weight of the lowest A–C mode in the rigid-shift space'); axs[1].set_ylim(0, 1.05); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3); axs[1].set_title('(b) the true soft mode is only partly a rigid shift')
    axs[2].set_ylim(0, 1.0); axs[2].set_xlabel('$J_{CA}$'); axs[2].set_ylabel('frequency (units of $JS$)'); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3); axs[2].set_title('(c) relative gyration of the sublattice skyrmions')
    fig.suptitle(f'Mirror line, $D_{{ij}}={d}J_{{ij}}$, $L={L}$: internal relative mode of the three sublattice skyrmions', fontsize=12)
    fig.savefig('fig10_internal_modes.png')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('run', 'all'): run()
    if what in ('fig', 'all'): figure()
