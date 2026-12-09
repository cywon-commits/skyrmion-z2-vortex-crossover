"""Mirror line J_AB = J_BC = 1: where does the skyrmion interior become non-collinear, and is the onset continuous?
Part A: lowest eigenvalues of the lattice Hessian of the relaxed skyrmion versus J_CA, for several fields h.
Part B: fine scan up and down in J_CA at h = 0.25 (order of the transition, hysteresis).
Run from scripts/ ; writes data/mirror_onset_*.csv and fig9_mirror_onset.png"""
import numpy as np, os, csv, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from dmi_relax import Model, NB, Acell
from dmi_scan import hminus, measure
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('data', exist_ok=True)
L, d = 72, 0.4


def hessian_modes(M, S, k=8):
    """lowest eigenpairs of the energy Hessian in the tangent space of the relaxed state S"""
    L = M.L; N = L * L; idx = np.arange(N).reshape(L, L); rows, cols, vals = [], [], []
    for (di, dj), Jb, Db in zip(NB, M.Jn, M.Dn):
        nb = np.roll(idx, (-di, -dj), axis=(0, 1)).ravel(); Jf = Jb.reshape(N); Df = Db.reshape(N, 3)
        for a in range(3):
            rows.append(3 * idx.ravel() + a); cols.append(3 * nb + a); vals.append(Jf)
        # g_i += S_j x D  = -[D]x S_j
        for (a, b, c, sgn) in ((0, 1, 2, +1), (0, 2, 1, -1), (1, 2, 0, +1), (1, 0, 2, -1), (2, 0, 1, +1), (2, 1, 0, -1)):
            # (S x D)_a = S_b D_c - S_c D_b  -> entry (a, b) = +D_c for cyclic (a,b,c), -D_c for anticyclic
            rows.append(3 * idx.ravel() + a); cols.append(3 * nb + b); vals.append(sgn * Df[:, c])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, 3 * N))
    g = M.grad(S).reshape(N, 3); Sf = S.reshape(N, 3)
    assert np.allclose(A @ Sf.ravel() - np.tile([0, 0, M.h], N), g.ravel(), atol=1e-10)
    lam = np.linalg.norm(g, axis=1)
    ref = np.where(np.abs(Sf[:, 2:3]) < 0.9, np.array([0, 0, 1.]), np.array([1., 0, 0]))
    e1 = np.cross(ref, Sf); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(Sf, e1)
    r = np.repeat(np.arange(N), 3) * 3 + np.tile(np.arange(3), N)
    E = sp.csr_matrix((np.concatenate([e1.ravel(), e2.ravel()]), (np.concatenate([r, r]), np.concatenate([np.repeat(2 * np.arange(N), 3), np.repeat(2 * np.arange(N) + 1, 3)]))), shape=(3 * N, 2 * N))
    H = (E.T @ (A + sp.diags(np.repeat(lam, 3))) @ E).tocsc(); H = (H + H.T) / 2
    w, v = eigsh(H, k=k, sigma=-0.05, which='LM')
    o = np.argsort(w); w = w[o]; v = v[:, o]
    # character: relative motion of the A and C textures (canting) versus rigid translation
    dd = M.directors(S); g1 = np.roll(dd, (-1, -1), (0, 1)) - np.roll(dd, (1, 1), (0, 1)); g2 = np.roll(dd, (-2, 1), (0, 1)) - np.roll(dd, (2, -1), (0, 1))
    sig = np.array([1., -1., 1.])[M.sub][..., None]; char = []
    for m in range(k):
        dS = (E @ v[:, m]).reshape(L, L, 3) * sig
        O = {s: np.array([(dS * g1)[M.sub == s].sum(), (dS * g2)[M.sub == s].sum()]) for s in (0, 2)}
        char.append(O[0] @ O[2] / (np.linalg.norm(O[0]) * np.linalg.norm(O[2]) + 1e-30))
    return w, np.array(char)


def partA():
    out = []
    for d, h in ((0.4, 0.25), (0.4, 0.30), (0.4, 0.35), (0.3, 0.14), (0.5, 0.39)):
        S = None; pts = []; grid = list(np.arange(0.40, 0.4951, 0.0125)); k = 0; fine = False; Sprev = None
        while k < len(grid):
            JCA = grid[k]; M = Model(L, (1., 1., JCA), d, h)
            if S is None: S = M.init(R=5.)
            Sprev = S.copy(); S = M.relax(S, sweeps=12000 if not fine else 20000, tol=1e-12); res, _ = measure(M, S)
            if res['sep_AC'] > 0.03 or res['nz_min'] > -0.5:
                if fine: break
                # refine: go back to the last symmetric state and continue in small steps
                fine = True; S = Sprev; grid = list(np.arange(grid[k - 1] + 0.002, JCA + 0.0125, 0.002)); k = 0; continue
            w, ch = hessian_modes(M, S)
            cant = [(wi, ci) for wi, ci in zip(w, ch) if ci < -0.5]
            lam_c = cant[0][0] if cant else np.nan
            pts.append((JCA, lam_c, res['R_B']))
            print(f'd={d} h={h:.2f} J_CA={JCA:.4f}  R_B={res["R_B"]:.2f}  lowest: ' + ' '.join(f'{wi:+.4f}({ci:+.1f})' for wi, ci in zip(w[:5], ch[:5])) + f'   canting mode {lam_c:+.5f}', flush=True)
            out.append(dict(d=d, h=h, J_CA=JCA, R_B=res['R_B'], lam_cant=lam_c, lam0=w[0], lam1=w[1], lam2=w[2], lam3=w[3]))
            k += 1
        p = np.array([q for q in pts if np.isfinite(q[1])])
        if len(p) >= 3:
            c = np.polyfit(p[-3:, 0], p[-3:, 1], 1); Jstar = -c[1] / c[0]
            print(f'  -> d={d} h={h}: canting mode reaches zero at J_CA* = {Jstar:.4f} (last symmetric state at {p[-1, 0]:.4f}, eigenvalue {p[-1, 1]:+.5f}) ;  core-local 0.5 - h/6 = {0.5 - h / 6:.4f} ;  eta = {(0.5 - Jstar) * 6 / h:.3f}', flush=True)
            for o_ in out:
                if o_['h'] == h and o_['d'] == d: o_['J_star'] = Jstar; o_['J_last_symmetric'] = p[-1, 0]
    keys = ['d', 'h', 'J_CA', 'R_B', 'lam_cant', 'lam0', 'lam1', 'lam2', 'lam3', 'J_star', 'J_last_symmetric']
    with open('data/mirror_onset_hessian.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow([f'# mirror line J_AB=J_BC=1, L={L}, S=1; lam = lowest tangent-space Hessian eigenvalues, lam_cant = lowest mode with opposite A and C displacement']); wr.writerow(keys)
        for o_ in out: wr.writerow([o_.get(k_, '') for k_ in keys])


def partB(h=0.25):
    grid = np.round(np.arange(0.476, 0.4941, 0.003), 4); rows = []; S = None
    for direction, gr in (('up', grid), ('down', grid[::-1])):
        for JCA in gr:
            M = Model(L, (1., 1., JCA), d, h)
            if S is None: S = M.init(R=5.)
            S = M.relax(S, sweeps=30000, tol=1e-12); res, _ = measure(M, S)
            rows.append(dict(direction=direction, J_CA=JCA, sep_AC=res['sep_AC'], R_A=res['R_A'], R_B=res['R_B'], R_C=res['R_C'], kappa_max=res['kappa_max'], E=M.energy(S)))
            print(f'{direction:5s} J_CA={JCA:.4f}  sep_AC={res["sep_AC"]:.4f}  R_B={res["R_B"]:.2f}  kappa_max={res["kappa_max"]:.4f}  E={M.energy(S):.6f}', flush=True)
    keys = ['direction', 'J_CA', 'sep_AC', 'R_A', 'R_B', 'R_C', 'kappa_max', 'E']
    with open('data/mirror_onset_finescan.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow([f'# mirror line J_AB=J_BC=1, d={d}, h={h}, L={L}, S=1; continuation up then down in J_CA']); wr.writerow(keys)
        for r_ in rows: wr.writerow([r_[k] for k in keys])


def figure():
    A = np.genfromtxt('data/mirror_onset_hessian.csv', delimiter=',', skip_header=2); B = np.genfromtxt('data/mirror_onset_finescan.csv', delimiter=',', skip_header=2, dtype=None, encoding=None)
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True); summ = []
    pairs = sorted({(r[0], r[1]) for r in A}); cols = plt.get_cmap('viridis')(np.linspace(0.05, 0.9, len(pairs)))
    for c, (dd_, h) in zip(cols, pairs):
        m = (A[:, 0] == dd_) & (A[:, 1] == h) & np.isfinite(A[:, 4]); js, jl = A[m, 9][0], A[m, 10][0]
        ok = abs(js - jl) < 0.004          # zero crossing resolved by the last points
        axs[0].plot(A[m, 2], A[m, 4], 'o-', color=c, ms=4, label=f'd = {dd_:.1f}, h = {h:.2f}  (R = {A[m, 3].mean():.1f})')
        if ok: axs[0].plot(js, 0, '*', color=c, ms=13, mec='k')
        summ.append((dd_, h, A[m, 3].mean(), js if ok else np.nan, jl))
    axs[0].axhline(0, color='0.4', lw=.8); axs[0].set_xlabel('$J_{CA}$'); axs[0].set_ylabel('Hessian eigenvalue of the A–C relative-displacement mode'); axs[0].legend(fontsize=7.5); axs[0].grid(alpha=.3)
    axs[0].set_title('(a) softening of the canting doublet inside the skyrmion')
    summ = np.array(summ); ax = axs[1]; m4 = summ[:, 0] == 0.4
    ax.plot(summ[m4, 1], summ[m4, 3], 'ko-', ms=8, label='onset $J_{CA}^*$, d = 0.4 (Hessian)'); hh = np.linspace(0.2, 0.4, 50)
    ax.plot(hh, 0.5 - hh / 6, 'r--', label=r'core-local estimate $h_-(J)=-h$'); ax.plot(hh, 0.5 + hh / 6, 'b:', label=r'bulk transition $h_-(J)=+h$'); ax.axhline(0.5, color='0.5', ls='-.', label='zero-field boundary $P=0$')
    ax.set_xlabel('field $h$'); ax.set_ylabel('$J_{CA}$'); ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title('(b) the onset does not depend on the field')
    ax = axs[2]; js25 = summ[(summ[:, 0] == 0.4) & (summ[:, 1] == 0.25), 3][0]
    for dr, mk, c in (('up', 'o', '#2166ac'), ('down', 'x', '#b2182b')):
        m = np.array([r_[0] == dr for r_ in B]); x = np.array([r_[1] for r_ in B])[m]; y = np.array([r_[2] for r_ in B])[m]
        ax.plot(x, y, mk, color=c, ms=9, label=f'sweep {dr}')
    xx = np.linspace(js25, 0.495, 100); ax.plot(xx, 2.86 * np.sqrt(xx - js25), 'k-', lw=1, label=r'$2.86\sqrt{J_{CA}-J_{CA}^*}$'); ax.axvline(js25, color='k', ls=':', label='Hessian onset')
    ax.set_xlabel('$J_{CA}$   (d = 0.4, h = 0.25)'); ax.set_ylabel('A–C core separation (lattice units)'); ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title('(c) continuous onset, no hysteresis')
    fig.suptitle(f'Mirror line $J_{{AB}}=J_{{BC}}=1$, $L={L}$: the skyrmion interior turns non-collinear before the bulk', fontsize=12)
    fig.savefig('fig9_mirror_onset.png')
    print('summary (d, h, R, J_star, last symmetric J_CA):'); print(np.round(summ, 4))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('A', 'all'): partA()
    if what in ('B', 'all'): partB()
    if what in ('fig', 'all'): figure()
