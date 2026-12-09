"""Mirror line J_AB = J_BC = 1: anatomy of the mode that softens inside the skyrmion, on the triangular lattice.
The tangent-space Hessian is split exactly into five pieces,
    exchange between deviations, DMI between deviations, exchange part of the local field, DMI part of the local field, Zeeman,
and evaluated on (i) the true soft mode and (ii) the rigid relative shift of the A and C sublattice textures.
Run from scripts/ ; writes data/mode_budget.csv, data/mode_budget_fields.npz and fig11_soft_mode_anatomy.png"""
import numpy as np, os, csv, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.sparse as sp, scipy.linalg as sla
from scipy.sparse.linalg import eigsh
from dmi_relax import Model, NB
from dmi_scan import measure
from internal_modes import rigid_basis
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('data', exist_ok=True)
L = 72; TERMS = ['exch_mode', 'dmi_mode', 'exch_field', 'dmi_field', 'zeeman']


def pieces(M, S):
    L = M.L; N = L * L; idx = np.arange(N).reshape(L, L); rJ, cJ, vJ, rD, cD, vD = [], [], [], [], [], []
    for (di, dj), Jb, Db in zip(NB, M.Jn, M.Dn):
        nb = np.roll(idx, (-di, -dj), axis=(0, 1)).ravel(); Jf = Jb.reshape(N); Df = Db.reshape(N, 3)
        for a in range(3):
            rJ.append(3 * idx.ravel() + a); cJ.append(3 * nb + a); vJ.append(Jf)
        for (a, b, c, sgn) in ((0, 1, 2, +1), (0, 2, 1, -1), (1, 2, 0, +1), (1, 0, 2, -1), (2, 0, 1, +1), (2, 1, 0, -1)):
            rD.append(3 * idx.ravel() + a); cD.append(3 * nb + b); vD.append(sgn * Df[:, c])
    AJ = sp.csr_matrix((np.concatenate(vJ), (np.concatenate(rJ), np.concatenate(cJ))), shape=(3 * N, 3 * N))
    AD = sp.csr_matrix((np.concatenate(vD), (np.concatenate(rD), np.concatenate(cD))), shape=(3 * N, 3 * N))
    Sf = S.reshape(N, 3); gJ = (AJ @ Sf.ravel()).reshape(N, 3); gD = (AD @ Sf.ravel()).reshape(N, 3)
    lJ = -np.einsum('ij,ij->i', Sf, gJ); lD = -np.einsum('ij,ij->i', Sf, gD); lZ = M.h * Sf[:, 2]
    ref = np.where(np.abs(Sf[:, 2:3]) < 0.9, np.array([0, 0, 1.]), np.array([1., 0, 0]))
    e1 = np.cross(ref, Sf); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(Sf, e1)
    r = np.repeat(np.arange(N), 3) * 3 + np.tile(np.arange(3), N)
    E = sp.csr_matrix((np.concatenate([e1.ravel(), e2.ravel()]), (np.concatenate([r, r]), np.concatenate([np.repeat(2 * np.arange(N), 3), np.repeat(2 * np.arange(N) + 1, 3)]))), shape=(3 * N, 2 * N))
    H = (E.T @ (AJ + AD + sp.diags(np.repeat(lJ + lD + lZ, 3))) @ E).tocsc(); H = (H + H.T) / 2
    return H, E, AJ, AD, lJ, lD, lZ


def budget(u3, AJ, AD, lJ, lD, lZ):
    """u3: tangent deviation as a (3N,) vector with unit norm"""
    w2 = np.sum(u3.reshape(-1, 3) ** 2, 1)
    return dict(exch_mode=u3 @ (AJ @ u3), dmi_mode=u3 @ (AD @ u3), exch_field=lJ @ w2, dmi_field=lD @ w2, zeeman=lZ @ w2)


def anatomy(M, S, u3):
    u = u3.reshape(M.L, M.L, 3); dz = M.directors(S)[..., 2]; w2 = np.sum(u * u, -1); out = {}
    for s, nm in enumerate('ABC'): out['w_' + nm] = w2[M.sub == s].sum()
    out['core'] = w2[dz < -0.5].sum(); out['wall'] = w2[np.abs(dz) <= 0.5].sum(); out['outside'] = w2[dz > 0.5].sum()
    out['mean_dz'] = (dz * w2).sum(); out['z_fraction'] = (u[..., 2] ** 2).sum()
    return out


def analyse(JCA, h, d, S=None):
    M = Model(L, (1., 1., JCA), d, h); S = M.relax(M.init(R=5.) if S is None else S, sweeps=14000, tol=1e-12); res, _ = measure(M, S)
    H, E, AJ, AD, lJ, lD, lZ = pieces(M, S); V = rigid_basis(M, S, E); O = V.T @ V; Oi = np.linalg.inv(O)
    wr, cr = sla.eigh(V.T @ (H @ V), O)
    kAC = [k for k in range(6) if cr[0:2, k] @ cr[4:6, k] < 0 and abs(wr[k]) < 2]
    v_rig = V @ cr[:, kAC[0]]; v_rig /= np.linalg.norm(v_rig)
    w, v = eigsh(H, k=10, sigma=-0.05, which='LM'); o = np.argsort(w); v_true = None
    for m in o:                                  # lowest mode with opposite A and C displacement and appreciable rigid weight
        c = Oi @ (V.T @ v[:, m]); wgt = (V.T @ v[:, m]) @ c
        if c[0:2] @ c[4:6] < 0 and wgt > 0.1: v_true = v[:, m]; lam = w[m]; rw = wgt; break
    out = dict(d=d, h=h, J_CA=JCA, R_B=res['R_B'], lam_true=lam, lam_rigid=v_rig @ (H @ v_rig), rigid_weight=rw)
    for name, vec in (('true', v_true), ('rigid', v_rig)):
        u3 = E @ vec; bt = budget(u3, AJ, AD, lJ, lD, lZ); an = anatomy(M, S, u3)
        out.update({f'{name}_{k}': x for k, x in bt.items()}); out.update({f'{name}_{k}': x for k, x in an.items()})
        print(f'  {name:5s}: ' + ' '.join(f'{k}={bt[k]:+.4f}' for k in TERMS) + f' | sum={sum(bt.values()):+.5f}')
        print('         ' + ' '.join(f'{k}={x:.3f}' for k, x in an.items()))
    return out, S, M, E @ v_true, E @ v_rig


def run():
    rows = []
    for d, h, JCA in ((0.4, 0.25, 0.482), (0.4, 0.35, 0.482), (0.5, 0.39, 0.470)):
        print(f'd={d} h={h} J_CA={JCA}', flush=True); o, S, M, ut, ur = analyse(JCA, h, d); rows.append(o)
        print(f'  eigenvalue true {o["lam_true"]:+.5f}  rigid Rayleigh quotient {o["lam_rigid"]:+.5f}  rigid weight of true mode {o["rigid_weight"]:.3f}', flush=True)
        if (d, h) == (0.4, 0.25): np.savez_compressed('data/mode_budget_fields.npz', pos=M.pos, sub=M.sub, S=S.astype(np.float32), u_true=ut.reshape(L, L, 3).astype(np.float32), u_rigid=ur.reshape(L, L, 3).astype(np.float32))
    keys = list(rows[0].keys())
    with open('data/mode_budget.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow([f'# mirror line J_AB=J_BC=1, L={L}, S=1; unit-norm modes; the five budget terms sum to the Hessian Rayleigh quotient']); wr.writerow(keys)
        for r_ in rows: wr.writerow([r_[k] for k in keys])


def figure():
    A = np.genfromtxt('data/mode_budget.csv', delimiter=',', skip_header=1, names=True); F = np.load('data/mode_budget_fields.npz')
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.9), constrained_layout=True); r0 = A[0]; xs = np.arange(5)
    net = lambda pre, r: [r[pre + 'exch_mode'] + r[pre + 'exch_field'], r[pre + 'dmi_mode'] + r[pre + 'dmi_field'], r[pre + 'zeeman']]
    ax = axs[0]; xs = np.arange(3); wdt = 0.13
    for k, (r, hatch) in enumerate(zip(A, ('', '//', '..'))):
        ax.bar(xs - 0.4 + (2 * k) * wdt, net('rigid_', r), wdt, color='#92c5de', hatch=hatch, edgecolor='k', lw=.4, label=f'rigid shift, d={r["d"]:.1f}, h={r["h"]:.2f} (sum {r["lam_rigid"]:+.3f})')
        ax.bar(xs - 0.4 + (2 * k + 1) * wdt, net('true_', r), wdt, color='#b2182b', hatch=hatch, edgecolor='k', lw=.4, label=f'true mode, d={r["d"]:.1f}, h={r["h"]:.2f} (sum {r["lam_true"]:+.3f})')
    ax.axhline(0, color='k', lw=.8); ax.set_xticks(xs); ax.set_xticklabels(['exchange (net)', 'DMI (net)', 'Zeeman']); ax.set_ylabel('contribution to the Hessian eigenvalue'); ax.legend(fontsize=7); ax.grid(alpha=.3, axis='y')
    ax.set_title('(a) exact split of the eigenvalue just below the onset')
    ax = axs[1]; grp = ['w_A', 'w_B', 'w_C', 'core', 'wall', 'outside', 'z_fraction']; xg = np.arange(len(grp))
    ax.bar(xg - .2, [r0['rigid_' + k] for k in grp], .4, color='#92c5de', label='rigid relative shift'); ax.bar(xg + .2, [r0['true_' + k] for k in grp], .4, color='#b2182b', label='true soft mode')
    ax.set_xticks(xg); ax.set_xticklabels(['on A', 'on B\n(hub)', 'on C', 'core\n$d_z<-\\frac{1}{2}$', 'wall', 'outside\n$d_z>\\frac{1}{2}$', 'along\n$z$'], fontsize=8); ax.set_ylabel('fraction of the mode weight'); ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    ax.set_title('(b) where the mode lives')
    pos = F['pos']; c0 = pos[np.unravel_index(np.argmin((F['S'] * np.array([1., -1., 1.])[F['sub']][..., None])[..., 2]), F['sub'].shape)]; p = pos - c0; dz = (F['S'] * np.array([1., -1., 1.])[F['sub']][..., None])[..., 2]
    for ax, key, ttl in ((axs[2], 'u_rigid', '(c) rigid relative shift'), (axs[3], 'u_true', '(d) true soft mode')):
        u = F[key]; w2 = np.sum(u * u, -1); sel = (np.abs(p[..., 0]) < 13) & (np.abs(p[..., 1]) < 13)
        sc = ax.scatter(p[sel][:, 0], p[sel][:, 1], c=w2[sel] / w2.max(), s=26, cmap='magma', marker='h')
        ax.tricontour(p[sel][:, 0], p[sel][:, 1], dz[sel], levels=[-0.5, 0.5], colors=['c', 'w'], linewidths=1.1)
        for s, col in ((0, '#4daf4a'), (2, '#ffd92f')):
            m = sel & (F['sub'] == s); ax.quiver(p[m][:, 0], p[m][:, 1], u[m][:, 0], u[m][:, 1], color=col, pivot='mid', scale=0.9, width=.004)
        ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_facecolor('k')
        ax.set_title(ttl + '\ncolour: weight; arrows: in-plane deviation on A (green) and C (yellow)', fontsize=9)
    fig.suptitle('Mirror line, triangular lattice: the mode that makes the skyrmion interior non-collinear (contours: director $d_z=\\pm\\frac{1}{2}$)', fontsize=12)
    fig.savefig('fig11_soft_mode_anatomy.png')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('run', 'all'): run()
    if what in ('fig', 'all'): figure()
