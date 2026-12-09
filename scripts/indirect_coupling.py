"""Direct and indirect parts of the coupling V between the A-C relative shift (m = 1) and the elliptic deformation (m = 2), mirror line.
The cubic-derivative term T (see hybrid_coupling.py) acts twice:
  direct   : bilinear term on the axisymmetric state.  In a field the hub director n_B differs from n_A = n_C = n_AC at O(h), so with X[nu] = O nu_B + J_CA O nu_AC
             V_dir(u, eta) = sum_A u.Y - sum_C u.Y ,  Y = -X[eta] + (eta_AC.u) n_AC.X[n]
  indirect : the static source f = -/+ X[n]_perp on A / C (m = 3, opposite on A and C) warps the skyrmion, w = -H^{-1} f,
             and the cubic vertex of the isotropic theory couples w (m = 3) to shift (m = 1) x elliptic (m = 2):  V_ind = E'''[u, eta, w].
Procedure on the lattice:
  S*   relaxed state;  S_ax  its axisymmetric, A = C symmetrised part (radial spline fit);  w = S* - S_ax
  V(S0; u, v) = d^2 E / da db  by finite differences of the energy along the pure shift (u) and pure elliptic (v) vectors
  V_total = V(S*),  V_direct = V(S_ax) (compared with the formula),  V(S_ax + w_3a) with w_3a the m = 3 antisymmetric part of w,
  V(S_ax + w_pred) with w_pred = -H[S_ax]^{-1} f_formula  (analytic source, numerical response and vertex).
Run from scripts/ ; writes data/indirect_coupling.csv"""
import numpy as np, os, csv
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, lsqr, eigsh
from scipy.interpolate import BSpline
from multiprocessing import Pool
from dmi_relax import Model, NB
from landau_coupling import tangent_hessian, centre, label, push
from hybrid_coupling import odd_op
os.makedirs('data', exist_ok=True)
L = 72
CASES = ((0.3, 0.14, 0.0170), (0.4, 0.25, 0.0330), (0.4, 0.35, 0.0334), (0.5, 0.39, 0.0557))


def tangent_matrix(M, S):
    """tangent-space second derivative of the energy for the retraction normalise(S + u); valid away from equilibrium (multiplier -S.g)"""
    N = L * L; idx = np.arange(N).reshape(L, L); rows, cols, vals = [], [], []
    for (di, dj), Jb, Db in zip(NB, M.Jn, M.Dn):
        nb = np.roll(idx, (-di, -dj), axis=(0, 1)).ravel(); Jf = Jb.reshape(N); Df = Db.reshape(N, 3)
        for a in range(3): rows.append(3 * idx.ravel() + a); cols.append(3 * nb + a); vals.append(Jf)
        for (a, b, c, sgn) in ((0, 1, 2, +1), (0, 2, 1, -1), (1, 2, 0, +1), (1, 0, 2, -1), (2, 0, 1, +1), (2, 1, 0, -1)):
            rows.append(3 * idx.ravel() + a); cols.append(3 * nb + b); vals.append(sgn * Df[:, c])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, 3 * N))
    g = M.grad(S).reshape(N, 3); Sf = S.reshape(N, 3); lam = -(Sf * g).sum(1)
    ref = np.where(np.abs(Sf[:, 2:3]) < 0.9, np.array([0, 0, 1.]), np.array([1., 0, 0]))
    e1 = np.cross(ref, Sf); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(Sf, e1)
    r = np.repeat(np.arange(N), 3) * 3 + np.tile(np.arange(3), N)
    E = sp.csr_matrix((np.concatenate([e1.ravel(), e2.ravel()]), (np.concatenate([r, r]), np.concatenate([np.repeat(2 * np.arange(N), 3), np.repeat(2 * np.arange(N) + 1, 3)]))), shape=(3 * N, 2 * N))
    Hm = (E.T @ (A + sp.diags(np.repeat(lam, 3))) @ E).tocsc(); return (Hm + Hm.T) / 2, E


def polar(M, cen):
    dp = M.pos - cen; fr = dp @ np.linalg.inv(M.B); fr -= np.round(fr); dp = fr @ M.B; r = np.hypot(dp[..., 0], dp[..., 1]); ph = np.arctan2(dp[..., 1], dp[..., 0])
    z = np.zeros_like(r); return r, ph, np.stack([np.cos(ph), np.sin(ph), z], -1), np.stack([-np.sin(ph), np.cos(ph), z], -1)


def basis(r, rmax, dk=0.5):
    t = np.concatenate([[0.] * 3, np.arange(0, rmax + dk, dk), [rmax + dk] * 3]); return BSpline.design_matrix(np.clip(r, 0, rmax), t, 3)


def tangent(S, u): return u - (u * S).sum(-1, keepdims=True) * S


def axisym(M, S, cen):
    """axisymmetric part of the state; also the smooth director fields n_AC(r), n_B(r) evaluated on all sites (the hub director differs from the others at O(h))"""
    dd = M.directors(S); r, ph, rh, th = polar(M, cen); rmax = r.max(); comp = [(dd * rh).sum(-1), (dd * th).sum(-1), dd[..., 2]]; Ball = basis(r.ravel(), rmax); ext = []
    for mask in (M.sub != 1, M.sub == 1):
        Bm = basis(r[mask], rmax); fit = [(Ball @ lsqr(Bm, c[mask], atol=1e-13, btol=1e-13)[0]).reshape(r.shape) for c in comp]
        f = fit[0][..., None] * rh + fit[1][..., None] * th + fit[2][..., None] * np.array([0, 0, 1.]); ext.append(f / np.linalg.norm(f, axis=-1, keepdims=True))
    out = np.where((M.sub == 1)[..., None], ext[1], ext[0]); return np.array([1., -1., 1.])[M.sub][..., None] * out, ext[0], ext[1]


def extend(M, field, mask, cen, m):
    """smooth extension to all sites of a field known on the sites `mask`, keeping the azimuthal harmonic m of its components in the polar frame"""
    r, ph, rh, th = polar(M, cen); rmax = r.max(); frame = (rh, th, np.broadcast_to(np.array([0, 0, 1.]), rh.shape)); out = np.zeros_like(field)
    D = lambda rr, pp: sp.hstack([basis(rr, rmax, 1.0).multiply(np.cos(m * pp)[:, None]), basis(rr, rmax, 1.0).multiply(np.sin(m * pp)[:, None])]).tocsr()
    Dm, Da = D(r[mask], ph[mask]), D(r.ravel(), ph.ravel())
    for k in range(3): out += (Da @ lsqr(Dm, (field * frame[k]).sum(-1)[mask], damp=1e-3, atol=1e-13, btol=1e-13)[0]).reshape(r.shape)[..., None] * frame[k]
    return out


def warp3(M, S0, w, cen):
    """m = 3 part of the tangent field w that is opposite on A and C (and the remaining m = 3 parts, for reference)"""
    r, ph, rh, th = polar(M, cen); rmax = r.max(); comp = [(w * rh).sum(-1), (w * th).sum(-1), w[..., 2]]; coef = {}; des = {}
    for s in range(3):
        m = M.sub == s; Bm = basis(r[m], rmax, 1.0); des[s] = sp.hstack([Bm.multiply(np.cos(3 * ph[m])[:, None]), Bm.multiply(np.sin(3 * ph[m])[:, None])]).tocsr()
        coef[s] = [lsqr(des[s], c[m], damp=1e-3, atol=1e-13, btol=1e-13)[0] for c in comp]
    anti = np.zeros_like(w); rest = np.zeros_like(w); frame = (rh, th, np.broadcast_to(np.array([0, 0, 1.]), rh.shape))
    for k in range(3):
        ca = (coef[0][k] - coef[2][k]) / 2; cs = (coef[0][k] + coef[2][k]) / 2
        for s, sg in ((0, 1), (2, -1)):
            m = M.sub == s; anti[m] += (des[s] @ (sg * ca))[:, None] * frame[k][m]; rest[m] += (des[s] @ cs)[:, None] * frame[k][m]
        m = M.sub == 1; rest[m] += (des[1] @ coef[1][k])[:, None] * frame[k][m]
    return tangent(S0, anti), tangent(S0, rest)


def Vfd(M, S0, us, vs, a=0.3):
    V = np.zeros((2, 2))
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            u_, v_ = tangent(S0, u), tangent(S0, v)
            V[i, j] = (M.energy(push(S0, (a, u_), (a, v_))) - M.energy(push(S0, (a, u_), (-a, v_))) - M.energy(push(S0, (-a, u_), (a, v_))) + M.energy(push(S0, (-a, u_), (-a, v_)))) / (4 * a * a)
    return V


def symmetrise(M, S0, us, vs, cen):
    """trial vectors with exact sublattice structure: shift = +phi(r) on A, -phi(r) on C, 0 on B (m = 1);  elliptic = eta_AC(r) on A, C and -eta_B(r) on B (m = 2)"""
    sig = np.array([1., -1., 1.])[M.sub][..., None]; mA, mB, mC = [(M.sub == k)[..., None] for k in range(3)]; U, Vv, fields = [], [], []
    for u in us:
        phi = 0.5 * (extend(M, u, M.sub == 0, cen, 1) - extend(M, u, M.sub == 2, cen, 1)); U.append(tangent(S0, phi * (mA * 1. - mC * 1.)))
    for v in vs:
        eta = sig * v; eAC = extend(M, eta, M.sub != 1, cen, 2); eB = extend(M, eta, M.sub == 1, cen, 2); Vv.append(tangent(S0, np.where(mB, -eB, eAC))); fields.append((eAC, eB))
    return U, Vv, fields


def Vformula(M, us, fields, nAC, nB):
    """V_dir = sum_A u.Y - sum_C u.Y ,  Y = -X[eta] + (eta_AC.u) n_AC.X[n] ,  X[nu] = O nu_B + J_CA O nu_AC   (J_AB = J_BC = 1)"""
    J = M.J[2]; On = odd_op(M, nB) + J * odd_op(M, nAC); mA, mC = M.sub == 0, M.sub == 2; V = np.zeros((2, 2))
    for j, (eAC, eB) in enumerate(fields):
        Oe = odd_op(M, eB) + J * odd_op(M, eAC)
        for i, u in enumerate(us):
            t = -(u * Oe).sum(-1) + (eAC * u).sum(-1) * (nAC * On).sum(-1); V[i, j] = t[mA].sum() - t[mC].sum()
    return V


def job(c):
    d, h, Pl = c; P = Pl + 0.004 * (d / 0.4) ** 2; M = Model(L, (1., 1., (1 - P) / 2), d, h); S = M.relax(M.init(R=5.), sweeps=40000, tol=1e-15); w, modes = tangent_hessian(M, S, 16); cen, _ = centre(M, S)
    lab = ['%d%s' % label(M, m, cen)[:2] for m in modes]
    up = [n for n in range(4, 15) if abs(w[n + 1] - w[n]) < 2e-2 * w[n] and lab[n] in ('1a', '2s') and (modes[n][M.sub == 1] ** 2).sum() < 0.345][0]
    idx = [2, 3, up, up + 1]; V4 = [modes[n] for n in idx]; WB = np.array([[(x[M.sub == 1] * y[M.sub == 1]).sum() for y in V4] for x in V4]); ev, C = np.linalg.eigh(WB)
    pure = [sum(C[i, k] * V4[i] for i in range(4)) for k in range(4)]; us, vs = pure[:2], pure[2:]; Vhess = (C.T @ np.diag(w[idx]) @ C)[:2, 2:]
    Sax, nAC, nB = axisym(M, S, cen); wtot = tangent(Sax, S - Sax); w3a, w3rest = warp3(M, Sax, wtot, cen)
    mAC = (M.sub == 0)[..., None] * 1. - (M.sub == 2)[..., None] * 1.
    f, _ = warp3(M, Sax, tangent(Sax, -mAC * (odd_op(M, nB) + M.J[2] * odd_op(M, nAC))), cen)                                  # analytic source (gradient of E_3)
    g = tangent(Sax, M.grad(Sax)); g3a, _ = warp3(M, Sax, g, cen)
    Hm, E = tangent_matrix(M, Sax); lo = eigsh(Hm, k=6, sigma=-0.05, which='LM')[1]; defl = lambda x: x - lo @ (lo.T @ x)          # translations and the two soft doublets removed
    solve = lambda rhs: (E @ defl(spsolve(Hm + 1e-6 * sp.identity(Hm.shape[0], format='csc'), -defl(E.T @ rhs.ravel())))).reshape(L, L, 3)
    wpred = solve(f); wlin = solve(g)
    U0, V0, fields = symmetrise(M, Sax, us, vs, cen)
    Vs = dict(total=Vfd(M, S, us, vs), hessian=Vhess, direct=Vfd(M, Sax, us, vs), sym_fd=Vfd(M, Sax, U0, V0), sym_formula=Vformula(M, U0, fields, nAC, nB), sym_total=Vfd(M, S, U0, V0), with_w3a=Vfd(M, push(Sax, (1., w3a)), us, vs),
              with_wpred=Vfd(M, push(Sax, (1., wpred)), us, vs), with_wlin=Vfd(M, push(Sax, (1., wlin)), us, vs))
    ref = Vs['total']; sc = lambda V: np.sum(ref * V) / np.sqrt(2 * np.sum(ref * ref))                 # signed component along the total coupling
    out = dict(d=d, h=h, P=P, **{'V_' + k: sc(v) for k, v in Vs.items()}, norm_w=np.linalg.norm(wtot), norm_w3a=np.linalg.norm(w3a), norm_w3rest=np.linalg.norm(w3rest), norm_wpred=np.linalg.norm(wpred),
               overlap_wpred_w3a=np.sum(wpred * w3a) / (np.linalg.norm(wpred) * np.linalg.norm(w3a)), source_ratio=np.sum(f * g3a) / np.sum(f * f), source_overlap=np.sum(f * g3a) / (np.linalg.norm(f) * np.linalg.norm(g3a)))
    out.update(norm_u_sym=np.mean([np.linalg.norm(u) for u in U0]), norm_v_sym=np.mean([np.linalg.norm(v) for v in V0]))
    print(' '.join(f'{k}={v:.4f}' for k, v in out.items()), flush=True); return out


if __name__ == '__main__':
    with Pool(os.cpu_count()) as pool: rows = pool.map(job, CASES)
    with open('data/indirect_coupling.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
