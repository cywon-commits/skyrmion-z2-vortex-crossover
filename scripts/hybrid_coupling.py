"""Third-order gradient coupling between the A-C relative shift (m = 1) and the elliptic deformation (m = 2) on the mirror line J_AB = J_BC = 1.

Bonds from sublattice s to s+1 (A->B, B->C, C->A) point along e_j = a1, -a2, a2-a1; with M_j v = v + v x (d z x e_j) the bond sum is
    O f = (1/2) sum_j [ M_j f(r + e_j) - M_j^T f(r - e_j) ] = T f / 8 + O(grad^5),   T f / 8 = sum_j [ (e_j.grad)^3 f / 6 + (1/2) ((e_j.grad)^2 f) x (d z x e_j) ]
(exchange: Re (dx + i dy)^3 / 8; DMI: a second-derivative term of the same trigonal symmetry; checked in operator_check.py).  Bonds s -> s-1 give -T.
NOTE: V_direct below assumes n_B = n_A = n_C; in a field the hub director differs at O(h) and this evaluation is not reliable -- see indirect_coupling.py.
For spins A = n + eta + u_A, B = -(n + eta), C = n + eta + u_C the odd part O = (Sigma+ - Sigma-)/2 = T/8 + ... gives
    E_3 = sum_A u_A.[-(J_AB + J_CA) O nu] + sum_C u_C.[(J_BC + J_CA) O nu] ,  nu = n + eta
i.e. a static source -(1/4)(1 + J_CA) T n for the antisymmetric field (m = 3, trigonal warping of opposite sense on A and C) and the bilinear coupling
    V(u, eta) = (1 + J_CA) [ sum_A ( -u.O eta + (eta.u) n.O n ) + sum_C ( u.O eta - (eta.u) n.O n ) ] .
Here: (i) the two lowest doublets of the lattice Hessian are rotated into a pure shift doublet (no weight on B) and a pure elliptic doublet;
(ii) their coupling V_total (from the Hessian) is compared with V_direct (formula above, evaluated with the lattice operator O);
(iii) two-level prediction of the onset:  E_s(P*) E_q = V^2 ,  E_s = s (P - P_s0)  ->  P* = P_s0 + V^2 / (s E_q).
Run from scripts/ ; writes data/hybrid_coupling.csv"""
import numpy as np, os, csv
from multiprocessing import Pool
from dmi_relax import Model, a1, a2
from landau_coupling import tangent_hessian, centre, label
os.makedirs('data', exist_ok=True)
L = 72
PLUS = ((1, 0), (0, -1), (-1, 1))
CASES = ((0.3, 0.14, 0.0170, 0.0159), (0.4, 0.25, 0.0330, 0.0281), (0.4, 0.35, 0.0334, 0.0330), (0.5, 0.39, 0.0557, 0.0434), (0.6, 0.5625, 0.0912, np.nan))   # d, h, lattice P*, continuum P*


def odd_op(M, f):
    out = np.zeros_like(f)
    for (di, dj) in PLUS:
        e = di * a1 + dj * a2; k = M.d * np.array([-e[1], e[0], 0.])
        fp = np.roll(f, (-di, -dj), (0, 1)); fm = np.roll(f, (di, dj), (0, 1))
        out += 0.5 * (fp + np.cross(fp, k)) - 0.5 * (fm - np.cross(fm, k))
    return out


def analyse(d, h, P):
    M = Model(L, (1., 1., (1 - P) / 2), d, h); S = M.relax(M.init(R=5.), sweeps=30000, tol=1e-14); w, modes = tangent_hessian(M, S, 16); cen, _ = centre(M, S)
    lab = ['%d%s' % label(M, m, cen)[:2] for m in modes]
    up = [n for n in range(4, 15) if abs(w[n + 1] - w[n]) < 2e-2 * w[n] and lab[n] in ('1a', '2s') and (modes[n][M.sub == 1] ** 2).sum() < 0.345]
    if not up: raise RuntimeError(f'd={d} h={h} P={P:.4f}: no partner doublet below the continuum: ' + ' '.join(f'{w[n]:.3f}:{lab[n]}' for n in range(2, 12)))
    dbl = [2, up[0]]
    idx = [dbl[0], dbl[0] + 1, dbl[1], dbl[1] + 1]; V4 = [modes[n] for n in idx]; w4 = w[idx]
    WB = np.array([[(x[M.sub == 1] * y[M.sub == 1]).sum() for y in V4] for x in V4]); ev, C = np.linalg.eigh(WB)
    pure = [sum(C[i, k] * V4[i] for i in range(4)) for k in range(4)]; Hp = C.T @ np.diag(w4) @ C          # 0,1: shift (no B weight); 2,3: elliptic
    Es = np.mean(np.diag(Hp)[:2]); Eq = np.mean(np.diag(Hp)[2:]); Vtot = np.linalg.svd(Hp[:2, 2:], compute_uv=False)
    sig = np.array([1., -1., 1.])[M.sub][..., None]; n = M.directors(S); On = odd_op(M, n); nOn = (n * On).sum(-1); mA, mC = M.sub == 0, M.sub == 2; Vd = np.zeros((2, 2))
    for a in range(2):
        u = pure[a]
        for b in range(2):
            eta = sig * pure[2 + b]; Oe = odd_op(M, eta); t = -(u * Oe).sum(-1) + (eta * u).sum(-1) * nOn
            Vd[a, b] = (1 + M.J[2]) * (t[mA].sum() - t[mC].sum())
    return dict(d=d, h=h, P=P, E_shift=Es, E_elliptic=Eq, wB_shift=ev[:2].mean(), wB_elliptic=ev[2:].mean(), V_total=Vtot.mean(), V_direct=np.linalg.svd(Vd, compute_uv=False).mean(), lam_low=w4[0], lam_high=w4[2])


def job(c):
    try: return _job(c)
    except RuntimeError as e: print(e, flush=True); return None


def _job(c):
    d, h, Pl, Pc = c; r1 = analyse(d, h, Pl + 0.010 * (d / 0.4) ** 2); r2 = analyse(d, h, Pl + 0.004 * (d / 0.4) ** 2)
    s = (r1['E_shift'] - r2['E_shift']) / (r1['P'] - r2['P']); Ps0 = r2['P'] - r2['E_shift'] / s
    out = dict(d=d, h=h, b=h / d ** 2, P_lattice=Pl, P_continuum=Pc, slope=s, P_shift_bare=Ps0, E_elliptic=r2['E_elliptic'], V_total=r2['V_total'], V_direct=r2['V_direct'], V_total_far=r1['V_total'], V_direct_far=r1['V_direct'],
               P_two_level=Ps0 + r2['V_total'] ** 2 / (s * r2['E_elliptic']), P_two_level_direct=Ps0 + r2['V_direct'] ** 2 / (s * r2['E_elliptic']), wB_shift=r2['wB_shift'], wB_elliptic=r2['wB_elliptic'])
    print(' '.join(f'{k}={v:.4f}' for k, v in out.items()), flush=True); return out


if __name__ == '__main__':
    with Pool(os.cpu_count()) as pool: rows = [r for r in pool.map(job, CASES) if r]
    with open('data/hybrid_coupling.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
