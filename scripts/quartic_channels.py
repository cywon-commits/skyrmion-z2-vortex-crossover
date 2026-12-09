"""Effective quartic coefficient of the core-separation doublet, and which modes reduce it (J_AB = 1 + delta, J_BC = 1 - delta).
Along one member e1 of the soft doublet (amplitude A) and all other tangent directions x:
    E = E0 + (lam/2) A^2 + (b0/4) A^4 + A^2 g.x + (1/2) x.H.x     ->     b_eff = b0 - 2 g.H^{-1}.g ,   x = -A^2 H^{-1} g
g is the force that appears at second order in A (from gradients at +-A), H the tangent Hessian with translations and the doublet removed.
The response x is split by azimuthal number m (0 or 2) and by its parity under A <-> C.
In the (n, phi) effective theory the quartic term (u/2)|phi|^4 with an induced canting phi_1 ~ delta gives the vertex 2 u phi_1 . dphi |eta|^2 :
the doublet couples to the m = 0 antisymmetric (radius-difference) fluctuation with strength ~ delta, which lowers b_eff by ~ delta^2 / (mass ~ d^2).
Run from scripts/ ; writes data/quartic_channels.csv"""
import numpy as np, os, csv
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, lsqr, eigsh
from multiprocessing import Pool
from dmi_relax import Model
from landau_coupling import centre, push
from indirect_coupling import tangent_matrix, polar, basis, tangent
os.makedirs('data', exist_ok=True)
L, D_, H_ = 72, 0.4, 0.25
PSTAR = {0.0: 0.0330, 0.02: 0.0317, 0.04: 0.0267, 0.06: 0.0152, 0.07: 0.0045}


def harmonic(M, w, cen, m):
    """parts of the field w with azimuthal number m: (opposite on A and C, equal on A and C plus the B part)"""
    r, ph, rh, th = polar(M, cen); rmax = r.max(); frame = (rh, th, np.broadcast_to(np.array([0, 0, 1.]), rh.shape)); comp = [(w * f).sum(-1) for f in frame]; coef, des = {}, {}
    for s in range(3):
        k = M.sub == s; Bm = basis(r[k], rmax, 1.0)
        des[s] = Bm.tocsr() if m == 0 else sp.hstack([Bm.multiply(np.cos(m * ph[k])[:, None]), Bm.multiply(np.sin(m * ph[k])[:, None])]).tocsr()
        coef[s] = [lsqr(des[s], c[k], damp=1e-3, atol=1e-13, btol=1e-13)[0] for c in comp]
    anti = np.zeros_like(w); sym = np.zeros_like(w)
    for q in range(3):
        ca = (coef[0][q] - coef[2][q]) / 2; cs = (coef[0][q] + coef[2][q]) / 2
        for s, sg in ((0, 1), (2, -1)):
            k = M.sub == s; anti[k] += (des[s] @ (sg * ca))[:, None] * frame[q][k]; sym[k] += (des[s] @ cs)[:, None] * frame[q][k]
        k = M.sub == 1; sym[k] += (des[1] @ coef[1][q])[:, None] * frame[q][k]
    return anti, sym


def job(delta):
    P = PSTAR[delta] + 0.004; M = Model(L, (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2), D_, H_); S = M.relax(M.init(R=5.), sweeps=40000, tol=1e-15); cen, _ = centre(M, S)
    Hm, E = tangent_matrix(M, S); w, v = eigsh(Hm, k=4, sigma=-0.05, which='LM'); o = np.argsort(w); w, v = w[o], v[:, o]; e1 = (E @ v[:, 2]).reshape(L, L, 3); E0 = M.energy(S)

    def force(A):
        T = S + A * e1; nrm = np.linalg.norm(T, axis=-1, keepdims=True); Sp = T / nrm; g = M.grad(Sp); return E.T @ ((g - (g * Sp).sum(-1, keepdims=True) * Sp) / nrm).ravel()
    out = dict(delta=delta, P=P, lam=w[2])
    for A in (0.5, 0.25):
        g = (force(A) + force(-A)) / (2 * A * A); g -= v @ (v.T @ g)
        x = spsolve(Hm + 1e-7 * sp.identity(Hm.shape[0], format='csc'), -g); x -= v @ (v.T @ x)
        b0 = 4 * ((M.energy(push(S, (A, e1))) + M.energy(push(S, (-A, e1))) - 2 * E0) / 2 - 0.5 * w[2] * A * A) / A ** 4
        red = -2 * g @ x; out.update({f'b0_A{A}': b0, f'reduction_A{A}': red, f'beff_A{A}': b0 - red})
    X = (E @ x).reshape(L, L, 3); G = (E @ g).reshape(L, L, 3); sig = np.array([1., -1., 1.])[M.sub][..., None]; tot = -2 * np.sum(G * X)
    for m in (0, 2):
        an, sy = harmonic(M, sig * X, cen, m); out[f'm{m}_antisym'] = -2 * np.sum(G * sig * an) / tot; out[f'm{m}_sym'] = -2 * np.sum(G * sig * sy) / tot
    print(' '.join(f'{k}={v_:.5f}' for k, v_ in out.items()), flush=True); return out


if __name__ == '__main__':
    with Pool(os.cpu_count()) as pool: rows = pool.map(job, list(PSTAR))
    with open('data/quartic_channels.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
