"""Origin of the cubic invariant c3 of the soft doublet (mirror line).
With s = pure A-C relative shift (m = 1) and q = pure elliptic deformation (m = 2), rotation symmetry allows only the vertex s s q (1 + 1 - 2 = 0);
s s s, s q q and q q q need the lattice.  The soft doublet psi = cos(alpha) s + sin(alpha) q (mixed by the third-order gradient term) then has
    c3 = 3 W cos^2(alpha) sin(alpha) ,   W = |T(s, s, q)| ,   T = cubic form of the energy  (E = ... - c3 cos(3 phi - phi0) A^3).
Here the cubic form C(v) = [E(+v) - E(-v)]/2 is evaluated on the lattice for the pure vectors and for the soft doublet.
Run from scripts/ ; writes data/cubic_vertex.csv"""
import numpy as np, os, csv
from dmi_relax import Model
from landau_coupling import tangent_hessian, centre, label, push
os.makedirs('data', exist_ok=True)
L = 72


def job(d, h, Ps):
    P = Ps + 0.004; M = Model(L, (1., 1., (1 - P) / 2), d, h); S = M.relax(M.init(R=5.), sweeps=40000, tol=1e-15); w, modes = tangent_hessian(M, S, 16); cen, _ = centre(M, S)
    lab = ['%d%s' % label(M, m, cen)[:2] for m in modes]
    up = [n for n in range(4, 15) if abs(w[n + 1] - w[n]) < 2e-2 * w[n] and lab[n] in ('1a', '2s') and (modes[n][M.sub == 1] ** 2).sum() < 0.345][0]
    V4 = [modes[n] for n in (2, 3, up, up + 1)]; WB = np.array([[(x[M.sub == 1] * y[M.sub == 1]).sum() for y in V4] for x in V4]); ev, C = np.linalg.eigh(WB)
    pure = [sum(C[i, k] * V4[i] for i in range(4)) for k in range(4)]; s, q = pure[:2], pure[2:]; cos2 = C[0, 0] ** 2 + C[0, 1] ** 2            # weight of the shift in the soft mode
    A = 0.5; Cf = lambda v: (M.energy(push(S, (A, v))) - M.energy(push(S, (-A, v)))) / (2 * A ** 3)
    def amp3(a, b):                                                            # amplitude of the cos(3 phi) harmonic of the cubic form within a doublet
        ph = np.arange(6) * np.pi / 6; y = np.array([Cf(np.cos(p) * a + np.sin(p) * b) for p in ph]); X = np.stack([np.cos(3 * ph), np.sin(3 * ph), np.cos(ph), np.sin(ph)], 1)
        k = np.linalg.lstsq(X, y, rcond=None)[0]; return np.hypot(k[0], k[1])
    T = lambda a, b: (Cf(a + b) - Cf(a - b) - 2 * Cf(b)) / 6                   # T(a, a, b)
    W = np.sqrt(np.mean([T(s[i], q[0]) ** 2 + T(s[i], q[1]) ** 2 for i in range(2)])); Wsqq = np.sqrt(np.mean([T(q[i], s[0]) ** 2 + T(q[i], s[1]) ** 2 for i in range(2)]))
    out = dict(d=d, h=h, P=P, lam_soft=w[2], shift_weight=cos2, c3_soft=amp3(V4[0], V4[1]), c3_predicted=3 * W * cos2 * np.sqrt(1 - cos2), W_ssq=W, T_sqq=Wsqq, c_sss=amp3(s[0], s[1]), c_qqq=amp3(q[0], q[1]))
    print(' '.join(f'{k}={v:.3e}' if abs(v) < 1e-2 else f'{k}={v:.4f}' for k, v in out.items()), flush=True); return out


if __name__ == '__main__':
    rows = [job(0.4, 0.25, 0.0330), job(0.4, 0.35, 0.0334), job(0.3, 0.14, 0.0170)]
    with open('data/cubic_vertex.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
