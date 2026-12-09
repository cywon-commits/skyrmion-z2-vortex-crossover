"""Why the onset of the core separation turns discontinuous off the mirror line (J_AB = 1 + delta, J_BC = 1 - delta).
Order parameter: relative displacement eps of the A and C sublattice skyrmions, an m = 1 doublet.  With the continuous rotation
symmetry there is no cubic invariant; non-critical modes x_n couple as x_n eps^2 (m = 0 and m = 2 only):
    E = (lam/2) a^2 + sum_n [ G_n x_n a^2 + (k_n/2) x_n^2 ] + (b0/4) a^4   ->   b_eff/4 = b0/4 - sum_n G_n^2 / (2 k_n)
(a = amplitude along one member of the doublet, x_n = amplitude of Hessian eigenmode n, unit-norm eigenvectors).
The A <-> C exchange (delta -> -delta) sends the m = 0 radius-difference mode x -> -x and leaves eps^2 invariant, so its G is odd in delta.
G_n is obtained from energies:  d^2E/da^2 (x) = lam + 2 G_n x.   b_eff is measured independently from the separated state, a^2 = -lam/b_eff.
Run from scripts/ ; writes data/landau_coupling_modes.csv and data/landau_coupling_summary.csv"""
import numpy as np, os, csv, sys
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
from dmi_relax import Model, NB
os.makedirs('data', exist_ok=True)
L, D_, H_ = 72, 0.4, 0.25
PSTAR = {0.0: 0.0330, 0.02: 0.0317, 0.04: 0.0267, 0.06: 0.0152, 0.07: 0.0045}     # continuous onset (generic_onset / reentry)


def tangent_hessian(M, S, k):
    L = M.L; N = L * L; idx = np.arange(N).reshape(L, L); rows, cols, vals = [], [], []
    for (di, dj), Jb, Db in zip(NB, M.Jn, M.Dn):
        nb = np.roll(idx, (-di, -dj), axis=(0, 1)).ravel(); Jf = Jb.reshape(N); Df = Db.reshape(N, 3)
        for a in range(3): rows.append(3 * idx.ravel() + a); cols.append(3 * nb + a); vals.append(Jf)
        for (a, b, c, sgn) in ((0, 1, 2, +1), (0, 2, 1, -1), (1, 2, 0, +1), (1, 0, 2, -1), (2, 0, 1, +1), (2, 1, 0, -1)):
            rows.append(3 * idx.ravel() + a); cols.append(3 * nb + b); vals.append(sgn * Df[:, c])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, 3 * N))
    g = M.grad(S).reshape(N, 3); Sf = S.reshape(N, 3); lam = np.linalg.norm(g, axis=1)
    ref = np.where(np.abs(Sf[:, 2:3]) < 0.9, np.array([0, 0, 1.]), np.array([1., 0, 0]))
    e1 = np.cross(ref, Sf); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(Sf, e1)
    r = np.repeat(np.arange(N), 3) * 3 + np.tile(np.arange(3), N)
    E = sp.csr_matrix((np.concatenate([e1.ravel(), e2.ravel()]), (np.concatenate([r, r]), np.concatenate([np.repeat(2 * np.arange(N), 3), np.repeat(2 * np.arange(N) + 1, 3)]))), shape=(3 * N, 2 * N))
    Hm = (E.T @ (A + sp.diags(np.repeat(lam, 3))) @ E).tocsc(); Hm = (Hm + Hm.T) / 2
    w, v = eigsh(Hm, k=k, sigma=-0.05, which='LM'); o = np.argsort(w)
    return w[o], [(E @ v[:, m]).reshape(L, L, 3) for m in o]


def centre(M, S):
    o = M.analyse(S); return o['c_B'], np.linalg.norm(o['c_A'] - o['c_C'])


def label(M, dS, cen):
    """azimuthal number m of the mode (from the z component of the director change) and the relative sign on A and C"""
    dz = (np.array([1., -1., 1.])[M.sub] * dS[..., 2]); dp = M.pos - cen; fr = dp @ np.linalg.inv(M.B); fr -= np.round(fr); dp = fr @ M.B; ph = np.arctan2(dp[..., 1], dp[..., 0])
    c = {s: np.array([(dz * np.exp(1j * m * ph))[M.sub == s].sum() for m in range(4)]) for s in (0, 2)}
    tot = np.abs(c[0]) ** 2 + np.abs(c[2]) ** 2; m = int(np.argmax(tot)); par = np.real(c[0][m] * np.conj(c[2][m]))
    wA = np.abs(c[0][m]) ** 2 / tot[m]
    return m, ('s' if par > 0 else 'a'), wA


def push(S, *terms):
    T = S + sum(a * dS for a, dS in terms); return T / np.linalg.norm(T, axis=-1, keepdims=True)


def job(delta):
    Ps = PSTAR[delta]; J = lambda P: (1 + delta, 1 - delta, (1 - delta ** 2 - P) / 2); S = None; lamP = []
    for P in (Ps + 0.008, Ps + 0.004):
        M = Model(L, J(P), D_, H_); S = M.relax(M.init(R=5.) if S is None else S, sweeps=25000, tol=1e-14)
        w, modes = tangent_hessian(M, S, 30); cen, sep0 = centre(M, S); lab = [label(M, dS, cen) for dS in modes]
        iE = 2; lamP.append((P, w[iE]))                          # lowest non-zero doublet (modes 0, 1 are translations)
    e1 = modes[iE]; E0 = M.energy(S); a = 0.3; rows = []
    kap = np.mean([centre(M, push(S, (sgn * a, e1)))[1] for sgn in (1, -1)]) / a                      # core separation per unit amplitude
    d2 = lambda terms: (M.energy(push(S, (a, e1), *terms)) - 2 * M.energy(push(S, *terms)) + M.energy(push(S, (-a, e1), *terms))) / a ** 2
    print(f'delta={delta}: P={P:.4f} lam_E={w[iE]:.5f} label={lab[iE][0]}{lab[iE][1]}  d2E/da2={(M.energy(push(S, (a, e1))) - 2 * E0 + M.energy(push(S, (-a, e1)))) / a ** 2:.5f}  sep per unit amplitude={kap:.4f}  residual sep={sep0:.1e}', flush=True)
    for n in range(len(w)):
        if n < 4: continue                                                                           # translations and the doublet itself
        G = [(d2([(x, modes[n])]) - d2([(-x, modes[n])])) / (4 * x) for x in (0.3, 0.6)]
        rows.append(dict(delta=delta, P=P, mode=n, k=w[n], m=lab[n][0], parity=lab[n][1], weight_A=lab[n][2], G=G[0], G_check=G[1], G2_over_2k=G[0] ** 2 / (2 * w[n])))
    # cubic and quartic terms of the doublet itself, from energies along psi = A (cos phi e1 + sin phi e2):  E - E0 = (lam/2) A^2 - c3 cos(3 phi - phi0) A^3 + (b0/4) A^4
    e2 = modes[iE + 1]; phis = np.arange(12) * np.pi / 6; odd = {}; b0 = {}
    for A in (0.5, 1.0):
        Ep = np.array([M.energy(push(S, (A * np.cos(p), e1), (A * np.sin(p), e2))) for p in phis]) - E0
        odd[A] = (Ep[:6] - Ep[6:]) / (2 * A ** 3); ev = (Ep[:6] + Ep[6:]) / 2
        b0[A] = 4 * np.mean(ev - 0.5 * np.mean([w[iE], w[iE + 1]]) * A ** 2) / A ** 4
    X = np.stack([np.cos(3 * phis[:6]), np.sin(3 * phis[:6]), np.cos(phis[:6]), np.sin(phis[:6])], 1)
    c3 = {A: np.linalg.lstsq(X, -odd[A], rcond=None)[0] for A in odd}; c3a = {A: np.hypot(*c3[A][:2]) for A in c3}; c1a = np.hypot(*c3[0.5][2:])
    print(f'delta={delta}: cubic c3 = {c3a[0.5]:.3e} ({c3a[1.0]:.3e} at A = 1), m = 1 harmonic {c1a:.1e} ; bare quartic b0 = {b0[0.5]:.5f} ({b0[1.0]:.5f})', flush=True)
    slope = (lamP[0][1] - lamP[1][1]) / (lamP[0][0] - lamP[1][0]); beff = []
    for P in (Ps - 0.004, Ps - 0.008, Ps - 0.012):                                                    # separated branch: a^2 = -lam/b_eff
        Mb = Model(L, J(P), D_, H_); S = Mb.relax(S, sweeps=30000, tol=1e-14); sep = centre(Mb, S)[1]; lam = lamP[1][1] + slope * (P - lamP[1][0])
        beff.append((P, sep, lam, -lam / (sep / kap) ** 2 if lam < 0 and sep > 0.02 else np.nan))
    tot = {key: sum(r['G2_over_2k'] for r in rows if (r['m'], r['parity']) == key) for key in ((0, 'a'), (0, 's'), (2, 's'), (2, 'a'))}
    oth = sum(r['G2_over_2k'] for r in rows) - sum(tot.values())
    sm = dict(delta=delta, P=lamP[1][0], lam_E=lamP[1][1], dlam_dP=slope, sep_per_amplitude=kap, label=f'{lab[iE][0]}{lab[iE][1]}', lam_partner=w[4], c3=c3a[0.5], c3_check=c3a[1.0], c1=c1a, b0=b0[0.5], b0_check=b0[1.0], m0_antisym=tot[(0, 'a')], m0_sym=tot[(0, 's')], m2_sym=tot[(2, 's')], m2_antisym=tot[(2, 'a')], other=oth,
              beff_over_4=np.nanmean([b[3] for b in beff]) / 4, **{f'sep_{i}': b[1] for i, b in enumerate(beff)}, **{f'beff4_{i}': b[3] / 4 for i, b in enumerate(beff)})
    print(f'delta={delta}: sum G^2/2k  m0-antisym={tot[(0, "a")]:.5f}  m0-sym={tot[(0, "s")]:.5f}  m2-sym={tot[(2, "s")]:.5f}  m2-antisym={tot[(2, "a")]:.5f}  other={oth:.5f} | b_eff/4 from separated branch: ' + ' '.join(f'{b[3] / 4:.5f}(sep {b[1]:.3f})' for b in beff), flush=True)
    return rows, sm


def run(deltas):
    with Pool(min(len(deltas), os.cpu_count())) as pool: res = pool.map(job, deltas)
    for name, data in (('landau_coupling_modes.csv', sum([r[0] for r in res], [])), ('landau_coupling_summary.csv', [r[1] for r in res])):
        with open('data/' + name, 'w', newline='') as f:
            wr = csv.writer(f); wr.writerow(list(data[0].keys()))
            for r in data: wr.writerow(list(r.values()))


def hybrid():
    """character of the two lowest doublets on the mirror line: weight on the hub sublattice B (0 for a pure A-C relative shift,
    1/3 for a deformation of the whole skyrmion) and the dominant azimuthal number"""
    rows = []
    for d, h, Ps in ((0.4, 0.25, 0.0330), (0.4, 0.35, 0.0334), (0.3, 0.14, 0.0170)):
        S = None
        for P in (Ps + 0.06, Ps + 0.03, Ps + 0.012, Ps + 0.004, Ps + 0.0015):
            M = Model(L, (1., 1., (1 - P) / 2), d, h); S = M.relax(M.init(R=5.) if S is None else S, sweeps=25000, tol=1e-14); w, modes = tangent_hessian(M, S, 10); cen, _ = centre(M, S)
            dbl = [n for n in range(2, 9) if abs(w[n + 1] - w[n]) < 1e-3 * max(w[n], 1e-4)][:2]
            q = dict(d=d, h=h, P=P)
            for i, n in enumerate(dbl): q.update({f'lam_{i}': w[n], f'wB_{i}': (modes[n][M.sub == 1] ** 2).sum(), f'label_{i}': '%d%s' % label(M, modes[n], cen)[:2]})
            rows.append(q); print(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in q.items()), flush=True)
    with open('data/landau_coupling_hybrid.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))


if __name__ == '__main__':
    if sys.argv[1:] == ['hybrid']: hybrid()
    else: run([float(x) for x in sys.argv[1:]] or list(PSTAR))
