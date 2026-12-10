"""Axisymmetric reduction of the (n, phi) effective Hamiltonian: no lattice input.
    F = (3/4) J_S |D n|^2 - h n_z + phi.(Q + 3P).phi + Sigma z_perp.phi + (u/2)|phi|^4
Q is the antisymmetric operator of radial_mode.py (J_CA [(3/4)|grad eta|^2 - (3/2) d DMI] - (1 - J_CA) rho + h cos(theta)), here for any azimuthal number m:
    eta = p(r) cos(m phi) e1 + q(r) sin(m phi) e2
    Mpp = J [(3/4)(theta'^2 + (m^2 + cos^2)/r^2) - (3/2) d s (theta' - sin cos / r)] + V,   Mqq = J (3/4)(m^2 + 1)/r^2 + V,   Mpq = m J [(3/2) cos / r^2 + (3/2) d s sin / r]
Leading order in delta = (J_AB - J_BC)/(J_AB + J_BC):  Sigma = 2 delta h [1 + J_CA / (2 J_S)],  u = 3 J_CA  (J_AB = J_BC = 1 elsewhere).
  1. induced canting (m = 0, along e1):   (K_0 + 3P) phi_1 + u phi_1^3 = Sigma sin(theta) / 2
  2. onset of the m = 1 doublet with the extra mass  3 u phi_1^2 (along e1),  u phi_1^2 (along e2):   lowest eigenvalue + 3P = 0
  3. quartic coefficient of the doublet (unit-norm mode, sum over A and C sites):  b0 = (u pi / 2 A_c) int r dr (3 p^4 + 3 q^4 + 2 p^2 q^2)
     reduced by the fluctuations of the canting driven by the vertex 2 u (phi_1.dphi)|eta|^2 + 4 u (phi_1.eta)(dphi.eta):
        m = 0:  force (pi / A_c) u phi_1 (6 p^2 + 2 q^2),            stiffness (2 pi / A_c)(K_0 + 3P + 3 u phi_1^2)
        m = 2:  force (pi / A_c) u phi_1 (3 p^2 - q^2, 2 p q),       stiffness (pi / A_c)(K_2 + 3P + (3, 1) u phi_1^2)
     b_eff = b0 - g.K^{-1}.g
Run from scripts/ ; writes data/radial_effective.csv"""
import numpy as np, os, csv
from scipy.linalg import eigh, solve
from scipy.optimize import brentq, minimize
from radial_mode import profile, S_HEL
os.makedirs('data', exist_ok=True)
AC = 1.5 * np.sqrt(3)


def mats(r, dr, th, tp, d, J, V, m):
    n = len(r); c, sn = np.cos(th), np.sin(th); K = np.zeros((2 * n, 2 * n)); w = r * dr; rm = 0.5 * (r[1:] + r[:-1]); kk = J * 0.75 * rm / dr
    for off in (0, n):
        i = np.arange(n - 1) + off; K[i, i] += kk; K[i + 1, i + 1] += kk; K[i, i + 1] -= kk; K[i + 1, i] -= kk
    Mpp = J * (0.75 * (tp ** 2 + (m * m + c ** 2) / r ** 2) - 1.5 * d * S_HEL * (tp - sn * c / r)) + V
    Mqq = J * 0.75 * (m * m + 1) / r ** 2 + V; Mpq = m * J * (1.5 * c / r ** 2 + 1.5 * d * S_HEL * sn / r)
    i = np.arange(n); K[i, i] += w * Mpp; K[i + n, i + n] += w * Mqq; K[i, i + n] += w * Mpq; K[i + n, i] += w * Mpq
    return K, w


_PROF = {}


def setup(d, h, delta, P, n=500):
    J2 = 0.5 * (1 - delta ** 2 - P); JS = 2 - J2; key = (d, h, round(J2, 2), n)                  # the profile depends on P only through H = h / J_S
    if key not in _PROF: _PROF[key] = profile(d, h / (2 - round(J2, 2)), n=n)
    r, dr, th, tp = _PROF[key]; c, sn = np.cos(th), np.sin(th)
    rho = 0.75 * (tp ** 2 + sn ** 2 / r ** 2) - 1.5 * d * S_HEL * (tp + sn * c / r); V = -(1 - J2) * rho + h * c
    K0, w = mats(r, dr, th, tp, d, J2, V, 0); K0 = K0[:n, :n] + np.diag(3 * P * w); Sig = 2 * delta * h * (1 + J2 / (2 * JS))
    src = w * Sig * sn / 2; u = 3 * J2; phi1 = np.zeros(n)
    if delta:                                              # Newton for  K0 phi + u w phi^3 = src  (the m = 0 mode is itself nearly soft: keep the phi^3 term)
        phi1 = np.sign(Sig) * (abs(Sig) / (2 * u)) ** (1 / 3) * sn            # local balance u phi^3 ~ Sigma sin / 2 as a start on the branch that follows the source
        for it in range(200):
            F = K0 @ phi1 - src + u * w * phi1 ** 3; step = solve(K0 + np.diag(3 * u * w * phi1 ** 2), F, assume_a='sym'); phi1 = phi1 - step
            if np.abs(step).max() < 1e-12: break
    return dict(r=r, dr=dr, th=th, tp=tp, V=V, w=w, J2=J2, u=3 * J2, phi1=phi1, K0=K0, n=n, d=d, P=P)


def doublet(s):
    n, w, u, f = s['n'], s['w'], s['u'], s['phi1']; K, _ = mats(s['r'], s['dr'], s['th'], s['tp'], s['d'], s['J2'], s['V'], 1)
    K += np.diag(np.concatenate([w * 3 * u * f ** 2, w * u * f ** 2])); lam, v = eigh(K, np.diag(np.concatenate([w, w])), subset_by_index=[0, 0]); return lam[0], v[:n, 0], v[n:, 0]


def onset(d, h, delta):
    f = lambda P: doublet(setup(d, h, delta, P))[0] + 3 * P; Ps = np.linspace(0.5 * d * d, -0.5 * d * d, 21); prev = f(Ps[0])
    for a, b in zip(Ps[:-1], Ps[1:]):                    # first sign change coming from the collinear side
        cur = f(b)
        if prev > 0 >= cur: return brentq(f, b, a, xtol=1e-6)
        prev = cur
    return np.nan


def m0_onset(d, h):
    """threshold of the m = 0 antisymmetric (radius-difference) mode on the mirror line"""
    def f(P):
        s = setup(d, h, 0.0, P); return eigh(s['K0'], np.diag(s['w']), eigvals_only=True, subset_by_index=[0, 0])[0]
    return brentq(f, -0.6 * d * d, 0.6 * d * d, xtol=1e-6)


def quartic(d, h, delta, P):
    s = setup(d, h, delta, P); lam, p, q = doublet(s); n, w, u, f = s['n'], s['w'], s['u'], s['phi1']
    nrm = (np.pi / AC) * np.sum(w * (p * p + q * q)) * 2; p, q = p / np.sqrt(nrm), q / np.sqrt(nrm)          # (pi/A_c) int (p^2 + q^2) = 1/2
    b0 = (u * np.pi / (2 * AC)) * np.sum(w * (3 * p ** 4 + 3 * q ** 4 + 2 * p * p * q * q))
    g0 = (np.pi / AC) * w * u * f * (6 * p * p + 2 * q * q); Kx = (2 * np.pi / AC) * (s['K0'] + np.diag(w * 3 * u * f ** 2)); red0 = g0 @ solve(Kx, g0, assume_a='sym')
    K2, _ = mats(s['r'], s['dr'], s['th'], s['tp'], d, s['J2'], s['V'], 2); K2 += np.diag(np.concatenate([w * (3 * P + 3 * u * f ** 2), w * (3 * P + u * f ** 2)]))
    g2 = (np.pi / AC) * np.concatenate([w * u * f * (3 * p * p - q * q), w * 2 * u * f * p * q]); red2 = g2 @ solve((np.pi / AC) * K2, g2, assume_a='sym')
    i = np.argmax(np.abs(f)); return dict(lam=lam + 3 * P, phi1_max_over_delta=f[i] / delta if delta else 0.0, r_max=s['r'][i], b0=b0, red_m0=red0, red_m2=red2, beff=b0 - red0 - red2)


if __name__ == '__main__':
    rows = []
    for d, h in ((0.2, 0.0625), (0.3, 0.14), (0.4, 0.25), (0.4, 0.35), (0.5, 0.39)):
        P00 = onset(d, h, 0.0); P0m = m0_onset(d, h); print(f'd={d} h={h}: onset of the doublet P_s0={P00:.5f} ({P00 / d / d:.3f} d^2), of the radius-difference mode {P0m:.5f} ({P0m / d / d:.3f} d^2)', flush=True)
        for x in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25):
            delta = x * d; Ps = onset(d, h, delta)
            if not np.isfinite(Ps): print(f'   delta={delta:.4f} ({x} d): no onset of the doublet'); continue
            qd = quartic(d, h, delta, Ps + 0.004 * (d / 0.4) ** 2)
            rows.append(dict(d=d, h=h, delta=delta, delta_over_d=x, P_onset=Ps, P_over_P0=Ps / P00, **qd))
            print('   ' + ' '.join(f'{k}={v:.5f}' for k, v in rows[-1].items() if k not in ('d', 'h')), flush=True)
    with open('data/radial_effective.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))
