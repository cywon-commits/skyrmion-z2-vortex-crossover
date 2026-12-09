"""Tests of the (n, phi) effective Hamiltonian  (phi = canting field, u_A = J_BC phi, u_B = 0, u_C = -J_AB phi).
Local expansion of the lattice energy to second order in the transverse parts u_s gives, per unit cell,
    (3/2)[J_AB |u_A + u_B|^2 + J_BC |u_B + u_C|^2 - J_CA |u_A - u_C|^2] + (h n_z / 2)(u_A^2 - u_B^2 + u_C^2) - h z_perp . (u_A + u_B + u_C)
so that along the soft direction
    mass    r + (h n_z / 2)(J_AB^2 + J_BC^2),  r = (3/2)(J_AB + J_BC) P
    source  -h (J_BC - J_AB) z_perp . phi          (Zeeman; no gradients)
and, with F1 = (3/4) J_CA (J_BC - J_AB) phi . (lap n)_perp and the equation of the texture (3/2) J_S (lap n)_perp = -h z_perp,
    total source   Sigma z_perp . phi ,   Sigma = -h (J_BC - J_AB) [1 + J_CA / (2 J_S)] ,   J_S = J_AB + J_BC - J_CA .
The induced canting phi_1 ~ Sigma / mass is O(delta) with no power of d, and the quartic term (u/2) |phi|^4, u = (3/4)(J_AB + J_BC)^2 T,
raises the mass of the transverse fluctuation eta by  u phi_1^2 + 2 u (phi_1 . eta_hat)^2 :  Delta P* ~ -delta^2 d^0.
  source : radial profile of the antisymmetric force on a mirror-line state when the couplings are made asymmetric, versus Sigma sin(theta)
  shift  : induced phi_1(r) in relaxed asymmetric states, and the predicted shift of the onset versus the measured one
Run from scripts/ : python3 effective_theory_check.py source|shift ; writes data/effective_theory_*.csv"""
import numpy as np, os, csv, sys
from scipy.sparse.linalg import lsqr
from multiprocessing import Pool
from dmi_relax import Model
from landau_coupling import tangent_hessian, centre, label
from indirect_coupling import polar, basis
os.makedirs('data', exist_ok=True)
L = 72
PSTAR = {(0.4, 0.25): {0.0: 0.0330, 0.02: 0.0317, 0.04: 0.0267, 0.06: 0.0152}, (0.3, 0.14): {0.0: 0.0170, 0.02: 0.0155, 0.03: 0.0133, 0.04: 0.0095}}


def save(name, rows):
    with open('data/' + name, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))


def frames(M, S, cen):
    """polar angle theta of each director and the unit vector theta_hat = d n / d theta"""
    dd = M.directors(S); r, ph, rh, th = polar(M, cen); nr = (dd * rh).sum(-1); theta = np.arctan2(-nr, dd[..., 2])          # Neel helicity of this model: n_r < 0
    that = -np.cos(theta)[..., None] * rh - np.sin(theta)[..., None] * np.array([0, 0, 1.]); return r, theta, that, dd


def radial_fit(r, y, mask, rgrid, dk=0.5):
    Bm = basis(r[mask], r.max(), dk); return basis(rgrid, r.max(), dk) @ lsqr(Bm, y[mask], damp=1e-4, atol=1e-13, btol=1e-13)[0]


def source():
    rows = []
    for d, h, P in ((0.4, 0.25, 0.05), (0.4, 0.35, 0.05), (0.3, 0.14, 0.03)):
        M0 = Model(L, (1., 1., (1 - P) / 2), d, h); S = M0.relax(M0.init(R=5.), sweeps=30000, tol=1e-14); cen, _ = centre(M0, S); r, theta, that, dd = frames(M0, S, cen)
        dl = 0.01; J = (1 + dl, 1 - dl, (1 - dl * dl - P) / 2); M = Model(L, J, d, h); g = M.grad(S); gt = (g * that).sum(-1)       # spin-space force along theta_hat (A, C spins = directors)
        rg = np.linspace(0.6, 16, 78); fA = radial_fit(r, gt, M.sub == 0, rg); fC = radial_fit(r, gt, M.sub == 2, rg); thA = radial_fit(r, theta, M.sub != 1, rg)
        lat = (J[1] * fA - J[0] * fC) / dl                                                   # dE/dphi_theta per unit delta
        JS = J[0] + J[1] - J[2]; Sig = -h * (J[1] - J[0]) * (1 + J[2] / (2 * JS)) / dl; pred = -Sig * np.sin(thA); zee = h * (J[1] - J[0]) / dl * np.sin(thA)
        q = rg >= 2.5                                                                            # the spline fit is unreliable inside r < 2.5 (few sites)
        k = np.sum((lat * pred)[q]) / np.sum((pred * pred)[q]); kz = np.sum((lat * zee)[q]) / np.sum((zee * zee)[q]); ov = np.sum((lat * pred)[q]) / np.sqrt(np.sum(lat[q] ** 2) * np.sum(pred[q] ** 2))
        print(f'd={d} h={h}: lattice force / prediction = {k:.3f}   (Zeeman part alone would give {kz:.3f}; prediction/Zeeman = {1 + J[2] / (2 * JS):.3f})   shape overlap = {ov:.4f}', flush=True)
        rows += [dict(d=d, h=h, r=a, theta=b, force_lattice=c, force_predicted=e) for a, b, c, e in zip(rg, thA, lat, pred)]
    save('effective_theory_source.csv', rows)


def _shift(a):
    d, h, dl = a; Ps = PSTAR[(d, h)][dl]; P = Ps + 0.004 * (d / 0.4) ** 2; J = (1 + dl, 1 - dl, (1 - dl * dl - P) / 2); M = Model(L, J, d, h)
    S = M.relax(M.init(R=5.), sweeps=40000, tol=1e-14); cen, _ = centre(M, S); r, theta, that, dd = frames(M, S, cen); w, modes = tangent_hessian(M, S, 16)
    lab = ['%d%s' % label(M, m, cen)[:2] for m in modes]
    up = [n for n in range(4, 15) if abs(w[n + 1] - w[n]) < 2e-2 * w[n] and (modes[n][M.sub == 1] ** 2).sum() < 0.30]
    idx = [2, 3, up[0], up[0] + 1]; V4 = [modes[n] for n in idx]; WB = np.array([[(x[M.sub == 1] * y[M.sub == 1]).sum() for y in V4] for x in V4]); ev, C = np.linalg.eigh(WB)
    u = sum(C[i, 0] * V4[i] for i in range(4)); Es = (C.T @ np.diag(w[idx]) @ C)[0, 0]                 # pure relative shift (no weight on B) and its energy
    rc, pc = [], []                                                        # phi_1(r) from shell means (bin width 1), no spline
    for lo in np.arange(0, 24, 1.0):
        sA = (M.sub == 0) & (r >= lo) & (r < lo + 1); sC = (M.sub == 2) & (r >= lo) & (r < lo + 1)
        if sA.sum() and sC.sum(): rc.append((r[sA].mean() + r[sC].mean()) / 2); pc.append((theta[sA].mean() - theta[sC].mean()) / (J[0] + J[1]))
    phi1 = np.interp(r, rc, pc); uq = 0.5 * 0.75 * (J[0] + J[1]) ** 2 * J[0] * J[1] * J[2]; m = M.sub != 1; uu      # u/2 = (u * u).sum(-1); ut = (u * that).sum(-1) ** 2
    dlam = (uq * phi1 ** 2 * (2 * uu + 4 * ut))[m].sum() / uu.sum(); dperp = (uq * phi1 ** 2 * 2 * uu)[m].sum() / uu.sum(); i = int(np.argmax(np.abs(pc))); p1, rg = np.array(pc), np.array(rc)
    fpar = ut[m].sum() / uu[m].sum()
    out = dict(d=d, h=h, delta=dl, P=P, phi1_max=p1[i], r_max=rg[i], phi1_over_delta=p1[i] / dl, E_shift_mode=Es, fraction_along_theta=fpar, dlam_quartic=dlam, dlam_perp_only=dperp, dP_predicted=-dlam / 2.9, dP_measured=Ps - PSTAR[(d, h)][0.0])
    print(' '.join(f'{k}={v:.4f}' for k, v in out.items()), flush=True); return out


def shift():
    with Pool(os.cpu_count()) as pool: rows = pool.map(_shift, [(d, h, dl) for (d, h), v in PSTAR.items() for dl in v if dl > 0])
    save('effective_theory_shift.csv', rows)


if __name__ == '__main__':
    {'source': source, 'shift': shift}[sys.argv[1]]()
