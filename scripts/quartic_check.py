"""P < 0 (just inside the non-collinear region): quartic Ginzburg-Landau theory of the canting field on a
Q = 1 texture of the hub sublattice, checked against exact classical lattice energies.
Units: S^2 = 1, nearest-neighbour distance a = 1, energies are totals unless stated per cell."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from canting_check import setup, energy, config, coeffs, E2
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
Acell = 3 * np.sqrt(3) / 2

JAB, JBC = 1.0, 0.7
Ptarget = -2e-4
J = (JAB, JBC, (JAB * JBC - Ptarget) / (JAB + JBC)); P, T, Jh = coeffs(J)
J0 = (JAB, JBC, JAB * JBC / (JAB + JBC))
print('J =', np.round(J, 6), ' P = %.3e  T = %.5f' % (P, T))

# ---- (A) uniform state: exact condensation energy and GL coefficients
al, be, ga = np.sqrt(J[0] * J[2] / J[1]), np.sqrt(J[0] * J[1] / J[2]), np.sqrt(J[1] * J[2] / J[0])
Econd_exact = 1.5 * (be - al - ga) ** 2
print('condensation energy per cell: exact closed triangle %.6e   (3/2)P^2/T = %.6e' % (Econd_exact, 1.5 * P * P / T))
r = 1.5 * Jh * P; u = 0.75 * Jh ** 2 * T; phi0 = np.sqrt(-r / u)
V = lambda f: 3 * (-J[0] * np.cos(np.arctan(J[1] * f)) - J[1] * np.cos(np.arctan(J[0] * f)) + J[2] * np.cos(np.arctan(J[1] * f) + np.arctan(J[0] * f)))
f1, f2 = phi0, 2 * phi0; d1, d2 = V(f1) - V(0), V(f2) - V(0)
u_num = 2 * (d2 - 4 * d1) / (f2 ** 4 - 4 * f1 ** 4 + 0 * 1) if False else 2 * (d2 / f2 ** 2 - d1 / f1 ** 2) / (f2 ** 2 - f1 ** 2)
print('quartic coefficient u: ansatz (numerical) %.5f   (3/4)(JAB+JBC)^2 T = %.5f ;  phi0 = %.5f' % (u_num, u, phi0))
xi = np.sqrt(T / (2 * Jh * abs(P))); print('coherence length xi = %.1f' % xi)

# ---- (B) skyrmion of the hub sublattice with holomorphic canting field, zeros at w = +-sqrt(t) R
L = 600; I, Jx, pos, sub = setup(L); c0 = (L // 2) * (a := np.array([1.5, np.sqrt(3) / 2])) + a / 3
x = pos[..., 0] - c0[0]; y = pos[..., 1] - c0[1]; r2 = x * x + y * y
mask = (r2 < (0.43 * L * np.sqrt(3) / 2) ** 2).astype(float)
ex = np.zeros((L, L, 3)); ex[..., 0] = -1.; ez = np.zeros((L, L, 3)); ez[..., 2] = 1.
Eu = energy(config(ez, phi0 * ex, sub, J, 1.), sub, J, mask=mask) - energy(config(ez, 0 * ex, sub, J, 1.), sub, J, mask=mask)


def texture(R, t):
    den = r2 + R * R
    n = np.stack([2 * R * x / den, 2 * R * y / den, (r2 - R * R) / den], -1)
    dxn = np.stack([2 * R * (R * R + y * y - x * x), -4 * R * x * y, 4 * R * R * x], -1) / den[..., None] ** 2
    dyn = np.stack([-4 * R * x * y, 2 * R * (R * R + x * x - y * y), 4 * R * R * y], -1) / den[..., None] ** 2
    v = phi0 / (2 * R) * ((x + 1j * y) ** 2 - t * R * R)
    phi = v.real[..., None] * dxn + v.imag[..., None] * dyn
    return n, phi, 8 * R * R / den ** 2


def dd(R, t):
    n, phi, gn2 = texture(R, t)
    Es = energy(config(n, phi, sub, J, 1.), sub, J, mask=mask) - energy(config(n, 0 * phi, sub, J, 1.), sub, J, mask=mask)
    # finite-disc remainder of the T term (exactly zero for a holomorphic field on the infinite plane): evaluate at P = 0 and remove
    Es -= phi0 ** 2 * (E2(n, phi / phi0, sub, J0, periodic=False, mask=mask) - E2(ez, ex, sub, J0, periodic=False, mask=mask))
    p2 = np.einsum('ijk,ijk->ij', phi, phi)
    main = 0.5 * u * ((p2 - phi0 ** 2) ** 2 * mask).sum() / 3
    e1 = -0.375 * Jh * P * (gn2 * p2 * mask).sum() / 3
    return Es - Eu, main, e1


unit = 1.5 * P * P / T      # condensation energy per cell
print('\nexcess energy of the canted skyrmion over (collinear skyrmion + uniform canting), in units of E_cond per cell')
print('   R     t    lattice     GL main    main+dE1   analytic (pi/3)(t^4-2t^2+7) R^2/Acell')
rows = []
for R in (6., 9., 12.):
    for t in (0., 0.5, 1.0, 1.5, 2.0):
        lat, main, e1 = dd(R, t); ana = np.pi / 3 * (t ** 4 - 2 * t ** 2 + 7) * R * R / Acell
        rows.append((R, t, lat / unit, main / unit, (main + e1) / unit, ana))
        print('%5.0f  %4.1f  %9.3f  %9.3f  %9.3f  %9.3f' % rows[-1])
rows = np.array(rows)

# finer scan of t at R = 9 to locate the minimum
ts = np.linspace(0.6, 1.4, 9); sc = np.array([dd(9., t)[0] / unit for t in ts])
pf = np.polyfit(ts, sc, 2); print('\nR = 9: minimum of the lattice energy at t = %.3f  (theory t = 1, zeros at |w| = R)' % (-pf[1] / (2 * pf[0])))

# ---- figure
fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
ax = axs[0]; tt = np.linspace(0, 2.1, 200)
for R, mk in ((6., 'o'), (9., 's'), (12., '^')):
    m = rows[:, 0] == R
    ax.plot(rows[m, 1], rows[m, 2] / (R * R / Acell), mk, ms=8, label=f'lattice, R = {R:.0f}')
ax.plot(tt, np.pi / 3 * (tt ** 4 - 2 * tt ** 2 + 7), 'k-', lw=1.5, label=r'$\frac{\pi}{3}(t^4-2t^2+7)$')
ax.axvline(1, color='0.5', ls=':'); ax.set_xlabel(r'$t=|w_1|^2/R^2$  (zeros of the canting field at $w=\pm w_1$)')
ax.set_ylabel(r'$\Delta E\,/\,[E_{\rm cond}\,R^2/A_{\rm cell}]$'); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('(a) energy vs position of the two zeros')
ax = axs[1]; Rv = 1.; g = np.linspace(-3.2, 3.2, 400); X, Y = np.meshgrid(g, g); d = X * X + Y * Y + 1
nx, ny, nz = 2 * X / d, 2 * Y / d, (X * X + Y * Y - 1) / d
im = ax.pcolormesh(X, Y, np.sqrt(1 - nx ** 2), cmap='viridis', shading='auto', vmin=0, vmax=1)
gq = np.linspace(-3, 3, 19); XQ, YQ = np.meshgrid(gq, gq); dq = XQ ** 2 + YQ ** 2 + 1
dxn = np.stack([2 * (1 + YQ ** 2 - XQ ** 2), -4 * XQ * YQ, 4 * XQ], -1) / dq[..., None] ** 2; dyn = np.stack([-4 * XQ * YQ, 2 * (1 + XQ ** 2 - YQ ** 2), 4 * YQ], -1) / dq[..., None] ** 2
v = 0.5 * ((XQ + 1j * YQ) ** 2 - 1); ph = v.real[..., None] * dxn + v.imag[..., None] * dyn
ax.quiver(XQ, YQ, ph[..., 0], ph[..., 1], color='w', pivot='mid', scale=22, width=.004)
th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), 'w--', lw=1); ax.plot([-1, 1], [0, 0], 'r*', ms=16, mec='w')
ax.set_aspect('equal'); ax.set_xlabel('x / R'); ax.set_ylabel('y / R'); fig.colorbar(im, ax=ax, shrink=.8, label=r'$|\phi|/\phi_0=\sqrt{1-n_x^2}$')
ax.set_title('(b) optimal canting field: two $\\mathbb{Z}_2$ vortices (stars) on the $n_z=0$ ring (dashed)\narrows: in-plane part of $\\phi$')
ax = axs[2]; eta = 0.5
dxf = np.stack([2 * (1 + Y ** 2 - X ** 2), -4 * X * Y, 4 * X], -1) / d[..., None] ** 2; dyf = np.stack([-4 * X * Y, 2 * (1 + X ** 2 - Y ** 2), 4 * Y], -1) / d[..., None] ** 2
vf = 0.5 * ((X + 1j * Y) ** 2 - 1); phf = eta * (vf.real[..., None] * dxf + vf.imag[..., None] * dyf); nf = np.stack([nx, ny, nz], -1)
for wgt, col, lab in ((JBC, '#2a6fbb', 'A'), (0., '#e07b1a', 'B (hub)'), (-JAB, '#2e9e4f', 'C')):
    dvec = nf + wgt * phf; dvec /= np.linalg.norm(dvec, axis=-1, keepdims=True)
    ax.contour(X, Y, dvec[..., 2], levels=[0.0], colors=[col], linewidths=[2.0])
    k = np.unravel_index(np.argmin(dvec[..., 2]), X.shape); ax.plot(X[k], Y[k], 'o', color=col, ms=9, label=f'sublattice {lab}: core')
ax.plot([-1, 1], [0, 0], 'r*', ms=15, mec='k', label='$\\mathbb{Z}_2$ vortex (collinear point)'); ax.set_aspect('equal'); ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=.3)
ax.set_xlabel('x / R'); ax.set_ylabel('y / R')
ax.set_title('(c) same state seen per sublattice (canting exaggerated):\nthree mutually displaced skyrmions; rings: sublattice moment in-plane')
fig.suptitle(r'Just inside the non-collinear region ($P<0$, $R\ll\xi$): a $Q=1$ texture carries two $\mathbb{Z}_2$ vortices at $w=\pm R$', fontsize=12)
fig.savefig('fig7_skyrmion_Z2_vortex_pair.png')
