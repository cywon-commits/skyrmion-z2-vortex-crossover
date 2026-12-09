"""Check of the gradient expansion for the soft canting mode of the Lieb-Mattis ferrimagnet
(B down, soft mode u_A = J_BC*phi, u_B = 0, u_C = -J_AB*phi) against exact classical lattice energies.
Energies are per three-site cell, in units of S^2, nearest-neighbour distance a = 1."""
import numpy as np
a1 = np.array([1, 0.]); a2 = np.array([.5, np.sqrt(3) / 2])


def setup(L):
    I, Jx = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
    pos = I[..., None] * a1 + Jx[..., None] * a2
    sub = (I - Jx) % 3
    return I, Jx, pos, sub


def energy(Sp, sub, J, periodic=True, mask=None):
    """sum over bonds J_ss' S_i.S_j ; bonds i->i+a1, i+a2, i+(a2-a1)"""
    Jmat = np.zeros((3, 3)); Jmat[0, 1] = Jmat[1, 0] = J[0]; Jmat[1, 2] = Jmat[2, 1] = J[1]; Jmat[2, 0] = Jmat[0, 2] = J[2]
    E = 0.
    for (di, dj) in [(1, 0), (0, 1), (-1, 1)]:
        Sn = np.roll(Sp, (-di, -dj), axis=(0, 1)); sn = np.roll(sub, (-di, -dj), axis=(0, 1))
        e = Jmat[sub, sn] * np.einsum('ijk,ijk->ij', Sp, Sn)
        if mask is not None:
            e = e * mask * np.roll(mask, (-di, -dj), axis=(0, 1))
        E += e.sum()
    return E


def config(n, phi, sub, J, eps):
    """a = n + eps*J_BC*phi, b = -n, c = n - eps*J_AB*phi, normalised"""
    w = np.array([J[1], 0., -J[0]])[sub]; sig = np.array([1., -1., 1.])[sub]
    S = sig[..., None] * n + eps * w[..., None] * phi
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def E2(n, phi, sub, J, eps=1e-3, **kw):
    f = lambda e: energy(config(n, phi, sub, J, e), sub, J, **kw)
    return (f(eps) + f(-eps) - 2 * f(0)) / (2 * eps ** 2)


def coeffs(J):
    JAB, JBC, JCA = J
    P = JAB * JBC - JCA * (JAB + JBC); T = JAB * JBC * JCA
    return P, T, JAB + JBC


print('=== tests on simple textures (L = 240, periodic) ===')
L = 240; I, Jx, pos, sub = setup(L); Nc = L * L / 3
for J in [(1.0, 1.0, 0.3), (1.2, 0.8, 0.25), (1.0, 0.6, 0.375)]:
    P, T, Jh = coeffs(J)
    # (i) uniform n, uniform phi
    n = np.zeros((L, L, 3)); n[..., 2] = 1; phi = np.zeros((L, L, 3)); phi[..., 0] = 1
    print(f'J={J}  P={P:.4f}  T={T:.4f}')
    print('  (i) uniform          lattice %.6f   theory %.6f' % (E2(n, phi, sub, J) / Nc, 1.5 * Jh * P))
    # (ii) uniform n, modulated phi
    k = 2 * np.pi * 4 / L * np.array([1, 0.]); ph = pos @ k
    phi = np.zeros((L, L, 3)); phi[..., 0] = np.cos(ph)
    print('  (ii) phi~cos(kx)     lattice %.6f   theory %.6f' % (E2(n, phi, sub, J) / Nc, 0.5 * (1.5 * Jh * P + 0.75 * T * (k @ k))))
    # (iii) spiral n in the xy spin plane
    q = 2 * np.pi * 4 / L; th = q * pos[..., 0]
    n = np.stack([np.cos(th), np.sin(th), 0 * th], -1); et = np.stack([-np.sin(th), np.cos(th), 0 * th], -1); ez = np.zeros((L, L, 3)); ez[..., 2] = 1
    base = 1.5 * Jh * P - 0.375 * (Jh * P + 2 * T) * q ** 2
    print('  (iii) spiral, phi || dn   lattice %.6f   theory %.6f' % (E2(n, et, sub, J) / Nc, base + 0.75 * T * q ** 2))
    print('  (iii) spiral, phi perp dn lattice %.6f   theory %.6f' % (E2(n, ez, sub, J) / Nc, base))

print('\n=== Belavin-Polyakov skyrmion exactly on the boundary P = 0 ===')
L = 420; I, Jx, pos, sub = setup(L); c0 = (L // 2) * (a1 + a2) + (a1 + a2) / 3; x = pos[..., 0] - c0[0]; y = pos[..., 1] - c0[1]
r2 = x * x + y * y; mask = (r2 < (0.42 * L * np.sqrt(3) / 2) ** 2).astype(float)
JAB, JBC = 1.0, 0.7; J = (JAB, JBC, JAB * JBC / (JAB + JBC)); P, T, Jh = coeffs(J)
print('J =', np.round(J, 5), ' P =', P, ' T =', round(T, 5))
for R in (6., 10., 16.):
    den = r2 + R * R
    n = np.stack([2 * R * x / den, 2 * R * y / den, (r2 - R * R) / den], -1)
    gn2 = 8 * R * R / den ** 2                                    # (grad n)^2
    def dn(dx, dy, h=1e-4):
        d = lambda X, Y: np.stack([2 * R * X / (X * X + Y * Y + R * R), 2 * R * Y / (X * X + Y * Y + R * R), (X * X + Y * Y - R * R) / (X * X + Y * Y + R * R)], -1)
        return (d(x + h * dx, y + h * dy) - d(x - h * dx, y - h * dy)) / (2 * h)
    dxn = dn(1, 0)
    holo = dxn                                                    # translation mode: holomorphic tangent field
    rot = np.cross(n, dxn)                                        # i * (holomorphic) : also a zero mode
    env = np.exp(-r2 / (2 * (0.7 * R) ** 2))[..., None]
    nonholo = dxn * env                                           # same direction, different profile: not holomorphic
    tang = np.cross(n, np.array([0, 0, 1.])); tang_norm = np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-12
    azim = tang / tang_norm * np.sqrt(gn2)[..., None] * (np.sqrt(r2) / np.sqrt(den))[..., None]   # unit-like azimuthal field, vortex at centre
    for name, phi in [('translation d_x n      ', holo), ('n x d_x n              ', rot), ('gaussian * d_x n       ', nonholo)]:
        scale = 0.75 * T * (np.einsum('ijk,ijk->ij', phi, phi) * gn2 * mask).sum()   # natural scale: (3/4) T sum |phi|^2 (grad n)^2
        print(f'  R={R:4.0f}  {name} E2 / [(3/4)T sum|phi|^2(grad n)^2] = {E2(n, phi, sub, J, periodic=False, mask=mask) / scale:+.5f}')

print('\n=== same skyrmion slightly inside the LM region: effective stiffness of the zero modes ===')
R = 10.; den = r2 + R * R; n = np.stack([2 * R * x / den, 2 * R * y / den, (r2 - R * R) / den], -1); gn2 = 8 * R * R / den ** 2
h = 1e-4; d = lambda X, Y: np.stack([2 * R * X / (X * X + Y * Y + R * R), 2 * R * Y / (X * X + Y * Y + R * R), (X * X + Y * Y - R * R) / (X * X + Y * Y + R * R)], -1)
phi = (d(x + h, y) - d(x - h, y)) / (2 * h)
for JCA in (0.38, 0.40, 0.405):
    J = (1.0, 0.7, JCA); P, T, Jh = coeffs(J)
    p2 = np.einsum('ijk,ijk->ij', phi, phi) * mask
    th = 1.5 * Jh * P * (p2 * (1 - gn2 / 4)).sum() / 3            # per site -> per cell: sum over sites / 3
    print(f'  J_CA={JCA}  P={P:+.4f}   lattice E2 = {E2(n, phi, sub, J, periodic=False, mask=mask):+.5f}   theory (3/2)(JAB+JBC)P sum|phi|^2(1-(grad n)^2/4) = {th:+.5f}')
