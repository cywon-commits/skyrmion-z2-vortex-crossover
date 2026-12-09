"""Collective-coordinate inputs for a skyrmion in the collinear Lieb-Mattis region of the
three-coupling triangular antiferromagnet (B sublattice down).  Checks closed forms against LSWT."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'mathtext.fontset': 'cm', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
a1 = np.array([1, 0.]); a2 = np.array([.5, np.sqrt(3) / 2])


def lswt(k, J, S=0.5, h=0.0, sig=(1, -1, 1)):
    """J = (JAB, JBC, JCA); returns the three positive magnon energies at wavevector k."""
    g = np.exp(1j * k @ a1) + np.exp(-1j * k @ a2) + np.exp(1j * k @ (a2 - a1))   # s -> s+1
    A = np.zeros((3, 3), complex); B = np.zeros((3, 3), complex)
    for s in range(3):
        t = (s + 1) % 3; Jb = J[s]
        if sig[s] * sig[t] > 0:      # parallel: hopping
            A[s, t] += S * Jb * g; A[t, s] += S * Jb * np.conj(g); A[s, s] -= 3 * S * Jb; A[t, t] -= 3 * S * Jb
        else:                        # antiparallel: pairing
            B[s, t] += S * Jb * g; B[t, s] += S * Jb * np.conj(g); A[s, s] += 3 * S * Jb; A[t, t] += 3 * S * Jb
    for s in range(3): A[s, s] += h * sig[s]
    # B(k) pairs a_s(k) a_t(-k); B(-k)^* = B(k) for this real-space-symmetric form
    M = np.block([[A, B], [-B.conj().T, -A.conj()]]) if False else np.block([[A, B], [-np.conj(B.T), -A.T]])
    w = np.linalg.eigvals(M)
    w = np.sort(np.abs(w.real))
    return w[::2]


def closed(J, S=0.5):
    JAB, JBC, JCA = J
    Jm = JCA; rt = np.sqrt((JAB - Jm) * (JBC - Jm))
    return dict(gap_minus=-3 * S * (Jm - rt), gap_plus=3 * S * (Jm + rt),
                D=1.5 * S * (JAB + JBC - JCA),                        # omega = D k^2 (a=1)
                rho_s=S ** 2 * (JAB + JBC - JCA) / np.sqrt(3))


print('check LSWT vs closed forms (S=1/2, B down, J_CA weakest)')
for J in [(1.0, 1.0, 0.0), (1.0, 1.0, 0.3), (1.2, 0.9, 0.25), (1.0, 0.7, 0.1), (1.3, 1.1, 0.5)]:
    c = closed(J); w0 = lswt(np.array([1e-7, 0]), J)
    q = 0.02; Dn = np.mean([lswt(q * np.array([np.cos(t), np.sin(t)]), J)[0] for t in (0, .5, 1.1)]) / q ** 2
    inv = [1 / max(x, 1e-12) for x in J]; LM = inv[2] > inv[0] + inv[1]
    print(f'J={J}  LM={LM}  Gamma modes={np.round(w0, 5)}  closed gaps=({c["gap_minus"]:.5f},{c["gap_plus"]:.5f})  D_num={Dn:.5f}  D_closed={c["D"]:.5f}')

# ---------- maps over the coupling triangle (S=1/2, Jbar=1)
g = np.linspace(-0.62, 1.08, 700); hh = np.linspace(-0.95, 0.95, 700)
X, Y = np.meshgrid(g, hh); eps = np.hypot(X, Y); ph = np.arctan2(Y, X)
Jk = np.array([1 + 2 * eps * np.cos(ph - 2 * np.pi * k / 3) for k in range(3)])
inside = np.all(Jk >= 0, axis=0)
Js = np.sort(Jk, axis=0); Jm, J1, J2 = Js[0], Js[1], Js[2]
with np.errstate(invalid='ignore', divide='ignore'):
    rt = np.sqrt(np.clip((J1 - Jm) * (J2 - Jm), 0, None)); S = .5
    gm = -3 * S * (Jm - rt); gp = 3 * S * (Jm + rt)
    LM = inside & (gm > 0)
    E0 = 4 * np.pi * S ** 2 * (J1 + J2 - Jm) / np.sqrt(3)
    lowgap = np.minimum(gm, gp)
V = np.array([[np.cos(t), np.sin(t)] for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
for ax, Z, lab, cm in [(axs[0], np.where(LM, E0, np.nan), r'skyrmion rest energy $E_0=4\pi\rho_s$  (units of $\bar J$, $S=1/2$)', 'viridis'),
                       (axs[1], np.where(LM, lowgap, np.nan), r'lowest internal-mode gap $\min(\Delta_-,\Delta_+)$', 'magma'),
                       (axs[2], np.where(LM, lowgap / E0, np.nan), r'$\min(\Delta_\pm)/E_0$', 'cividis')]:
    ax.imshow(np.where(inside & ~LM, 1., np.nan), extent=[g[0], g[-1], hh[0], hh[-1]], origin='lower', cmap='Oranges', vmin=0, vmax=4)
    im = ax.imshow(Z, extent=[g[0], g[-1], hh[0], hh[-1]], origin='lower', cmap=cm)
    ax.plot(*np.vstack([V, V[:1]]).T, 'k', lw=1.2); ax.plot(*V.T, 'ko', ms=5); ax.plot(*(-V / 2).T, 'kD', ms=5); ax.plot(0, 0, 'k^', ms=7)
    ax.set_aspect('equal'); ax.axis('off'); cb = fig.colorbar(im, ax=ax, shrink=.75); ax.set_title(lab)
    ax.text(.0, .12, r'non-collinear' '\n' r'$SO(3)$: no skyrmion', ha='center', fontsize=8)
axs[1].annotate(r'$\Delta_-\to0$ on the $1/J$ triangle-inequality boundary', (.28, .13), (.2, .78), fontsize=8.5, ha='center', arrowprops=dict(arrowstyle='->'))
fig.suptitle('Lieb–Mattis region: inputs of the skyrmion collective-coordinate theory (closed forms, checked against linear spin waves)', fontsize=12)
fig.savefig('fig6_LM_skyrmion_inputs.png')

# ---------- lowest-Landau-level skyrmion band for N_phi = 1 (S=1/2, Q=1)
t = np.linspace(-np.pi, np.pi, 601); T1, T2 = np.meshgrid(t, t)
f = np.cos(T1) + np.cos(T2) - np.cos(T1 + T2)
print('LLL band, E/(2U1) range:', f.min(), f.max(), ' bandwidth/|U1| =', 2 * (f.max() - f.min()))
