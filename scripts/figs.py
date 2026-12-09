import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'mathtext.fontset': 'cm',
                     'savefig.dpi': 170, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
SUBC = ['#2a6fbb', '#e07b1a', '#2e9e4f']   # A, B, C
SUBN = ['A', 'B', 'C']
CM = plt.get_cmap('RdBu_r')
a1 = np.array([1, 0.]); a2 = np.array([.5, np.sqrt(3) / 2])
S0 = np.array([[np.cos(2 * np.pi * s / 3), np.sin(2 * np.pi * s / 3), 0] for s in range(3)])


def lattice(Rmax, hexagon=False):
    c = (a1 + a2) / 3
    n = int(Rmax * 2) + 3
    pts, sub = [], []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            r = i * a1 + j * a2 - c
            if np.hypot(*r) <= Rmax:
                pts.append(r); sub.append((i - j) % 3)
    return np.array(pts), np.array(sub)


def bonds(ax, pts, sub=None, strong=None, lw=0.5, color='0.82'):
    d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    I, J = np.where((d > 0.9) & (d < 1.1))
    for i, j in zip(I, J):
        if i < j:
            st = strong is not None and {sub[i], sub[j]} == set(strong)
            ax.plot(*zip(pts[i], pts[j]), color='0.45' if st else color, lw=1.6 if st else lw, zorder=0)


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def draw3(ax, pts, sub, S, mask=None, size=120):
    """disk colour = S_z, ring = sublattice, arrow = in-plane part"""
    m = np.ones(len(pts), bool) if mask is None else mask
    ax.scatter(pts[m, 0], pts[m, 1], s=size, c=S[m, 2], cmap=CM, vmin=-1, vmax=1,
               edgecolors=[SUBC[s] for s in sub[m]], linewidths=1.6, zorder=2)
    ax.quiver(pts[m, 0], pts[m, 1], S[m, 0], S[m, 1], pivot='mid', angles='xy', scale_units='xy',
              scale=1.45, width=0.0038, headwidth=3.4, headlength=3.8, color='k', zorder=3)


def fin(ax, R):
    ax.set_aspect('equal'); ax.set_xlim(-R - .6, R + .6); ax.set_ylim(-R - .6, R + .6); ax.axis('off')


def sub_legend(ax, loc='lower left', extra=None):
    h = [Line2D([], [], marker='o', ls='', mfc='w', mec=SUBC[s], mew=1.8, ms=8, label=f'sublattice {SUBN[s]}') for s in range(3)]
    if extra: h += extra
    ax.legend(handles=h, loc=loc, fontsize=8, frameon=True, framealpha=.9, borderpad=.4)


def sz_bar(fig, axes, label=r'$S_z$ (out of plane)'):
    sm = plt.cm.ScalarMappable(cmap=CM, norm=plt.Normalize(-1, 1))
    cb = fig.colorbar(sm, ax=axes, shrink=.6, pad=.015, aspect=25); cb.set_label(label); cb.set_ticks([-1, 0, 1])


# ───────────────────────── Fig 1: coupling triangle → order-parameter space
def fig1():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw=dict(width_ratios=[1.05, 1]), constrained_layout=True)
    g = np.linspace(-0.62, 1.08, 900); h = np.linspace(-0.95, 0.95, 900)
    X, Y = np.meshgrid(g, h); eps = np.hypot(X, Y); ph = np.arctan2(Y, X)
    J = [1 + 2 * eps * np.cos(ph - 2 * np.pi * k / 3) for k in range(3)]
    inside = (J[0] >= 0) & (J[1] >= 0) & (J[2] >= 0)
    inv = [1 / np.maximum(j, 1e-9) for j in J]
    nc = (inv[0] <= inv[1] + inv[2]) & (inv[1] <= inv[0] + inv[2]) & (inv[2] <= inv[0] + inv[1])
    Z = np.where(inside, np.where(nc, 1., 2.), np.nan)
    ax.imshow(Z, extent=[g[0], g[-1], h[0], h[-1]], origin='lower', cmap=ListedColormap(['#f6d7b0', '#cfe0f1']), vmin=1, vmax=2)
    V = np.array([[np.cos(t), np.sin(t)] for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
    ax.plot(*np.vstack([V, V[:1]]).T, 'k', lw=1.3)
    for k in range(3):
        ax.plot(*zip(V[k], -V[k] / 2), color='0.35', ls='-.', lw=.8)
    ax.plot(*V.T, 'ko', ms=7); ax.plot(*(-V / 2).T, 'kD', ms=6); ax.plot(0, 0, 'k^', ms=9)
    ax.text(1.03, 0, 'honeycomb', ha='left', va='center'); ax.text(.29, .5, 'dice', ha='left', va='bottom')
    ax.text(.06, -.1, 'triangle', ha='left', va='top', fontsize=9)
    ax.text(.68, .30, r'$J_{CA}=0$  (Lieb–Mattis edge)', rotation=-30, fontsize=8.5, ha='center', va='bottom')
    ax.annotate('non-collinear (canted coplanar)\n' r'$SO(3)$:  $\mathbb{Z}_2$ vortex, no skyrmion', (.12, .03), (-.5, 1.02), fontsize=10, ha='left',
                arrowprops=dict(arrowstyle='->', color='0.2'), bbox=dict(fc='#f6d7b0', ec='0.4'))
    ax.annotate('collinear Lieb–Mattis ferrimagnet\n' r'$S^2$:  skyrmion, no vortex', (.42, -.3), (.55, -.86), fontsize=10, ha='left',
                arrowprops=dict(arrowstyle='->', color='0.2'), bbox=dict(fc='#cfe0f1', ec='0.4'))
    ax.annotate('honeycomb mirror, small $r$:\npartial disorder, rim Néel ' r'$\to S^2$', (.78, 0), (.95, .55), fontsize=9, ha='left',
                arrowprops=dict(arrowstyle='->', color='0.2'), bbox=dict(fc='w', ec='0.4'))
    ax.set_xlim(-.65, 1.75); ax.set_ylim(-1.0, 1.2); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(a) zero-field order-parameter space in the coupling triangle')
    bx.axis('off')
    rows = [('', r'$S^2$  (collinear)', r'$SO(3)$  (non-collinear)'),
            (r'$\pi_1$:  2D point / 3D line defect', '0   (no vortex)', r'$\mathbb{Z}_2$   vortex'),
            (r'$\pi_2$:  2D texture / 3D point defect', r'$\mathbb{Z}$   skyrmion / Bloch point', '0   (none)'),
            (r'$\pi_3$:  3D texture', r'$\mathbb{Z}$   hopfion', r'$\mathbb{Z}$   Skyrme soliton'),
            ('residual gauge group (spinons)', r'$U(1)$', r'$\mathbb{Z}_2$'),
            ('Goldstone modes', 'ferrimagnet: 1 quadratic\nNéel: 2 linear', r'$M=0$: 3 linear' '\n' r'$M\neq0$: 1 linear + 1 quadratic')]
    tb = bx.table(cellText=rows, bbox=[0, .36, 1, .6], cellLoc='center', colWidths=[.38, .31, .31])
    tb.auto_set_font_size(False); tb.set_fontsize(9)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor('0.6'); c.set_linewidth(.6)
        if i == 0: c.set_facecolor(['w', '#cfe0f1', '#f6d7b0'][j])
    bx.text(0, .28, 'In a field:\n'
                    r'  1/3 plateau  $\to$  discrete:  $\mathbb{Z}_3$ (triangular point),  $\mathbb{Z}_2$ (honeycomb mirror),  unique (generic)' '\n'
                    r'  off the plateau (Y, V, spin flop)  $\to$  $S^1$:  integer vortices,  $\pi_1(S^1)=\mathbb{Z}$',
            fontsize=9.5, va='top', bbox=dict(fc='w', ec='0.6'), transform=bx.transAxes)
    bx.set_title('(b) homotopy groups and what they classify')
    fig.savefig('fig1_order_parameter_map.png'); plt.close(fig)


# ───────────────────────── Fig 2: collinear (S^2) skyrmions
def fig2():
    R = 7.6; pts, sub = lattice(R); rho = np.hypot(*pts.T); ph = np.arctan2(pts[:, 1], pts[:, 0]); Rs = 2.6
    Th = 2 * np.arctan2(Rs, rho)
    n = np.c_[np.sin(Th) * np.cos(ph), np.sin(Th) * np.sin(ph), np.cos(Th)]
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.1), constrained_layout=True)
    ax = axs[0]
    gx = np.linspace(-R, R, 23); GX, GY = np.meshgrid(gx, gx); gr = np.hypot(GX, GY); m = gr <= R
    gt = 2 * np.arctan2(Rs, gr); gp = np.arctan2(GY, GX)
    ax.quiver(GX[m], GY[m], (np.sin(gt) * np.cos(gp))[m], (np.sin(gt) * np.sin(gp))[m], np.cos(gt)[m], cmap=CM, clim=(-1, 1),
              pivot='mid', angles='xy', scale_units='xy', scale=1.45, width=.006, edgecolor='0.3', linewidth=.3)
    ax.scatter(GX[m], GY[m], s=14, c=np.cos(gt)[m], cmap=CM, vmin=-1, vmax=1, edgecolors='0.3', linewidths=.3)
    ax.add_patch(Circle((0, 0), Rs, fill=False, ls='--', ec='0.3')); ax.text(0, -Rs - .55, r'$n_z=0$', ha='center', fontsize=9)
    fin(ax, R); ax.set_title('(a) director field $\\mathbf{n}(\\mathbf{r})\\in S^2$\n' r'$Q=\frac{1}{4\pi}\int \mathbf{n}\cdot(\partial_x\mathbf{n}\times\partial_y\mathbf{n})\,d^2r=1$')
    ax = axs[1]; sig = np.array([1, -1, 1])[sub]; S = n * sig[:, None]
    bonds(ax, pts); draw3(ax, pts, sub, S); fin(ax, R); sub_legend(ax)
    ax.set_title('(b) Lieb–Mattis ferrimagnet ($M=M_s/3$ along $\\mathbf{n}$)\n' r'$\mathbf{S}_A=\mathbf{S}_C=+\mathbf{n}$,  $\mathbf{S}_B=-\mathbf{n}$')
    ax = axs[2]; sig = np.array([1, -1, 0])[sub]; S = n * sig[:, None]; rim = sub != 2
    bonds(ax, pts, sub, strong=(0, 1)); draw3(ax, pts, sub, S, mask=rim)
    ax.scatter(pts[~rim, 0], pts[~rim, 1], s=70, c='0.88', edgecolors=SUBC[2], linewidths=1.2, zorder=2)
    fin(ax, R); sub_legend(ax, extra=[Line2D([], [], marker='o', ls='', mfc='0.88', mec=SUBC[2], ms=8, label='hub: disordered')])
    ax.set_title('(c) honeycomb mirror, partial disorder\n' r'rim Néel $\mathbf{S}_A=-\mathbf{S}_B=\mathbf{n}$, hubs disordered')
    sz_bar(fig, axs)
    fig.suptitle(r'Collinear order ($S^2$):  $\pi_2(S^2)=\mathbb{Z}$  $\Rightarrow$  skyrmion of the director; no vortex ($\pi_1=0$)', fontsize=13)
    fig.savefig('fig2_collinear_S2_skyrmion.png'); plt.close(fig)


# ───────────────────────── Fig 3: non-collinear (SO(3)) Z2 vortices
def fig3():
    R = 6.6; pts, sub = lattice(R); rho = np.hypot(*pts.T); ph = np.arctan2(pts[:, 1], pts[:, 0])
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 13.4), constrained_layout=True)
    # (a) rotation about e3
    ax = axs[0, 0]; bonds(ax, pts)
    for s in range(3):
        m = sub == s; ang = ph[m] + 2 * np.pi * s / 3
        ax.quiver(pts[m, 0], pts[m, 1], np.cos(ang), np.sin(ang), pivot='mid', angles='xy', scale_units='xy', scale=1.3,
                  width=.0075, color=SUBC[s], zorder=3)
    ax.plot(0, 0, 'k*', ms=13); fin(ax, R)
    ax.legend(handles=[Line2D([], [], color=SUBC[s], lw=3, label=f'sublattice {SUBN[s]}') for s in range(3)], loc='lower left', fontsize=8)
    ax.set_title('(a) $\\mathbb{Z}_2$ vortex, rotation axis $\\mathbf{e}_3$ (normal to the spin plane):\n'
                 r'$R=R_{\mathbf{e}_3}(\varphi)$; spins stay coplanar, each sublattice winds by $2\pi$')
    # (b) rotation about e1 = S_A
    ax = axs[0, 1]; c, s_ = np.cos(ph), np.sin(ph)
    S = np.c_[S0[sub, 0], S0[sub, 1] * c, S0[sub, 1] * s_]
    bonds(ax, pts); draw3(ax, pts, sub, S); ax.plot(0, 0, 'k*', ms=13); fin(ax, R); sub_legend(ax)
    ax.set_title('(b) same $\\mathbb{Z}_2$ class, rotation axis $\\mathbf{e}_1=\\mathbf{S}_A$ (in the spin plane):\n'
                 r'$R=R_{\mathbf{e}_1}(\varphi)$; $\mathbf{S}_A$ uniform, $\mathbf{S}_B,\mathbf{S}_C$ precess; chirality $\boldsymbol{\kappa}$ winds by $2\pi$')
    # (c) 4π vortex with smooth core
    ax = axs[1, 0]; tau = np.pi / 2 * (1 - np.exp(-(rho / 2.3) ** 2))
    S = np.array([qrot((np.sin(t) * np.cos(p), np.cos(t), 0, np.sin(t) * np.sin(p))) @ S0[s] for t, p, s in zip(tau, ph, sub)])
    bonds(ax, pts); draw3(ax, pts, sub, S); fin(ax, R); sub_legend(ax)
    ax.set_title('(c) "double vortex" ($4\\pi$ far-field winding) has a smooth core:\n'
                 r'the frame escapes out of plane $\Rightarrow$ two $\mathbb{Z}_2$ vortices annihilate, $1+1=0$')
    # (d) SO(3) ball
    ax = axs[1, 1]; ax.add_patch(Circle((0, 0), 1, fc='#f6d7b0', ec='k', lw=1.4, alpha=.6))
    ax.annotate('', (1, 0), (-1, 0), arrowprops=dict(arrowstyle='-|>', color='#b2182b', lw=2.4))
    ax.plot([-1, 1], [0, 0], 'o', color='#b2182b', ms=9); ax.plot(0, 0, 'k.', ms=8)
    ax.text(0, .07, r'$2\pi$ rotation loop' '\n(closed: end points identified)', ha='center', color='#b2182b', fontsize=10)
    ax.text(0, -.1, 'identity', ha='center', va='top', fontsize=8)
    ax.text(-1.05, 0, r'$-\pi\hat{\mathbf{n}}$', ha='right', va='center'); ax.text(1.05, 0, r'$+\pi\hat{\mathbf{n}}$', ha='left', va='center')
    t = np.linspace(0, 2 * np.pi, 200)
    for k, a in enumerate([.75, .5, .25]):
        ax.plot(.02 + a * .55 * np.cos(t), -.55 + a * .28 * np.sin(t), color='#2166ac', lw=1.5, alpha=1 - .25 * k)
    ax.text(.02, -1.12, r'$4\pi$ loop: can be slid off and shrunk to a point (belt trick)', ha='center', color='#2166ac', fontsize=10)
    ax.text(0, .62, r'$SO(3)$ = ball of radius $\pi$' '\n' r'point = (axis $\hat{\mathbf{n}}$) $\times$ (angle $\theta\leq\pi$)' '\n antipodal surface points identified',
            ha='center', fontsize=9.5)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.3, 1.2); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(d) why $\\mathbb{Z}_2$:  $\\pi_1(SO(3))=\\mathbb{Z}_2$\n' r'(a) and (b) are the same loop, tilted; (c) is the loop traversed twice')
    sz_bar(fig, axs)
    fig.suptitle(r'Non-collinear order ($SO(3)$ frame of three sublattice moments):  $\mathbb{Z}_2$ vortices, no skyrmion ($\pi_2=0$)', fontsize=13)
    fig.savefig('fig3_noncollinear_SO3_Z2_vortex.png'); plt.close(fig)


# ───────────────────────── Fig 4: 3D textures
FPROF = lambda r: np.pi / (1 + r ** 3)
FINV = lambda f: (np.pi / f - 1) ** (1 / 3)


def fiber(th, phm, r0=1., n=400):
    q0 = np.array([np.cos(th / 2), -np.sin(th / 2) * np.sin(phm), np.sin(th / 2) * np.cos(phm), 0])
    b = np.linspace(0, 2 * np.pi, n)
    out = []
    for bb in b:
        q = qmul(q0, np.array([np.cos(bb), 0, 0, np.sin(bb)])); v = q[1:]; v2 = v @ v
        if v2 < 1e-9: out.append([np.nan] * 3); continue
        f = np.arctan2(np.sqrt(v2), q[0]); out.append(FINV(f) * v / np.sqrt(v2))
    return np.array(out)


def clip(P, L):
    P = P.copy(); P[np.any(np.abs(P) > L, axis=1)] = np.nan; return P


def fig4():
    fig = plt.figure(figsize=(14, 13)); L = 2.4
    hsv = plt.get_cmap('hsv')
    # (a) hopfion preimages
    ax = fig.add_subplot(221, projection='3d')
    for k, pm in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False)):
        ax.plot(*clip(fiber(np.pi / 2, pm), L).T, color=hsv(k / 12), lw=1.5)
    ax.plot(*fiber(np.pi, 0).T, color='k', lw=3.2, label=r'$\mathbf{m}=-\hat z$ (core ring)')
    ax.plot([0, 0], [0, 0], [-L, L], color='0.4', lw=3.2, label=r'$\mathbf{m}=+\hat z$ (axis, closes at $\infty$)')
    ax.plot([], [], color=hsv(0.), lw=1.5, label=r'$m_z=0$, colour = azimuth of $\mathbf{m}$')
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_zlim(-L, L); ax.set_box_aspect((1, 1, 1)); ax.view_init(24, -58)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z'); ax.legend(fontsize=8, loc='upper left')
    ax.set_title('(a) $S^2$ moment in 3D: hopfion ($H=1$)\n' r'preimages of points of $S^2$ are closed loops, every pair linked once')
    # (b) cross-section
    ax = fig.add_subplot(222); g = np.linspace(-2.4, 2.4, 27); X, Zz = np.meshgrid(g, g); r = np.hypot(X, Zz) + 1e-9
    f = FPROF(r); sx, sz = X / r, Zz / r
    mx = sx * sz * (1 - np.cos(2 * f)); my = -sx * np.sin(2 * f); mz = np.cos(2 * f) + sz ** 2 * (1 - np.cos(2 * f))
    qv = ax.quiver(X, Zz, mx, mz, my, cmap=CM, clim=(-1, 1), pivot='mid', angles='xy', scale_units='xy', scale=4.6, width=.005,
                   edgecolor='0.3', linewidth=.3)
    ax.scatter(X, Zz, s=10, c=my, cmap=CM, vmin=-1, vmax=1, edgecolors='0.4', linewidths=.3)
    for x0 in (-1, 1):
        ax.add_patch(Circle((x0, 0), .09, fc='k'))
    ax.axvline(0, color='0.4', lw=2.5, alpha=.5); cb = fig.colorbar(qv, ax=ax, shrink=.7); cb.set_label(r'$m_y$ (normal to the section)'); cb.set_ticks([-1, 0, 1])
    ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('z')
    ax.set_title('(b) section $y=0$ of (a): arrows = $(m_x,m_z)$\n' r'each half-plane cuts the ring once and shows one 2D skyrmion ($\mathbf{m}=-\hat z$ at $\bullet$)')
    # (c) SO(3) Skyrme soliton
    ax = fig.add_subplot(223, projection='3d'); t = np.linspace(0, 2 * np.pi, 200); z0 = np.zeros_like(t); EC = ['#c0392b', '#1e8449', '#1f4e9c']
    ax.plot(z0, np.cos(t), np.sin(t), color=EC[0], lw=3, label=r'$\mathbf{e}_1=-\hat x$')
    ax.plot(np.sin(t), z0, np.cos(t), color=EC[1], lw=3, label=r'$\mathbf{e}_2=-\hat y$')
    ax.plot(np.cos(t), np.sin(t), z0, color=EC[2], lw=3, label=r'$\mathbf{e}_3=-\hat z$')
    for d in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]):
        d = np.array(d) / np.linalg.norm(d)
        for rr in (0.35, .7, 1.0, 1.5, 2.2, 3.0):
            f = FPROF(rr); Rm = qrot(np.r_[np.cos(f), np.sin(f) * d]); p = rr * d
            for a in range(3):
                ax.quiver(*p, *Rm[:, a], length=.42, color=EC[a], lw=1.3, arrow_length_ratio=.3)
    for d in np.eye(3):
        ax.plot(*zip(-2.6 * d, 3.3 * d), color='0.7', lw=.7)
    ax.plot(*zip([0, 0, 0], 3.3 * np.ones(3) / np.sqrt(3)), color='0.7', lw=.7)
    Lc = 2.6; ax.set_xlim(-Lc, Lc); ax.set_ylim(-Lc, Lc); ax.set_zlim(-Lc, Lc); ax.set_box_aspect((1, 1, 1)); ax.view_init(22, -52)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z'); ax.legend(fontsize=8, loc='upper left', title='core rings')
    ax.set_title('(c) $SO(3)$ frame in 3D: Skyrme soliton, $R=R_{\\hat r}(2f(r))$\n'
                 r'three orthogonal core rings: each $\mathbf{e}_a$ is itself a hopfion, $H[\mathbf{e}_a]=1$')
    # (d) Bloch point
    ax = fig.add_subplot(224, projection='3d'); N = 46; i = np.arange(N) + .5; th = np.arccos(1 - 2 * i / N); pp = np.pi * (1 + 5 ** .5) * i
    d = np.c_[np.sin(th) * np.cos(pp), np.sin(th) * np.sin(pp), np.cos(th)]
    for rr in (.9, 1.8):
        ax.quiver(*(rr * d).T, *d.T, length=.55, colors=CM((d[:, 2] + 1) / 2), lw=1.4, arrow_length_ratio=.35)
    ax.scatter([0], [0], [0], color='k', s=60)
    Lc = 2.3; ax.set_xlim(-Lc, Lc); ax.set_ylim(-Lc, Lc); ax.set_zlim(-Lc, Lc); ax.set_box_aspect((1, 1, 1)); ax.view_init(20, -55)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z'); ax.set_xticks([-2,0,2]); ax.set_yticks([-2,0,2]); ax.set_zticks([-2,0,2])
    ax.set_title('(d) collinear only: singular point defect (Bloch point / hedgehog of $\\mathbf{n}$)\n'
                 r'$\pi_2(S^2)=\mathbb{Z}$;  forbidden for the $SO(3)$ frame, $\pi_2(SO(3))=0$')
    fig.suptitle(r'3D textures:  $\pi_3(S^2)=\pi_3(SO(3))=\mathbb{Z}$, same charge seen through the Hopf map', fontsize=13, y=.97)
    fig.savefig('fig4_3D_hopfion_skyrmion.png'); plt.close(fig)


# ───────────────────────── Fig 5: discrete and S^1 order in a field
def fig5():
    R = 7.4; pts, sub = lattice(R); ph = np.mod(np.arctan2(pts[:, 1], pts[:, 0]) - np.pi / 2, 2 * np.pi); rho = np.hypot(*pts.T)
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.3), constrained_layout=True)
    UP, DN = CM(.88), CM(.1)

    def updown(ax, down):
        up = ~down
        ax.scatter(pts[up, 0], pts[up, 1], s=75, marker='^', c=[UP], edgecolors='0.2', linewidths=.5, zorder=2)
        ax.scatter(pts[down, 0], pts[down, 1], s=95, marker='v', c=[DN], edgecolors='0.2', linewidths=.5, zorder=2)
    ax = axs[0]; sec = (ph // (2 * np.pi / 3)).astype(int)
    for k in range(3):
        ax.add_patch(Wedge((0, 0), R + .5, 90 + 120 * k, 210 + 120 * k, fc=SUBC[k], alpha=.13, ec='none'))
        a = np.pi / 2 + 2 * np.pi * k / 3; ax.plot([0, (R + .5) * np.cos(a)], [0, (R + .5) * np.sin(a)], 'k--', lw=1.2)
        am = a + np.pi / 3; ax.text((R + 1.3) * np.cos(am), (R + 1.1) * np.sin(am), f'{SUBN[k]} down', ha='center', va='center', color='k', fontsize=10,
                                    bbox=dict(fc='w', ec=SUBC[k], lw=1.5))
    bonds(ax, pts); updown(ax, sub == sec); ax.plot(0, 0, 'k*', ms=13); fin(ax, R + 1)
    ax.set_title('(a) triangular point, 1/3 plateau: three up-up-down states ($\\mathbb{Z}_3$)\n' 'domain walls and a three-domain junction')
    ax = axs[1]; left = pts[:, 0] < 0
    ax.axvspan(-R - .6, 0, color=SUBC[0], alpha=.12); ax.axvspan(0, R + .6, color=SUBC[1], alpha=.12); ax.axvline(0, color='k', ls='--', lw=1.2)
    bonds(ax, pts, sub, strong=(0, 1)); updown(ax, np.where(left, sub == 0, sub == 1)); fin(ax, R)
    ax.text(-R / 2, R + .9, 'A down', ha='center', bbox=dict(fc='w', ec=SUBC[0], lw=1.5)); ax.text(R / 2, R + .9, 'B down', ha='center', bbox=dict(fc='w', ec=SUBC[1], lw=1.5))
    ax.set_ylim(-R - .6, R + 1.6)
    ax.set_title('(b) honeycomb mirror, 1/3 plateau: rim Néel $\\parallel\\mathbf{h}$, hubs (C) up ($\\mathbb{Z}_2$)\n' 'Ising domain wall; thick bonds = $J_{AB}$')
    ax.legend(handles=[Line2D([], [], marker='^', ls='', mfc=UP, mec='0.2', ms=9, label=r'$S_z=+S$'), Line2D([], [], marker='v', ls='', mfc=DN, mec='0.2', ms=9, label=r'$S_z=-S$')],
              loc='lower left', fontsize=8)
    ax = axs[2]; p2 = np.arctan2(pts[:, 1], pts[:, 0]) + np.pi / 2; cant = .3; amp = np.tanh(rho / 1.2)
    sgn = np.array([1, -1, 0])[sub]; ip = np.sqrt(1 - cant ** 2) * amp * sgn
    S = np.c_[ip * np.cos(p2), ip * np.sin(p2), np.where(sub == 2, 1., cant)]
    bonds(ax, pts, sub, strong=(0, 1)); draw3(ax, pts, sub, S); ax.plot(0, 0, 'k*', ms=11); fin(ax, R); sub_legend(ax)
    ax.set_title('(c) just off the plateau (spin flop): rim Néel $\\perp\\mathbf{h}$, hubs up ($S^1$)\n' r'integer vortex of the in-plane Néel angle, $\pi_1(S^1)=\mathbb{Z}$')
    sz_bar(fig, axs[2:], label=r'$S_z$ (along $\mathbf{h}$)')
    fig.suptitle('In a magnetic field: discrete order on the 1/3 plateau, $U(1)$ order next to it', fontsize=13)
    fig.savefig('fig5_plateau_domains_and_vortex.png'); plt.close(fig)


for f in (fig1, fig2, fig3, fig4, fig5):
    f(); print(f.__name__, 'ok')

# numerical checks quoted in the reply
def hopf_check():
    # degree of U(r)=exp(i f r̂·σ), f=2atan(1/r): N = (2/π)∫ sin²f (-f') dr
    r = np.linspace(1e-6, 60, 2000001); f = FPROF(r); df = np.gradient(f, r)
    print('deg U =', np.trapezoid(-2 / np.pi * np.sin(f) ** 2 * df, r))
    P1, P2 = fiber(np.pi, 0, n=1500)[:-1], fiber(np.pi / 2, .3, n=1500)[:-1]   # Gauss linking integral
    d1 = np.roll(P1, -1, 0) - P1; d2 = np.roll(P2, -1, 0) - P2; rr = P1[:, None, :] - P2[None, :, :]
    lk = np.einsum('ijk,ijk->', np.cross(d1[:, None, :], d2[None, :, :]), rr / np.linalg.norm(rr, axis=2, keepdims=True) ** 3) / (4 * np.pi)
    print('linking number of two preimages =', lk)
hopf_check()
