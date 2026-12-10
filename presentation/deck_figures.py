import numpy as np, matplotlib, sys
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon
from scipy.interpolate import griddata
REPO = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..') + '/'
for f in fm.findSystemFonts():
    if 'NotoSansCJK' in f or 'NotoSerifCJK' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'mathtext.fontset': 'stix', 'axes.unicode_minus': False, 'font.size': 19,
                     'axes.edgecolor': '#16213A', 'axes.labelcolor': '#16213A', 'xtick.color': '#4A5568', 'ytick.color': '#4A5568', 'text.color': '#16213A',
                     'savefig.transparent': True})
INK, MUTE, BG = '#16213A', '#4A5568', '#F7F6F1'
CA, CB, CC, RED = '#2F6FB0', '#6B7280', '#D9782D', '#B83A4B'
DPI = 100


def save(fig, name): fig.savefig(name, dpi=2 * DPI, transparent=True); plt.close(fig); print('saved', name)


# ---------- lattice states ----------
lat = np.load(REPO + 'data/mode_budget_fields.npz'); POS, SUB = lat['pos'], lat['sub']
states = np.load(REPO + 'data/dmi_states_mirror.npz'); JCAS = list(np.round(states['J_CA'], 3))


def state(jca):
    S = states['spins'][JCAS.index(jca)]; return np.array([1., -1., 1.])[SUB][..., None] * S


def fields(jca, half=16, ngrid=161):
    """directors of A, B, C interpolated onto a common grid centred on the skyrmion (B minimum of n_z)"""
    n = state(jca); L = 72; a1 = np.array([1., 0]); a2 = np.array([.5, np.sqrt(3) / 2]); B = np.stack([a1 * L, a2 * L])
    i = np.argmin(np.where(SUB == 1, n[..., 2], 9)); c = POS.reshape(-1, 2)[i]
    dp = POS - c; fr = dp @ np.linalg.inv(B); fr -= np.round(fr); dp = fr @ B
    g = np.linspace(-half, half, ngrid); X, Y = np.meshgrid(g, g); out = {}
    for s in range(3):
        m = (SUB == s); pts = dp[m]; vals = n[m]; keep = np.abs(pts).max(1) < half + 3
        out[s] = np.stack([griddata(pts[keep], vals[keep][:, k], (X, Y), method='cubic') for k in range(3)], -1)
    return X, Y, out


def canting(F):
    return 0.5 * np.linalg.norm(F[0] - F[2], axis=-1)


# ---------- figures ----------
def cover():
    X, Y, F = fields(0.535, half=11, ngrid=221)
    fig = plt.figure(figsize=(8, 8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-11, 11); ax.set_ylim(-11, 11)
    for s, col, lw in ((1, '#C9D1DB', 3), (0, '#7FB2E5', 6), (2, '#F2A766', 6)):
        for lev, a in ((0, 1.0), (-0.6, 0.55), (0.6, 0.55)): ax.contour(X, Y, F[s][..., 2], levels=[lev], colors=[col], linewidths=lw * (1 if lev == 0 else 0.5), alpha=a, linestyles='--' if s == 1 else '-')
    sl = slice(None, None, 14)
    ax.quiver(X[sl, sl], Y[sl, sl], F[1][sl, sl, 0], F[1][sl, sl, 1], color='#AEB7C4', scale=28, width=0.004, alpha=0.7)
    save(fig, 'cover_art.png')


def model():
    fig = plt.figure(figsize=(8.4, 6.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect('equal'); ax.axis('off')
    a1 = np.array([1., 0]); a2 = np.array([.5, np.sqrt(3) / 2]); col = {0: CA, 1: CB, 2: CC}; lab = {0: 'A', 1: 'B', 2: 'C'}
    pts = {}
    for i in range(-4, 6):
        for j in range(-1, 5):
            p = i * a1 + j * a2
            if -0.2 < p[0] < 5.6 and -0.2 < p[1] < 3.6: pts[(i, j)] = p
    bond = {frozenset((0, 1)): (CA, '-', 'J_AB'), frozenset((1, 2)): (CC, '-', 'J_BC'), frozenset((0, 2)): (MUTE, '--', 'J_CA')}
    for (i, j), p in pts.items():
        for di, dj in ((1, 0), (0, 1), (-1, 1)):
            q = pts.get((i + di, j + dj))
            if q is None: continue
            s1, s2 = (i - j) % 3, (i + di - j - dj) % 3; c, ls, _ = bond[frozenset((s1, s2))]
            ax.plot([p[0], q[0]], [p[1], q[1]], ls, color=c, lw=4, alpha=0.85, zorder=1)
    for (i, j), p in pts.items():
        s = (i - j) % 3; ax.add_patch(Circle(p, 0.2, color=col[s], zorder=3)); ax.text(p[0], p[1], lab[s], ha='center', va='center', color='white', fontsize=17, fontweight='bold', zorder=4)
    ax.set_xlim(-0.5, 5.9); ax.set_ylim(-0.5, 3.9)
    save(fig, 'model_lattice.png')


def spins():
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.6)); fig.subplots_adjust(0.02, 0.02, 0.98, 0.86, wspace=0.15)
    for ax, ang, title in ((axs[0], 0, '공선 (S²)'), (axs[1], 35, '비공선 (SO(3))')):
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.5, 1.5)
        P = {'A': (-1.0, -0.7), 'C': (1.0, -0.7), 'B': (0, 0.95)}
        ax.add_patch(Polygon(list(P.values()), closed=True, fill=False, ec='#C5CBD3', lw=2.5))
        for k, c, th in (('A', CA, ang), ('C', CC, -ang), ('B', CB, 180)):
            x, y = P[k]; t = np.deg2rad(th); dx, dy = 0.62 * np.sin(t), 0.62 * np.cos(t)
            ax.add_patch(FancyArrowPatch((x - dx / 2, y - dy / 2), (x + dx / 2, y + dy / 2), arrowstyle='-|>,head_width=7,head_length=10', lw=5, color=c, mutation_scale=2.2))
            ax.add_patch(Circle((x, y), 0.07, color=INK))
            ax.text(x + (0.42 if k != 'B' else 0.38) * (1 if k != 'A' else -1), y - 0.05, k, fontsize=22, fontweight='bold', color=c, ha='center', va='center')
        ax.set_title(title, fontsize=22, color=INK, pad=6)
    save(fig, 'model_spins.png')


def topology():
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 5.6)); fig.subplots_adjust(0.01, 0.02, 0.99, 0.88, wspace=0.08)
    g = np.linspace(-2.4, 2.4, 17); X, Y = np.meshgrid(g, g); R0 = 1.0; r = np.hypot(X, Y) + 1e-9
    th = 2 * np.arctan2(R0, r); nx, ny, nz = -np.sin(th) * X / r, -np.sin(th) * Y / r, np.cos(th)
    ax = axs[0]; ax.set_aspect('equal'); ax.axis('off')
    gg = np.linspace(-2.6, 2.6, 300); XX, YY = np.meshgrid(gg, gg); rr = np.hypot(XX, YY); ax.imshow(np.cos(2 * np.arctan2(R0, rr)), extent=[-2.6, 2.6, -2.6, 2.6], cmap='RdBu', vmin=-1.3, vmax=1.3, alpha=0.55, origin='lower')
    ax.quiver(X, Y, nx, ny, color=INK, scale=14, width=0.006); ax.add_patch(Circle((0, 0), R0, fill=False, ec=INK, lw=2, ls='--'))
    ax.set_title('공선 쪽: 스커미온  (Q = 1)', fontsize=21)
    ax = axs[1]; ax.set_aspect('equal'); ax.axis('off')
    w = X + 1j * Y; w1 = R0; phi = (w - w1) * (w + w1); e = phi / (np.abs(phi) + 0.35)
    k = np.abs((XX + 1j * YY - w1) * (XX + 1j * YY + w1)); ax.imshow(k / (k + 0.6), extent=[-2.6, 2.6, -2.6, 2.6], cmap='Oranges', vmin=0, vmax=1.2, origin='lower', alpha=0.8)
    ax.quiver(X, Y, e.real, e.imag, color=INK, scale=16, width=0.006)
    for x0 in (-R0, R0): ax.add_patch(Circle((x0, 0), 0.16, color=RED, zorder=5))
    ax.add_patch(Circle((0, 0), R0, fill=False, ec=INK, lw=2, ls='--'))
    ax.set_title('경계 너머: 벌어짐 방향 e  (영점 = $\\mathbb{Z}_2$ 소용돌이)', fontsize=21)
    save(fig, 'topology.png')


def phaseline():
    fig = plt.figure(figsize=(16.0, 6.8))
    axl = fig.add_axes([0.03, 0.08, 0.94, 0.2]); axl.set_xlim(0.12, -0.16); axl.set_ylim(-1, 1); axl.axis('off')
    axl.annotate('', xy=(-0.16, 0), xytext=(0.12, 0), arrowprops=dict(arrowstyle='-|>', lw=3, color=INK, mutation_scale=30))
    axl.axvspan(0.12, 0.033, ymin=0.35, ymax=0.65, color='#DCE6F2'); axl.axvspan(0.033, -0.083, ymin=0.35, ymax=0.65, color='#F6E3D3'); axl.axvspan(-0.083, -0.16, ymin=0.35, ymax=0.65, color='#F0D2C2')
    for x, lab in ((0.033, 'P*  스커미온이 갈라짐'), (-0.083, '벌크 전이 (h = 0.25)')):
        axl.plot([x, x], [-0.55, 0.55], color=RED if x > 0 else INK, lw=4); axl.text(x, -0.95, lab, ha='center', fontsize=20, color=RED if x > 0 else INK, fontweight='bold')
    axl.text(0.118, 0.62, 'P = J_AB J_BC − J_CA(J_AB + J_BC)', fontsize=18, color=MUTE, ha='left')
    axl.text(-0.158, 0.62, '비공선 쪽', fontsize=18, color=MUTE, ha='right')
    for i, (jca, t) in enumerate(((0.4, '① 세 중심 일치'), (0.52, '② 중심부만 비공선'), (None, '③ $\\mathbb{Z}_2$ 소용돌이 쌍 (모식도)'))):
        ax = fig.add_axes([0.06 + 0.31 * i, 0.36, 0.26, 0.54]); ax.set_aspect('equal'); ax.axis('off')
        if jca is not None:
            X, Y, F = fields(jca, half=13); k = canting(F)
            ax.contourf(X, Y, k, levels=np.linspace(0, 1, 21), cmap='Oranges', vmin=-0.05, vmax=1.1)
            for s, col, lw in ((1, CB, 2.5), (0, CA, 3.5), (2, CC, 3.5)): ax.contour(X, Y, F[s][..., 2], levels=[0], colors=[col], linewidths=lw)
            lab = t + f'   P = {1 - 2 * jca:+.2f}'
        else:
            g = np.linspace(-13, 13, 300); X, Y = np.meshgrid(g, g); w = (X + 1j * Y) / 5.0; k = np.abs((w - 1) * (w + 1)); k = 0.45 * k / (k + 0.25)
            ax.contourf(X, Y, k, levels=np.linspace(0, 1, 21), cmap='Oranges', vmin=-0.05, vmax=1.1); ax.add_patch(Circle((0, 0), 5, fill=False, ec=CB, lw=3, ls='--'))
            for x0 in (-5, 5): ax.add_patch(Circle((x0, 0), 0.9, color=RED))
            lab = t
        ax.add_patch(plt.Rectangle((-13, -13), 26, 26, fill=False, ec='#C5CBD3', lw=2)); ax.set_xlim(-13.5, 13.5); ax.set_ylim(-13.5, 13.5)
        ax.text(0, 14.6, lab, ha='center', fontsize=20, color=INK)
    save(fig, 'phaseline.png')


def split():
    fig = plt.figure(figsize=(16.2, 6.2))
    for i, jca in enumerate((0.45, 0.5, 0.535)):
        ax = fig.add_axes([0.0 + 0.2 * i, 0.12, 0.19, 0.74]); ax.set_aspect('equal'); ax.axis('off')
        X, Y, F = fields(jca, half=8.5, ngrid=181)
        for s, col, lw in ((1, CB, 2.5), (0, CA, 4), (2, CC, 4)):
            ax.contour(X, Y, F[s][..., 2], levels=[0], colors=[col], linewidths=lw, linestyles='--' if s == 1 else '-')
            mz = np.nan_to_num(F[s][..., 2], nan=9); j = np.unravel_index(np.argmin(mz), mz.shape); ax.plot(X[j], Y[j], 'o', color=col, ms=9)
        ax.add_patch(plt.Rectangle((-8.5, -8.5), 17, 17, fill=False, ec='#C5CBD3', lw=2)); ax.text(0, 9.3, f'P = {1 - 2 * jca:+.3f}', ha='center', fontsize=20)
    ax = fig.add_axes([0.66, 0.16, 0.32, 0.72])
    d = np.genfromtxt(REPO + 'data/mirror_onset_finescan.csv', delimiter=',', skip_header=2, dtype=None, encoding=None)
    up = [(1 - 2 * r[1], r[2]) for r in d if r[0] == 'up']
    extra = [(0.0, 0.516), (-0.04, 1.276), (-0.07, 2.104)]
    P = np.array([u[0] for u in up] + [e[0] for e in extra]); S = np.array([u[1] for u in up] + [e[1] for e in extra])
    ax.plot(P, S, 'o-', color=RED, lw=3, ms=8); ax.axvline(0.0330, color=MUTE, ls='--', lw=2); ax.axvline(-0.083, color=INK, lw=2)
    ax.text(0.036, 1.75, 'P*', fontsize=20, color=MUTE); ax.text(-0.080, 0.2, '벌크\n전이', fontsize=18, color=INK)
    ax.set_xlim(0.055, -0.09); ax.set_xlabel('P  (공선 → 비공선)'); ax.set_ylabel('A–C 중심 거리 (격자 간격)'); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'split.png')


def mechanism():
    z = np.load(REPO + 'data/radial_mode_profiles.npz'); r, th, p, q = z['r_b1.5625'], z['theta_b1.5625'], z['p_b1.5625'], z['q_b1.5625']
    d, h, Ps, gam = 0.4, 0.25, 0.028, 0.83; x = r * 0.05; m = x < 6       # profiles stored at d = 0.05 (lengths scale as 1/d)
    fig, ax = plt.subplots(figsize=(10.4, 6.6)); fig.subplots_adjust(0.12, 0.14, 0.97, 0.95)
    mass = 3 * Ps + gam * h * np.cos(th)
    ax.axhline(0, color=INK, lw=1.5)
    ax.fill_between(x[m], mass[m], 0, where=mass[m] < 0, color=CC, alpha=0.3, lw=0)
    ax.plot(x[m], np.cos(th[m]) * 0.25, color=CA, lw=4, label='n_z(r) × 0.25  (스커미온 무늬)')
    ax.plot(x[m], mass[m], color=CC, lw=4, label='벌어짐의 국소 질량  3P + γh n_z')
    amp = np.sqrt(p ** 2 + q ** 2); amp = amp / amp[m].max() * 0.2
    ax.plot(x[m], amp[m], color=RED, lw=3.5, ls='--', label='연화 모드의 진폭 (상대 변위)')
    ax.annotate('질량 < 0: 중심부는 벌어짐을 선호', xy=(0.7, -0.07), xytext=(2.2, -0.15), fontsize=19, color='#8A4A14', arrowprops=dict(arrowstyle='-', color='#8A4A14', lw=1.5))
    ax.set_xlabel('중심으로부터의 거리 r·d'); ax.set_ylabel('에너지 (J 단위)'); ax.set_xlim(0, 6); ax.set_ylim(-0.25, 0.46)
    ax.legend(frameon=False, fontsize=17, loc='upper left', bbox_to_anchor=(0.0, 1.02)); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'mechanism.png')


def symmetry():
    fig, axs = plt.subplots(1, 3, figsize=(15.6, 5.4)); fig.subplots_adjust(0.01, 0.03, 0.99, 0.86, wspace=0.12)
    t = np.linspace(0, 2 * np.pi, 200)
    ax = axs[0]
    ax.plot(np.cos(t), np.sin(t), '--', color=CB, lw=2.5); ax.plot(0.32 + np.cos(t), np.sin(t), color=CA, lw=4); ax.plot(-0.32 + np.cos(t), np.sin(t), color=CC, lw=4)
    ax.annotate('', xy=(0.62, 0), xytext=(0.05, 0), arrowprops=dict(arrowstyle='-|>', lw=3, color=CA, mutation_scale=22)); ax.annotate('', xy=(-0.62, 0), xytext=(-0.05, 0), arrowprops=dict(arrowstyle='-|>', lw=3, color=CC, mutation_scale=22))
    ax.set_title('A–C 상대 변위  (m = 1)', fontsize=21)
    ax = axs[1]
    ax.plot(1.25 * np.cos(t), 0.8 * np.sin(t), color=INK, lw=4); ax.plot(np.cos(t), np.sin(t), '--', color=CB, lw=2.5)
    ax.set_title('스커미온의 타원 변형  (m = 2)', fontsize=21)
    for a in axs[:2]: a.set_aspect('equal'); a.axis('off'); a.set_xlim(-1.5, 1.5); a.set_ylim(-1.35, 1.35)
    ax = axs[2]; g = np.linspace(-1.5, 1.5, 300); X, Y = np.meshgrid(g, g); A = np.hypot(X, Y); ph = np.arctan2(Y, X)
    E = -0.5 * A ** 2 - 0.35 * np.cos(3 * ph) * A ** 3 + 0.25 * A ** 4 * 1.6
    ax.contourf(X, Y, E, levels=24, cmap='Blues_r'); ax.contour(X, Y, E, levels=24, colors='white', linewidths=0.6, alpha=0.5)
    mins = [(np.cos(a), np.sin(a)) for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
    for mx, my in mins:
        r0 = A[np.unravel_index(np.argmin(np.where(np.abs(ph - np.arctan2(my, mx)) < 0.05, E, 9)), E.shape)]; ax.plot(mx * r0, my * r0, 'o', color=RED, ms=12)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title('E(ψ)의 3회 대칭 골짜기', fontsize=21)
    save(fig, 'symmetry.png')


def levels():
    fig, ax = plt.subplots(figsize=(8.6, 6.4)); fig.subplots_adjust(0.17, 0.14, 0.97, 0.95)
    P = np.linspace(-0.01, 0.07, 300); s, Ps0, Eq, V = 2.9, 0.0288, 0.0213, 0.0167
    Es = s * (P - Ps0); lo = 0.5 * (Es + Eq) - np.sqrt(0.25 * (Es - Eq) ** 2 + V ** 2); hi = 0.5 * (Es + Eq) + np.sqrt(0.25 * (Es - Eq) ** 2 + V ** 2)
    ax.plot(P, Es, '--', color=CA, lw=3, label='순수 상대 변위  s(P − P_s0)'); ax.plot(P, Eq + 0 * P, '--', color=CB, lw=3, label='타원 변형  E_q')
    ax.plot(P, lo, color=RED, lw=4.5, label='혼성된 연화 모드'); ax.plot(P, hi, color=RED, lw=2, alpha=0.5)
    ax.axhline(0, color=INK, lw=1.5); Pst = Ps0 + V ** 2 / (s * Eq)
    for x, lab, c, dy, ha in ((Ps0, 'P_s0 (연속체)', CA, 0.012, 'left'), (Pst, 'P* (격자)', RED, -0.022, 'right')):
        ax.plot([x], [0], 'o', color=c, ms=11); ax.text(x + (-0.002 if ha == 'left' else 0.002), dy, lab, ha=ha, fontsize=18, color=c)
    ax.set_xlim(0.07, -0.01); ax.set_ylim(-0.1, 0.12); ax.set_xlabel('P'); ax.set_ylabel('고유값'); ax.legend(frameon=False, fontsize=16, loc='lower left')
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'levels.png')


def strip():
    fig, ax = plt.subplots(figsize=(9.6, 6.6)); fig.subplots_adjust(0.13, 0.14, 0.97, 0.95)
    data = {0.3: ([0, .02, .03, .04], [.0170, .0155, .0133, .0095]), 0.4: ([0, .02, .04, .06], [.0330, .0317, .0267, .0152]), 0.5: ([0, .02, .04, .06, .08], [.0557, .0559, .0517, .0436, .0269])}
    for (d, (x, y)), mk, c in zip(data.items(), ('s', 'o', '^'), (CA, INK, CC)):
        ax.plot(np.array(x) / d, np.array(y) / y[0], mk, color=c, ms=12, label=f'격자 d = {d}', mec='white', mew=1.5)
    xc = np.array([0, .05, .10, .15]); yc = np.array([1, .934, .702, .01]); xs = np.linspace(0, 0.15, 100)
    ax.plot(xs, np.interp(xs, xc, yc), color=RED, lw=3.5, label='유효 이론 (격자 입력 없음)')
    ax.axhline(0, color=MUTE, lw=1.5); ax.set_xlabel('비대칭 δ / d     (δ = (J_AB − J_BC)/(J_AB + J_BC))'); ax.set_ylabel('문턱  P*(δ) / P*(0)')
    ax.set_xlim(-0.005, 0.21); ax.set_ylim(-0.08, 1.12); ax.legend(frameon=False, fontsize=17, loc='lower left', bbox_to_anchor=(0, 0.06)); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'strip.png')


def diagram():
    fig, ax = plt.subplots(figsize=(15.0, 7.2)); fig.subplots_adjust(0.09, 0.13, 0.99, 0.97)
    x = np.linspace(-0.32, 0.32, 600); P0 = 0.18; w = 0.16; Pb = -0.52
    dome = np.where(np.abs(x) < w, P0 * (1 - (x / w) ** 2), np.nan)
    ax.fill_between(x, Pb, np.where(np.isnan(dome), Pb, dome), color='#F6E3D3', lw=0)
    ax.fill_between(x, -0.75, Pb, color='#E7C9B6', lw=0)
    inner = np.abs(x) < 0.11; edge = (np.abs(x) >= 0.11) & (np.abs(x) < w)
    ax.plot(x[inner], dome[inner], color=RED, lw=4); ax.plot(np.where(edge, x, np.nan), np.where(edge, dome, np.nan), color=RED, lw=8, ls=(0, (2, 1.2)))
    ax.axhline(Pb, color=INK, lw=4)
    ax.axvline(0, color=MUTE, lw=1.5, ls=':')
    ax.text(0, 0.30, '공선 스커미온: 세 부격자 중심이 일치', ha='center', fontsize=21)
    ax.text(0, -0.22, '자발적 어긋남\n(세 부격자 스커미온)', ha='center', fontsize=21, color='#8A4A14', fontweight='bold')
    for s in (-1, 1): ax.text(s * 0.245, -0.18, '반지름 차이만\n(유도된 변형)', ha='center', fontsize=19, color=INK)
    ax.text(0, -0.66, '벌크 전이 너머: 벌어짐의 두 영점 = $\\mathbb{Z}_2$ 소용돌이 쌍', ha='center', fontsize=20, color=INK)
    ax.annotate('연속 (도약 < 0.01)', xy=(0.05, P0 * (1 - (0.05 / w) ** 2)), xytext=(0.12, 0.17), fontsize=18, color=RED, arrowprops=dict(arrowstyle='-', color=RED, lw=1.5))
    ax.annotate('불연속 (쌍안정)', xy=(0.135, P0 * (1 - (0.135 / w) ** 2)), xytext=(0.19, 0.04), fontsize=18, color=RED, arrowprops=dict(arrowstyle='-', color=RED, lw=1.5))
    ax.text(-0.31, 0.03, '띠의 반폭 ≈ 0.15–0.2 d', fontsize=18, color=MUTE)
    ax.annotate('', xy=(-w, 0.0), xytext=(0, 0.0), arrowprops=dict(arrowstyle='<->', color=MUTE, lw=2))
    ax.set_xlim(-0.32, 0.32); ax.set_ylim(-0.75, 0.38)
    ax.set_xlabel('거울 대칭 깨짐  δ / d      (0 = dice 거울선)'); ax.set_ylabel('P / d²'); ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'diagram.png')


if __name__ == '__main__':
  for f in (sys.argv[1:] or ['cover', 'model', 'spins', 'topology', 'phaseline', 'split', 'mechanism', 'symmetry', 'levels', 'strip', 'diagram']): globals()[f]()
