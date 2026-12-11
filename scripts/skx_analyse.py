"""Analysis of the skyrmion-lattice states written by skx_lattice.py.
Canting without the gradient artefact: on each A site, phi_A = n_A - <n_C over its three C neighbours> (the three sit at 120 degrees,
so the first-order gradient cancels), projected perpendicular to n_A.  Zeros = local minima of |phi| on the A sublattice (a triangular
lattice of spacing sqrt3) below 0.35 of the 90th percentile, counted only where the bulk is non-collinear.
Director of each skyrmion: shift s = c_A - c_C (weights 1 - n_z on each sublattice) and ellipse q from weights (1 - n_z) on all sites."""
import numpy as np, sys, csv
from skx_lattice import RectModel, K, D, a1, a2
from dmi_relax import NB


def canting(M, S):
    n = M.directors(S); A = M.sub == 0; avgC = np.zeros_like(n); cnt = np.zeros(n.shape[:2])
    for di, dj in NB:
        nb = np.roll(n, (-di, -dj), (0, 1)); isC = np.roll(M.sub, (-di, -dj), (0, 1)) == 2
        avgC += np.where(isC[..., None], nb, 0); cnt += isC
    avgC /= np.maximum(cnt, 1)[..., None]; phi = n - avgC; phi -= (phi * n).sum(-1, keepdims=True) * n
    return np.where(A, np.linalg.norm(phi, axis=-1), np.nan), n


def zeros(M, S):
    mag, n = canting(M, S); A = M.sub == 0; ref = np.nanpercentile(mag, 90)
    # neighbours on the A sublattice: offsets (i, j) with i - j = 0 mod 3 at distance sqrt3
    offs = [(1, 1), (-1, -1), (2, -1), (-2, 1), (1, -2), (-1, 2)]
    nbm = np.minimum.reduce([np.roll(np.nan_to_num(mag, nan=9), o, (0, 1)) for o in offs])
    m = A & (mag <= nbm) & (mag < 0.35 * ref)
    return M.pos[m], mag[m], ref


def directors(M, S):
    n = M.directors(S); out = []
    for cc in M.centres():
        dp = M.minimg(M.pos - cc); r = np.hypot(dp[..., 0], dp[..., 1]); w = (r < 0.5 * M.L1 / K) & (M.sub == 1)
        i = np.argmin(np.where(w, n[..., 2], 9)); c0 = M.pos.reshape(-1, 2)[i]
        dp = M.minimg(M.pos - c0); r = np.hypot(dp[..., 0], dp[..., 1]); cell = r < 0.45 * M.L1 / K; wt = np.clip(1 - n[..., 2], 0, None) * cell
        cs = [(wt[M.sub == s][:, None] * dp[M.sub == s]).sum(0) / wt[M.sub == s].sum() for s in range(3)]
        c = (wt[..., None] * dp).sum((0, 1)) / wt.sum(); x = dp - c
        I = [(wt * x[..., 0] ** 2).sum(), (wt * x[..., 1] ** 2).sum(), (wt * x[..., 0] * x[..., 1]).sum()]
        out.append(dict(centre=c0 + c, shift=cs[0] - cs[2], q=(I[0] - I[1] + 2j * I[2]) / (I[0] + I[1])))
    return out


def load(h, L2, P):
    M = RectModel(72, L2, (1., 1., (1 - P) / 2), D, h); S = np.load(f'data/skx_states_h{h}_L{L2}.npz')[f'P{P:+.3f}'].astype(float)
    return M, S / np.linalg.norm(S, axis=-1, keepdims=True)


if __name__ == '__main__':
    rows = []
    for h, L2 in ((0.25, 72), (0.25, 75), (0.25, 69), (0.35, 72), (0.35, 75), (0.35, 69)):
        z = np.load(f'data/skx_states_h{h}_L{L2}.npz')
        for key in z.files:
            P = float(key[1:]); M, S = load(h, L2, P); dr = directors(M, S); sh = np.array([x['shift'] for x in dr]); q = np.array([x['q'] for x in dr])
            ang = np.degrees(np.arctan2(sh[:, 1], sh[:, 0])); pts, mags, ref = zeros(M, S); cen = np.array([x['centre'] for x in dr])
            dist = np.array([np.min(np.linalg.norm(M.minimg(cen - p), axis=-1)) for p in pts]) if len(pts) else np.array([])
            a = 72 / K
            row = dict(h=h, L2=L2, P=P, shift_abs=np.linalg.norm(sh, axis=1).mean(), shift_ang_list=' '.join(f'{x:.0f}' for x in ang),
                       q_abs=np.abs(q).mean(), q_mean=abs(q.mean()), q_mean_arg_deg=np.degrees(np.angle(q.mean())) / 2,
                       phi_ref=ref, n_zeros=len(pts), zero_dist_mean=dist.mean() if len(dist) else np.nan, zeros_at_interstitial=int((np.abs(dist - a / np.sqrt(3)) < 2.0).sum()),
                       zeros_within_R6=int((dist < 6).sum()))
            rows.append(row)
    rows.sort(key=lambda r: (r['h'], r['L2'], -r['P']))
    for r in rows: print(f"h={r['h']} L2={r['L2']} P={r['P']:+.3f}: |s|={r['shift_abs']:.2f} |q|={r['q_abs']:.3f} |<q>|={r['q_mean']:.3f} at {r['q_mean_arg_deg']:+.0f}deg  phi_ref={r['phi_ref']:.3f} zeros={r['n_zeros']} (d_mean {r['zero_dist_mean']:.1f}; interstitial {r['zeros_at_interstitial']}, inside r<6 {r['zeros_within_R6']})")
    with open('data/skx_lattice_analysis.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(rows[0].keys()))
        for r in rows: wr.writerow(list(r.values()))


def phi_field(M, S):
    """canting vector on A sites (gradient-corrected), as in canting()"""
    n = M.directors(S); avgC = np.zeros_like(n); cnt = np.zeros(n.shape[:2])
    for di, dj in NB:
        nb = np.roll(n, (-di, -dj), (0, 1)); isC = np.roll(M.sub, (-di, -dj), (0, 1)) == 2
        avgC += np.where(isC[..., None], nb, 0); cnt += isC
    phi = n - avgC / np.maximum(cnt, 1)[..., None]; return phi - (phi * n).sum(-1, keepdims=True) * n, n


def winding(M, S, p, rad=3.0, npt=48):
    """winding of the in-plane angle of phi on a circle around p (valid where n is close to z, i.e. between skyrmions);
    phi is interpolated from the nearest A site"""
    phi, n = phi_field(M, S); A = M.sub == 0; P_ = M.pos[A]; F = phi[A]; nz = n[A][:, 2]; ang = []; nzs = []
    for t in np.linspace(0, 2 * np.pi, npt, endpoint=False):
        q = p + rad * np.array([np.cos(t), np.sin(t)]); d = np.linalg.norm(M.minimg(P_ - q), axis=-1); i = np.argmin(d)
        ang.append(np.arctan2(F[i, 1], F[i, 0])); nzs.append(nz[i])
    a = np.unwrap(np.array(ang + ang[:1])); return int(np.round((a[-1] - a[0]) / (2 * np.pi))), float(np.min(nzs))
