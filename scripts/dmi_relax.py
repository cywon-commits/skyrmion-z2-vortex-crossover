"""Classical relaxation of one skyrmion in the three-coupling triangular antiferromagnet with
interfacial DMI (D_ij = d * J_ij * z x delta_ij) and a field along z.  S = 1, nearest-neighbour distance 1.
E = sum_<ij> [ J_ij S_i.S_j + D_ij.(S_i x S_j) ] - h sum_i S_i^z .
Sublattices (i-j) mod 3 = A,B,C ; B is the down (hub) sublattice of the up-up-down background."""
import numpy as np
a1 = np.array([1, 0.]); a2 = np.array([.5, np.sqrt(3) / 2]); Acell = 3 * np.sqrt(3) / 2
NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (-1, 1), (1, -1)]


class Model:
    def __init__(self, L, J, d, h):
        self.L, self.J, self.d, self.h = L, J, d, h
        I, Jx = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
        self.sub = (I - Jx) % 3
        self.pos = I[..., None] * a1 + Jx[..., None] * a2
        Jm = np.zeros((3, 3)); Jm[0, 1] = Jm[1, 0] = J[0]; Jm[1, 2] = Jm[2, 1] = J[1]; Jm[2, 0] = Jm[0, 2] = J[2]
        self.Jn, self.Dn = [], []
        for (di, dj) in NB:
            dl = di * a1 + dj * a2; dl = dl / np.linalg.norm(dl)
            Jb = Jm[self.sub, (self.sub + di - dj) % 3]
            self.Jn.append(Jb[..., None]); self.Dn.append(d * Jb[..., None] * np.array([-dl[1], dl[0], 0.]))   # z x delta
        # periodic box vectors for minimum-image distances
        self.B = np.array([L * a1, L * a2])

    def grad(self, S):
        g = np.zeros_like(S)
        for (di, dj), Jb, Db in zip(NB, self.Jn, self.Dn):
            Sn = np.roll(S, (-di, -dj), axis=(0, 1))
            g += Jb * Sn + np.cross(Sn, Db)
        g[..., 2] -= self.h
        return g

    def energy(self, S):
        g = self.grad(S); g[..., 2] += self.h
        return 0.5 * np.einsum('ijk,ijk->', S, g) - self.h * S[..., 2].sum()

    def relax(self, S, sweeps=4000, tol=1e-9, over=0.0, verbose=False):
        last = self.energy(S)
        for it in range(sweeps):
            for s in range(3):
                g = self.grad(S); m = self.sub == s
                new = -g[m] / np.linalg.norm(g[m], axis=-1, keepdims=True)
                if over:      # mild over-relaxation: reflect partially about the local field
                    new = new + over * (new - S[m]); new /= np.linalg.norm(new, axis=-1, keepdims=True)
                S[m] = new
            if it % 200 == 199:
                e = self.energy(S)
                if verbose: print(it + 1, e)
                if abs(e - last) < tol * abs(e): break
                last = e
        return S

    def init(self, R=6., center=None, canted=None):
        L = self.L; c = (L // 2) * (a1 + a2) + (a1 + a2) / 3 if center is None else center
        x = self.pos[..., 0] - c[0]; y = self.pos[..., 1] - c[1]; r = np.hypot(x, y) + 1e-9
        th = 2 * np.arctan2(R, r) * np.exp(-(r / (3.5 * R)) ** 2 * 0 - 0) * (r < 0.45 * L * 0.866)   # Neel skyrmion, n = -z at centre
        ph = np.arctan2(y, x) + np.pi          # helicity pi (sign fixed by the DMI convention; relaxation corrects it)
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        sig = np.array([1., -1., 1.])[self.sub][..., None]
        S = sig * n + 1e-3 * np.random.default_rng(0).normal(size=n.shape)
        return S / np.linalg.norm(S, axis=-1, keepdims=True)

    # ---------- observables
    def directors(self, S):
        return np.array([1., -1., 1.])[self.sub][..., None] * S

    def analyse(self, S):
        L = self.L; d = self.directors(S); out = {}
        bg = {}
        for s, nm in enumerate('ABC'):
            m = self.sub == s
            far = np.median(d[m][:, 2]); bg[nm] = far
            wgt = np.clip(far - d[m][:, 2], 0, None)
            p = self.pos[m]; p0 = p[np.argmax(wgt)]
            dp = p - p0; fr = dp @ np.linalg.inv(self.B); fr -= np.round(fr); dp = fr @ self.B
            cen = p0 + (wgt[:, None] * dp).sum(0) / wgt.sum()
            out['R_' + nm] = np.sqrt((d[m][:, 2] < 0).sum() * Acell / np.pi); out['c_' + nm] = cen; out['dz_far_' + nm] = far
            out['dzmin_' + nm] = d[m][:, 2].min()
        # non-collinearity on up triangles (i,j),(i+1,j),(i,j+1)
        T = [d, np.roll(d, (-1, 0), (0, 1)), np.roll(d, (0, -1), (0, 1))]
        st = [self.sub, np.roll(self.sub, (-1, 0), (0, 1)), np.roll(self.sub, (0, -1), (0, 1))]
        dA = sum(np.where((s_ == 0)[..., None], t_, 0) for t_, s_ in zip(T, st)); dB = sum(np.where((s_ == 1)[..., None], t_, 0) for t_, s_ in zip(T, st))
        dC = sum(np.where((s_ == 2)[..., None], t_, 0) for t_, s_ in zip(T, st))
        kap = np.linalg.norm(np.cross(dA, dC), axis=-1)              # sin(angle between A and C moments)
        kab = np.linalg.norm(np.cross(dA, dB), axis=-1)
        out['kappa'] = kap; out['kappa_AB'] = kab; out['kappa_bg'] = np.median(kap); out['kappa_max'] = kap.max()
        out['tri_pos'] = self.pos + (a1 + a2) / 3
        return out


if __name__ == '__main__':
    import sys, time
    J = (1.0, 1.0, 0.45); d = 0.4
    for h in (0.15, 0.25, 0.35, 0.5):
        M = Model(72, J, d, h); t0 = time.time()
        S = M.relax(M.init(R=5.), sweeps=3000)
        o = M.analyse(S)
        print(f'h={h}: E={M.energy(S):.4f}  R_A={o["R_A"]:.2f} R_B={o["R_B"]:.2f} R_C={o["R_C"]:.2f}  dz_far={o["dz_far_B"]:.3f} dzmin_B={o["dzmin_B"]:.3f}  kappa_bg={o["kappa_bg"]:.4f} kappa_max={o["kappa_max"]:.4f}  ({time.time()-t0:.0f}s)')
