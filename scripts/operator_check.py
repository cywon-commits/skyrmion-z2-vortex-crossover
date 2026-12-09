"""Check of the third-order operator of the bond sum on an analytic Neel skyrmion:\n(1/2) sum_j [ M_j f(r + e_j) - M_j^T f(r - e_j) ] = sum_j [ (e_j.grad)^3 / 6 + (1/2) ((e_j.grad)^2 f) x (d z x e_j) ] + O(grad^5),   M_j v = v + v x (d z x e_j).\nThe exchange part is (1/8) Re (dx + i dy)^3; the DMI part is a second-derivative term with the same trigonal symmetry (no d^2, d^3 terms: the lattice DMI is linear in d)."""
import numpy as np
a1=np.array([1,0.]);a2=np.array([.5,np.sqrt(3)/2]); es=[a1,-a2,a2-a1]
def nf(p,R):
    x,y=p[...,0],p[...,1]; r=np.hypot(x,y)+1e-300; th=2*np.arctan2(R,r); return np.stack([-np.sin(th)*x/r,-np.sin(th)*y/r,np.cos(th)],-1)
def run(R,d,pts):
    f=lambda p: nf(p,R)
    def O(p):
        out=0
        for e in es:
            k=d*np.array([-e[1],e[0],0.]); fp=f(p+e); fm=f(p-e); out=out+0.5*(fp+np.cross(fp,k))-0.5*(fm-np.cross(fm,k))
        return out
    def dd(g,e,eps=0.02): return lambda p: (g(p+eps*e)-g(p-eps*e))/(2*eps)
    T=sum(dd(dd(dd(f,e),e),e)(pts)/6 + 0.5*np.cross(dd(dd(f,e),e)(pts), d*np.array([-e[1],e[0],0.])) for e in es)*8
    o=O(pts); return np.linalg.norm(o-T/8)/np.linalg.norm(o), np.linalg.norm(o)
rng=np.random.default_rng(1)
for R,d in ((5,0.4),(10,0.2),(20,0.1),(5,0.0),(10,0.0)):
    pts=rng.uniform(-1.5*R,1.5*R,(400,2)); err,nrm=run(R,d,pts); print(f'R={R} d={d}: |O n - T n/8|/|O n| = {err:.4f}   (|O n| = {nrm:.3e})')
