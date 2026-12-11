"""Shared linearized Landau-Lifshitz solver (alpha = 0) about an equilibrium S0 of E = (1/2) S.Jm S (+ optional terms).
Tangent frame (u, v), u x v = S0, dS = a u + b v;  Hs = P^T Hess(E) P - diag(S0 . H0);  d xi/dt = Omega Hs xi with
(Omega x)_a = x_b, (Omega x)_b = -x_a.  Returns the slowest pairs +-i omega (omega > 0 member) as dS fields on all sites,
so dS(t) = Re(dS exp(i omega t)).  Optional: onz (extra z-z on-site curvature), rank-one term kap p p^T in Cartesian z (pz)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
def unit(v): return v/np.linalg.norm(v,axis=-1)[...,None]
def slow_modes(Jm,S0,idx,nm=6,H0=None,onz=None,kap=0.,pz=None):
    N=len(S0); H0=Jm@S0 if H0 is None else H0; lam=np.sum(S0*H0,1)
    ref=np.where(np.abs(S0[:,2:3])<0.9,np.array([[0,0,1.]]),np.array([[1.,0,0]]))
    U=unit(np.cross(ref,S0)); V=np.cross(S0,U)
    m=len(idx); loc=-np.ones(N,int); loc[idx]=np.arange(m)
    Jc=Jm.tocoo(); keep=(loc[Jc.row]>=0)&(loc[Jc.col]>=0); ii,jj,jv=Jc.row[keep],Jc.col[keep],Jc.data[keep]
    li,lj=loc[ii],loc[jj]; Bs=[U,V]; R_,C_,X_=[],[],[]
    oz=np.zeros(N) if onz is None else onz
    for p in range(2):
        for q in range(2):
            R_+=[2*li+p,2*np.arange(m)+p]; C_+=[2*lj+q,2*np.arange(m)+q]
            X_+=[jv*np.sum(Bs[p][ii]*Bs[q][jj],1), oz[idx]*Bs[p][idx,2]*Bs[q][idx,2]-(lam[idx] if p==q else 0.)]
    Hs=sp.csr_matrix((np.concatenate(X_),(np.concatenate(R_),np.concatenate(C_))),shape=(2*m,2*m)); Hs=0.5*(Hs+Hs.T)
    Om=sp.csr_matrix((np.tile([1.,-1.],m),(np.arange(2*m),np.arange(2*m)^1)),shape=(2*m,2*m))
    M0=(Om@Hs).tocsc(); lu=sla.splu(M0)
    if kap and pz is not None:
        pv=np.zeros(2*m); pv[0::2]=pz[idx]*U[idx,2]; pv[1::2]=pz[idx]*V[idx,2]; op=Om@pv; y=lu.solve(op); den=1+kap*pv@y
        solve=lambda b: (lambda x: x-y*(kap*(pv@x)/den))(lu.solve(b)); mv=lambda x: M0@x+op*(kap*(pv@x))
    else:
        solve=lu.solve; mv=lambda x: M0@x
    mu,vec=sla.eigs(sla.LinearOperator((2*m,2*m),matvec=mv),k=2*nm,sigma=0,
                    OPinv=sla.LinearOperator((2*m,2*m),matvec=solve),which="LM",tol=1e-10)
    out=[]
    for kk in np.argsort(np.abs(mu.imag)):
        om=mu[kk].imag
        if om<=0 or abs(mu[kk].real)>1e-3*om or any(abs(om-o)<1e-9 for o,_ in out): continue
        v=vec[:,kk]/np.linalg.norm(vec[:,kk]); dS=np.zeros((N,3),complex); dS[idx]=v[0::2,None]*U[idx]+v[1::2,None]*V[idx]
        out.append((om,dS))
    return out
def sense(c2):
    """orbit sense of the real 2-vector Re(c2 exp(i w t)): +1 CCW, -1 CW"""
    return 1 if np.imag(np.conj(c2[0])*c2[1])<0 else -1
