"""Lowest normal modes of the linearized Landau-Lifshitz dynamics (alpha = 0) about the clean equilibrium of skyrmion_resonance.py
(same disk, same holding of the zeros, same size penalty).  Instead of guessing the slow coordinates, solve the full problem:
    at each moving site, tangent frame (u, v) with u x v = S0, dS = a u + b v,
    E2 = (1/2) xi^T Hs xi,   Hs = P^T Hess(E) P - diag(S0 . H0),   H0 = dE/dS at S0,
    dS/dt = -S x H  ->  da/dt = (Hs xi)_b,  db/dt = -(Hs xi)_a,   i.e. d xi/dt = Omega Hs xi.
Eigenvalues come in pairs +-i omega; the ones closest to zero are the slow modes.  The size penalty
(kappa/2)(Phi - Phi0)^2 adds kappa p p^T (rank one) plus kappa (Phi - Phi0)/2 on the A z-z diagonal; the rank-one part is
handled by Sherman-Morrison inside the shift-invert solve.
For each slow mode it prints omega, the sense of the orbit of the centre X (CCW/CW), |dX| per unit mode norm, and where the
mode lives: A inside 1.5 R of the centre, A outside, B/C within 3 of a held zero, B/C elsewhere.
Optional last argument "anti": start from the mirror image S(x, -y) of the texture (an antiskyrmion of n, Q -> -Q; sites keep
their sublattice).  Isotropic exchange dynamics is invariant under a pure spatial mirror (spins untouched), so every
frequency is unchanged and every real-space orbit sense flips; the two lowest modes stay opposite in sense.
Optional "ritz": also project the dynamics on global in-plane rotations with envelope J0(j01 r/R_D) applied to all spins
(dS = psi a x S0), the lattice counterpart of the beta coordinate of two_coordinate_model.py: prints K_beta, G_beta, omega_beta.
usage: python3 linear_modes.py g R [Rd/R=5] [kappa=0.005] [hard | bond:Delta] [nmodes=8] [anti] [ritz]"""
import numpy as np, sys, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import minimize
from defect_dyn_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.
kap=float(sys.argv[4]) if len(sys.argv)>4 else 0.005; hold=sys.argv[5] if len(sys.argv)>5 else "hard"
nm=int(sys.argv[6]) if len(sys.argv)>6 else 8; anti="anti" in sys.argv[7:]; ritz="ritz" in sys.argv[7:]
D=Disk(g,k*R); P=predict(g,R,k*R); A=D.sub==0; BC=~A
rs=R/np.sqrt(3); zs=[rs+0j,-rs+0j]
if anti: pos0=D.pos.copy(); D.pos=pos0*np.array([1.,-1.])
n=bp(D.pos,R); S=D.ansatz(R,zs); S[A]=-n[A]
if anti: D.pos=pos0
pin=D.pins(zs); S[pin]=n[pin]
free=BC.copy(); free[pin]=False; S,res=D.relax(S,free)
zp=[D.pos[pin[0]]*0.5+D.pos[pin[1]]*0.5, D.pos[pin[2]]*0.5+D.pos[pin[3]]*0.5]
mov=np.hypot(*D.pos.T)<k*R-2
if hold=="hard": mov[pin]=False
else:
    Dl=float(hold.split(":")[1])
    for i in pin:
        for d in range(6):
            j=D.nbr[i,d]
            if j>=0 and D.sub[j]==0:
                D.w[i,d]+=Dl; dj=np.where(D.nbr[j]==i)[0][0]; D.w[j,dj]+=Dl
    ok=D.nbr>=0; rows=np.repeat(np.arange(D.N),6).reshape(D.N,6)
    D.Jm=sp.csr_matrix((D.w[ok],(rows[ok],D.nbr[ok])),shape=(D.N,D.N))
w=lambda Az: ((1+Az)/2)**2; Phi0=w(S[A,2]).sum()
idx=np.where(mov)[0]; St=S.copy()
def f(v):
    V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St; dP=w(St[A,2]).sum()-Phi0
    H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[idx]
    return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
r=minimize(f,S[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=80000,maxfun=160000,gtol=1e-10,ftol=1e-18,maxcor=40))
St[idx]=unit(r.x.reshape(-1,3)); S0=St
# fields at equilibrium
dP=w(S0[A,2]).sum()-Phi0; H0=D.Jm@S0; H0[A,2]+=kap*dP*(1+S0[A,2])/2
lam=np.sum(S0*H0,1); Ht=H0-lam[:,None]*S0
print(f"g={g} R={R} {hold}: N={D.N} moving={len(idx)}  max tangential residual {np.abs(Ht[idx]).max():.1e}  Phi-Phi0 {dP:.2e}")
# tangent frames
ref=np.where(np.abs(S0[:,2:3])<0.9,np.array([[0,0,1.]]),np.array([[1.,0,0]]))
U=unit(np.cross(ref,S0)); V=np.cross(S0,U)          # U x V = S0
m=len(idx); loc=-np.ones(D.N,int); loc[idx]=np.arange(m)
Jc=D.Jm.tocoo(); keep=(loc[Jc.row]>=0)&(loc[Jc.col]>=0); ii,jj,jv=Jc.row[keep],Jc.col[keep],Jc.data[keep]
li,lj=loc[ii],loc[jj]; Bs=[U,V]; R_,C_,X_=[],[],[]
for p in range(2):
    for q in range(2):
        R_.append(2*li+p); C_.append(2*lj+q); X_.append(jv*np.sum(Bs[p][ii]*Bs[q][jj],1))
# onsite: -lambda, plus the penalty curvature kappa (Phi-Phi0)/2 on A z-z
onz=np.zeros(D.N); onz[A]=kap*dP/2
for p in range(2):
    for q in range(2):
        R_.append(2*np.arange(m)+p); C_.append(2*np.arange(m)+q)
        X_.append(onz[idx]*Bs[p][idx,2]*Bs[q][idx,2]-(lam[idx] if p==q else 0.))
Hs=sp.csr_matrix((np.concatenate(X_),(np.concatenate(R_),np.concatenate(C_))),shape=(2*m,2*m))
Hs=0.5*(Hs+Hs.T)
pv=np.zeros(2*m); gz=np.zeros(D.N); gz[A]=(1+S0[A,2])/2      # dPhi/dS_z
pv[0::2]=gz[idx]*U[idx,2]; pv[1::2]=gz[idx]*V[idx,2]
Om=sp.lil_matrix((2*m,2*m)); Om=sp.csr_matrix((np.tile([1.,-1.],m),(np.arange(2*m),np.arange(2*m)^1)),shape=(2*m,2*m))
# Omega: (Omega x)_a = x_b, (Omega x)_b = -x_a
if ritz:
    from scipy.special import j0 as J0
    RDl=k*R-1.5; rr=np.hypot(*D.pos.T); ps=np.where(rr<RDl,J0(2.4048*rr/RDl),0.)
    Vr=[]
    for a in (np.array([1.,0,0]),np.array([0,1.,0])):
        dSr=ps[:,None]*np.cross(a,S0); x=np.zeros(2*m); x[0::2]=np.sum(dSr[idx]*U[idx],1); x[1::2]=np.sum(dSr[idx]*V[idx],1); Vr.append(x)
    Vr=np.array(Vr).T; Kr=Vr.T@(Hs@Vr)+kap*np.outer(Vr.T@pv,Vr.T@pv); Gr=-(Vr.T@(Om@Vr))
    print(f"  Ritz on beta: K_beta = {Kr[0,0]:.4f},{Kr[1,1]:.4f}  G_beta = {Gr[0,1]:+.3f}  omega_beta = {np.sqrt(np.linalg.det(0.5*(Kr+Kr.T)))/abs(Gr[0,1]):.5f}")
M0=(Om@Hs).tocsc(); lu=sla.splu(M0); op=Om@pv; y=lu.solve(op); den=1+kap*pv@y
def solve(b):    # (M0 + kap op pv^T)^-1 b
    x=lu.solve(b); return x-y*(kap*(pv@x)/den)
Mfull=sla.LinearOperator((2*m,2*m),matvec=lambda x: M0@x+op*(kap*(pv@x)))
OPinv=sla.LinearOperator((2*m,2*m),matvec=solve)
mu,vec=sla.eigs(Mfull,k=2*nm,sigma=0,OPinv=OPinv,which="LM",tol=1e-10)
o=np.argsort(np.abs(mu.imag)+1e-9*np.abs(mu.real)); mu,vec=mu[o],vec[:,o]
X0=(w(S0[A,2])[:,None]*D.pos[A]).sum(0)/w(S0[A,2]).sum(); Wt=w(S0[A,2]).sum()
rA=np.hypot(*(D.pos-X0).T); dz=np.min([np.hypot(*(D.pos-z).T) for z in zp],0)
regions={"A core(r<1.5R)":A&(rA<1.5*R),"A out":A&(rA>=1.5*R),"BC near zero(<3)":BC&(dz<3),"BC rest":BC&(dz>=3)}
print(f"London omega_X = {P['w_X']:.5f};  modes (omega>0 member of each pair):")
seen=[]
for kk in range(len(mu)):
    om=mu[kk].imag
    if om<=0 or abs(mu[kk].real)>1e-3*abs(om): continue
    if any(abs(om-s)<1e-9 for s in seen): continue
    seen.append(om); v=vec[:,kk]; v=v/np.linalg.norm(v)
    dS=np.zeros((D.N,3),complex); dS[idx]=v[0::2,None]*U[idx]+v[1::2,None]*V[idx]
    # centre displacement: dX = sum_A dw (r - X0) / W, dw = (1+A_z)/2 dA_z
    dw=gz[A]*dS[A,2]; cX=(dw[:,None]*(D.pos[A]-X0)).sum(0)/Wt
    ts=np.linspace(0,2*np.pi/om,64,endpoint=False); Xt=np.real(cX[None,:]*np.exp(1j*om*ts)[:,None])
    Lz=np.mean(Xt[:,0]*np.roll(Xt[:,1],-1)-Xt[:,1]*np.roll(Xt[:,0],-1))
    wts={kn:np.sum(np.abs(dS[msk])**2) for kn,msk in regions.items()}
    # far-field tilt of n = -A: fit dn_x, dn_y on A sites with 2.5R < r < 0.6 Rd to beta_c J0(j01 r/R_D) (complex amplitudes)
    from scipy.special import j0 as J0
    ring=A&(rA>2.5*R)&(rA<0.6*k*R); prof=J0(2.4048*rA[ring]/(k*R-1.5)); dn=-dS[ring,:2]
    bc=np.array([np.vdot(prof,dn[:,q])/np.vdot(prof,prof) for q in (0,1)])
    tilt=np.linalg.norm(bc); mob=np.linalg.norm(cX)/(R*tilt/2) if tilt>0 else np.nan
    print(f"  omega {om:.5f}  period {2*np.pi/om:8.1f}  |dX| {np.linalg.norm(cX):.3f}  sense {'CCW' if Lz>0 else 'CW'}  tilt {tilt:.4f}  |dX|/(R tilt/2) {mob:.2f}  "
          +"  ".join(f"{kn} {wv:.2f}" for kn,wv in wts.items()))
