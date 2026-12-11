"""Gyrotropic resonance of the skyrmion centre X with the canting zeros held fixed in the lab (test of omega_X = K/G_X, D4/D8).
Every spin moves (Landau-Lifshitz, alpha = 0) except: the B and C sites nearest the two zero positions (held along n of the
starting texture, so the zeros cannot follow) and an edge ring of width 2.  The skyrmion would shrink if left alone, so its size
is held by a feedback field on A that keeps Phi = sum_A ((1 + A_z)/2)^2 at its starting value:
    E_p = (kappa/2) (Phi - Phi0)^2,   dE_p/dS_i = kappa (Phi - Phi0) (1 + A_z,i)/2 z, added to the field the core uses
    (the core's field is dE/dS; recomputed every 4 steps).
It depends only on the size, so translations of X stay free.  Start: A = BP centred at (d, 0), zeros held at +-rho_p e^{i phi_p}
about the origin, B and C relaxed.  London prediction (each zero: V = 2 pi rho_e ln(r^2 + R^2) with r its distance from X):
    omega_X = sqrt(det Hess_X sum V) / G_X,  G_X = 4 pi S (2c - 1) Q / A_c  (times the fraction of the BP charge inside the disk).
Mode "clean" (argument d given as clean:eps): no released BP.  All spins are first relaxed together (L-BFGS, zeros held, size
penalty on), X sits at its minimum; then a weak gradient field (energy eps sum_A x A_z) acts for 50 and is removed.
Holding the zeros (last argument): "hard" freezes the B and C sites (this also freezes n there, adding a restoring force on X that
does not come from the canting); "bond:Delta" instead strengthens the AF bonds from those sites to their A neighbours by Delta,
which keeps B and C collinear with the local axis -S_A (a zero) while n stays free to follow the skyrmion.
usage: python3 skyrmion_resonance.py g R T [d=0.8 | clean:eps] [Rd/R=5] [kappa=0.005] [hard | bond:Delta]"""
import numpy as np, sys
from defect_dyn_common import *
g,R,T=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); arg4=sys.argv[4] if len(sys.argv)>4 else "0.8"
clean=arg4.startswith("clean"); eps=float(arg4.split(":")[1]) if clean else 0.; d0=0. if clean else float(arg4)
k=float(sys.argv[5]) if len(sys.argv)>5 else 5.; kap=float(sys.argv[6]) if len(sys.argv)>6 else 0.005
D=Disk(g,k*R); P=predict(g,R,k*R); A=D.sub==0; BC=~A; dt=0.04
rs=R/np.sqrt(3); zs=[rs+0j,-rs+0j]
n=bp(D.pos,R,(d0,0.)); S=D.ansatz(R,zs,(d0,0.)); S[A]=-n[A]; pin=D.pins(zs); n0=bp(D.pos,R); S[pin]=n[pin]
free=BC.copy(); free[pin]=False; S,res=D.relax(S,free)
zp=[D.pos[pin[0]]*0.5+D.pos[pin[1]]*0.5, D.pos[pin[2]]*0.5+D.pos[pin[3]]*0.5]   # held zero positions (mid of the B and C pins)
hold=sys.argv[7] if len(sys.argv)>7 else "hard"
mov=np.hypot(*D.pos.T)<k*R-2
if hold=="hard": mov[pin]=False
else:   # strengthen the bonds from the held B and C sites to their A neighbours (both directions), keep them free
    Dl=float(hold.split(":")[1])
    for i in pin:
        for d in range(6):
            j=D.nbr[i,d]
            if j>=0 and D.sub[j]==0:
                D.w[i,d]+=Dl; dj=np.where(D.nbr[j]==i)[0][0]; D.w[j,dj]+=Dl
    ok=D.nbr>=0; rows=np.repeat(np.arange(D.N),6).reshape(D.N,6)
    import scipy.sparse as sp; D.Jm=sp.csr_matrix((D.w[ok],(rows[ok],D.nbr[ok])),shape=(D.N,D.N))
w=lambda Az: ((1+Az)/2)**2; Phi0=w(S[A,2]).sum()
def centre(S):
    ww=w(S[A,2]); return (ww[:,None]*D.pos[A]).sum(0)/ww.sum(), np.sqrt(A_c*ww.sum()/np.pi)
def hpen(S):
    he=np.zeros_like(S); dP=w(S[A,2]).sum()-Phi0; he[A,2]=kap*dP*(1+S[A,2])/2; return he
if clean:   # relax everything together under the size penalty, zeros held
    from scipy.optimize import minimize
    idx=np.where(mov)[0]; St=S.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St; dP=w(St[A,2]).sum()-Phi0
        H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[idx]
        return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,S[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=80000,maxfun=160000,gtol=1e-10,ftol=1e-18,maxcor=40))
    St[idx]=unit(r.x.reshape(-1,3)); S=St
    # static stiffness: relax again with a weak gradient field (energy eps sum_A x A_z, or with y), force F = -eps sum_A (1 + A_z)
    def relax_with(Sstart,hk,Xt=None,lam=2.0):
        St=Sstart.copy(); rA=D.pos[A]
        def f(v):
            V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St+hk; dP=w(St[A,2]).sum()-Phi0
            H[A,2]+=kap*dP*(1+St[A,2])/2; Ep=0.
            if Xt is not None:   # (lam/2)|X_c - X_t|^2, X_c = sum w r / sum w over A
                ww=w(St[A,2]); W=ww.sum(); Xc=(ww[:,None]*rA).sum(0)/W; dX=Xc-Xt; Ep=0.5*lam*dX@dX
                H[A,2]+=lam*((rA-Xc)@dX)*(1+St[A,2])/2/W
            Hf=H[idx]
            return 0.5*np.sum(St*(D.Jm@St))+np.sum(hk*St)+0.5*kap*dP**2+Ep,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
        r=minimize(f,Sstart[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=80000,maxfun=160000,gtol=1e-10,ftol=1e-18,maxcor=40))
        St[idx]=unit(r.x.reshape(-1,3)); return St
    # adiabatic family: relax with gradient fields +-es along x and y; K from F/dX, Berry curvature G_XY = sum S.(d_X S x d_Y S)
    TA0=D.triangles(0); nb0=bp(D.pos,R); frac0=solid(-nb0[TA0[:,0]],-nb0[TA0[:,1]],-nb0[TA0[:,2]]).sum()/(4*np.pi)
    X0,_=centre(S); es=0.3; lam=2.0; st={}; Fs={}
    for ax in (0,1):
        for sg in (1,-1):
            Xt=X0.copy(); Xt[ax]+=sg*es; st[(ax,sg)]=relax_with(S,np.zeros_like(S),Xt,lam); Xc=centre(st[(ax,sg)])[0]
            Fs[(ax,sg)]=-lam*(Xc-Xt)          # force the penalty exerts on the centre
    Xs={kk:centre(v)[0] for kk,v in st.items()}
    J=np.array([[(Xs[(ax,1)]-Xs[(ax,-1)])[i]/(2*es) for ax in (0,1)] for i in (0,1)])     # d(X,Y)/d(target)
    dS=[(st[(ax,1)]-st[(ax,-1)])/(2*es) for ax in (0,1)]
    Ge=np.sum(S*np.cross(dS[0],dS[1]),1); Gad=Ge.sum()/np.linalg.det(J); Gsub=[Ge[D.sub==q].sum()/np.linalg.det(J) for q in range(3)]
    F=np.array([[(Fs[(ax,1)]-Fs[(ax,-1)])[i]/(2*es) for ax in (0,1)] for i in (0,1)])     # dF/d(target)
    Kmat=F@np.linalg.inv(J)                                                                   # equilibrium: K dX = F
    Kdet=np.linalg.det(0.5*(Kmat+Kmat.T)); Kst=[Kmat[0,0],Kmat[1,1]]
    print(f"  adiabatic family: K = [[{Kmat[0,0]:+.5f},{Kmat[0,1]:+.5f}],[{Kmat[1,0]:+.5f},{Kmat[1,1]:+.5f}]]  sqrt(det) = {np.sqrt(abs(Kdet)):.5f}")
    print(f"  adiabatic G_XY = {Gad:+.4f}  (A {Gsub[0]:+.4f}, B {Gsub[1]:+.4f}, C {Gsub[2]:+.4f})   static rigid-A value G_X = {4*np.pi*(2*P['c']-1)/A_c:.4f} x disk fraction")
    print(f"  prediction from the adiabatic family: omega = sqrt(det K)/|G| = {np.sqrt(abs(Kdet))/abs(Gad):.5f}, sense {'CCW' if Gad*np.sign(Kmat[0,0])>0 else 'CW'} (G>0, K>0 -> CCW)   rigid-translation check: A part / (-4 pi/A_c x disk fraction) = {Gsub[0]/(-4*np.pi/A_c*abs(frac0)):.2f}")
    hk=np.zeros_like(S); hk[A,2]=eps*D.pos[A,0]; S=D.run_p(S,mov,dt,0.,int(50/dt),A,kap,Phi0,hk); tag_extra=f"_clean{eps:g}"
else: tag_extra=""
rec=[]; t=0.; nsub=4; every=25
while t<=T:
    X,Reff=centre(S); rec.append((t,X[0],X[1],Reff,D.energy(S)+0.5*kap*(w(S[A,2]).sum()-Phi0)**2))
    S=D.run_p(S,mov,dt,0.,every,A,kap,Phi0)
    t+=every*dt
rec=np.array(rec); tag=f"g{g}_R{R:g}_d{d0:g}_Rd{k:g}R_k{kap:g}"+tag_extra+("" if hold=="hard" else "_"+hold.replace(":",""))
np.savetxt(f"resonance_{tag}.csv",rec,delimiter=",",header="t,X,Y,R_eff,E",comments="",fmt="%.8g")
# London prediction at the actual held positions
rho_e=P['rho_e']; c=P['c']
TA=D.triangles(0); n00=bp(D.pos,R); frac=-solid(-n00[TA[:,0]],-n00[TA[:,1]],-n00[TA[:,2]]).sum()/(4*np.pi)
GX=4*np.pi*(2*c-1)/A_c*abs(frac)
H=np.zeros((2,2))
for z in zp:
    x,y=-z; r2=x*x+y*y; a=4*np.pi*rho_e/(r2+R*R); b=-8*np.pi*rho_e/(r2+R*R)**2
    H+=a*np.eye(2)+b*np.outer([x,y],[x,y])
om_pred=np.sqrt(np.linalg.det(H))/GX
t_=rec[:,0]; z=(rec[:,1]-rec[:,1].mean())+1j*(rec[:,2]-rec[:,2].mean())
sense=np.mean(np.imag(np.conj(z[:-1])*np.diff(z)))
ang=np.unwrap(np.angle(z)); om_meas=abs(np.polyfit(t_,ang,1)[0])
print(f"{tag}: N={D.N} held zeros at r={np.hypot(*zp[0]):.2f},{np.hypot(*zp[1]):.2f}  BP charge in disk {abs(frac):.3f}  G_X={GX:.3f}  start residual {res:.1e}")
print(f"  R_eff {rec[0,3]:.3f} -> range {rec[:,3].min():.3f}-{rec[:,3].max():.3f};  energy drift {rec[-1,4]-rec[0,4]:+.1e}")
print(f"  orbit: |X - mean| {np.abs(z).min():.2f}-{np.abs(z).max():.2f}, sense {'CCW' if sense>0 else 'CW'};  turns {(ang[-1]-ang[0])/(2*np.pi):+.2f}")
if clean: print(f"  London sqrt(det K) = {np.sqrt(np.linalg.det(H)):.5f}")
print(f"  omega measured {om_meas:.5f} (period {2*np.pi/om_meas:.0f})   London prediction {om_pred:.5f} (period {2*np.pi/om_pred:.0f})   ratio {om_meas/om_pred:.2f}")
