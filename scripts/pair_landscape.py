"""Energy landscape E(rho, phi) of the canting-zero pair on a held Belavin-Polyakov skyrmion (A = -n, Q = 1), and the small-oscillation
frequency it predicts.  The pair (zeros at z and -z about the skyrmion centre) is held by a weak, smooth field along n on B and C
sites, h_i = h0 exp(-|r_i - z|^2 / w^2) n_i, so the target moves continuously, not site by site.  Each point is a full L-BFGS
minimum of E_ex - sum h.S, warm-started from the previous point.  Reported: the zeros' measured positions (amplitude-weighted
centres), the exchange energy E_ex (field term removed) and the field energy.
Small oscillations of the free pair: p_phi = G_v rho^2 is conjugate to phi, so
    omega = sqrt(E_rhorho E_phiphi) / (2 G_v rho_eq),
with E_rhorho, E_phiphi the curvatures of E_ex along the measured rho and phi.
usage: python3 pair_landscape.py g R [Rd/R=5] [h0=0.3] [w=0.8] [offx offy] [phionly|full]"""
import numpy as np, sys
from scipy.optimize import minimize
from defect_dyn_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.
h0=float(sys.argv[4]) if len(sys.argv)>4 else 0.3; wid=float(sys.argv[5]) if len(sys.argv)>5 else 0.8
off=(float(sys.argv[6]),float(sys.argv[7])) if len(sys.argv)>7 else (0.31,0.17)
D=Disk(g,k*R,off=off); P=predict(g,R,k*R); n=bp(D.pos,R); mov=D.sub!=0; idx=np.where(mov)[0]
def relax(S,he,gtol=1e-10):
    St=S.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St-he
        Hf=H[idx]; return 0.5*np.sum(St*(D.Jm@St))-np.sum(he*St),((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,S[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=60000,maxfun=120000,gtol=gtol,ftol=1e-18,maxcor=40))
    St[idx]=unit(r.x.reshape(-1,3)); return St
def field(z):
    he=np.zeros_like(n)
    for s in (1,-1):
        d2=(D.pos[:,0]-s*z.real)**2+(D.pos[:,1]-s*z.imag)**2; he+=(h0*np.exp(-d2/wid**2)*mov)[:,None]*n
    return he
def locate(S,guess):
    p=D.amp(S,n); out=[]
    for z in guess:
        sel=mov&((D.pos[:,0]-z.real)**2+(D.pos[:,1]-z.imag)**2<9); wt=np.clip(0.55*D.sth-p[sel],0,None)**2
        q=(wt[:,None]*D.pos[sel]).sum(0)/wt.sum(); out.append(q[0]+1j*q[1])
    return out
# free equilibrium
rs=R/np.sqrt(3); S=D.ansatz(R,[rs+0j,-rs+0j]); S=relax(S,np.zeros_like(n)); E0=D.energy(S)
p=D.amp(S,n); inner=mov&(np.hypot(*D.pos.T)<2*R); q=np.where(inner)[0]; i=q[np.argmin(p[q])]
far=q[np.dot(D.pos[q],D.pos[i])<0]; j=far[np.argmin(p[far])]
z1,z2=locate(S,[D.pos[i,0]+1j*D.pos[i,1],D.pos[j,0]+1j*D.pos[j,1]]); zc=(z1-z2)/2; rho_eq=abs(zc); phi_eq=np.angle(zc)
print(f"g={g} R={R:g} off={off} N={D.N} G_v={P['Gv']:.4f} h0={h0} w={wid}: free pair at rho={rho_eq:.3f} phi={np.degrees(phi_eq):.2f} deg (z1={z1:.2f}, z2={z2:.2f})")
def scan(targets,label):
    global S
    rows=[]
    for zt in targets:
        he=field(zt); S=relax(S,he); Eex=D.energy(S); a,b=locate(S,[zt,-zt]); zm=(a-b)/2
        rows.append((abs(zt),np.angle(zt),abs(zm),np.angle(zm),abs(a),abs(b),Eex-E0,-np.sum(he*S)))
    rows=np.array(rows); np.savetxt(f"landscape_{label}_g{g}_R{R:g}_off{off[0]:g}_{off[1]:g}.csv",rows,delimiter=",",
        header="rho_target,phi_target,rho_meas,phi_meas,|z1|,|z2|,E_ex-E0,E_field",comments="",fmt="%.10g"); return rows
phionly=len(sys.argv)>8 and sys.argv[8]=="phionly"
if len(sys.argv)>8 and sys.argv[8]=="full":   # half turn, harmonic decomposition: the pair repeats after pi, so only cos/sin(2m phi)
    F=scan([rho_eq*np.exp(1j*(phi_eq+d)) for d in np.radians(np.arange(0,180.01,2.0))],"full"); ph=np.unwrap(F[:,3]*2)/2; E=F[:,6]
    cols=[np.ones_like(ph)]+[f(2*m*ph) for m in range(1,4) for f in (np.cos,np.sin)]; X=np.array(cols).T; c,*_=np.linalg.lstsq(X,E,rcond=None)
    amp=[np.hypot(c[2*m-1],c[2*m]) for m in range(1,4)]; res=E-X@c
    print(f"  SUMMARY off={off} |off|={np.hypot(*off):.3f} dir={np.degrees(np.arctan2(off[1],off[0])):.0f} g={g} xi_e={P['xi']:.2f}: U2={amp[0]:.2e} U4={amp[1]:.2e} U6={amp[2]:.2e}"
          f"  ripple (residual) range={res.max()-res.min():.2e} rms={res.std():.2e}  measured-phi span={np.degrees(ph[-1]-ph[0]):.0f} deg  rho_eq={rho_eq:.3f}")
    sys.exit()
dphi=np.radians(np.arange(-24,24.01,1.0 if not phionly else 2.0)); A=scan([rho_eq*np.exp(1j*(phi_eq+d)) for d in dphi],"phi")
if phionly:
    c2=np.polyfit(A[:,3]-phi_eq,A[:,6],2); res=A[:,6]-np.polyval(c2,A[:,3]-phi_eq)
    print(f"  SUMMARY off={off} |off|={np.hypot(*off):.3f} dir={np.degrees(np.arctan2(off[1],off[0])):.0f} g={g}: broad E_phiphi={2*c2[0]:.5f}  ripple range={res.max()-res.min():.2e} rms={res.std():.2e}  rho_eq={rho_eq:.3f}")
    sys.exit()
drho=np.arange(-1.2,1.21,0.05); B=scan([(rho_eq+d)*np.exp(1j*phi_eq) for d in drho],"rho")
print("  phi scan: target dphi(deg), measured dphi(deg), measured rho, E_ex-E0")
for r in A[::4]: print(f"   {np.degrees(r[1]-phi_eq):+6.1f} {np.degrees(r[3]-phi_eq):+7.2f} {r[2]:7.3f} {r[6]:+.6f}")
print("  rho scan: target rho, measured rho, E_ex-E0")
for r in B[::6]: print(f"   {r[0]:6.3f} {r[2]:7.3f} {r[6]:+.6f}")
# curvatures from quadratic fits over the inner part, against measured coordinates
for lab,wphi,wrho in (("local (|dphi|<4 deg, |drho|<0.35)",np.radians(4),0.35),("broad (whole scan)",9.,9.)):
    ia=np.abs(A[:,3]-phi_eq)<wphi; cphi=np.polyfit(A[ia,3]-phi_eq,A[ia,6],2)[0]*2
    ib=np.abs(B[:,2]-rho_eq)<wrho; crho=np.polyfit(B[ib,2]-rho_eq,B[ib,6],2)[0]*2
    om=np.sqrt(max(crho,0)*max(cphi,0))/(2*P['Gv']*rho_eq)
    print(f"  {lab}: E_phiphi={cphi:.5f} E_rhorho={crho:.5f} -> period 2pi/omega = {2*np.pi/om if om>0 else np.inf:.0f},"
          f" tangential/radial amplitude rho*sqrt(E_rhorho/E_phiphi) = {rho_eq*np.sqrt(crho/cphi) if cphi>0 and crho>0 else np.nan:.2f}")
# ripple: residual of the phi scan after removing a quadratic
res=A[:,6]-np.polyval(np.polyfit(A[:,3]-phi_eq,A[:,6],2),A[:,3]-phi_eq)
print(f"  phi scan residual after a quadratic: rms {res.std():.2e}, range {res.max()-res.min():.2e}")
