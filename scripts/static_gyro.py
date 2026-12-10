"""Static measurement of the gyrotropic partition (no dynamics).
(1) G_X with the zeros pinned: shift the skyrmion centre X by +-d in x and y, re-relax B,C with the two zeros
    pinned in the lab frame, and evaluate G_XY = sum_i S_i.(dS_i/dX x dS_i/dY) by sublattice.
    London prediction: (G^B+G^C)/(-G^A) = 2c  (zeros carried rigidly along would give 2).
(2) G_v from the sublattice solid angle around one zero: sum_tri [Omega_B+Omega_C-2c Omega_n] -> 4 pi (1-c).
(3) core size: |psi|(r)/sin(theta) around the zero against the Pade form of the Ginzburg-Landau vortex
    (f^2 = u^2(a1+a2 u^2)/(1+b1 u^2+a2 u^4), u=r/xi, a1=11/32, b1=1/3, a2=11/384), xi_e = (1/2) sqrt(g/(2g-1)).
usage: python3 static_gyro.py g R [Rd/R=5] [d=0.2]"""
import numpy as np, sys
from defect_dyn_common import *
g=float(sys.argv[1]); R=float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.; dl=float(sys.argv[4]) if len(sys.argv)>4 else 0.2
D=Disk(g,k*R); P=predict(g,R,k*R); rs=R/np.sqrt(3); zs=[rs+0j,-rs+0j]; pin=D.pins(zs); free=D.sub!=0; free[pin]=False
def state(X,S0=None):
    S=D.ansatz(R,zs,X) if S0 is None else S0.copy(); n=bp(D.pos,R,X); S[D.sub==0]=-n[D.sub==0]; S[pin]=n[pin]
    return D.relax(S,free)
S0,r0=state((0,0)); res=[r0]; sh={}
for key,X in dict(xp=(dl,0),xm=(-dl,0),yp=(0,dl),ym=(0,-dl)).items(): sh[key],r=state(X,S0); res.append(r)
dX=(sh["xp"]-sh["xm"])/(2*dl); dY=(sh["yp"]-sh["ym"])/(2*dl); dens=np.sum(S0*np.cross(dX,dY),1)
G=[dens[D.sub==s].sum() for s in range(3)]
print(f"g={g} c={P['c']:.4f} R={R} Rd={k*R:g} N={D.N} xi_e={P['xi']:.3f} rho*={rs:.2f} max residual torque={max(res):.1e}")
print(f"  G^A={G[0]:+.4f} G^B={G[1]:+.4f} G^C={G[2]:+.4f}  (4pi/A_c={4*np.pi/A_c:.4f}; disk holds {-G[0]*A_c/(4*np.pi):.3f} of it)")
ratio=(G[1]+G[2])/(-G[0]); print(f"  (G^B+G^C)/(-G^A) = {ratio:.4f}   London, zeros pinned: 2c = {2*P['c']:.4f}   zeros carried along: 2")
print(f"  G_X/(-G^A) = {ratio-1:.4f}   prediction 2c-1 = {2*P['c']-1:.4f}")
n0=bp(D.pos,R); z=np.array([rs,0.]); out=[]
for sb in (1,2):
    T=D.triangles(sb); cen=D.pos[T].mean(1); d=np.hypot(cen[:,0]-z[0],cen[:,1]-z[1])
    on=solid(n0[T[:,0]],n0[T[:,1]],n0[T[:,2]]); out.append((d,np.sign(on.sum())*(solid(S0[T[:,0]],S0[T[:,1]],S0[T[:,2]])-P['c']*on)))
print("  solid angle around one zero, sum_tri[Omega_B+Omega_C-2c Omega_n]/(4pi(1-c))  (-> 1):")
for rc in (1.5,2.5,3.5,4.5,5.5):
    print(f"    r_c={rc}: {sum(o[d<rc].sum() for d,o in out)/(4*np.pi*(1-P['c'])):+.4f}")
p=D.amp(S0,n0)/D.sth; BC=D.sub!=0; d=np.hypot(D.pos[:,0]-z[0],D.pos[:,1]-z[1]); sel=BC&(d<5)&(d>0.3)
def pade(u): return np.sqrt(u*u*(11/32+11/384*u*u)/(1+u*u/3+11/384*u**4))
xs=np.linspace(0.3,4,371); err=[np.mean((p[sel]-pade(d[sel]/x))**2) for x in xs]
print(f"  core fit to the GL vortex profile: xi={xs[int(np.argmin(err))]:.2f}  (formula {P['xi']:.2f})")
np.savez_compressed(f"static_gyro_g{g}_R{R:g}.npz",pos=D.pos,sub=D.sub,S0=S0,dens=dens)
