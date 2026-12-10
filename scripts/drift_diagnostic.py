"""Long-time dynamics of the two canting zeros on a pinned skyrmion, each zero tracked separately.
A is held at -n (Belavin-Polyakov, Q=1); B,C follow Landau-Lifshitz dynamics (llcore.c).
start = pin   : the zeros are held at +-rho0 (nearest B and C spin fixed along n), B,C are fully relaxed, then released.
start = legacy: London ansatz followed by 15 time units at alpha=1 (as in zero_precession.py).
Collective-coordinate expectations: p_phi = G_v rho^2 is conserved at alpha=0; with damping
d rho/dt = D_v F_r/(G_v^2+D_v^2) (towards rho*); the pair centre orbits at w_cm = sqrt(Kxx Kyy)/(2 G_v).
usage: python3 drift_diagnostic.py g R rho0 alpha T Rd/R start [phi0 in degrees]"""
import numpy as np, sys
from defect_dyn_common import *
g,R,rho0,alpha,T,k=[float(v) for v in sys.argv[1:7]]; start=sys.argv[7] if len(sys.argv)>7 else "pin"; ph0=np.radians(float(sys.argv[8])) if len(sys.argv)>8 else 0.
D=Disk(g,k*R); P=predict(g,R,k*R); n=bp(D.pos,R); zs=[rho0*np.exp(1j*ph0),-rho0*np.exp(1j*ph0)]; mov=D.sub!=0; dt=0.04
S=D.ansatz(R,zs)
if start=="pin":
    pin=D.pins(zs); S[pin]=n[pin]; free=mov.copy(); free[pin]=False; S,res=D.relax(S,free)
else:
    S=D.run(S,mov,dt,1.0,int(15/dt)); res=np.nan
prev=D.track(D.amp(S,n),[np.array([z.real,z.imag]) for z in zs]); E0=D.energy(S); rec=[]; ns=25
for q in range(int(T/(ns*dt))+1):
    prev=D.track(D.amp(S,n),prev)
    rec.append((q*ns*dt,prev[0][0],prev[0][1],prev[1][0],prev[1][1],D.energy(S)-E0,S[mov,2].sum()))
    S=D.run(S,mov,dt,alpha,ns)
rec=np.array(rec); tag=f"g{g}_R{R:g}_rho{rho0:g}_a{alpha:g}_Rd{k:g}R_{start}"+(f"_phi{np.degrees(ph0):g}" if ph0 else "")
np.savetxt(f"drift_{tag}.csv",rec,delimiter=",",header="t,x1,y1,x2,y2,E-E0,Sz_BC",comments="",fmt="%.8g")
t=rec[:,0]; d=rec[:,1:3]-rec[:,3:5]; cm=(rec[:,1:3]+rec[:,3:5])/2; rho=np.hypot(*d.T)/2; phi=np.unwrap(np.arctan2(d[:,1],d[:,0]))
r1=np.hypot(rec[:,1],rec[:,2]); r2=np.hypot(rec[:,3],rec[:,4])
print(f"{tag}: N={D.N} xi_e={P['xi']:.2f} rho*={R/np.sqrt(3):.2f} G_v={P['Gv']:.4f} start residual={res:.1e}  periods: cm {2*np.pi/P['w_cm']:.0f}")
nw=8; L=len(rec)//nw
for q in range(nw):
    s=slice(q*L,(q+1)*L); sl=np.polyfit(t[s],phi[s],1)[0]; rm=rho[s].mean(); pr=P['phidot'](rm)
    print(f"  t={t[s][0]:6.0f}-{t[s][-1]:6.0f}: rho={rm:6.3f} rho1={r1[s].mean():6.3f} rho2={r2[s].mean():6.3f} |cm|={np.hypot(*cm[s].mean(0)):.3f}"
          f"  dphi/dt={sl:+.5f} |pred|={abs(pr):.5f} ratio={abs(sl/pr):.3f}  dE={rec[s,5].mean():+.2e} dSz={rec[s,6].mean()-rec[0,6]:+.3f}")
