"""Is the rho oscillation of the zero pair a transient of the abrupt release?  (A pinned as BP, Q=1; B,C Landau-Lifshitz, alpha=0)
ramp  T_r : start as in drift_diagnostic.py (B and C sites nearest +-rho0 held along n, the rest relaxed).  The hard pins are
            replaced by a strong field along n on those two sites only (h_p = 10), relaxed briefly with alpha = 1 so nothing
            jumps, then h_p is lowered linearly to 0 over T_r with alpha = 0, and the pair runs free.  T_r = 0 is an abrupt release.
clean     : no pins at all.  B,C relaxed by L-BFGS from the London ansatz at +-rho0 (the zeros settle at their equilibrium radius),
            then run at alpha = 0 for T_quiet (is the equilibrium still?), then a weak field h_k along n on the two sites nearest
            the zeros for t_k (a small kick), then a free run.
usage: python3 slow_release.py g R rho0 ramp T_r T_free [Rd/R=5]
       python3 slow_release.py g R rho0 clean T_quiet T_free [Rd/R=5] [h_k=0.3] [t_k=20] [offx offy]
(offx, offy: position of the skyrmion centre relative to the lattice, default 0.31 0.17)"""
import numpy as np, sys
from defect_dyn_common import *
g,R,rho0=[float(v) for v in sys.argv[1:4]]; mode=sys.argv[4]; Ta=float(sys.argv[5]); Tf=float(sys.argv[6])
k=float(sys.argv[7]) if len(sys.argv)>7 else 5.
off=(float(sys.argv[10]),float(sys.argv[11])) if len(sys.argv)>11 else (0.31,0.17)
D=Disk(g,k*R,off=off); P=predict(g,R,k*R); n=bp(D.pos,R); mov=D.sub!=0; dt=0.04; ns=25
zs=[rho0+0j,-rho0+0j]; S=D.ansatz(R,zs); rec=[]; t=0.
def site_field(idx,h):
    he=np.zeros_like(n); he[idx]=-h*n[idx]; return he   # the core's field is dE/dS: -h n pulls S toward n
if mode=="ramp":
    pin=D.pins(zs); S[pin]=n[pin]; free=mov.copy(); free[pin]=False; S,res=D.relax(S,free)
    hp=10.; S=D.run(S,mov,dt,1.0,int(30/dt),site_field(pin,hp))
else:
    S,res=D.relax(S,mov,maxit=80000)
prev=None
def note(ph):
    global prev
    p=D.amp(S,n)
    if prev is None:   # first call: locate the two lowest-amplitude B,C sites on opposite sides
        prev=[]
        for z in zs:   # lowest-amplitude B,C site within 4 of each starting zero (the free edge also has low amplitude)
            q=np.where(mov&((D.pos[:,0]-z.real)**2+(D.pos[:,1]-z.imag)**2<16))[0]; prev.append(D.pos[q[np.argmin(p[q])]].copy())
    prev=D.track(p,prev,rad=3.0)
    rec.append((t,ph,prev[0][0],prev[0][1],prev[1][0],prev[1][1],D.energy(S),np.sum(S[mov]*n[mov])))
if mode=="ramp":
    while t<Ta:
        note(0); S=D.run(S,mov,dt,0.,ns,site_field(pin,hp*(1-t/Ta))); t+=ns*dt
else:
    while t<Ta:
        note(0); S=D.run(S,mov,dt,0.,ns); t+=ns*dt
    hk=float(sys.argv[8]) if len(sys.argv)>8 else 0.3; tk=float(sys.argv[9]) if len(sys.argv)>9 else 20.
    kick=D.pins([prev[0][0]+1j*prev[0][1],prev[1][0]+1j*prev[1][1]]); t1=t
    while t<t1+tk:
        note(1); S=D.run(S,mov,dt,0.,ns,site_field(kick,hk)); t+=ns*dt
t0=t
while t<t0+Tf:
    note(2); S=D.run(S,mov,dt,0.,ns); t+=ns*dt
rec=np.array(rec); tag=f"g{g}_R{R:g}_rho{rho0:g}_{mode}{Ta:g}_Rd{k:g}R"+("" if off==(0.31,0.17) else f"_off{off[0]:g}_{off[1]:g}")
np.savetxt(f"slow_{tag}.csv",rec,delimiter=",",header="t,phase,x1,y1,x2,y2,E,Sn_BC",comments="",fmt="%.8g")
def stats(sel,label):
    f=rec[sel]
    if len(f)<3: return
    tt=f[:,0]; d=f[:,2:4]-f[:,4:6]; rho=np.hypot(*d.T)/2; ph=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    det=rho-np.polyval(np.polyfit(tt,rho,1),tt)
    print(f"  {label:10s} t={tt[0]:6.0f}-{tt[-1]:6.0f}: rho start {rho[0]:5.2f} mean {rho.mean():5.2f} min {rho.min():5.2f} max {rho.max():5.2f}"
          f"  p2p(detrended) {det.max()-det.min():5.2f}  dphi/dt {np.polyfit(tt,ph,1)[0]:+.5f}  pred at mean {-P['phidot'](rho.mean()):+.5f}")
print(f"{tag}: N={D.N} rho*={R/np.sqrt(3):.2f} G_v={P['Gv']:.4f} start residual {res:.1e}  energy drift in free run {rec[rec[:,1]==2][-1,6]-rec[rec[:,1]==2][0,6]:+.1e}")
stats(rec[:,1]==0,"ramp" if mode=="ramp" else "quiet"); stats(rec[:,1]==1,"kick"); stats(rec[:,1]==2,"free")
