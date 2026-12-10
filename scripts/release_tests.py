"""Is the rho oscillation of the zero pair the cyclotron motion of massive zeros?  (A pinned as BP, Q=1; B,C Landau-Lifshitz)
Inertial picture: M x'' + G_v z x x' = F.  Released from rest, a zero traces a cycloid: rho oscillates with omega_c = G_v/M and
radial amplitude ~ |F(rho0)| M / G_v^2, starting at the release radius and moving first along F.
modes
  rest  : the B and C sites nearest +-rho0 held along n, all other B,C fully relaxed (as drift_diagnostic.py), then released.
  drag  : same start; the hard pins are swapped for a soft field along n (h0 exp(-d^2/w^2) on B,C) that is carried round at the predicted guiding-centre rate (rate ramped up over t_ramp),
          for t_drag; then the pin field is ramped down over 50 and the pair runs free.  A massive zero released while
          already moving at the drift velocity should show little or no cycloid.
Recorded: positions of both zeros, E, sum_BC S_z (lab) and sum_BC S.n (local axis).
usage: python3 release_tests.py g R rho0 mode T_free [Rd/R=5] [t_drag=400] [h0=1.5] [w=1.5]"""
import numpy as np, sys
from defect_dyn_common import *
g,R,rho0=[float(v) for v in sys.argv[1:4]]; mode=sys.argv[4]; Tf=float(sys.argv[5]); k=float(sys.argv[6]) if len(sys.argv)>6 else 5.
tdrag=float(sys.argv[7]) if len(sys.argv)>7 else 400.; h0=float(sys.argv[8]) if len(sys.argv)>8 else 1.5; wid=float(sys.argv[9]) if len(sys.argv)>9 else 1.5
D=Disk(g,k*R); P=predict(g,R,k*R); n=bp(D.pos,R); mov=D.sub!=0; dt=0.04; ns=25
Om=-P['phidot'](rho0)       # sign: measured precession is opposite to the sign returned by predict()
def hfield(phi,amp):
    h=np.zeros_like(n)
    for sgn in (1,-1):
        zx,zy=sgn*rho0*np.cos(phi),sgn*rho0*np.sin(phi); d2=(D.pos[:,0]-zx)**2+(D.pos[:,1]-zy)**2
        h+=(amp*np.exp(-d2/wid**2)*mov)[:,None]*n
    return h
zs=[rho0+0j,-rho0+0j]; S=D.ansatz(R,zs); pin=D.pins(zs); S[pin]=n[pin]; free=mov.copy(); free[pin]=False; S,res=D.relax(S,free)
rec=[]; t=0.; phi=0.; prev=[np.array([rho0,0.]),np.array([-rho0,0.])]
def note(tag):
    global prev
    prev=D.track(D.amp(S,n),prev,rad=3.0)
    rec.append((t,tag,prev[0][0],prev[0][1],prev[1][0],prev[1][1],D.energy(S),S[mov,2].sum(),np.sum(S[mov]*n[mov])))
if mode=="drag":   # soft pins replace the hard ones under strong damping, then a slow, weakly damped drag, then a slow release
    movp=mov.copy(); movp[pin]=False
    S=D.run(S,movp,dt,1.0,int(60/dt),hfield(0.,h0))      # soft field added while the hard pins still hold
    S=D.run(S,mov,dt,1.0,int(100/dt),hfield(0.,h0))      # hard pins released, soft field holds
    tr=150.; ad=0.02
    while t<tdrag:
        note(0); rate=Om*min(t/tr,1.); phi+=rate*ns*dt; S=D.run(S,mov,dt,ad,ns,hfield(phi,h0)); t+=ns*dt
    t1=t
    while t<t1+100:
        note(1); phi+=Om*ns*dt; S=D.run(S,mov,dt,ad*(1-(t-t1)/100),ns,hfield(phi,h0*(1-(t-t1)/100))); t+=ns*dt
t0=t
while t<t0+Tf:
    note(2); S=D.run(S,mov,dt,0.,ns); t+=ns*dt
rec=np.array(rec); tag=f"g{g}_R{R:g}_rho{rho0:g}_{mode}_Rd{k:g}R"
np.savetxt(f"release_{tag}.csv",rec,delimiter=",",header="t,phase(0 drag 1 ramp 2 free),x1,y1,x2,y2,E,Sz_BC,Sn_BC",comments="",fmt="%.8g")
f=rec[rec[:,1]==2]; tt=f[:,0]-f[0,0]; d=f[:,2:4]-f[:,4:6]; rho=np.hypot(*d.T)/2; ph=np.unwrap(np.arctan2(d[:,1],d[:,0]))
r1=np.hypot(f[:,2],f[:,3]); r2=np.hypot(f[:,4],f[:,5])
print(f"{tag}: N={D.N} rho*={R/np.sqrt(3):.2f} G_v={P['Gv']:.4f} predicted rate {Om:+.5f}  free-run energy drift {f[-1,6]-f[0,6]:+.1e}")
print(f"  free run: rho start {rho[0]:.2f}, min {rho.min():.2f}, max {rho.max():.2f}, std {rho.std():.3f}; mean dphi/dt {np.polyfit(tt,ph,1)[0]:+.5f}")
for q in range(0,len(f),len(f)//10):
    print(f"   t={tt[q]:6.0f} rho={rho[q]:6.2f} r1={r1[q]:6.2f} r2={r2[q]:6.2f} phi={np.degrees(ph[q]):7.1f}  Sz={f[q,7]-f[0,7]:+7.3f}  Sn={f[q,8]-f[0,8]:+7.3f}")
