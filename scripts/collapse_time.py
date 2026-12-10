"""How fast does the skyrmion shrink once the collinear axis is released?  (nearest-neighbour couplings only)
Start: A = -n (Belavin-Polyakov, Q=1, radius R), B,C relaxed with A held (zeros at their equilibrium radius).
Then every spin follows Landau-Lifshitz dynamics except an edge ring of width 2 (held, so Q cannot leave through the edge).
Recorded: Q of the A sublattice (solid angles), R_eff = sqrt(A_c sum_A ((1+S_A^z)/2)^2/pi)  (= R for the BP profile),
skyrmion centre, zero positions, energy.   usage: python3 collapse_time.py g R alpha T [Rd/R=5]"""
import numpy as np, sys
from defect_dyn_common import *
g,R,alpha,T=[float(v) for v in sys.argv[1:5]]; k=float(sys.argv[5]) if len(sys.argv)>5 else 5.
D=Disk(g,k*R); P=predict(g,R,k*R); n=bp(D.pos,R); rs=R/np.sqrt(3); A=D.sub==0; dt=0.04
S=D.ansatz(R,[rs+0j,-rs+0j]); S,res=D.relax(S,~A)
mov=np.hypot(*D.pos.T)<k*R-2; TA=D.triangles(0); E0=D.energy(S); prev=[np.array([rs,0.]),np.array([-rs,0.])]; rec=[]; ns=50
for q in range(int(T/(ns*dt))+1):
    wt=((1+S[A,2])/2)**2; Reff=np.sqrt(A_c*wt.sum()/np.pi); X=(wt[:,None]*D.pos[A]).sum(0)/wt.sum()
    Q=solid(S[TA[:,0]],S[TA[:,1]],S[TA[:,2]]).sum()/(4*np.pi); prev=D.track(D.amp(S,D.local_n(S)),prev)
    rec.append((q*ns*dt,Q,Reff,X[0],X[1],prev[0][0],prev[0][1],prev[1][0],prev[1][1],D.energy(S)-E0))
    if abs(Q)<0.5: break
    S=D.run(S,mov,dt,alpha,ns)
rec=np.array(rec); tag=f"g{g}_R{R:g}_a{alpha:g}_Rd{k:g}R"
np.savetxt(f"collapse_{tag}.csv",rec,delimiter=",",header="t,Q_A,R_eff,X,Y,x1,y1,x2,y2,E-E0",comments="",fmt="%.8g")
t=rec[:,0]; Rf=rec[:,2]; h=len(rec)//2; sl=np.polyfit(t[h:],Rf[h:],1)[0]
print(f"{tag}: N={D.N} Q: {rec[0,1]:+.3f} -> {rec[-1,1]:+.3f}  R_eff: {Rf[0]:.3f} -> {Rf[-1]:.3f} at t={t[-1]:.0f}"
      f"  dR/dt (second half)={sl:+.2e}  tau_c=R/|dR/dt|={Rf[0]/abs(sl):.3g}  |X| max={np.hypot(rec[:,3],rec[:,4]).max():.2f}  dE={rec[-1,-1]:+.3e}")
for f in (0.,.25,.5,.75,1.):
    r=rec[min(int(f*(len(rec)-1)),len(rec)-1)]
    print(f"   t={r[0]:6.0f} Q={r[1]:+.3f} R_eff={r[2]:.3f} X=({r[3]:+.2f},{r[4]:+.2f}) zeros r=({np.hypot(r[5]-r[3],r[6]-r[4]):.2f},{np.hypot(r[7]-r[3],r[8]-r[4]):.2f})")
