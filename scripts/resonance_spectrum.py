"""Signed spectrum of the centre orbit Z(t) = X + iY from resonance_*.csv.  A peak at +omega is a counterclockwise (CCW)
component, at -omega a clockwise (CW) one, so two modes of opposite sense show up separately instead of being fitted as one.
Prints the two strongest peaks (Hann-windowed periodogram, |omega| < 0.03) and, if frequencies are given, the least-squares
amplitudes of Z = c0 + sum_k c_k exp(i w_k t) for those signed frequencies (e.g. the linear-mode values, CCW > 0, CW < 0).
usage: python3 resonance_spectrum.py file.csv [w1 w2 ...]"""
import numpy as np, sys
d=np.loadtxt(sys.argv[1],delimiter=",",skiprows=1); t=d[:,0]; Z=d[:,1]+1j*d[:,2]; Z=Z-Z.mean()
win=np.hanning(len(t)); om=np.linspace(-0.03,0.03,6001)
P=np.abs(np.exp(-1j*np.outer(om,t))@(win*Z))**2; P/=P.max()
pk=[i for i in range(1,len(om)-1) if P[i]>=P[i-1] and P[i]>=P[i+1] and abs(om[i])>2*np.pi/t[-1]]
pk=sorted(pk,key=lambda i:-P[i])[:3]
print(f"{sys.argv[1].split('/')[-1]}  T={t[-1]:.0f}  (resolution {2*np.pi/t[-1]:.5f})  peaks: "
      +"  ".join(f"{om[i]:+.5f} ({'CCW' if om[i]>0 else 'CW'}, {P[i]:.2f})" for i in pk))
if len(sys.argv)>2:
    ws=[float(x) for x in sys.argv[2:]]; Bm=np.column_stack([np.ones_like(t)]+[np.exp(1j*w*t) for w in ws])
    c=np.linalg.lstsq(Bm,Z,rcond=None)[0]; r=np.linalg.norm(Z-Bm@c)/np.linalg.norm(Z)
    print("   fixed-frequency amplitudes: "+"  ".join(f"{w:+.5f}: {abs(ck):.3f}" for w,ck in zip(ws,c[1:]))+f"   residual {r:.2f}")
