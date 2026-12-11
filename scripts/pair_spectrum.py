"""Signed spectrum of each zero's local orbit z_k(t) - <z_k> in the free phase of slow_*.csv (+omega CCW, -omega CW),
and least-squares amplitudes at given signed frequencies.  usage: python3 pair_spectrum.py slow_file.csv [w1 w2 ...]"""
import numpy as np, sys
d=np.loadtxt(sys.argv[1],delimiter=",",skiprows=1); d=d[d[:,1]==2]; t=d[:,0]-d[0,0]
ws=[float(x) for x in sys.argv[2:]]; om=np.linspace(-0.03,0.03,6001); win=np.hanning(len(t)); line=[]
for k,(cx,cy) in enumerate(((2,3),(4,5))):
    Z=d[:,cx]+1j*d[:,cy]; Z=Z-Z.mean(); P=np.abs(np.exp(-1j*np.outer(om,t))@(win*Z))**2; P/=P.max()
    pk=[i for i in range(1,len(om)-1) if P[i]>=P[i-1] and P[i]>=P[i+1] and abs(om[i])>2*np.pi/t[-1]]
    pk=sorted(pk,key=lambda i:-P[i])[:3]
    s=f"zero{k+1} peaks "+" ".join(f"{om[i]:+.5f}({P[i]:.2f})" for i in pk)
    if ws:
        B=np.column_stack([np.ones_like(t)]+[np.exp(1j*w*t) for w in ws]); c=np.linalg.lstsq(B,Z,rcond=None)[0]
        s+="  amps "+" ".join(f"{w:+.5f}:{abs(x):.3f}" for w,x in zip(ws,c[1:]))+f" res {np.linalg.norm(Z-B@c)/np.linalg.norm(Z):.2f}"
    line.append(s)
print(f"{sys.argv[1].split('/')[-1]} T={t[-1]:.0f} (res {2*np.pi/t[-1]:.5f})\n   "+"\n   ".join(line))
