"""Frequency and rotation sense of the zero-pair mode after a weak kick (reads slow_*.csv from slow_release.py clean runs).
Sense: each zero's displacement from its mean position, in the local (radial, tangential) frame of the pair, as a complex
number d = dr + i r dphi; the sign of mean Im(conj(d) d') says counterclockwise (+) or clockwise (-).  With G > 0 (outer pair drifts
counterclockwise under an inward force), a massless gyro particle in a well turns counterclockwise and a massive one's
cyclotron motion turns clockwise.   usage: python3 mode_sense.py file.csv [...]"""
import numpy as np, sys
from scipy.optimize import curve_fit
A_c=3*np.sqrt(3)/2
def f(t,a,b,A,w,p): return a+b*t+A*np.cos(w*t+p)
for fn in sys.argv[1:]:
    r=np.loadtxt(fn,delimiter=",",skiprows=1); r=r[r[:,1]==2]; t=r[:,0]-r[0,0]
    g=float(fn.split("_g")[1].split("_")[0]); R=float(fn.split("_R")[1].split("_")[0]); c=1/(2*g); Gv=4*np.pi*(1-c)/A_c
    d=r[:,2:4]-r[:,4:6]; rho=np.hypot(*d.T)/2; ph=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    best=None
    for w0 in np.linspace(0.002,0.05,80):
        try:
            p,_=curve_fit(f,t,rho,p0=[rho.mean(),0,0.2,w0,0],maxfev=20000); res=np.mean((f(t,*p)-rho)**2)
            if best is None or res<best[1]: best=(p,res)
        except Exception: pass
    w=abs(best[0][3])
    # pair relative mode in the (radial, tangential) frame
    dr=rho-np.polyval(np.polyfit(t,rho,1),t); dtg=(ph-np.polyval(np.polyfit(t,ph,1),t))*rho.mean(); z=dr+1j*dtg
    sense=np.mean(np.imag(np.conj(z[:-1])*np.diff(z)))
    # each zero separately, in lab coordinates
    s_each=[]
    for i in (2,4):
        x=r[:,i]-r[:,i].mean(); y=r[:,i+1]-r[:,i+1].mean(); zz=x+1j*y; s_each.append(np.mean(np.imag(np.conj(zz[:-1])*np.diff(zz))))
    # spectral check: dominant frequency of the radial and of the tangential signal
    fr=np.fft.rfftfreq(len(t),t[1]-t[0])*2*np.pi; pr=np.abs(np.fft.rfft(dr*np.hanning(len(t)))); pt=np.abs(np.fft.rfft(dtg*np.hanning(len(t))))
    print(f"{fn:44s} g={g} R={R:g} G_v={Gv:.3f}  period {2*np.pi/w:6.0f}  omega/G_v={w/Gv:.4f}  M=G_v/omega={Gv/w:5.1f}"
          f"  radial/tangential amp {dr.std():.3f}/{dtg.std():.3f}  pair-mode sense {'CCW' if sense>0 else 'CW'} ({sense:+.1e})"
          f"  zeros {['CCW' if s>0 else 'CW' for s in s_each]}  FFT peak radial {2*np.pi/fr[1+np.argmax(pr[1:])]:.0f}, tangential {2*np.pi/fr[1+np.argmax(pt[1:])]:.0f}")
