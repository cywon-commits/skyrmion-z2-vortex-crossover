import numpy as np
from canting_check import setup, energy, config, coeffs
Acell=3*np.sqrt(3)/2
def run(Pt,L,R,t,JAB=1.0,JBC=0.7):
    J=(JAB,JBC,(JAB*JBC-Pt)/(JAB+JBC)); P,T,Jh=coeffs(J)
    r=1.5*Jh*P; u=0.75*Jh**2*T; phi0=np.sqrt(-r/u) if P<0 else 1e-3
    I,Jx,pos,sub=setup(L); a=np.array([1.5,np.sqrt(3)/2]); c0=(L//2)*a+a/3
    x=pos[...,0]-c0[0]; y=pos[...,1]-c0[1]; r2=x*x+y*y; mask=(r2<(0.43*L*np.sqrt(3)/2)**2).astype(float)
    ex=np.zeros((L,L,3)); ex[...,0]=-1.; ez=np.zeros((L,L,3)); ez[...,2]=1.
    Eu=energy(config(ez,phi0*ex,sub,J,1.),sub,J,mask=mask)-energy(config(ez,0*ex,sub,J,1.),sub,J,mask=mask)
    den=r2+R*R; n=np.stack([2*R*x/den,2*R*y/den,(r2-R*R)/den],-1)
    dxn=np.stack([2*R*(R*R+y*y-x*x),-4*R*x*y,4*R*R*x],-1)/den[...,None]**2
    dyn=np.stack([-4*R*x*y,2*R*(R*R+x*x-y*y),4*R*R*y],-1)/den[...,None]**2
    v=phi0/(2*R)*((x+1j*y)**2-t*R*R); phi=v.real[...,None]*dxn+v.imag[...,None]*dyn
    Es=energy(config(n,phi,sub,J,1.),sub,J,mask=mask)-energy(config(n,0*phi,sub,J,1.),sub,J,mask=mask)
    return (Es-Eu), 1.5*P*P/T if P<0 else 1., phi0, T
print('P=0: pure quadratic energy of holomorphic field (should vanish), absolute / phi0^2')
for L in (600,900):
    for t in (0.,1.,2.):
        d,_,p0,T=run(0.,L,9.,t); print(f'  L={L} t={t}: dE/phi0^2 = {d/p0**2:+.5f}')
print('P<0: (lattice - analytic) in E_cond units')
for Pt in (-2e-4,-1e-4):
    for L in (600,900):
        for t in (0.,1.):
            d,unit,p0,T=run(Pt,L,9.,t); ana=np.pi/3*(t**4-2*t**2+7)*81/Acell
            print(f'  P={Pt} L={L} t={t}: lattice {d/unit:9.2f} analytic {ana:8.2f} diff {d/unit-ana:+8.2f}   diff*E_cond/phi0^2 = {(d/unit-ana)*unit/p0**2:+.5f}')
