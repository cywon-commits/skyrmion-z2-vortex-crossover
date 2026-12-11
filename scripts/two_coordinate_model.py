"""Two-coordinate gyro model of the skyrmion resonance in a disk with a fixed edge: relative translation X and global rotation beta.
Continuum n-field with net spin density s (ferrimagnet, s = (2c - 1)/A_c) and isotropic stiffness rho_B = sqrt(rho_e-axis rho_nu).
Trial manifold (4 parameters q = (X, Y, bx, by)):
    n(r; q) = Rot(psi(r) b) [ n_BP(r - X chi(r)) ],   psi = J0(j01 r/R_D) (lowest fixed-edge envelope),  chi = 1 inside 0.7 R_D,
    tapered to 0 at R_D;  outside R_D: n_BP(r) (the fixed ring).
A uniform global rotation of a BP texture is a Moebius map: it tilts the far field and moves the core by R beta/2, at no bulk cost.
Energy: E = E_ex[n] (rho_B/2 int |grad n|^2, finite differences) + (1/2)(Kxx X^2 + Kyy Y^2); the second term is the pull of the
canting zeros on the core, which is invariant under global spin rotations (so it depends on X only, not on beta).
London: Kxx = 3 pi rho_n/R^2, Kyy = 6 pi rho_n/R^2, rho_n = g s_c^2/sqrt3; multiplied by kfac (1 = London).
Equations of motion from s n_dot = -n x dE/dn projected on the manifold:  Gamma q_dot = grad_q E,
    Gamma_ab = s int n . (d_b n x d_a n).
Prints the two modes: omega, the sense of the observed centre (A_z-weighted centroid, as in the lattice runs), and the ratios to
the uniform-disk type-B frequency and to London omega_X = sqrt(Kxx Kyy)/G_X.
Optional nenv > 1: the rotation gets nenv envelopes J0(j0k r/R_D), k = 1..nenv (2 + 2 nenv coordinates), to test how much the
type-B envelope deforms around the skyrmion (the 2-coordinate model is nenv = 1).
Optional mu: the lattice runs hold the skyrmion size with (kappa/2)(Phi - Phi0)^2, Phi = sum_A ((1 + A_z)/2)^2, and sit at
Phi - Phi0 < 0, i.e. with a multiplier mu = kappa (Phi - Phi0) on Phi.  Phi is not invariant under spin rotations, so mu adds
mu (1/A_c) int ((1 - n_z)/2)^2 to the energy (it changes K_beta, not K_X).
usage: python3 two_coordinate_model.py g R RdR [kfac=1] [h=0.5] [nenv=1] [mu=0]"""
import numpy as np, sys
from scipy.special import j0
from scipy.linalg import eig
g,R,RdR=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); kfac=float(sys.argv[4]) if len(sys.argv)>4 else 1.
h=float(sys.argv[5]) if len(sys.argv)>5 else 0.5; ne=int(sys.argv[6]) if len(sys.argv)>6 else 1
mu=float(sys.argv[7]) if len(sys.argv)>7 else 0.
from scipy.special import jn_zeros
A_c=3*np.sqrt(3)/2; c=1/(2*g); sc2=1-c*c; s=(2*c-1)/A_c
rho_B=np.sqrt(np.sqrt(3)/2*c*(c+g)/np.sqrt(3)); rho_n=g*sc2/np.sqrt(3)
RD=RdR*R-1.5; j01=2.404825557695773
Kxx,Kyy=kfac*3*np.pi*rho_n/R**2,kfac*6*np.pi*rho_n/R**2
L=RD+2; xs=np.arange(-L,L+h/2,h); Xg,Yg=np.meshgrid(xs,xs,indexing="ij"); r=np.hypot(Xg,Yg)
inside=r<RD; psis=[np.where(inside,j0(z*r/RD),0.) for z in jn_zeros(0,ne)]; psi=psis[0]; chi=np.clip((RD-r)/(0.3*RD),0,1)
def bp(x,y):
    r2=x*x+y*y; return np.stack([2*R*x,2*R*y,r2-R*R],-1)/(r2+R*R)[...,None]
def field(q):
    X,Y=q[:2]; n=bp(Xg-X*chi,Yg-Y*chi)
    th=sum(ps[...,None]*np.array([q[2+2*k],q[3+2*k],0.]) for k,ps in enumerate(psis)); a=np.linalg.norm(th,axis=-1)[...,None]; k=th/np.where(a>0,a,1)
    ca,sa=np.cos(a),np.sin(a)          # Rodrigues rotation by angle |th| about th
    return n*ca+np.cross(k,n)*sa+k*np.sum(k*n,-1)[...,None]*(1-ca)
def E(q):
    n=field(q); dx=np.diff(n,axis=0); dy=np.diff(n,axis=1)
    return 0.5*rho_B*(np.sum(dx**2)+np.sum(dy**2))+0.5*(Kxx*q[0]**2+Kyy*q[1]**2)+mu/A_c*np.sum(((1-n[...,2])/2)**2*inside)*h*h
def centre(n):
    w=((1-n[...,2])/2)**2*inside; return np.array([np.sum(w*Xg),np.sum(w*Yg)])/np.sum(w)
nq=2+2*ne; d=np.array([0.2,0.2]+[0.004]*(2*ne)); q0=np.zeros(nq); E0=E(q0); K=np.zeros((nq,nq))
for a in range(nq):
    for b in range(a,nq):
        if a==b:
            ea=np.zeros(nq); ea[a]=d[a]; K[a,a]=(E(ea)-2*E0+E(-ea))/d[a]**2
        else:
            ea=np.zeros(nq); ea[a]=d[a]; eb=np.zeros(nq); eb[b]=d[b]
            K[a,b]=K[b,a]=(E(ea+eb)-E(ea-eb)-E(-ea+eb)+E(-ea-eb))/(4*d[a]*d[b])
I=np.eye(nq); dn=[(field(I[a]*d[a])-field(-I[a]*d[a]))/(2*d[a]) for a in range(nq)]
n0=field(q0); Gam=np.array([[s*np.sum(n0*np.cross(dn[b],dn[a]))*h*h for b in range(nq)] for a in range(nq)])
dC=np.array([(centre(field(I[a]*d[a]))-centre(field(-I[a]*d[a])))/(2*d[a]) for a in range(nq)]).T   # dX_obs/dq
GX=abs(Gam[0,1]); wX=np.sqrt(Kxx*Kyy)/GX; wB=np.sqrt(np.sqrt(3)/2*c*(c+g)/np.sqrt(3))/s*(j01/RD)**2
mu,V=eig(K,Gam)     # Gam qdot = K q -> q = v e^{mu t}, Gam mu v = K v
print(f"g={g} R={R} Rd/R={RdR} kfac={kfac} mu={mu}: G_X={GX:.4f} (4 pi s = {4*np.pi*s:.4f})  G_beta={abs(Gam[2,3]):.2f} "
      f"(s pi R_D^2 J1^2 = {s*np.pi*RD**2*0.2695:.2f})  G_Xbeta={Gam[0,2]:+.4f},{Gam[0,3]:+.4f} (2 pi s R = {2*np.pi*s*R:.4f})  "
      f"K_beta={K[2,2]:.4f} (rho_B pi j^2 J1^2 = {rho_B*np.pi*j01**2*0.2695:.4f})  dXobs/dbeta={np.linalg.norm(dC[:,2]):.2f} (R/2={R/2})")
for m,v in sorted([(m,V[:,i]) for i,m in enumerate(mu) if m.imag>0],key=lambda t:t[0].imag)[:2]:
    om=m.imag; cx=dC@v                      # observed centre Re(cx e^{i om t})
    sense="CCW" if np.imag(np.conj(cx[0])*cx[1])<0 else "CW"
    print(f"  omega {om:.5f} {sense}   /type-B(uniform) {om/wB:.2f}   /London {om/wX:.2f}   |beta|/|X| {np.linalg.norm(v[2:])/np.linalg.norm(v[:2]):.4f}")
