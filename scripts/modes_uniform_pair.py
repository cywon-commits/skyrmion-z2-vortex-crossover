"""Linear normal modes for two checks (uses lin_modes_core.slow_modes).
uniform g Rd [nm]: uniform canted state (n = z, A = -n, B,C = c n +- s x) in a disk with a fixed ring r >= Rd - 2.
    Continuum prediction for the type-B (ferrimagnetic) Goldstone mode with a fixed edge:
        s_net omega = sqrt(rho_e rho_nu) k^2,  k = j_{|m|,1}/R_D,  s_net = (2c - 1) S/A_c,
        rho_e = (sqrt3/2) c  (rotations about e),  rho_nu = (c + g)/sqrt3  (about the normal of the spin plane),
        rho_n = g s^2/sqrt3 (about n, the canting stiffness; type-A partner, linear in k).
    Type-A (canting phase, rotation about n): susceptibility to a field along n (= rotation rate in the rotating frame)
        chi_n = 1/(3 g A_c) (B, C fold toward n: c -> (1 + h/3)/(2g)),  c_A = sqrt(rho_n/chi_n) = (3/sqrt2) g s,
        omega_m = c_A j_{|m|,1}/R_D;  these modes leave A still (A weight 0).
    For each mode: omega, angular number m of the n-tilt (dominant circular component), sense of the tilt rotation, weight of
    the A tilt (type-B modes tilt n; the type-A mode rotates e about n and leaves A nearly still).
pair g R rho0 [Rd/R=5] [offx offy] [nm]: the free-pair equilibrium of slow_release.py clean (A pinned as BP, B and C free,
    free edge).  For each mode: omega, weight within 3 of the zeros, displacement dz of each zero (from the linear fit of the
    canting field e_perp around the zero: dz = -M^-1 d eta0), the sense of that local orbit, and its split into drho, rho dphi.
usage: python3 modes_uniform_pair.py uniform g Rd [nm]
       python3 modes_uniform_pair.py pair g R rho0 [Rd/R] [offx offy] [nm]"""
import numpy as np, sys
from scipy.special import jn_zeros
from defect_dyn_common import *
from lin_modes_core import slow_modes, sense
mode=sys.argv[1]; g=float(sys.argv[2]); c=1/(2*g); s=np.sqrt(1-c*c)
rho_e=np.sqrt(3)/2*c; rho_nu=(c+g)/np.sqrt(3); rho_n=g*s*s/np.sqrt(3); snet=(2*c-1)/A_c
if mode=="uniform":
    Rd=float(sys.argv[3]); nm=int(sys.argv[4]) if len(sys.argv)>4 else 8
    D=Disk(g,Rd); S=np.zeros((D.N,3)); S[D.sub==0]=[0,0,-1.]; S[D.sub==1]=[s,0,c]; S[D.sub==2]=[-s,0,c]
    r=np.hypot(*D.pos.T); idx=np.where(r<Rd-2)[0]
    H=D.Jm@S; t=H-np.sum(H*S,1)[:,None]*S
    print(f"uniform g={g} Rd={Rd}: N={D.N} moving={len(idx)} bulk residual {np.abs(t[idx][r[idx]<Rd-4]).max():.1e}  "
          f"rho_e={rho_e:.4f} rho_nu={rho_nu:.4f} rho_n={rho_n:.4f} s_net={snet:.4f}")
    chi=1/(3*g*A_c); cA=np.sqrt(rho_n/chi)    # A-type (canting phase): L = chi/2 phidot^2 - rho_n/2 (grad phi)^2
    print(f"  type-A: chi_n = 1/(3 g A_c) = {chi:.4f}, c_A = sqrt(rho_n/chi_n) = (3/sqrt2) g s = {cA:.4f};  R_D={Rd-1.5}: "
          +"  ".join(f"m={m}: {cA*jn_zeros(m,1)[0]/(Rd-1.5):.5f}" for m in (0,1,2)))
    for RD in (Rd-2,Rd-1.5):
        print(f"  type-B prediction, R_D={RD}: "+"  ".join(f"m={m}: {np.sqrt(rho_e*rho_nu)/snet*(jn_zeros(m,1)[0]/RD)**2:.5f}" for m in (0,1,2)))
    A=np.where(D.sub==0)[0]; th=np.arctan2(D.pos[A,1],D.pos[A,0])
    for om,dS in slow_modes(D.Jm,S,idx,nm):
        dn=-dS[A,:2]; ap=(dn[:,0]+1j*dn[:,1]); am=(dn[:,0]-1j*dn[:,1])      # CCW, CW circular parts
        wA=np.sum(np.abs(dS[A])**2)
        sg=1 if np.sum(np.abs(ap)**2)>np.sum(np.abs(am)**2) else -1; a=ap if sg>0 else am
        pw=[abs(np.sum(a*np.exp(-1j*m*th)))**2 for m in range(-3,4)]; mm=int(np.argmax(pw))-3
        print(f"  omega {om:.5f}  m {mm:+d}  tilt sense {'CCW' if sg>0 else 'CW'}  A weight {wA:.2f}")
else:
    R,rho0=float(sys.argv[3]),float(sys.argv[4]); k=float(sys.argv[5]) if len(sys.argv)>5 else 5.
    off=(float(sys.argv[6]),float(sys.argv[7])) if len(sys.argv)>7 else (0.31,0.17); nm=int(sys.argv[8]) if len(sys.argv)>8 else 6
    D=Disk(g,k*R,off=off); n=bp(D.pos,R); mov=D.sub!=0; S=D.ansatz(R,[rho0+0j,-rho0+0j]); S,res=D.relax(S,mov,maxit=80000)
    p=D.amp(S,n); BC=np.where(mov&(np.hypot(*D.pos.T)<2*R))[0]; i1=BC[np.argmin(p[BC])]
    far=BC[np.hypot(*(D.pos[BC]-D.pos[i1]).T)>4]; i2=far[np.argmin(p[far])]
    zs=[D.pos[i1],D.pos[i2]]; zs=D.track(p,zs,rad=3.0)
    print(f"pair g={g} R={R} Rd={k}R off={off}: residual {res:.1e}  zeros at rho {np.hypot(*zs[0]):.2f}, {np.hypot(*zs[1]):.2f}")
    sig=np.where(D.sub==1,1.,-1.); fits=[]
    for z in zs:
        nz=unit(n[np.argmin(np.hypot(*(D.pos-z).T))]); f1=unit(np.cross([0,0,1.],nz)+np.array([1e-9,0,0])); f2=np.cross(nz,f1)
        q=np.where(mov&(np.hypot(*(D.pos-z).T)<2.5))[0]; Xd=np.column_stack([np.ones(len(q)),D.pos[q]-z])
        fits.append((q,Xd,f1,f2))
    def eta(F,q,f1,f2): tt=F[q]-np.sum(F[q]*n[q],1)[:,None]*n[q]; return sig[q,None]*np.column_stack([tt@f1,tt@f2])
    Ms=[]
    for (q,Xd,f1,f2) in fits:
        co=np.linalg.lstsq(Xd,eta(S,q,f1,f2),rcond=None)[0]; Ms.append(co[1:].T)   # eta ~ eta0 + M (r - z)
    for om,dS in slow_modes(D.Jm,S,np.where(mov)[0],nm):
        near=sum(np.sum(np.abs(dS[q])**2) for q,_,_,_ in fits); out=[]
        for (q,Xd,f1,f2),M,z in zip(fits,Ms,zs):
            d0=np.linalg.lstsq(Xd,eta(dS,q,f1,f2),rcond=None)[0][0]; dz=-np.linalg.solve(M,d0)
            rh=z/np.hypot(*z); ph=np.array([-rh[1],rh[0]])
            out.append(f"|dz| {np.linalg.norm(dz):.3f} {'CCW' if sense(dz)>0 else 'CW'} (|drho| {abs(rh@dz):.3f}, |rho dphi| {abs(ph@dz):.3f})")
        print(f"  omega {om:.5f}  period {2*np.pi/om:7.1f}  near-zero weight {near:.2f}  zero1 {out[0]}  zero2 {out[1]}")
