"""Precession of the two canting zeros on a pinned skyrmion (mirror line J_AB=J_AC=J, J_BC=J').
A sublattice is held at S_A = -n(r) (Belavin-Polyakov, Q=1); B and C follow Landau-Lifshitz dynamics
dS/dt = -S x H + alpha S x (S x H), H_i = sum_j J_ij S_j.  Prediction (London limit):
    G_v z x dx/dt = F,  G_v = 4 pi S (1-c)/A_c,  F_r = 2 pi rho_e [1/(2 rho) - (1+n_z(rho))/rho],
    => dphi/dt = F_r/(G_v rho)   (sign fixed by the spin-precession convention)."""
import numpy as np, sys
J=1.0; g=float(sys.argv[1]) if len(sys.argv)>1 else 0.56; Jp=g*J; c=1/(2*g); th=np.arccos(c)
R=float(sys.argv[2]) if len(sys.argv)>2 else 11.0; Rd=(float(sys.argv[6]) if len(sys.argv)>6 else 3.0)*R; rho0=float(sys.argv[3]) if len(sys.argv)>3 else 3.5
alpha=float(sys.argv[4]) if len(sys.argv)>4 else 0.01; T=float(sys.argv[5]) if len(sys.argv)>5 else 300.
a1=np.array([1,0.]); a2=np.array([.5,np.sqrt(3)/2]); n_=int(Rd*1.3)+2
idx={}; pos=[]; sub=[]
for i in range(-n_,n_+1):
    for j in range(-n_,n_+1):
        r=i*a1+j*a2+np.array([0.31,0.17])     # offset keeps sites off the skyrmion centre
        if r@r<Rd*Rd: idx[(i,j)]=len(pos); pos.append(r); sub.append((i-j)%3)
pos=np.array(pos); sub=np.array(sub); N=len(pos)
I=[];K=[];W=[]
for (i,j),k in idx.items():
    for d in [(1,0),(0,1),(1,-1),(-1,0),(0,-1),(-1,1)]:
        q=idx.get((i+d[0],j+d[1]))
        if q is not None:
            I.append(k);K.append(q);W.append(Jp if {sub[k],sub[q]}=={1,2} else J)
I=np.array(I);K=np.array(K);W=np.array(W)
x,y=pos.T; r2=x*x+y*y
n=np.stack([2*R*x,2*R*y,r2-R*R],1)/(r2+R*R)[:,None]
def unit(v): return v/np.linalg.norm(v,axis=1)[:,None]
e1=unit(np.stack([2*R*(R*R-x*x+y*y),-4*R*x*y,4*R*R*x],1)); e2=np.cross(n,e1)   # d n/dx direction
w=(x+1j*y)/R; w0=rho0/R
xh=np.array([1.,0,0]); eref=unit(xh-(n@xh)[:,None]*n)
def field(H_of):  # effective field
    pass
def Hf(S):
    H=np.zeros_like(S); np.add.at(H,I,W[:,None]*S[K]); return H
def energy(S): return 0.5*np.sum(S*Hf(S))
def init(s):
    chi=s*np.angle((w*w-w0*w0)/(w*w-1)); e=np.cos(chi)[:,None]*eref+np.sin(chi)[:,None]*np.cross(n,eref)
    S=-n.copy(); B=sub==1; C=sub==2
    S[B]=n[B]*c+e[B]*np.sin(th); S[C]=n[C]*c-e[C]*np.sin(th); return S
S=min((init(1),init(-1)),key=energy); mov=(sub!=0)[:,None]
def rhs(S,al):
    H=Hf(S); SxH=np.cross(S,H); return mov*(-SxH+al*np.cross(S,SxH))
def step(S,dt,al):
    k1=rhs(S,al);k2=rhs(S+.5*dt*k1,al);k3=rhs(S+.5*dt*k2,al);k4=rhs(S+dt*k3,al)
    return unit(S+dt/6*(k1+2*k2+2*k3+k4))
BC=sub!=0; sg=np.where(sub==1,1.,-1.)
def psi(S):
    t=S-np.sum(S*n,1)[:,None]*n; return sg*(np.sum(t*e1,1)+1j*np.sum(t*e2,1))
def zeros(S,prev):
    p=np.abs(psi(S)); m=BC&(r2<(2.2*R)**2); thr=0.55*np.sin(th)
    out=[]
    for z in prev:
        d2=np.sum((pos-z)**2,1); d2o=np.sum((pos+z)**2,1) if False else None
        other=[q for q in prev if q is not z][0]
        sel=m&(np.sum((pos-z)**2,1)<np.sum((pos-other)**2,1))&(np.sum((pos-z)**2,1)<16)
        wt=np.clip(thr-p[sel],0,None)**2
        out.append((wt[:,None]*pos[sel]).sum(0)/wt.sum() if wt.sum()>0 else z)
    return out
dt=0.04; prev=[np.array([rho0,0.]),np.array([-rho0,0.])]
for k in range(int(15/dt)): S=step(S,dt,1.0)
prev=zeros(S,prev); E0=energy(S)
A_c=3*np.sqrt(3)/2; rho_e=Jp*(1-c*c)/np.sqrt(3); Gv=4*np.pi*(1-c)/A_c
def pred(rho):
    nz=(rho*rho-R*R)/(rho*rho+R*R)
    img=rho/(Rd*Rd-rho*rho)+rho/(Rd*Rd+rho*rho)   # images of both zeros in the free edge of the disk
    return 2*np.pi*rho_e*((0.5-(1+nz))/rho+img)/rho/Gv
rec=[]; t=0.
for k in range(int(T/dt)+1):
    if k%50==0:
        prev=zeros(S,prev); d=prev[0]-prev[1]; cm=(prev[0]+prev[1])/2
        rec.append((t,np.hypot(*d)/2,np.arctan2(d[1],d[0]),cm[0],cm[1],energy(S)-E0))
    S=step(S,dt,alpha); t+=dt
rec=np.array(rec); rec[:,2]=np.unwrap(rec[:,2])
np.savetxt(f"zero_precession_g{g}_R{R:g}_rho{rho0:g}_Rd{Rd/R:g}R.csv",rec,delimiter=",",header="t,rho,phi,cm_x,cm_y,E-E0",comments="")
print(f"g={g} c={c:.4f} R={R} Rd={Rd:g} N={N} rho*={R/np.sqrt(3):.2f}  G_v={Gv:.4f} rho_e={rho_e:.4f} alpha={alpha}")
nw=4; L=len(rec)//nw
for q in range(nw):
    seg=rec[q*L:(q+1)*L]; sl=np.polyfit(seg[:,0],seg[:,2],1)[0]; rm=seg[:,1].mean()
    print(f"  t={seg[0,0]:6.1f}-{seg[-1,0]:6.1f}: rho={rm:6.3f}  dphi/dt measured={sl:+.5f}  |predicted|={abs(pred(rm)):.5f} (sign of F_r: {np.sign(pred(rm)):+.0f})  ratio={abs(sl)/abs(pred(rm)):.3f}  |cm|={np.hypot(seg[:,3].mean(),seg[:,4].mean()):.2f}")
