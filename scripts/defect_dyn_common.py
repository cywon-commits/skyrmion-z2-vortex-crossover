"""Shared tools for the defect-dynamics checks (mirror line J_AB=J_AC=J, J_BC=J', g=J'/J, S=1).
Disk of the triangular lattice with free edge; sublattice A carries -n(r-X) (Belavin-Polyakov, Q=1).
Energy E = (1/2) sum_ij J_ij S_i.S_j ; dynamics dS/dt = -S x H + alpha S x (S x H) (C core, llcore.c)."""
import numpy as np, ctypes, os, subprocess, scipy.sparse as sp
from scipy.optimize import minimize
A_c=3*np.sqrt(3)/2
HERE=os.path.dirname(os.path.abspath(__file__))
def _lib():
    so=os.path.join(HERE,"llcore.so"); src=os.path.join(HERE,"llcore.c")
    if not os.path.exists(so) or os.path.getmtime(so)<os.path.getmtime(src):
        subprocess.check_call(["gcc","-O3","-march=native","-fopenmp","-shared","-fPIC",src,"-o",so,"-lm"])
    L=ctypes.CDLL(so); P=np.ctypeslib.ndpointer
    L.run.argtypes=[ctypes.c_int,P(np.int32),P(np.float64),P(np.uint8),ctypes.c_void_p,P(np.float64),ctypes.c_double,ctypes.c_double,ctypes.c_int]
    L.run_p.argtypes=[ctypes.c_int,P(np.int32),P(np.float64),P(np.uint8),ctypes.c_void_p,P(np.uint8),ctypes.c_double,ctypes.c_double,P(np.float64),ctypes.c_double,ctypes.c_double,ctypes.c_int]
    return L
def unit(v): return v/np.linalg.norm(v,axis=-1)[...,None]
def bp(pos,R,X=(0.,0.)):
    x=pos[:,0]-X[0]; y=pos[:,1]-X[1]; r2=x*x+y*y
    return np.stack([2*R*x,2*R*y,r2-R*R],1)/(r2+R*R)[:,None]
def solid(a,b,c):
    return 2*np.arctan2(np.sum(a*np.cross(b,c),1),1+np.sum(a*b,1)+np.sum(b*c,1)+np.sum(c*a,1))
class Disk:
    def __init__(s,g,Rd,J=1.0,off=(0.31,0.17)):
        s.g=g; s.J=J; s.Jp=g*J; s.c=1/(2*g); s.sth=np.sqrt(1-s.c**2); s.Rd=Rd
        m=int(Rd*1.3)+2; a=np.arange(-m,m+1); ii,jj=np.meshgrid(a,a,indexing="ij")
        x=ii+0.5*jj+off[0]; y=np.sqrt(3)/2*jj+off[1]; keep=x*x+y*y<Rd*Rd
        s.N=N=int(keep.sum()); s.imap=np.full(ii.shape,-1,np.int64); s.imap[keep]=np.arange(N)
        s.gi=np.argwhere(keep); s.pos=np.stack([x[keep],y[keep]],1); s.sub=((ii-jj)%3)[keep]
        s.nbr=np.full((N,6),-1,np.int32); s.w=np.zeros((N,6))
        for d,(di,dj) in enumerate([(1,0),(0,1),(1,-1),(-1,0),(0,-1),(-1,1)]):
            q=s.look(di,dj); s.nbr[:,d]=q
            s.w[:,d]=np.where(q>=0,np.where((s.sub!=0)&(s.sub[np.clip(q,0,None)]!=0),s.Jp,J),0.)
        ok=s.nbr>=0; rows=np.repeat(np.arange(N),6).reshape(N,6)
        s.Jm=sp.csr_matrix((s.w[ok],(rows[ok],s.nbr[ok])),shape=(N,N)); s.lib=_lib()
    def look(s,di,dj):
        i=s.gi[:,0]+di; j=s.gi[:,1]+dj; n=s.imap.shape[0]; ok=(i>=0)&(i<n)&(j>=0)&(j<n)
        q=np.full(s.N,-1,np.int64); q[ok]=s.imap[i[ok],j[ok]]; return q.astype(np.int32)
    def energy(s,S): return 0.5*np.sum(S*(s.Jm@S))
    def ansatz(s,R,zs,X=(0.,0.)):
        """London ansatz: A=-n, B,C = c n +- sin(theta) e, canting phase with zeros at the complex positions zs."""
        n=bp(s.pos,R,X); xh=np.array([1.,0,0]); er=unit(xh-(n@xh)[:,None]*n)
        w=((s.pos[:,0]-X[0])+1j*(s.pos[:,1]-X[1]))/R; num=np.ones_like(w)
        for z in zs: num=num*(w-(z-(X[0]+1j*X[1]))/R)
        best=None
        for sg in (1,-1):
            chi=sg*np.angle(num/(w*w-1)); e=np.cos(chi)[:,None]*er+np.sin(chi)[:,None]*np.cross(n,er)
            S=-n.copy(); B=s.sub==1; C=s.sub==2
            S[B]=n[B]*s.c+e[B]*s.sth; S[C]=n[C]*s.c-e[C]*s.sth
            if best is None or s.energy(S)<s.energy(best): best=S
        return best
    def pins(s,zs):
        """Indices of the B site and the C site nearest to each zero (held along n to pin the zero)."""
        out=[]
        for z in zs:
            d2=(s.pos[:,0]-z.real)**2+(s.pos[:,1]-z.imag)**2
            for sb in (1,2):
                k=np.where(s.sub==sb)[0]; out.append(k[np.argmin(d2[k])])
        return np.array(out)
    def relax(s,S,free,gtol=1e-9,maxit=40000):
        idx=np.where(free)[0]; St=S.copy()
        def f(v):
            V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=s.Jm@St
            Hf=H[idx]; return 0.5*np.sum(St*H),((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
        r=minimize(f,S[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=maxit,maxfun=2*maxit,gtol=gtol,ftol=1e-17,maxcor=40))
        St[idx]=unit(r.x.reshape(-1,3)); H=s.Jm@St; t=H-np.sum(H*St,1)[:,None]*St
        return St,float(np.abs(t[idx]).max())
    def run(s,S,mov,dt,alpha,nsteps,hext=None):
        S=np.ascontiguousarray(S); he=None if hext is None else np.ascontiguousarray(hext,dtype=np.float64)
        s.lib.run(s.N,np.ascontiguousarray(s.nbr.ravel()),np.ascontiguousarray(s.w.ravel()),np.ascontiguousarray(mov.astype(np.uint8)),
                  None if he is None else he.ctypes.data,S,dt,alpha,nsteps); return S
    def run_p(s,S,mov,dt,alpha,nsteps,isA,kap,Phi0,hext=None):
        """As run, plus the conservative size constraint on the sites flagged by isA (see llcore.c, run_p)."""
        S=np.ascontiguousarray(S)
        he=None if hext is None else np.ascontiguousarray(hext,dtype=np.float64)
        s.lib.run_p(s.N,np.ascontiguousarray(s.nbr.ravel()),np.ascontiguousarray(s.w.ravel()),np.ascontiguousarray(mov.astype(np.uint8)),None if he is None else he.ctypes.data,
                    np.ascontiguousarray(isA.astype(np.uint8)),kap,Phi0,S,dt,alpha,nsteps); return S
    def local_n(s,S):
        """Collinear axis seen by each site: minus the mean of the neighbouring A spins (A sites: -S itself)."""
        isA=(s.sub==0); acc=np.zeros_like(S)
        for d in range(6):
            q=s.nbr[:,d]; ok=(q>=0)&isA[np.clip(q,0,None)]; acc[ok]+=S[q[ok]]
        acc[isA]=S[isA]; return -unit(acc+1e-300)
    def amp(s,S,n):
        t=S-np.sum(S*n,1)[:,None]*n; return np.linalg.norm(t,axis=1)
    def track(s,p,prev,rad=3.0):
        BC=s.sub!=0; out=[]
        for z in prev:
            sel=BC&((s.pos[:,0]-z[0])**2+(s.pos[:,1]-z[1])**2<rad*rad); wt=np.clip(0.55*s.sth-p[sel],0,None)**2
            out.append((wt[:,None]*s.pos[sel]).sum(0)/wt.sum() if wt.sum()>0 else z)
        return out
    def triangles(s,sb):
        k=np.where(s.sub==sb)[0]; a=k; b=s.look(2,-1)[k]; c=s.look(1,1)[k]; d=s.look(3,0)[k]
        up=np.stack([a,b,c],1)[(b>=0)&(c>=0)]; dn=np.stack([b,d,c],1)[(b>=0)&(c>=0)&(d>=0)]
        return np.concatenate([up,dn])
def predict(g,R,Rd=None):
    """London-limit numbers used in the comparisons (S=1, J=1)."""
    c=1/(2*g); Jp=g; rho_e=Jp*(1-c*c)/np.sqrt(3); Gv=4*np.pi*(1-c)/A_c; GX=4*np.pi*(2*c-1)/A_c
    xi=0.5*np.sqrt(g/(2*g-1)); K=3*np.sqrt(2)*np.pi*rho_e/R**2     # sqrt(Kxx Kyy), zeros at rho*=R/sqrt3
    def phidot(rho):
        nz=(rho*rho-R*R)/(rho*rho+R*R); img=0. if Rd is None else rho/(Rd*Rd-rho*rho)+rho/(Rd*Rd+rho*rho)
        return 2*np.pi*rho_e*((0.5-(1+nz))/rho+img)/rho/Gv
    return dict(c=c,rho_e=rho_e,Gv=Gv,GX=GX,xi=xi,w_cm=K/(2*Gv),w_X=K/GX,w_int=K*(GX+2*Gv)/(GX*2*Gv),phidot=phidot)
