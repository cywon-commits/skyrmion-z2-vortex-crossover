import numpy as np
from scipy.optimize import minimize
rng=np.random.default_rng(0)
L=6
nb=[(1,0),(0,1),(1,-1)]
def sub(i,j): return (i-j)%3
def build(J):  # J = (J_AB,J_BC,J_CA); sublattices 0=A,1=B,2=C
    Jm=np.zeros((3,3)); Jm[0,1]=Jm[1,0]=J[0]; Jm[1,2]=Jm[2,1]=J[1]; Jm[0,2]=Jm[2,0]=J[2]
    I,Jn,W=[],[],[]
    for i in range(L):
        for j in range(L):
            for d in nb:
                i2,j2=(i+d[0])%L,(j+d[1])%L
                I.append(i*L+j); Jn.append(i2*L+j2); W.append(Jm[sub(i,j),sub(i2,j2)])
    return np.array(I),np.array(Jn),np.array(W)
def unit(x):
    S=x.reshape(-1,3); return S/np.linalg.norm(S,axis=1)[:,None]
def run(J,ntry=8):
    I,Jn,W=build(J); best=None
    def f(x):
        S=unit(x); return np.sum(W*np.sum(S[I]*S[Jn],axis=1))
    def g(x):
        X=x.reshape(-1,3); n=np.linalg.norm(X,axis=1)[:,None]; S=X/n
        G=np.zeros_like(S); np.add.at(G,I,W[:,None]*S[Jn]); np.add.at(G,Jn,W[:,None]*S[I])
        G=(G-np.sum(G*S,axis=1)[:,None]*S)/n; return G.ravel()
    for t in range(ntry):
        r=minimize(f,rng.normal(size=3*L*L),jac=g,method='L-BFGS-B',options=dict(maxiter=20000,gtol=1e-10,ftol=1e-15))
        if best is None or r.fun<best.fun: best=r
    S=unit(best.x); e=best.fun/(L*L)
    # analytic: per site energy. bonds per site =3; each sublattice pair gets 1 bond per site => e = (J_AB a.b+J_BC b.c+J_CA c.a)
    w=np.array([1/J[1],1/J[2],1/J[0]])  # weights for A,B,C
    if 2*w.max()<w.sum():
        al=np.sqrt(np.array([J[0]*J[2]/J[1],J[0]*J[1]/J[2],J[1]*J[2]/J[0]])); ea=-0.5*np.sum(al**2); ph='coplanar'
    else:
        k=np.argmax(w); s=np.ones(3); s[k]=-1
        ea=J[0]*s[0]*s[1]+J[1]*s[1]*s[2]+J[2]*s[0]*s[2]; ph='collinear'
    # coplanarity: smallest singular value of spin matrix; cell periodicity
    sv=np.linalg.svd(S,compute_uv=False)
    sl=np.array([sub(i,j) for i in range(L) for j in range(L)])
    spread=max(np.linalg.norm(S[sl==k]-S[sl==k].mean(0),axis=1).max() for k in range(3))
    M=np.linalg.norm(S.mean(0))
    print(f"J={J}: E/site num={e:.8f} analytic={ea:.8f} [{ph}]  sing.vals/sqrtN={np.round(sv/np.sqrt(L*L),4)}  sublattice spread={spread:.1e}  |M|={M:.4f}")
for J in [(1,1,1),(1,0.7,0.411),(1,0.7,0.7),(1,0.45,0.45),(1,1,0.6),(1,1,0.45),(1,2.5,2.5),(1,0.9,0.5),(0.6,1,0.35)]:
    run(J)
