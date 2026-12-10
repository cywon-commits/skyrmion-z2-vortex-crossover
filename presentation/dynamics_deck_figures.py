"""Figures for the Korean deck on gyro-coupling redistribution and zero-pair precession (2026-12-10).
Reads only data/defect_dynamics/. Writes PNGs to the folder given as argv[1] (default: current folder)."""
import numpy as np, sys, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Ellipse
from matplotlib.colors import hsv_to_rgb
OUT=sys.argv[1] if len(sys.argv)>1 else "."; DATA=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","defect_dynamics")
DARK="#16213A"; LIGHT="#F7F6F1"; BLUE="#2F7FA8"; ORANGE="#D9762B"; GREY="#8A93A3"; BODY="#4A5568"; PALE="#E9E6DC"
plt.rcParams.update({"font.family":"Noto Sans CJK KR","font.size":15,"axes.edgecolor":BODY,"axes.labelcolor":DARK,"xtick.color":BODY,"ytick.color":BODY,
    "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":LIGHT,"figure.facecolor":LIGHT,"axes.facecolor":LIGHT,"mathtext.fontset":"dejavusans","axes.unicode_minus":False})
A_c=3*np.sqrt(3)/2
def save(fig,name,**kw): fig.savefig(os.path.join(OUT,name),dpi=200,**kw); plt.close(fig)
def bp(x,y,R):
    r2=x*x+y*y; return np.stack([2*R*x,2*R*y,r2-R*R],-1)/(r2+R*R)[...,None]

# ---------- relaxed texture (g=0.56, R=11): n_z and canting phase ----------
z=np.load(os.path.join(DATA,"static_gyro_g0.56_R11.npz")); pos=z["pos"]; sub=z["sub"]; S=z["S0"]; R=11.; c=1/(2*0.56); sth=np.sqrt(1-c*c)
x,y=pos.T; n=bp(x,y,R)
e1=np.stack([2*R*(R*R-x*x+y*y),-4*R*x*y,4*R*R*x],1); e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(n,e1)
t=S-np.sum(S*n,1)[:,None]*n; sg=np.where(sub==1,1.,-1.); psi=sg*(np.sum(t*e1,1)+1j*np.sum(t*e2,1))
BC=sub!=0; L=16
from matplotlib.colors import LinearSegmentedColormap
def phase_panel(ax,dark=False):
    sel=BC&(np.abs(x)<L)&(np.abs(y)<L); amp=np.abs(psi[sel])/sth
    cm=LinearSegmentedColormap.from_list("a",[DARK,"#2F5F7A","#9CC3D5",LIGHT if not dark else "#CFE3EC"])
    ax.scatter(x[sel],y[sel],c=amp,cmap=cm,vmin=0,vmax=1,s=150,marker="h",linewidths=0)
    q=sel&(sub==1)&(np.abs(x)<L-0.8)&(np.abs(y)<L-0.8)
    ph=np.angle(psi[q]); ax.quiver(x[q],y[q],np.cos(ph),np.sin(ph),color=ORANGE,scale=24,width=0.006,headwidth=3.6,headlength=4,pivot="mid")
    ax.add_patch(Circle((0,0),R/np.sqrt(3),fill=False,ls=(0,(4,3)),lw=1.8,ec=DARK if not dark else LIGHT))
    for sgn in (1,-1): ax.add_patch(Circle((sgn*R/np.sqrt(3),0),1.6,fill=False,lw=3.5,ec=DARK if not dark else LIGHT))
    ax.set_xlim(-L,L); ax.set_ylim(-L,L); ax.set_aspect(1); ax.axis("off")
fig,ax=plt.subplots(figsize=(6,6)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK); phase_panel(ax,dark=True); save(fig,"cover_phase.png",facecolor=DARK,bbox_inches="tight",pad_inches=0.05)
fig,axs=plt.subplots(1,2,figsize=(14,6.8),gridspec_kw=dict(wspace=0.08))
selA=(sub==0)&(np.abs(x)<L)&(np.abs(y)<L); nz=n[selA,2]
axs[0].scatter(x[selA],y[selA],c=nz,cmap="RdBu_r",vmin=-1,vmax=1,s=330,marker="h",linewidths=0)
g=np.linspace(-L+1.5,L-1.5,9); X,Y=np.meshgrid(g,g); N=bp(X,Y,R); axs[0].quiver(X,Y,N[...,0],N[...,1],color=DARK,scale=13,width=0.006,headwidth=4)
axs[0].add_patch(Circle((0,0),R/np.sqrt(3),fill=False,ls=(0,(4,3)),lw=1.8,ec=DARK)); axs[0].set_xlim(-L,L); axs[0].set_ylim(-L,L); axs[0].set_aspect(1); axs[0].axis("off")
axs[0].set_title("공선 축 n의 무늬 (스커미온, Q = 1)",color=DARK,fontsize=19,pad=12)
phase_panel(axs[1]); axs[1].set_title("캔팅 e: 어두울수록 작다, 화살표는 방향",color=DARK,fontsize=19,pad=12)
save(fig,"texture_two_panels.png",bbox_inches="tight",pad_inches=0.1)

# ---------- model: lattice patch + spin states along g ----------
fig=plt.figure(figsize=(15,6.2)); a1=fig.add_axes([0.0,0.02,0.40,0.96]); a2=fig.add_axes([0.43,0.0,0.57,1.0])
col={0:DARK,1:BLUE,2:ORANGE}; sites=[]
for i in range(-4,5):
    for j in range(-4,5):
        p=np.array([i+0.5*j,np.sqrt(3)/2*j])
        if np.hypot(*p)<3.3: sites.append((p,(i-j)%3))
for p,s in sites:
    for d in [(1,0),(0.5,np.sqrt(3)/2),(-0.5,np.sqrt(3)/2)]:
        q=p+np.array(d)
        for p2,s2 in sites:
            if np.allclose(p2,q):
                bc={s,s2}=={1,2}; a1.plot([p[0],q[0]],[p[1],q[1]],color=DARK if bc else GREY,lw=4.5 if bc else 1.6,zorder=1,solid_capstyle="round")
for p,s in sites: a1.add_patch(Circle(p,0.2,fc=col[s],ec=LIGHT,lw=1.5,zorder=3))
a1.set_xlim(-3.6,3.6); a1.set_ylim(-3.3,3.3); a1.set_aspect(1); a1.axis("off")
a2.set_xlim(0.2,1.15); a2.set_ylim(-0.75,1.25); a2.axis("off")
a2.annotate("",xy=(1.12,-0.35),xytext=(0.25,-0.35),arrowprops=dict(arrowstyle="-|>",color=DARK,lw=2))
for gx,lab in [(0.5,"1/2"),(1.0,"1")]:
    a2.plot([gx,gx],[-0.39,-0.31],color=DARK,lw=2); a2.text(gx,-0.5,"$g$ = "+lab,ha="center",va="top",fontsize=17,color=DARK)
a2.text(1.13,-0.28,"$g = J'/J$",ha="right",va="bottom",fontsize=17,color=DARK)
def triad(cx,cy,angs,sc=0.17):
    for k,ang in enumerate(angs):
        dx=sc*np.sin(ang); dy=sc*np.cos(ang)
        a2.add_patch(FancyArrowPatch((cx-0.0*dx,cy),(cx+dx,cy+dy*2.9),arrowstyle="-|>,head_width=5,head_length=9",lw=4,color=col[k],mutation_scale=2.2,zorder=3))
for gx,gv,lab in [(0.33,0.3,"공선 페리자성"),(0.72,0.72,"캔팅 (공면)"),(1.0,1.0,"120° 상")]:
    if gv<0.5: angs=[np.pi,0.06,-0.06]
    else: th=np.arccos(1/(2*gv)); angs=[np.pi,th,-th]
    triad(gx,0.35,angs); a2.text(gx,1.12,lab,ha="center",fontsize=18,color=DARK,weight="bold")
save(fig,"model.png",bbox_inches="tight",pad_inches=0.1)

# ---------- Thiele / Hall-angle schematic ----------
fig,ax=plt.subplots(figsize=(7.2,6.2)); ax.set_xlim(-3.2,3.4); ax.set_ylim(-2.6,3.0); ax.set_aspect(1); ax.axis("off")
rr=np.linspace(0,1.6,60); th=np.linspace(0,2*np.pi,181); RR,TT=np.meshgrid(rr,th); nzz=(RR**2-1)/(RR**2+1)
ax.pcolormesh(RR*np.cos(TT),RR*np.sin(TT),nzz,cmap="RdBu_r",vmin=-1,vmax=1,shading="auto",alpha=0.9)
for r0 in (0.45,0.9,1.3):
    for a in np.linspace(0,2*np.pi,int(6+6*r0),endpoint=False):
        ax.add_patch(FancyArrowPatch((r0*np.cos(a),r0*np.sin(a)),((r0+0.25)*np.cos(a),(r0+0.25)*np.sin(a)),arrowstyle="-|>",mutation_scale=9,color=DARK,lw=1.4))
ax.add_patch(FancyArrowPatch((0,0),(3.0,0),arrowstyle="-|>",mutation_scale=28,lw=4,color=GREY))
ang=np.radians(38); ax.add_patch(FancyArrowPatch((0,0),(2.7*np.cos(ang),2.7*np.sin(ang)),arrowstyle="-|>",mutation_scale=28,lw=4.5,color=ORANGE))
from matplotlib.patches import Arc
ax.add_patch(Arc((0,0),3.6,3.6,theta1=0,theta2=38,color=DARK,lw=2)); ax.text(1.95,0.55,r"$\theta_H$",fontsize=24,color=DARK)
ax.text(3.05,-0.42,"힘 F",fontsize=20,color=BODY,ha="right"); ax.text(1.6,2.25,"속도 v",fontsize=20,color="#B85A12")
save(fig,"thiele.png",bbox_inches="tight",pad_inches=0.1)

# ---------- share chart ----------
gg=np.linspace(0.5,1.0,400); cc=1/(2*gg); fx=2*cc-1
fig,ax=plt.subplots(figsize=(9.4,6.4))
ax.fill_between(gg,0,fx,color=BLUE,alpha=0.85,lw=0); ax.fill_between(gg,fx,1,color=ORANGE,alpha=0.85,lw=0)
gm=np.array([0.52,0.53,0.56,0.60,0.65]); fm=np.array([0.9316,0.8962,0.7963,0.6780,0.5491])-0  # G_X/(-G^A), R=11
ax.plot(gm,fm,"o",ms=11,mfc=LIGHT,mec=DARK,mew=2.2,zorder=5)
ax.text(0.585,0.42,"n의 무늬 $G_X$\n몫 = 2c − 1",color=LIGHT,fontsize=19,weight="bold",ha="center",va="center")
ax.text(0.85,0.75,"캔팅 영점 2Q개\n몫 = 2(1 − c)",color=DARK,fontsize=19,weight="bold",ha="center",va="center")
ax.annotate("정적 측정\n(R = 11)",xy=(0.60,0.678),xytext=(0.66,0.93),fontsize=16,color=DARK,arrowprops=dict(arrowstyle="-",color=DARK,lw=1.3),ha="left",va="center",
            bbox=dict(boxstyle="round,pad=0.3",fc=LIGHT,ec="none"))
ax.set_xlim(0.5,1.0); ax.set_ylim(0,1); ax.set_xlabel("결합비  $g = J'/J$",fontsize=18); ax.set_ylabel("전체 자이로 결합 4πSQ/A_c 에 대한 몫",fontsize=17)
ax.set_xticks([0.5,0.6,0.7,0.8,0.9,1.0]); ax.set_xticklabels(["0.5\n공선 경계","0.6","0.7","0.8","0.9","1.0\n120° 상"]); ax.tick_params(labelsize=15)
save(fig,"share.png",bbox_inches="tight",pad_inches=0.15)

# ---------- precession: schematic + trajectory (g=0.52) ----------
fig,axs=plt.subplots(1,2,figsize=(15,6.8),gridspec_kw=dict(wspace=0.12))
ax=axs[0]; Rs=11; rs=Rs/np.sqrt(3); ax.add_patch(Circle((0,0),Rs,fc=PALE,ec="none")); ax.add_patch(Circle((0,0),rs,fill=False,ls=(0,(5,4)),lw=2,ec=DARK))
def arc_arrow(r,a0,a1,colr):
    a=np.linspace(a0,a1,40); ax.plot(r*np.cos(a),r*np.sin(a),color=colr,lw=3.2)
    ax.add_patch(FancyArrowPatch((r*np.cos(a[-2]),r*np.sin(a[-2])),(r*np.cos(a[-1]),r*np.sin(a[-1])),arrowstyle="-|>",mutation_scale=26,color=colr,lw=0))
for s in (0,np.pi):
    arc_arrow(3.6,s+0.15,s-0.85,BLUE); arc_arrow(9.6,s-0.15,s+0.85,ORANGE)
    for r0,cl in ((3.6,BLUE),(9.6,ORANGE)): ax.plot(r0*np.cos(s),r0*np.sin(s),"o",ms=13,mfc=cl,mec=DARK,mew=1.5)
ax.text(0,rs+0.6,r"$\rho^* = R/\sqrt{3}$",ha="center",fontsize=19,color=DARK)
ax.text(0,-12.6,"안쪽은 시계 방향, 바깥쪽은 반시계 방향",ha="center",fontsize=17,color=BODY)
ax.set_xlim(-12.5,12.5); ax.set_ylim(-13.6,12.5); ax.set_aspect(1); ax.axis("off"); ax.set_title("예측: ρ*에서 멈추고 방향이 바뀐다",fontsize=19,color=DARK,pad=10)
r=np.loadtxt(os.path.join(DATA,"drift_g0.52_R11_rho10_a0_Rd5R_pin.csv"),delimiter=",",skiprows=1); tt=r[:,0]
ax=axs[1]; ax.add_patch(Circle((0,0),rs,fill=False,ls=(0,(5,4)),lw=2,ec=DARK)); ax.add_patch(Circle((0,0),Rs,fill=False,lw=1,ec=GREY))
for k,(i,j) in enumerate(((1,2),(3,4))):
    sc=ax.scatter(r[:,i],r[:,j],c=tt,cmap="cividis",s=5,lw=0)
    ax.plot(r[0,i],r[0,j],"o",ms=10,mfc=LIGHT,mec=DARK,mew=2); ax.plot(r[-1,i],r[-1,j],"s",ms=10,mfc=ORANGE,mec=DARK,mew=1.5)
cb=fig.colorbar(sc,ax=ax,fraction=0.04,pad=0.02); cb.set_label("시간 t",fontsize=16); cb.ax.tick_params(labelsize=13)
ax.set_xlim(-13,13); ax.set_ylim(-13,13); ax.set_aspect(1); ax.set_xlabel("x (격자 간격)",fontsize=16); ax.set_ylabel("y",fontsize=16); ax.tick_params(labelsize=13)
ax.set_title("계산: g = 0.52, 감쇠 없음, 두 영점의 궤적",fontsize=19,color=DARK,pad=10)
save(fig,"precession.png",bbox_inches="tight",pad_inches=0.15)

# ---------- three observables: icons ----------
def icon(kind):
    fig,ax=plt.subplots(figsize=(4.2,3.4)); ax.set_xlim(-2.2,2.2); ax.set_ylim(-1.7,1.7); ax.set_aspect(1); ax.axis("off")
    if kind=="prec":
        ax.add_patch(Circle((0,0),1.5,fc=PALE,ec="none")); ax.add_patch(Circle((0,0),0.87,fill=False,ls=(0,(4,3)),lw=1.8,ec=DARK))
        for s in (0,np.pi):
            a=np.linspace(s+0.2,s+1.2,30); ax.plot(0.87*np.cos(a),0.87*np.sin(a),color=ORANGE,lw=3)
            ax.add_patch(FancyArrowPatch((0.87*np.cos(a[-2]),0.87*np.sin(a[-2])),(0.87*np.cos(a[-1]),0.87*np.sin(a[-1])),arrowstyle="-|>",mutation_scale=20,color=ORANGE,lw=0))
            ax.plot(0.87*np.cos(s+0.2),0.87*np.sin(s+0.2),"o",ms=12,mfc=ORANGE,mec=DARK)
    if kind=="hall":
        ax.add_patch(Circle((-1.2,-0.8),0.55,fc=BLUE,ec=DARK,lw=1.5,alpha=0.9))
        for q in (-1.2,): pass
        ax.add_patch(FancyArrowPatch((-1.2,-0.8),(1.9,-0.8),arrowstyle="-|>",mutation_scale=22,lw=3,color=GREY))
        ax.add_patch(FancyArrowPatch((-1.2,-0.8),(1.5,1.2),arrowstyle="-|>",mutation_scale=22,lw=3.5,color=ORANGE))
        for dx in (-0.25,0.25): ax.plot(-1.2+dx,-0.8,"o",ms=8,mfc=ORANGE,mec=DARK)
    if kind=="res":
        ax.add_patch(Ellipse((0,0),2.4,1.6,fill=False,lw=3,ec=BLUE)); ax.add_patch(FancyArrowPatch((1.2,0.05),(1.15,0.35),arrowstyle="-|>",mutation_scale=22,color=BLUE,lw=0))
        ax.add_patch(Circle((0.85,0.55),0.42,fc=BLUE,ec=DARK,lw=1.5,alpha=0.9))
        for sx in (-1.6,1.6): ax.plot(sx,0,"X",ms=15,mfc=ORANGE,mec=DARK,mew=1.2)
    save(fig,f"icon_{kind}.png",bbox_inches="tight",pad_inches=0.05)
for k in ("prec","hall","res"): icon(k)

# ---------- validity window ----------
gg=np.linspace(0.505,1.0,500); xi=0.5*np.sqrt(gg/(2*gg-1))
gm=[0.52,0.53,0.56,0.60,0.65]; xim=[1.66,1.42,1.10,0.92,0.82]
fig,ax=plt.subplots(figsize=(9.4,6.2))
ax.axhspan(0,1,color=PALE,lw=0); ax.text(0.99,0.18,"ξ_e < a = 1: 영점이 격자에 걸린다",ha="right",fontsize=16,color=BODY)
ax.plot(gg,xi,color=DARK,lw=3); ax.plot(gm,xim,"o",ms=11,mfc=ORANGE,mec=DARK,mew=1.8,label="격자 계산에서 맞춘 코어 크기")
ax.axvspan(0.5,4/7,color=BLUE,alpha=0.18,lw=0); ax.axvline(4/7,color=BLUE,lw=2,ls=(0,(5,4)))
ax.text(4/7+0.01,3.3,"← 유효 창 (a ≪ ξ_e)",fontsize=18,color="#1F5E80",weight="bold"); ax.text(4/7+0.01,2.95,"경계 g = 4/7",fontsize=16,color="#1F5E80")
ax.annotate("g = 0.65: 영점이 격자에 걸림",xy=(0.65,0.74),xytext=(0.71,1.75),fontsize=16,color=DARK,arrowprops=dict(arrowstyle="-",color=DARK,lw=1.3))
ax.text(0.8,1.25,r"$\xi_e = \frac{1}{2}\sqrt{g/(2g-1)}$",fontsize=21,color=DARK)
ax.set_xlim(0.5,1.0); ax.set_ylim(0,3.8); ax.set_xlabel("결합비  $g = J'/J$",fontsize=18); ax.set_ylabel("영점 코어 크기 ξ_e (격자 간격)",fontsize=17); ax.tick_params(labelsize=15)
ax.legend(frameon=False,fontsize=15,loc="center right",bbox_to_anchor=(1,0.62))
save(fig,"window.png",bbox_inches="tight",pad_inches=0.15)

# ---------- surprises: rho(t) at alpha=0, and R(t) with free axis ----------
fig,axs=plt.subplots(1,2,figsize=(15.5,5.6),gridspec_kw=dict(wspace=0.22))
ax=axs[0]; ax.axhline(11/np.sqrt(3),color=DARK,ls=(0,(5,4)),lw=1.6); ax.text(20,11/np.sqrt(3)-0.2,"ρ* = 6.35",ha="left",va="top",fontsize=15,color=DARK)
for f,cl,lab in [("drift_g0.56_R11_rho10_a0_Rd5R_pin.csv",GREY,"원판 반지름 5R"),("drift_g0.56_R11_rho10_a0_Rd8R_pin.csv",BLUE,"8R"),("drift_g0.56_R11_rho10_a0_Rd12R_pin.csv",ORANGE,"12R")]:
    r=np.loadtxt(os.path.join(DATA,f),delimiter=",",skiprows=1); d=r[:,1:3]-r[:,3:5]; ax.plot(r[:,0],np.hypot(*d.T)/2,color=cl,lw=2.4,label=lab)
ax.axhspan(9.5,10.5,xmin=0,xmax=300/2000,color=ORANGE,alpha=0.12,lw=0); ax.text(150,10.75,"예전 계산\n구간",ha="center",fontsize=14,color=BODY)
ax.set_xlim(0,2000); ax.set_ylim(5,12.6); ax.set_xlabel("시간 t",fontsize=17); ax.set_ylabel("쌍의 반지름 ρ",fontsize=17); ax.tick_params(labelsize=14)
ax.legend(frameon=False,fontsize=14,loc="upper right",ncol=3); ax.set_title("감쇠 0, 에너지 보존: ρ가 흔들린다",fontsize=19,color=DARK,pad=10)
ax=axs[1]
for a,cl,lab in [("0",DARK,"α = 0"),("0.01",BLUE,"α = 0.01"),("0.05",ORANGE,"α = 0.05")]:
    r=np.loadtxt(os.path.join(DATA,f"collapse_g0.56_R11_a{a}_Rd5R.csv"),delimiter=",",skiprows=1); ax.plot(r[:,0],r[:,2],color=cl,lw=2.6,label=lab)
ax.set_xlim(0,600); ax.set_ylim(8,11.2); ax.set_xlabel("시간 t",fontsize=17); ax.set_ylabel("스커미온 반지름 R",fontsize=17); ax.tick_params(labelsize=14)
ax.legend(frameon=False,fontsize=15,loc="lower left"); ax.set_title("축을 풀면 감쇠와 무관하게 줄어든다",fontsize=19,color=DARK,pad=10)
save(fig,"surprises.png",bbox_inches="tight",pad_inches=0.15)
print("ok")

# ---------- slide 4, with a key that says what the arrows are ----------
BBLUE="#1F6E96"; LBLUE="#7FB8D6"
cmg=LinearSegmentedColormap.from_list("amp",[DARK,"#8A93A3","#E4E1D8",LIGHT])
def b_tilt_panel(ax,arrow=BBLUE,cmap=cmg,ring=DARK):
    sel=BC&(np.abs(x)<L)&(np.abs(y)<L); amp=np.abs(psi[sel])/sth
    ax.scatter(x[sel],y[sel],c=amp,cmap=cmap,vmin=0,vmax=1,s=150,marker="h",linewidths=0)
    q=sel&(sub==1)&(np.abs(x)<L-0.8)&(np.abs(y)<L-0.8); ph=np.angle(psi[q])
    ax.quiver(x[q],y[q],np.cos(ph),np.sin(ph),color=arrow,scale=24,width=0.0065,headwidth=3.6,headlength=4,pivot="mid")
    ax.add_patch(Circle((0,0),R/np.sqrt(3),fill=False,ls=(0,(4,3)),lw=1.8,ec=ring))
    for sgn in (1,-1): ax.add_patch(Circle((sgn*R/np.sqrt(3),0),1.6,fill=False,lw=3.5,ec=ORANGE))
    ax.set_xlim(-L,L); ax.set_ylim(-L,L); ax.set_aspect(1); ax.axis("off")
fig=plt.figure(figsize=(18,6.9))
a0=fig.add_axes([0.0,0.0,0.345,0.86]); a1=fig.add_axes([0.355,0.0,0.345,0.86]); a2=fig.add_axes([0.72,0.0,0.28,0.86])
selA=(sub==0)&(np.abs(x)<L)&(np.abs(y)<L)
a0.scatter(x[selA],y[selA],c=n[selA,2],cmap="RdBu_r",vmin=-1,vmax=1,s=330,marker="h",linewidths=0)
g=np.linspace(-L+1.5,L-1.5,9); X,Y=np.meshgrid(g,g); N=bp(X,Y,R); a0.quiver(X,Y,N[...,0],N[...,1],color=DARK,scale=13,width=0.006,headwidth=4)
a0.add_patch(Circle((0,0),R/np.sqrt(3),fill=False,ls=(0,(4,3)),lw=1.8,ec=DARK)); a0.set_xlim(-L,L); a0.set_ylim(-L,L); a0.set_aspect(1); a0.axis("off")
fig.text(0.1725,0.955,"① 공선 축 n = −S_A",ha="center",fontsize=23,color=DARK,weight="bold")
fig.text(0.1725,0.895,"화살표: n의 면내 성분 · 색: n_z (파랑 아래, 빨강 위)",ha="center",fontsize=17,color=BODY)
b_tilt_panel(a1)
fig.text(0.5275,0.955,"② B가 n에서 기운 방향",ha="center",fontsize=23,color=DARK,weight="bold")
fig.text(0.5275,0.895,"화살표: ③의 각 χ · 바탕: 기운 크기 (검정 = 영점)",ha="center",fontsize=17,color=BODY)
# key: one site, oblique view. 3D (X,Y,Z) -> screen (X, Z + 0.38 Y); n = +Z
P=lambda v: np.array([v[0],v[2]+0.38*v[1]])
a2.set_xlim(-1.9,1.9); a2.set_ylim(-3.05,2.25); a2.set_aspect(1); a2.axis("off")
fig.text(0.86,0.955,"③ 읽는 법 (한 자리)",ha="center",fontsize=23,color=DARK,weight="bold")
th=np.linspace(0,2*np.pi,200); rd=1.45
a2.fill(*np.array([P((rd*np.cos(t),rd*np.sin(t),0)) for t in th]).T,color=PALE,zorder=0)
a2.plot(*np.array([P((rd*np.cos(t),rd*np.sin(t),0)) for t in th]).T,color=GREY,lw=1.2)
def arr(v0,v1,col,lw=4,ls="-",ms=22,z=3):
    a2.add_patch(FancyArrowPatch(tuple(P(v0)),tuple(P(v1)),arrowstyle="-|>",mutation_scale=ms,lw=lw,color=col,ls=ls,zorder=z,shrinkA=0,shrinkB=0))
Ls=1.75; tilt=np.radians(48); chi=np.radians(60); o=(0,0,0)
e1=(1.25,0,0); arr(o,e1,GREY,lw=2.5,ls=(0,(4,3)),ms=18)
a2.text(*(P(e1)+np.array([0.3,-0.06])),"기준 $e_1$",fontsize=17,color=BODY,ha="center")
ang=np.linspace(0,chi,40); a2.plot(*np.array([P((0.55*np.cos(t),0.55*np.sin(t),0)) for t in ang]).T,color=DARK,lw=2)
a2.text(*(P((0.72*np.cos(chi/2),0.72*np.sin(chi/2),0))+np.array([0.02,0.0])),"χ",fontsize=21,color=DARK)
d=np.array([np.cos(chi),np.sin(chi),0.]); arr(o,1.25*d,BBLUE,lw=4.5)
B=Ls*(np.sin(tilt)*d+np.cos(tilt)*np.array([0,0,1.])); C=Ls*(-np.sin(tilt)*d+np.cos(tilt)*np.array([0,0,1.]))
a2.plot(*np.array([P(B),P(np.sin(tilt)*Ls*d)]).T,color=BBLUE,lw=1.4,ls=(0,(3,3)),zorder=2)
arr(o,(0,0,-1.15),"#5B6577",lw=4); arr(o,(0,0,1.85),DARK,lw=4.5); arr(o,C,ORANGE,lw=4); arr(o,B,BLUE,lw=4)
a2.text(*(P((0,0,1.85))+np.array([0.14,0.0])),"n",fontsize=21,color=DARK,weight="bold",va="center")
a2.text(*(P((0,0,-1.15))+np.array([0.14,0.08])),"A",fontsize=19,color="#5B6577",weight="bold",va="center")
a2.text(*(P(B)+np.array([0.1,0.04])),"B",fontsize=19,color=BBLUE,weight="bold")
a2.text(*(P(C)+np.array([-0.3,0.04])),"C",fontsize=19,color="#B85A12",weight="bold")
a2.text(*(P(1.25*d)+np.array([0.12,0.12])),"②의 화살표",fontsize=16,color=BBLUE,weight="bold")
a2.text(0,-3.0,"n에 수직한 면을 n 끝에서 내려다본다.\n$e_1$: x로 한 칸 갈 때 n이 기우는 쪽.\nC는 늘 반대쪽(χ + 180°)으로 기운다.",ha="center",va="bottom",fontsize=15.5,color=BODY,linespacing=1.45)
save(fig,"texture_explained.png")
fig,ax=plt.subplots(figsize=(6,6)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
b_tilt_panel(ax,arrow=LBLUE,cmap=LinearSegmentedColormap.from_list("ad",[ "#0B1222","#3A4A6B","#5C6B86"]),ring=LIGHT)
save(fig,"cover_phase.png",facecolor=DARK,bbox_inches="tight",pad_inches=0.05)
