/* Landau-Lifshitz RK4 core for the three-coupling triangular lattice (used through ctypes).
   dS/dt = -S x H + alpha S x (S x H),  H_i = sum_j J_ij S_j + he_i (he may be NULL). H is dE/dS here, so he adds the energy +he.S: to pull S toward a direction m, pass he = -h m.  Build: gcc -O3 -march=native -fopenmp -shared -fPIC */
#include <math.h>
#include <stdlib.h>
static void rhs(int N,const int*nb,const double*w,const unsigned char*mov,const double*he,const double*S,double*k,double al){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<N;i++){
    if(!mov[i]){k[3*i]=k[3*i+1]=k[3*i+2]=0;continue;}
    double hx=he?he[3*i]:0,hy=he?he[3*i+1]:0,hz=he?he[3*i+2]:0;
    for(int d=0;d<6;d++){int j=nb[6*i+d]; if(j>=0){double ww=w[6*i+d]; hx+=ww*S[3*j];hy+=ww*S[3*j+1];hz+=ww*S[3*j+2];}}
    double sx=S[3*i],sy=S[3*i+1],sz=S[3*i+2];
    double cx=sy*hz-sz*hy, cy=sz*hx-sx*hz, cz=sx*hy-sy*hx;
    double dx=sy*cz-sz*cy, dy=sz*cx-sx*cz, dz=sx*cy-sy*cx;
    k[3*i]=-cx+al*dx; k[3*i+1]=-cy+al*dy; k[3*i+2]=-cz+al*dz;
  }
}
void run(int N,const int*nb,const double*w,const unsigned char*mov,const double*he,double*S,double dt,double al,int nsteps){
  int M=3*N; double*k1=malloc(8*M),*k2=malloc(8*M),*k3=malloc(8*M),*k4=malloc(8*M),*T=malloc(8*M);
  for(int s=0;s<nsteps;s++){
    rhs(N,nb,w,mov,he,S,k1,al);
    for(int i=0;i<M;i++)T[i]=S[i]+0.5*dt*k1[i]; rhs(N,nb,w,mov,he,T,k2,al);
    for(int i=0;i<M;i++)T[i]=S[i]+0.5*dt*k2[i]; rhs(N,nb,w,mov,he,T,k3,al);
    for(int i=0;i<M;i++)T[i]=S[i]+dt*k3[i];     rhs(N,nb,w,mov,he,T,k4,al);
    for(int i=0;i<N;i++){
      double v[3]; for(int a=0;a<3;a++)v[a]=S[3*i+a]+dt/6*(k1[3*i+a]+2*k2[3*i+a]+2*k3[3*i+a]+k4[3*i+a]);
      double n=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); for(int a=0;a<3;a++)S[3*i+a]=v[a]/n;
    }
  }
  free(k1);free(k2);free(k3);free(k4);free(T);
}

/* Same, plus a size constraint on the sublattice flagged by isA: E_p = (kap/2)(Phi - Phi0)^2, Phi = sum_A ((1+S_z)/2)^2.
   Its gradient kap (Phi - Phi0)(1 + S_z)/2 z is added to H on those sites at every RK4 stage, so the dynamics stay conservative. */
static void rhs_p(int N,const int*nb,const double*w,const unsigned char*mov,const double*he,const unsigned char*isA,double kap,double Phi0,
                  const double*S,double*k,double al){
  double Phi=0;
  #pragma omp parallel for reduction(+:Phi)
  for(int i=0;i<N;i++) if(isA[i]){double q=0.5*(1+S[3*i+2]); Phi+=q*q;}
  double f=kap*(Phi-Phi0);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<N;i++){
    if(!mov[i]){k[3*i]=k[3*i+1]=k[3*i+2]=0;continue;}
    double hx=he?he[3*i]:0,hy=he?he[3*i+1]:0,hz=he?he[3*i+2]:0;
    if(isA[i]) hz+=f*0.5*(1+S[3*i+2]);
    for(int d=0;d<6;d++){int j=nb[6*i+d]; if(j>=0){double ww=w[6*i+d]; hx+=ww*S[3*j];hy+=ww*S[3*j+1];hz+=ww*S[3*j+2];}}
    double sx=S[3*i],sy=S[3*i+1],sz=S[3*i+2];
    double cx=sy*hz-sz*hy, cy=sz*hx-sx*hz, cz=sx*hy-sy*hx;
    double dx=sy*cz-sz*cy, dy=sz*cx-sx*cz, dz=sx*cy-sy*cx;
    k[3*i]=-cx+al*dx; k[3*i+1]=-cy+al*dy; k[3*i+2]=-cz+al*dz;
  }
}
void run_p(int N,const int*nb,const double*w,const unsigned char*mov,const double*he,const unsigned char*isA,double kap,double Phi0,
           double*S,double dt,double al,int nsteps){
  int M=3*N; double*k1=malloc(8*M),*k2=malloc(8*M),*k3=malloc(8*M),*k4=malloc(8*M),*T=malloc(8*M);
  for(int s=0;s<nsteps;s++){
    rhs_p(N,nb,w,mov,he,isA,kap,Phi0,S,k1,al);
    for(int i=0;i<M;i++)T[i]=S[i]+0.5*dt*k1[i]; rhs_p(N,nb,w,mov,he,isA,kap,Phi0,T,k2,al);
    for(int i=0;i<M;i++)T[i]=S[i]+0.5*dt*k2[i]; rhs_p(N,nb,w,mov,he,isA,kap,Phi0,T,k3,al);
    for(int i=0;i<M;i++)T[i]=S[i]+dt*k3[i];     rhs_p(N,nb,w,mov,he,isA,kap,Phi0,T,k4,al);
    for(int i=0;i<N;i++){
      double v[3]; for(int a=0;a<3;a++)v[a]=S[3*i+a]+dt/6*(k1[3*i+a]+2*k2[3*i+a]+2*k3[3*i+a]+k4[3*i+a]);
      double nn=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); for(int a=0;a<3;a++)S[3*i+a]=v[a]/nn;
    }
  }
  free(k1);free(k2);free(k3);free(k4);free(T);
}
