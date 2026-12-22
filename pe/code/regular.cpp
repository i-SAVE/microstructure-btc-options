// Simultaneous one-sided maximum, including shared time indices for all contracts.
// Bartlett HAC via zero padded rolling sums. Identity row of I is always row 0.
// Means: (B+1, 3, J); X: (J,3,n); covariance outputs (3,J,nb).
#include <vector>
#include <cmath>
#include <algorithm>
using std::vector;
inline double supremum(double A,double D,double a,double g,double h,double floor=0) {
 double ans=0;
 auto f=[&](double k){double num=A+D*k; if(num>0) ans=std::max(ans,num/std::sqrt(std::max(floor,a+k*(2*g+k*h))));};
 f(0); f(.2); double den=D*g-A*h;
 if(den!=0){double k=(A*g-D*a)/den; if(k>0&&k<.2)f(k);}
 return ans;
}
extern "C" void compute(int B,int n,int J,int nb,int L,int seg,const int *bs,const int *ends,const int *I,const double *N,const double *X,const double *m,const double *V0,const double *sf0,const unsigned char *act,const unsigned char *dif,double *V,double *sf,double *out,unsigned char *usable,unsigned char *usableF,int *zeros){
 int M=n+seg*L,P=J*nb;
 vector<double> x(J*M),y(J*M),f(M),z(n+L);
 for(int r=0;r<=B;r++){
  const int *ix=I+r*n;const double *v=m+3*J*r;
  double W=0,top=0,old=0,fixed=0; for(int t=0;t<n;t++)W+=N[ix[t]];
  double scale=1./(W*std::sqrt(1.+L));
  for(int j=0;j<J;j++){
   for(int c=0;c<3;c++){
    const double *a=X+(j*3+c)*n;
    double mu=v[c*J+j], mul=scale;
    if(c==1){mul*=.5/mu;mu*=mu;}
    double *u=c==0?x.data()+j*M:(c==1?y.data()+j*M:f.data());
    int l=0,k=0;
    for(int s=0;s<seg;s++){
     int end=ends[s]; double rolling=0;
     for(int t=l;t<end+L;t++){
      if(t<end){int i=ix[t];z[t]=(a[i]-mu*N[i])*mul;rolling+=z[t];}
      if(t-l>L)rolling-=z[t-L-1];
      u[k++]=rolling;
     }
     l=end;
    }
   }
   double ff=0;
   #pragma omp simd reduction(+:ff)
   for(int i=0;i<M;i++)ff+=f[i]*f[i];
   if(!r){sf[j]=std::sqrt(ff);usableF[j]=(act[j]&&ff>0&&sf0[j]>0);}
   else{
    double A=m[2*J+j]-v[2*J+j];
    old=std::max(old,A/std::sqrt(ff+1e-20));
    if(usableF[j]){
     top=std::max(top,A/std::sqrt(.8*ff+.2*sf[j]*sf[j]));
     fixed=std::max(fixed,A/sf0[j]);
     if(ff==0)zeros[0]++;
    }
   }
  }
  for(int j=0;j<J;j++)for(int l=0;l<nb;l++){
   int b=bs[l], p=j*nb+l;
   if(j==b)continue;
   double aa=0,ab=0,bb=0;
   const double *xc=&x[j*M],*xr=&y[j*M],*bc=&x[b*M],*br=&y[b*M];
   #pragma omp simd reduction(+:aa,ab,bb)
   for(int i=0;i<M;i++){
    double u=xc[i]-bc[i],w=xr[i]-br[i];aa+=u*u;ab+=u*w;bb+=w*w;
   }
   double a=V0[p],g=V0[P+p],h=V0[2*P+p];
   if(!r){
    V[p]=aa;V[P+p]=ab;V[2*P+p]=bb;
    usable[p]=(dif[p]&&aa>0&&bb>0&&ab*ab<(1.-1.e-10)*aa*bb&&a>0&&h>0&&g*g<(1.-1.e-10)*a*h);
    continue;
   }
   double A=(m[j]-m[b])-(v[j]-v[b]),D=(m[J+j]-m[J+b])-(v[J+j]-v[J+b]);
   old=std::max(old,supremum(A,D,aa+1e-20,ab,bb+1e-20,1e-20));
   if(usable[p]){
    fixed=std::max(fixed,supremum(A,D,a,g,h));
    top=std::max(top,supremum(A,D,.8*aa+.2*V[p],.8*ab+.2*V[P+p],.8*bb+.2*V[2*P+p]));
    if(aa==0||bb==0)zeros[1]++;
   }
  }
  if(r){out[(r-1)*3]=fixed;out[(r-1)*3+1]=top;out[(r-1)*3+2]=old;}
 }
}
