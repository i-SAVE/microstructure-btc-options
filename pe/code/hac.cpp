#include <vector>
#include <cmath>
#include <algorithm>
using std::vector;
extern "C" void compute(int B,int n,int J,int b0,int nb,int L,int seg,const int *ends,const int *idx,const double *N,const double *raw,const double *means,double *out,double *sf,double *ts,double *q){
 // first replica = identity sample; raw in J x 3 x n. Rolling sums with zero padding.
 int M=n+seg*L, P=J*nb;
 vector<double> x(J*M),y(J*M),f(M),z(n+L);
 for(int r=0;r<=B;r++){
  const int *I=idx+r*n;
  const double *v=means+3*J*r;
  double W=0,top=0; for(int t=0;t<n;t++)W+=N[I[t]];
  double scale=1./(W*std::sqrt(1.+L));
  for(int j=0;j<J;j++){
   for(int c=0;c<3;c++){
    const double *a=raw+(j*3+c)*n;
    double m=v[c*J+j], mul=scale;
    if(c==1){mul*=.5/m;m=m*m;}
    double *u=c==0?x.data()+j*M:(c==1?y.data()+j*M:f.data());
    int l=0,k=0;
    for(int s=0;s<seg;s++){
     int h=ends[s]; double rolling=0;
     for(int t=l;t<h+L;t++){
      if(t<h){int i=I[t];z[t]=(a[i]-m*N[i])*mul;rolling+=z[t];}
      if(t-l>L)rolling-=z[t-L-1];
      u[k++]=rolling;
     }
     l=h;
    }
   }
   double ff=0;
   #pragma omp simd reduction(+:ff)
   for(int i=0;i<M;i++)ff+=f[i]*f[i];
   double se=std::sqrt(ff+1e-20);
   if(!r)sf[j]=se;
   else top=std::max(top,(means[2*J+j]-v[2*J+j])/se);
  }
  for(int j=0;j<J;j++)for(int b=b0;b<b0+nb;b++){
   double aa=0,ab=0,bb=0;
   const double *xc=&x[j*M],*xr=&y[j*M],*bc=&x[b*M],*br=&y[b*M];
   #pragma omp simd reduction(+:aa,ab,bb)
   for(int i=0;i<M;i++){
    double u=xc[i]-bc[i],w=xr[i]-br[i];aa+=u*u;ab+=u*w;bb+=w*w;
   }
   aa+=1e-20;bb+=1e-20;
   int p=j*nb+b-b0;
   if(!r){out[p]=aa;out[P+p]=ab;out[P*2+p]=bb;continue;}
   double A=(means[j]-means[b])-(v[j]-v[b]),D=(means[J+j]-means[J+b])-(v[J+j]-v[J+b]);
   auto update=[&](double k){double num=A+D*k;if(num>0)top=std::max(top,num/std::sqrt(std::max(1e-20,aa+k*(2*ab+k*bb))));};
   update(0);update(.2);
   double den=D*ab-A*bb;
   if(den!=0){double k=(A*ab-D*aa)/den;if(k>0&&k<.2)update(k);}
  }
  if(r)ts[r-1]=top;
 }
}
