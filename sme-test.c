// Use actual reference codecs, including Q4_K's distinct bias scales.
#include "sme-panel.c"
#include <time.h>
#include <pthread.h>
#define DECL(name) extern void quantize_row_##name##_ref(const float*,void*,int64_t); \
                   extern void dequantize_row_##name(const void*,float*,int64_t)
DECL(q4_0); DECL(q8_0); DECL(q4_K); DECL(iq4_nl);
enum {M=256,N=64,K=256};
static float left[M*K],right[N*K],a[M*K],b[N*K],c[M*N],ref[M*N];
static unsigned char w[M*K*2],x[N*K*2];
static double now(void){ struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1.e6+t.tv_nsec/1000.; }
#define CODE(name) quantize_row_##name##_ref(left,w,M*K); dequantize_row_##name(w,a,M*K)
struct arm {int fmt,ith,nth;};
static void *worker(void *data) {
    const struct arm *arg=data;
    if(!x2_available()) abort();
    for(int iter=0;iter<40;iter++) x2_panel(arg->fmt,w,x,c,M,N,K,arg->ith,arg->nth);
    return NULL;
}
int main(void){
    if(!x2_available()) return 77;
    srand(222);
    for(int i=0;i<M*K;i++) left[i]=i<K?0:(rand()%4001-2000)/1700.f;
    for(int i=0;i<N*K;i++) right[i]=i<K?0:(rand()%2001-1000)/900.f;
    quantize_row_q8_0_ref(right,x,N*K);dequantize_row_q8_0(x,b,N*K);
    puts("format,threads,repeat,us,nmse,max_error");
    int formats[]={2,8,12,20};
    for(int f=0;f<4;f++){
        int fmt=formats[f];
        switch(fmt){
        case 2:CODE(q4_0);break; case 8:CODE(q8_0);break;
        case 12:CODE(q4_K);break; case 20:CODE(iq4_nl);break;
        }
        for(int j=0;j<N;j++)for(int i=0;i<M;i++){
            double sum=0;for(int k=0;k<K;k++) sum+=(double)a[i*K+k]*b[j*K+k];
            ref[j*M+i]=sum;
        }
        for(int t=1;t<=4;t*=2)for(int r=0;r<5;r++){
            memset(c,0,sizeof(c));
            double start=now();
            pthread_t th[4];
            struct arm args[4];
            for(int id=0;id<t;id++){
                args[id]=(struct arm){fmt,id,t};
                if(id && pthread_create(&th[id],NULL,worker,&args[id])) abort();
            }
            worker(args);
            for(int id=1;id<t;id++)if(pthread_join(th[id],NULL))abort();
            double elapsed=now()-start;
            double e=0,p=0,mx=0;
            for(int i=0;i<N*M;i++){
                double d=c[i]-ref[i]; e+=d*d; p+=ref[i]*ref[i];mx=fmax(mx,fabs(d));
            }
            if(!(e/p<1e-10)){fprintf(stderr,"fmt=%d nmse=%g\n",fmt,e/p);return 1;}
            printf("%d,%d,%d,%.3f,%.8g,%.8g\n",fmt,t,r,elapsed/40,e/p,mx);
        }
    }
}
