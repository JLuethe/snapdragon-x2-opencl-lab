// Four independent integer lanes per 32 values, matching the pinned SVE128 reduction.
#include "sme-panel.c"
#include <assert.h>
#include <time.h>
#include <sys/prctl.h>
extern void ggml_cpu_init(void);
extern void quantize_row_q5_0_ref(const float *,void *,int64_t);
extern void quantize_row_q8_0_ref(const float *,void *,int64_t);
extern void ggml_vec_dot_q5_0_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);

__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void lanes(const Panel x,const Panel w,Dot *dots){
    svbool_t p=svptrue_b8(),q=svptrue_b32();
    for(int g=0;g<4;g++){
        svzero_za();
        for(int j=g;j<8;j+=4){
            svint8_t a=svld1_s8(p,x[j]),b=svld1_s8(p,x[j]+64);
            svint8_t c=svld1_s8(p,w[j]),d=svld1_s8(p,w[j]+64);
            svmopa_za32_s8_m(0,p,p,a,c);svmopa_za32_s8_m(1,p,p,a,d);
            svmopa_za32_s8_m(2,p,p,b,c);svmopa_za32_s8_m(3,p,p,b,d);
        }
        for(int i=0;i<16;i++){
            svst1_hor_za32(0,i,q,dots[g][i]);svst1_hor_za32(1,i,q,dots[g][i]+16);
            svst1_hor_za32(2,i,q,dots[g][i+16]);svst1_hor_za32(3,i,q,dots[g][i+16]+16);
        }
    }
}

static void kernel(int nb,const uint8_t *w,const uint8_t *x,float *out){
    float acc[2][4][1024]={0};
    assert(nb%2==0);
    for(int b=0;b<nb;b++){
        Panel l,r;
        float ws[32],xs[32];
        Dot dots[4];
        panel(F_Q8,x,nb,b,l,xs,NULL,NULL);
        for(int i=0;i<32;i++){
            const uint8_t *p=w+22*(i*nb+b);
            ws[i]=fp(p);
            uint32_t hi;
            memcpy(&hi,p+2,4);
            for(int j=0;j<32;j++){
                int lo=(p[6+j%16]>>(4*(j/16)))&15;
                r[j/4][i*4+j%4]=lo+((hi>>j)&1)*16-16;
            }
        }
        lanes(l,r,dots);
        for(int g=0;g<4;g++)for(int i=0;i<32;i++)for(int j=0;j<32;j++){
            float *a=acc[b%2][g]+i*32+j;
            *a=fmaf(ws[j]*xs[i],dots[g][i][j],*a);
        }
    }
    for(int j=0;j<1024;j++){
        float v[4];
        for(int u=0;u<4;u++) v[u]=acc[0][u][j]+acc[1][u][j];
        out[j]=(v[0]+v[1])+(v[2]+v[3]);
    }
}
static double us(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1e6+ts.tv_nsec/1e3;}
int main(void){
    ggml_cpu_init();
    if(!x2_available() || (prctl(PR_SVE_GET_VL) & PR_SVE_VL_LEN_MASK)!=16)return 77;
    static float raw[32*2048],ref[1024],out[1024];
    static uint8_t w[32*64*22],x[32*64*34];
    srand(311);
    puts("k,trial,changed,peak,stock_dots_us,sme_us");
    for(int nb=2;nb<=64;nb*=2)for(int t=0;t<6;t++){
        int k=32*nb;
        for(int i=0;i<32*k;i++)raw[i]=i<k?0:(rand()%1001-500)/128.f;
        quantize_row_q5_0_ref(raw,w,32*k);
        for(int i=0;i<32*k;i++)raw[i]=i<k?0:(rand()%2001-1000)/199.f;
        quantize_row_q8_0_ref(raw,x,32*k);
        double times[2];
        for(int h=0;h<2;h++){
            int sme=h^(t&1);
            double start=us();
            if(sme)kernel(nb,w,x,out);
            else for(int i=0;i<32;i++)for(int j=0;j<32;j++)
                ggml_vec_dot_q5_0_q8_0(k,ref+i*32+j,0,w+j*nb*22,0,x+i*nb*34,0,1);
            times[sme]=us()-start;
        }
        int changed=0; float peak=0;
        for(int i=0;i<1024;i++){
            assert(isfinite(out[i]) && isfinite(ref[i]));
            changed+=out[i]!=ref[i]; peak=fmaxf(peak,fabsf(out[i]-ref[i]));
        }
        printf("%d,%d,%d,%.9g,%.2f,%.2f\n",k,t,changed,peak,times[0],times[1]);
    }
}
