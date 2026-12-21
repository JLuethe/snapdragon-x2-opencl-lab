// One 32 by 32 tile. Preserve Q8_K's FP32 superblock scale and signed partial sums.
#include "sme-panel.c"
#include <time.h>
#include <assert.h>
#define DECL(f) extern void quantize_row_##f##_ref(const float*,void*,int64_t); \
extern void ggml_vec_dot_##f##_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int)
DECL(q4_K);
DECL(iq4_xs);
extern void quantize_row_q8_K_ref(const float*,void*,int64_t);

static void tile(const unsigned char *w,const unsigned char *x,int nb,int xs,float out[32][32]){
    Panel l,r;
    Dot dots,acc,bias;
    const int stride=xs?136:144;
    memset(out,0,32*32*sizeof(float));
    for(int b=0;b<nb;b++){
        memset(acc,0,sizeof acc);
        memset(bias,0,sizeof bias);
        for(int k=0;k<8;k++){
            int sc[32],mn[32],sum[32];
            for(int i=0;i<32;i+=4){
                int8x16_t wl[4],wh[4],xl[4],xh[4];
                for(int j=0;j<4;j++){
                    int row=i+j;
                    const unsigned char *a=w+(row*nb+b)*stride;
                    const unsigned char *p=x+(row*nb+b)*292;
                    const int8_t *q=(const int8_t*)p+4+k*32;
                    xl[j]=vld1q_s8(q);xh[j]=vld1q_s8(q+16);
                    int16_t s[2];
                    memcpy(s,p+260+k*4,4);
                    sum[row]=s[0]+s[1];
                    const uint8_t *v=a+4;
                    if(xs){
                        uint16_t h;
                        memcpy(&h,a+2,2);
                        sc[row]=((v[k/2]>>(4*(k%2))&15)|((h>>(2*k)&3)<<4))-32;
                        mn[row]=0;
                        uint8x16_t z=vld1q_u8(a+8+16*k);
                        wl[j]=vqtbl1q_s8(vld1q_s8(iq),vandq_u8(z,vdupq_n_u8(15)));
                        wh[j]=vqtbl1q_s8(vld1q_s8(iq),vshrq_n_u8(z,4));
                    }else{
                        sc[row]=k<4?v[k]&63:(v[k+4]&15)|((v[k-4]>>6)<<4);
                        mn[row]=k<4?v[k+4]&63:(v[k+4]>>4)|((v[k]>>6)<<4);
                        const uint8_t *z=a+16+32*(k/2);
                        uint8x16_t u=vld1q_u8(z),t=vld1q_u8(z+16);
                        wl[j]=vreinterpretq_s8_u8(k%2?vshrq_n_u8(u,4):vandq_u8(u,vdupq_n_u8(15)));
                        wh[j]=vreinterpretq_s8_u8(k%2?vshrq_n_u8(t,4):vandq_u8(t,vdupq_n_u8(15)));
                    }
                }
                pack4(wl,l,0,i);pack4(wh,l,4,i);
                pack4(xl,r,0,i);pack4(xh,r,4,i);
            }
            product(r,l,dots);
            for(int i=0;i<32;i++)for(int j=0;j<32;j++){
                acc[i][j]+=dots[i][j]*sc[j];
                bias[i][j]+=sum[i]*mn[j];
            }
        }
        for(int i=0;i<32;i++){
            float d;
            memcpy(&d,x+(i*nb+b)*292,4);
            for(int j=0;j<32;j++){
                const unsigned char *p=w+(j*nb+b)*stride;
                // Match ARM nrc=1 order for each superblock.
                if(!xs)out[i][j]-=d*fp(p+2)*bias[i][j];
                out[i][j]+=d*fp(p)*acc[i][j];
            }
        }
    }
}
#ifdef X2_K_MODULE
void x2_k_panel(int fmt,const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int k,int ith,int nth){
    int xs=fmt==23;
    int nb=k/256;
    for(int t=ith;t<(m/32)*(n/32);t+=nth){
        int i=t%(m/32)*32,j=t/(m/32)*32;
        float result[32][32];
        tile(w+(size_t)i*nb*(xs?136:144),x+(size_t)j*nb*292,nb,xs,result);
        for(int a=0;a<32;a++)memcpy(dst+(size_t)(j+a)*m+i,result[a],128);
    }
}
#else
enum { MAX_K=2304 };
static float values[32*MAX_K],out[32][32],ref[32][32];
static _Alignas(64) unsigned char w[32*9*144],x[32*9*292];
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec/1000.;}
int main(void){
    extern void ggml_cpu_init(void); ggml_cpu_init();
    if(!x2_available())return 77;
    puts("format,k,trial,nmse,max_abs,different,us");
    srand(345);
    for(int xs=0;xs<=1;xs++)for(int nb=1;nb<=9;nb+=4)for(int trial=0;trial<4;trial++){
        int k=nb*256;
        for(int i=0;i<32*k;i++)values[i]=i<k?0:(rand()%201-100)/91.f;
        quantize_row_q8_K_ref(values,x,32*k);
        for(int i=0;i<32*k;i++)values[i]=i<k?0:(rand()%1001-300)/500.f;
        (xs?quantize_row_iq4_xs_ref:quantize_row_q4_K_ref)(values,w,32*k);
        for(int i=0;i<32;i++)for(int j=0;j<32;j++)
            (xs?ggml_vec_dot_iq4_xs_q8_K:ggml_vec_dot_q4_K_q8_K)(k,&ref[i][j],0,w+j*nb*(xs?136:144),0,x+i*nb*292,0,1);
        double start=now();
        for(int n=0;n<10;n++)tile(w,x,nb,xs,out);
        double duration=(now()-start)/10;
        double e=0,p=0,mx=0;
        int changed=0;
        for(int i=0;i<32;i++)for(int j=0;j<32;j++){
            double delta=out[i][j]-ref[i][j];
            e+=delta*delta;p+=(double)ref[i][j]*ref[i][j];
            mx=fmax(mx,fabs(delta));changed+=delta!=0;
        }
        printf("%s,%d,%d,%.9g,%.9g,%d,%.3f\n",xs?"IQ4_XS":"Q4_K",k,trial,e/p,mx,changed,duration);
        if(changed || !(e/p<1e-10))return 1;
    }
}
#endif
