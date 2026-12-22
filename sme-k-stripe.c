// Pinned b12973 Q4_K_8x8 and Q8_K_4x8. Match non-contracted NEON arithmetic.
#include <arm_neon.h>
#include <arm_sme.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <stdint.h>
#include <string.h>
typedef int8_t Panel[8][128];
typedef int32_t Dot[32][32];
int x2_stripe_available(void){
    return (getauxval(AT_HWCAP2)&HWCAP2_SME_I8I32) && svcntsw()==16;
}
typedef struct {
    Panel q[8];
    int32_t sum[8][32];
    float d[32];
} Inputs;
typedef struct {
    Panel q[8];
    union { int32_t scale[8][32]; float iq_scale[8][32]; };
    int32_t minimum[8][32];
    float d[32], dm[32];
} Weights;
// Eight bytes per row in storage, four per MOPA source lane.
static inline void split8(int8x16_t a, int8x16_t b,int8_t *l,int8_t *h){
    int32x4_t u=vreinterpretq_s32_s8(a),v=vreinterpretq_s32_s8(b);
    vst1q_s8(l,vreinterpretq_s8_s32(vuzp1q_s32(u,v)));
    vst1q_s8(h,vreinterpretq_s8_s32(vuzp2q_s32(u,v)));
}
static void input_block(const unsigned char *x,int nb,Inputs *a){
    for(int i=0;i<32;i+=4){
        const unsigned char *p=x+(size_t)i*nb*292;
        memcpy(a->d+i,p,16);
        for(int k=0;k<8;k++){
            int16x8_t sums=vdupq_n_s16(0);
            for(int j=0;j<4;j++){
                const int8_t *z=(const int8_t*)p+16+k*128+j*32;
                int8x16_t l=vld1q_s8(z),h=vld1q_s8(z+16);
                sums=vaddq_s16(sums,vpaddq_s16(vpaddlq_s8(l),vpaddlq_s8(h)));
                split8(l,h,a->q[k][2*j]+4*i,a->q[k][2*j+1]+4*i);
            }
            vst1q_s32(a->sum[k]+i,vpaddlq_s16(sums));
        }
    }
}
static void weight_block(const unsigned char *w,int nb,Weights *a){
    for(int i=0;i<32;i+=8){
        const unsigned char *p=w+(size_t)i*nb*144;
        for(int j=0;j<8;j++){
            _Float16 d,m;
            memcpy(&d,p+2*j,2);memcpy(&m,p+16+2*j,2);
            a->d[i+j]=d;a->dm[i+j]=m;
        }
        for(int k=0;k<8;k++){
            const unsigned char *v=p+32+k*12;
            for(int j=0;j<4;j++){
                a->scale[k][i+j]=v[j]&63;
                a->minimum[k][i+j]=v[j+4]&63;
                a->scale[k][i+j+4]=(v[j+8]&15)|((v[j]>>6)<<4);
                a->minimum[k][i+j+4]=(v[j+8]>>4)|((v[j+4]>>6)<<4);
            }
        }
        for(int k=0;k<4;k++)for(int j=0;j<4;j++)for(int r=0;r<8;r+=4){
            const unsigned char *z=p+128+k*256+j*64+r*8;
            uint8x16_t l=vld1q_u8(z),h=vld1q_u8(z+16),mask=vdupq_n_u8(15);
            int idx=4*(i+r);
            split8(vreinterpretq_s8_u8(vandq_u8(l,mask)),vreinterpretq_s8_u8(vandq_u8(h,mask)),
                   a->q[2*k][2*j]+idx,a->q[2*k][2*j+1]+idx);
            split8(vreinterpretq_s8_u8(vshrq_n_u8(l,4)),vreinterpretq_s8_u8(vshrq_n_u8(h,4)),
                   a->q[2*k+1][2*j]+idx,a->q[2*k+1][2*j+1]+idx);
        }
    }
}
static inline __attribute__((always_inline)) void dot_body(const Inputs *x,const Weights *w,Dot dots[8]) __arm_streaming __arm_inout("za") {
    svbool_t p=svptrue_b8(),q=svptrue_b32();
    for(int k=0;k<8;k++){
        svzero_za();
#pragma clang loop unroll(full)
        for(int j=0;j<8;j++){
            svint8_t a=svld1_s8(p,x->q[k][j]),b=svld1_s8(p,x->q[k][j]+64);
            svint8_t c=svld1_s8(p,w->q[k][j]),d=svld1_s8(p,w->q[k][j]+64);
            svmopa_za32_s8_m(0,p,p,a,c);svmopa_za32_s8_m(1,p,p,a,d);
            svmopa_za32_s8_m(2,p,p,b,c);svmopa_za32_s8_m(3,p,p,b,d);
        }
#pragma clang loop unroll(full)
        for(int i=0;i<16;i++){
            svst1_hor_za32(0,i,q,dots[k][i]);svst1_hor_za32(1,i,q,dots[k][i]+16);
            svst1_hor_za32(2,i,q,dots[k][i+16]);svst1_hor_za32(3,i,q,dots[k][i+16]+16);
        }
    }
}
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void batch_dot(const Inputs *x,const Weights *w,Dot dots[8]){
    dot_body(x,w,dots);
}
// Two prompt tiles share a weight block and a single streaming region.
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void pair_dot(const Inputs *x,int stride,const Weights *w,Dot dots[2][8]){
    dot_body(x,w,dots[0]);
    dot_body(x+stride,w,dots[1]);
}
static inline void stripe_accumulate(const Inputs *x,const Weights *w,const Dot dots[8],float out[32][32]){
    for(int i=0;i<32;i++)for(int j=0;j<32;j+=4){
        int32x4_t acc=vdupq_n_s32(0),bias=vdupq_n_s32(0);
#pragma clang loop unroll(full)
        for(int k=0;k<8;k++){
            acc=vmlaq_s32(acc,vld1q_s32(dots[k][i]+j),vld1q_s32(w->scale[k]+j));
            bias=vmlaq_n_s32(bias,vld1q_s32(w->minimum[k]+j),x->sum[k][i]);
        }
        float32x4_t a=vmulq_n_f32(vld1q_f32(w->d+j),x->d[i]);
        float32x4_t b=vmulq_n_f32(vld1q_f32(w->dm+j),x->d[i]);
        float32x4_t u=vsubq_f32(vld1q_f32(out[i]+j),vmulq_f32(b,vcvtq_f32_s32(bias)));
        vst1q_f32(out[i]+j,vaddq_f32(u,vmulq_f32(a,vcvtq_f32_s32(acc))));
    }
}
static void stripe_impl(int paired,const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int k,int ith,int nth){
    const int nb=k/256;
    enum {MaxBatch=4,MaxBlocks=36};
    Inputs stripe_x[MaxBlocks];
    Weights tile_w;
    for(int j=0;j<n;){
        int span=(n-j)/32;
        if(span>MaxBatch)span=MaxBatch;
        if(span>MaxBlocks/nb)span=MaxBlocks/nb;
        for(int col=0;col<span;col++)for(int b=0;b<nb;b++)
            input_block(x+((size_t)(j+col*32)*nb+b*4)*292,nb,&stripe_x[col*nb+b]);
        for(int i=32*ith;i<m;i+=32*nth){
            float out[MaxBatch][32][32]={0};
            for(int b=0;b<nb;b++){
                weight_block(w+((size_t)i*nb+b*8)*144,nb,&tile_w);
                Dot dots[2][8];
                int c=0;
                if(paired)for(;c+1<span;c+=2){
                    const Inputs *x0=&stripe_x[c*nb+b];
                    pair_dot(x0,nb,&tile_w,dots);
                    stripe_accumulate(x0,&tile_w,dots[0],out[c]);
                    stripe_accumulate(x0+nb,&tile_w,dots[1],out[c+1]);
                }
                for(;c<span;c++){
                    const Inputs *x0=&stripe_x[c*nb+b];
                    batch_dot(x0,&tile_w,dots[0]);
                    stripe_accumulate(x0,&tile_w,dots[0],out[c]);
                }
            }
            for(int c=0;c<span;c++)for(int r=0;r<32;r++)memcpy(dst+(size_t)(j+c*32+r)*m+i,out[c][r],128);
        }
        j+=span*32;
    }
}

void x2_stripe(const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int k,int ith,int nth){
    stripe_impl(0,w,x,dst,m,n,k,ith,nth);
}
void x2_stripe_pair(const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int k,int ith,int nth){
    stripe_impl(1,w,x,dst,m,n,k,ith,nth);
}
