// Experimental packed ggml panels. CPU offload is restricted to exact multiples.
#include <arm_neon.h>
#include <arm_sme.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>

enum { F_Q4=2,F_Q8=8,F_K=12,F_IQ=20 };
typedef int8_t Panel[8][128];
typedef int32_t Dot[32][32];
static const int8_t iq[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
static float fp(const unsigned char *p){_Float16 x; memcpy(&x,p,2); return x;}
static int bytes(int fmt){return fmt==F_Q8?34:fmt==F_K?144:18;}

__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void product(const Panel left,const Panel right,Dot out) {
    svbool_t p=svptrue_b8();
    svzero_za();
    for(int j=0;j<8;j++) {
        svint8_t a=svld1_s8(p,left[j]),b=svld1_s8(p,left[j]+64);
        svint8_t x=svld1_s8(p,right[j]),y=svld1_s8(p,right[j]+64);
        svmopa_za32_s8_m(0,p,p,a,x);
        svmopa_za32_s8_m(1,p,p,a,y);
        svmopa_za32_s8_m(2,p,p,b,x);
        svmopa_za32_s8_m(3,p,p,b,y);
    }
    for(int i=0;i<16;i++){
        svst1_hor_za32(0,i,svptrue_b32(),out[i]);
        svst1_hor_za32(1,i,svptrue_b32(),out[i]+16);
        svst1_hor_za32(2,i,svptrue_b32(),out[i+16]);
        svst1_hor_za32(3,i,svptrue_b32(),out[i+16]+16);
    }
}
static inline void pack4(int8x16_t x[4],Panel a,int k,int i){
    int32x4x2_t l=vzipq_s32(vreinterpretq_s32_s8(x[0]),vreinterpretq_s32_s8(x[1]));
    int32x4x2_t r=vzipq_s32(vreinterpretq_s32_s8(x[2]),vreinterpretq_s32_s8(x[3]));
    for(int j=0;j<2;j++){
        int64x2_t u=vreinterpretq_s64_s32(l.val[j]),v=vreinterpretq_s64_s32(r.val[j]);
        vst1q_s8(a[k+2*j]+4*i,vreinterpretq_s8_s64(vzip1q_s64(u,v)));
        vst1q_s8(a[k+2*j+1]+4*i,vreinterpretq_s8_s64(vzip2q_s64(u,v)));
    }
}
static void panel(int fmt,const unsigned char *base,int blocks,int block,Panel a,float *scale,float *bias,float *sum){
    for(int i=0;i<32;i+=4) {
        int8x16_t lo[4],hi[4];
        for(int j=0;j<4;j++){
            int r=i+j;
            const unsigned char *p=base+(size_t)(r*blocks+block)*bytes(fmt)/(fmt==F_K?8:1);
            if(fmt==F_K) p=base+((size_t)r*blocks/8+block/8)*144;
            scale[r]=fp(p);
            if(fmt==F_Q8){
                lo[j]=vld1q_s8((const int8_t*)p+2);
                hi[j]=vld1q_s8((const int8_t*)p+18);
                if(sum)sum[r]=vaddlvq_s8(lo[j])+vaddlvq_s8(hi[j]);
            }else if(fmt==F_K){
                int k=block%8;
                const uint8_t *s=p+4,*q=p+16+(k/2)*32;
                int sc=k<4?s[k]&63:(s[k+4]&15)|((s[k-4]>>6)<<4);
                int mn=k<4?s[k+4]&63:(s[k+4]>>4)|((s[k]>>6)<<4);
                scale[r]*=sc; bias[r]=-fp(p+2)*mn;
                uint8x16_t x=vld1q_u8(q),y=vld1q_u8(q+16);
                lo[j]=vreinterpretq_s8_u8(k%2?vshrq_n_u8(x,4):vandq_u8(x,vdupq_n_u8(15)));
                hi[j]=vreinterpretq_s8_u8(k%2?vshrq_n_u8(y,4):vandq_u8(y,vdupq_n_u8(15)));
            }else{
                uint8x16_t v=vld1q_u8(p+2),x=vandq_u8(v,vdupq_n_u8(15)),y=vshrq_n_u8(v,4);
                lo[j]=fmt==F_IQ?vqtbl1q_s8(vld1q_s8(iq),x):vreinterpretq_s8_u8(vsubq_u8(x,vdupq_n_u8(8)));
                hi[j]=fmt==F_IQ?vqtbl1q_s8(vld1q_s8(iq),y):vreinterpretq_s8_u8(vsubq_u8(y,vdupq_n_u8(8)));
            }
        }
        pack4(lo,a,0,i);pack4(hi,a,4,i);
    }
}
#include "sme-stream.h"
#include "sme-reuse.h"
int x2_available(void){return (getauxval(AT_HWCAP2)&HWCAP2_SME_I8I32) && svcntsw()==16;}
void x2_panel(int fmt,const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int k,int ith,int nth){
    const int blocks=k/32;
    if(fmt!=F_K && getenv("X2_REUSE")){
        reuse(fmt,w,x,dst,m,n,blocks,ith,nth);
        return;
    }
    if(fmt!=F_K && getenv("X2_GROUPED")){
        grouped(fmt,w,x,dst,m,n,blocks,ith,nth);
        return;
    }
    if(fmt!=F_K && blocks<=256 && getenv("X2_STREAM")){
        stripe(fmt,w,x,dst,m,n,blocks,ith,nth);
        return;
    }
    const int span=(n%64==0 && getenv("X2_PANEL_PAIR")) ? 64 : 32;
    for(int t=ith;t<(m/32)*(n/span);t+=nth){
        int i=t%(m/32)*32,j=t/(m/32)*span;
        Panel l,r;
        Dot dots;
        float ws[32],xs[32],bias[32],sum[32],acc[64][32]={{0}};
        for(int b=0;b<blocks;b++){
            panel(fmt,w+(size_t)i*blocks*bytes(fmt)/(fmt==F_K?8:1),blocks,b,l,ws,bias,NULL);
            for(int col=0;col<span;col+=32){
            panel(F_Q8,x+(size_t)(j+col)*blocks*34,blocks,b,r,xs,NULL,fmt==F_K?sum:NULL);
            product(r,l,dots);
            for(int a=0;a<32;a++)for(int u=0;u<32;u+=4){
                float32x4_t d=vcvtq_f32_s32(vld1q_s32(dots[a]+u));
                float32x4_t val=vfmaq_f32(vld1q_f32(acc[col+a]+u),d,vmulq_n_f32(vld1q_f32(ws+u),xs[a]));
                if(fmt==F_K) val=vfmaq_n_f32(val,vld1q_f32(bias+u),sum[a]*xs[a]);
                vst1q_f32(acc[col+a]+u,val);
            }
            }
        }
        for(int a=0;a<span;a++) memcpy(dst+(size_t)(a+j)*m+i,acc[a],128);
    }
}
