// Input buffers are the pinned ARM 4x4 IQ4_NL and Q8_0 layouts.
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
static inline const int8_t *nl_table(void);
static inline void native_block(const uint8_t *base,int nb,int index,
                                int8_t dst[8][128],float *scales,int weights){
    const int size=weights?72:136;
    for(int group=0;group<8;group++){
        const uint8_t *p=base+((size_t)group*8*nb+index)*size;
        uint16_t bits[4];
        memcpy(bits,p,8);
        vst1q_f32(scales+4*group,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(bits))));
        for(int t=0;t<(weights?4:8);t++){
            uint8x16_t q=vld1q_u8(p+8+16*t);
            if(weights){
                int8x16_t lookup=vld1q_s8(nl_table());
                vst1q_s8(dst[t]+16*group,vqtbl1q_s8(lookup,vandq_u8(q,vdupq_n_u8(15))));
                vst1q_s8(dst[t+4]+16*group,vqtbl1q_s8(lookup,vshrq_n_u8(q,4)));
            }else vst1q_u8((uint8_t *)dst[t]+16*group,q);
        }
    }
}
#define X2_NL_NATIVE
#define X2_NL_REPACK_ORDER
#include "sme-iq.c"
static inline const int8_t *nl_table(void){return iq;}
void x2_native(const uint8_t *w,const uint8_t *x,float *dst,int m,int n,int k,int ith,int nth){
    static _Thread_local Weights bank[16];
    int nb=k/256;
    assert(m==768 && (n==64 || n==96) && (k==1536 || k==2048 || k==4096) && nth==3);
    for(int i=ith*32;i<m;i+=nth*32){
        const uint8_t *row=w+(size_t)i*nb*144;
        for(int b=0;b<nb;b++)for(int t=0;t<8;t++)
            native_block(row,nb,b*8+t,bank[b].q[t],bank[b].iq_scale[t],1);
        for(int j=0;j<n;j+=32){
            float out[32][32];
            iq_tile_cached(bank,row,x+(size_t)j*nb*272,nb,0,1,out);
            for(int r=0;r<32;r++)memcpy(dst+(size_t)(j+r)*m+i,out[r],sizeof out[r]);
        }
    }
}
