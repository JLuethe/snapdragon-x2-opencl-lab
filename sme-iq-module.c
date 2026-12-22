// Private b12973 natural-layout matrix adapter. Fits full tiles only.
#include "sme-iq.c"
// Only storage persists. Repack every active block for each new weight tile.
static __attribute__((noinline)) void iq_reuse(int xs,const unsigned char *w,const unsigned char *x,
        float *out,int m,int n,int nb,int ith,int nth){
    static _Thread_local Weights bank[16];
    const int wb=xs?136:144, ab=xs?292:272;
    assert(nb>0 && nb<=16);
    if(!ith && getenv("X2_SME_TRACE"))fprintf(stderr,"reuse_%s %d %d %d\n",xs?"xs":"nl",m,n,nb*256);
    for(int i=ith*32;i<m;i+=nth*32){
        const uint8_t *row=w+(size_t)i*nb*wb;
        for(int b=0;b<nb;b++){
            if(xs)pack_xs_weights(row+136*b,nb,bank+b);
            else for(int t=0;t<8;t++){
                float unused[32];
                panel(F_IQ,row,8*nb,8*b+t,bank[b].q[t],bank[b].iq_scale[t],unused,NULL);
            }
        }
        for(int j=0;j<n;j+=32){
            float block[32][32];
            iq_tile_cached(bank,row,x+(size_t)j*nb*ab,nb,xs,1,block);
            for(int r=0;r<32;r++)memcpy(out+(size_t)(j+r)*m+i,block[r],sizeof block[r]);
        }
    }
}
#ifdef X2_NL_REPACK_ORDER
// Single-row tail uses NEON dots with the pinned ARM repack arithmetic.
static void nl_decode(const unsigned char *w,const unsigned char *x,
                      float *dst,int m,int k,int ith,int nth){
    const int8x16_t lookup=vld1q_s8(iq);
    if(!ith && getenv("X2_SME_TRACE"))fprintf(stderr,"nl_decode %d %d\n",m,k);
    for(int j=ith*4;j<m;j+=4*nth){
        float32x4_t acc=vdupq_n_f32(0);
        for(int b=0;b<k/32;b++){
            const unsigned char *a=x+b*34;
            int8x16_t lo=vld1q_s8((const int8_t *)a+2);
            int8x16_t hi=vld1q_s8((const int8_t *)a+18);
            int32x4_t partial[4];
            uint16_t scales[4];
#pragma clang loop unroll(full)
            for(int l=0;l<4;l++){
                const unsigned char *p=w+((size_t)(j+l)*(k/32)+b)*18;
                uint8x16_t q=vld1q_u8(p+2);
                int32x4_t dot=vdotq_s32(vdupq_n_s32(0),lo,vqtbl1q_s8(lookup,vandq_u8(q,vdupq_n_u8(15))));
                partial[l]=vdotq_s32(dot,hi,vqtbl1q_s8(lookup,vshrq_n_u8(q,4)));
                memcpy(scales+l,p,2);
            }
            int32x4_t sum=vpaddq_s32(vpaddq_s32(partial[0],partial[1]),vpaddq_s32(partial[2],partial[3]));
            float32x4_t scale=vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(scales))),fp(a));
            acc=vaddq_f32(acc,vmulq_f32(scale,vcvtq_f32_s32(sum)));
        }
        vst1q_f32(dst+j,acc);
    }
}
#endif
void x2_iq_panel(int xs,const unsigned char *weights,const unsigned char *activations,
                 float *output,int m,int n,int k,int ith,int nth){
#ifdef X2_NL_REPACK_ORDER
    if(n==1 && !xs && !(m%4) && !(k%32)){
        nl_decode(weights,activations,output,m,k,ith,nth);
        return;
    }
#endif
    assert(!(m%32) && !(n%32) && !(k%256) && nth>0);
    const int nb=k/256;
    if(n>=64 && nb<=16 && m/32>=nth && (m/32)%nth==0 && getenv("X2_IQ_REUSE")){
        iq_reuse(xs,weights,activations,output,m,n,nb,ith,nth);
        return;
    }
    const size_t wb=(size_t)nb*(xs?136:144),ab=(size_t)nb*(xs?292:272);
    for(int tile=ith;tile<(m/32)*(n/32);tile+=nth){
        int i=32*(tile%(m/32)),j=32*(tile/(m/32));
        float block[32][32];
        iq_tile(weights+i*wb,activations+j*ab,nb,xs,1,block);
        for(int r=0;r<32;r++)memcpy(output+(size_t)(j+r)*m+i,block[r],sizeof block[r]);
    }
}
