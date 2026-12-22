// Laboratory 32 x 32 tiles for b12973, natural ggml blocks, K divisible by 256.
#define X2_K_MODULE
#include "sme-k.c"
#include "sme-k-stripe.c"

static void pack_xs_weights(const uint8_t *w,int nb,Weights *a){
    for(int i=0;i<32;i+=4)for(int k=0;k<8;k++){
        int8x16_t lo[4],hi[4];
        for(int j=0;j<4;j++){
            const uint8_t *p=w+(i+j)*nb*136;
            uint16_t high;
            memcpy(&high,p+2,2);
            a->scale[k][i+j]=((p[4+k/2]>>(4*(k%2))&15)|((high>>(2*k)&3)<<4))-32;
            uint8x16_t q=vld1q_u8(p+8+k*16);
            lo[j]=vqtbl1q_s8(vld1q_s8(iq),vandq_u8(q,vdupq_n_u8(15)));
            hi[j]=vqtbl1q_s8(vld1q_s8(iq),vshrq_n_u8(q,4));
            if(!k)a->d[i+j]=fp(p);
        }
        pack4(lo,a->q[k],0,i); pack4(hi,a->q[k],4,i);
    }
}
static void pack_xs_inputs(const uint8_t *x,int nb,Inputs *b){
    for(int i=0;i<32;i+=4)for(int k=0;k<8;k++){
        int8x16_t xl[4],xh[4];
        for(int j=0;j<4;j++){
            const uint8_t *r=x+(i+j)*nb*292;
            xl[j]=vld1q_s8((const int8_t *)r+4+32*k);
            xh[j]=vld1q_s8((const int8_t *)r+20+32*k);
            if(!k)memcpy(b->d+i+j,r,4);
        }
        pack4(xl,b->q[k],0,i); pack4(xh,b->q[k],4,i);
    }
}

static void iq_tile_cached(const Weights *cache,const uint8_t *w,const uint8_t *x,int nb,int xs,int batched,float dst[32][32]){

    Inputs b;
    Weights a;
    Dot dots[8];
    float ws[8][32],as[8][32],unused[32];
    memset(dst,0,sizeof(float)*1024);
    for(int block=0;block<nb;block++){
        const Weights *weight=cache?cache+block:&a;
        if(xs){
            if(!cache)pack_xs_weights(w+136*block,nb,&a);
            pack_xs_inputs(x+292*block,nb,&b);
        }
        else for(int t=0;t<8;t++){
            if(!cache)panel(F_IQ,w,8*nb,8*block+t,a.q[t],ws[t],unused,NULL);
#ifdef X2_NL_NATIVE
            native_block(x,nb,8*block+t,b.q[t],as[t],0);
#else
            panel(F_Q8,x,8*nb,8*block+t,b.q[t],as[t],NULL,NULL);
#endif
        }
        const float (*scales)[32]=cache?weight->iq_scale:ws;
        if(batched)batch_dot(&b,weight,dots);
        else for(int t=0;t<8;t++)product(b.q[t],weight->q[t],dots[t]);
        for(int r=0;r<32;r++)for(int c=0;c<32;c+=4){
            float32x4_t acc=vld1q_f32(dst[r]+c);
            if(xs){
                int32x4_t sum=vdupq_n_s32(0);
                for(int t=0;t<8;t++)
                    sum=vmlaq_s32(sum,vld1q_s32(dots[t][r]+c),vld1q_s32(weight->scale[t]+c));
                float32x4_t d=vmulq_n_f32(vld1q_f32(weight->d+c),b.d[r]);
                acc=vfmaq_f32(acc,d,vcvtq_f32_s32(sum));
            }else{
                // The upstream ARM reference adds a pair of terms at a time.
                for(int t=0;t<8;t+=2){
                    // b12973 multiplies the second term before fusing the first.
                    float32x4_t d0=vmulq_n_f32(vld1q_f32(scales[t]+c),as[t][r]);
                    float32x4_t d1=vmulq_n_f32(vld1q_f32(scales[t+1]+c),as[t+1][r]);
                    float32x4_t a0=vcvtq_f32_s32(vld1q_s32(dots[t][r]+c));
                    float32x4_t a1=vcvtq_f32_s32(vld1q_s32(dots[t+1][r]+c));
#ifdef X2_NL_REPACK_ORDER
                    // CPU_REPACK 4x4 rounds the product before each ordered addition.
                    acc=vaddq_f32(acc,vmulq_f32(a0,d0));
                    acc=vaddq_f32(acc,vmulq_f32(a1,d1));
#else
                    acc=vaddq_f32(acc,vfmaq_f32(vmulq_f32(a1,d1),a0,d0));
#endif
                }
            }
            vst1q_f32(dst[r]+c,acc);
        }
    }
}

static inline void iq_tile(const uint8_t *w,const uint8_t *x,int nb,int xs,int batched,float dst[32][32]){
    iq_tile_cached(NULL,w,x,nb,xs,batched,dst);
}
