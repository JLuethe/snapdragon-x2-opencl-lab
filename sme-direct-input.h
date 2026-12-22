// One 32-row input tile occupies exactly the ordinary Q8_K work region.
_Static_assert(sizeof(Inputs)==32*292,"unexpected input layout");

// The pinned reference fuses the scaling multiply into its rounding offset.
// Keeping the low byte after the offset gives the signed value in [-127,127].
static inline int32x4_t quant4(const float *p,float scale){
    return vreinterpretq_s32_f32(vfmaq_n_f32(vdupq_n_f32(12582912.f),vld1q_f32(p),scale));
}
static inline int8x16_t quant16(const float *p,float scale){
    int16x8_t lo=vcombine_s16(vmovn_s32(quant4(p,scale)),vmovn_s32(quant4(p+4,scale)));
    int16x8_t hi=vcombine_s16(vmovn_s32(quant4(p+8,scale)),vmovn_s32(quant4(p+12,scale)));
    return vcombine_s8(vmovn_s16(lo),vmovn_s16(hi));
}
static void pack_inputs(const float *x,void *scratch,int n,int k,int ith,int nth,int active,int first){
    int nb=k/256;
    for(int tile=ith;tile<n/32*nb;tile+=nth){
        Inputs *a=(Inputs *)scratch+(tile-first);
        for(int i=0;i<32;i+=4){
            float scale[4];
            const float *rows[4];
            for(int r=0;r<4;r++){
                static const float zeros[256]={0};
                const float *p=i+r<active?x+((tile/nb*32+i+r)*nb+tile%nb)*256:zeros;
                rows[r]=p;
                float32x4_t max=vdupq_n_f32(0);
                for(int j=0;j<256;j+=4)max=vmaxq_f32(max,vabsq_f32(vld1q_f32(p+j)));
                float peak=vmaxvq_f32(max);
                if(!isfinite(peak))abort();
                // Ties must take the sign of the first maximal magnitude.
                int index=0;
                while(index<256 && fabsf(p[index])!=peak)index++;
                assert(index<256);
                scale[r]=peak==0?0:-127.f/p[index];
                a->d[i+r]=peak==0?0:1.f/scale[r];
            }
            for(int g=0;g<8;g++){
                int8x16_t lo[4],hi[4];
                for(int r=0;r<4;r++){
                    lo[r]=quant16(rows[r]+32*g,scale[r]);
                    hi[r]=quant16(rows[r]+32*g+16,scale[r]);
                    a->sum[g][i+r]=vaddlvq_s8(lo[r])+vaddlvq_s8(hi[r]);
                }
                pack4(lo,a->q[g],0,i);
                pack4(hi,a->q[g],4,i);
            }
        }
    }
}
void x2_direct_input(const float *x,void *scratch,int n,int k,int ith,int nth){
    pack_inputs(x,scratch,n,k,ith,nth,32,0);
}
