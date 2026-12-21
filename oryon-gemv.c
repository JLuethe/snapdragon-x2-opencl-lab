// b12973 Q4_K_8x8 times one Q8_K vector. clang -ffp-contract=off.
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

static inline int16x8_t params8(const uint8_t *p, int high) {
    // The 12 bytes of fields are followed by another group or packed codes.
    uint8x8_t a=vld1_u8(p+4*high), b=vld1_u8(p+8);
    uint8x8_t top=vshl_n_u8(vshr_n_u8(a,6),4);
    uint8x8_t tail=high?vshr_n_u8(b,4):vand_u8(b,vdup_n_u8(15));
    uint8x8_t first=vand_u8(a,vdup_n_u8(63));
    return vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(
        vzip1_u32(vreinterpret_u32_u8(first),vreinterpret_u32_u8(vorr_u8(top,tail))))));
}
static inline float32x4_t scales(const uint8_t *p, float d) {
    uint16x4_t h;
    memcpy(&h,p,8);
    return vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(h)),d);
}
void x2_decode(int k,float *restrict out,const void *weights,const void *input,int m){
    const uint8_t *p=weights;
    for(int i=0;i<m;i+=8){
        const int8_t *x=input;
        float32x4_t acc[2]={vdupq_n_f32(0),vdupq_n_f32(0)};
        for(int b=0;b<k/256;b++,p+=1152,x+=292){
            float d;
            memcpy(&d,x,4);
            int32x4_t bias[2]={vdupq_n_s32(0),vdupq_n_s32(0)};
            float32x4_t scale[2]={scales(p,d),scales(p+8,d)};
            for(int s=0;s<4;s++){
                int32x4_t lo[4]={0}, hi[4]={0};
                #pragma clang loop unroll(full)
                for(int j=0;j<4;j++){
                    const int8_t *v=x+4+64*s+8*j;
                    int8x8_t l=vld1_s8(v),h=vld1_s8(v+32);
                    for(int t=0;t<4;t++){
                        uint8x16_t z=vld1q_u8(p+128+s*256+j*64+t*16);
                        lo[t]=vdotq_s32(lo[t],vreinterpretq_s8_u8(vandq_u8(z,vdupq_n_u8(15))),vcombine_s8(l,l));
                        hi[t]=vdotq_s32(hi[t],vreinterpretq_s8_u8(vshrq_n_u8(z,4)),vcombine_s8(h,h));
                    }
                }
                for(int r=0;r<2;r++){
                    const uint8_t *fields=p+32+(2*s+r)*12;
                    int16x8_t a=params8(fields,0),min=params8(fields,1);
                    int16_t sums[2];
                    memcpy(sums,x+260+(2*s+r)*4,4);
                    int32x4_t *q=r?hi:lo;
                    for(int t=0;t<2;t++){
                        int32x4_t dot=vpaddq_s32(q[2*t],q[2*t+1]);
                        int16x4_t f=t?vget_high_s16(a):vget_low_s16(a);
                        int16x4_t g=t?vget_high_s16(min):vget_low_s16(min);
                        bias[t]=vmlal_n_s16(bias[t],g,sums[0]+sums[1]);
                        acc[t]=vfmaq_f32(acc[t],scale[t],vcvtq_f32_s32(vmulq_s32(dot,vmovl_s16(f))));
                    }
                }
            }
            for(int t=0;t<2;t++)
                acc[t]=vsubq_f32(acc[t],vmulq_f32(vcvtq_f32_s32(bias[t]),scales(p+16+8*t,d)));
        }
        vst1q_f32(out+i,acc[0]);
        vst1q_f32(out+i+4,acc[1]);
    }
}
