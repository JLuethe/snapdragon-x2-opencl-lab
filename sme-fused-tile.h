// One active K block per worker. No full activation panel or weight bank.
#include <arm_sve.h>
int x2_bank_vl(void){return svcntb()==16;}

__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void tile_pair(const Inputs *x,const Block *w,int halves,
                                                int count,int rows,Dot *dots){
    svbool_t all=svptrue_b8(),q=svptrue_b32();
    for(int tile=0;tile<count;tile++)for(int g=0;g<8*halves;g++){
        svzero_za();
        for(int j=0;j<8/halves;j++){
            int k=j+(g%halves)*4;
            const int8_t *l=x->q[g/halves][k],*r=w[tile].p[g/halves][k];
            svint8_t u=svld1_s8(all,l),a=svld1_s8(all,r),b=svld1_s8(all,r+64);
            svmopa_za32_s8_m(0,all,all,u,a);svmopa_za32_s8_m(1,all,all,u,b);
            if(rows>16){
                svint8_t v=svld1_s8(all,l+64);
                svmopa_za32_s8_m(2,all,all,v,a);svmopa_za32_s8_m(3,all,all,v,b);
            }
        }
        Dot *d=dots+tile*8*halves+g;
        for(int i=0;i<16 && i<rows;i++){
            svst1_hor_za32(0,i,q,(*d)[i]);svst1_hor_za32(1,i,q,(*d)[i]+16);
            if(i+16<rows){
                svst1_hor_za32(2,i,q,(*d)[i+16]);svst1_hor_za32(3,i,q,(*d)[i+16]+16);
            }
        }
    }
}

void x2_bank_panel(int fmt,const unsigned char *w,const unsigned char *x,float *out,
                   int m,int n,int k,int ith,int nth){
    const int bits=fmt-8,bytes=bits==4?144:bits==5?176:210;
    const int nb=k/256,halves=bits==6?2:1;
    static _Thread_local Dot dots[16];
    static _Thread_local Block pair[2];
    assert(fmt>=12 && fmt<=14 && k>0 && k<=4096 && !(k%256) && !(m%32) && n>0 && !(n%4));
    const int start=(m/32)*ith/nth,stop=(m/32)*(ith+1)/nth;
    for(int j=0;j<n;j+=32)for(int b=0;b<nb;b++){
        int rows=n-j<32?n-j:32;
        Inputs in;
        pack_inputs((const float *)x+j*k,&in,32,k,b,nb,rows,b);
        for(int tile=start;tile<stop;){
            int count=halves==1 && tile+1<stop?2:1;
            for(int t=0;t<count;t++)
                unpack(bits,w+((size_t)(tile+t)*32*nb+b)*bytes,nb*bytes,pair+t);
            tile_pair(&in,pair,halves,count,rows,dots);
            for(int t=0;t<count;t++){
                const Block *a=pair+t;
                for(int r=0;r<rows;r++)for(int c=0;c<32;c+=4){
#ifdef X2_ROUTED_Q4
                    assert(bits==4);
                    float *p=out+(size_t)(j+r)*m+(tile+t)*32+c;
                    float32x4_t v=b?vld1q_f32(p):vdupq_n_f32(0);
                    float32x4_t d=vmulq_n_f32(vld1q_f32(a->d+c),in.d[r]);
                    int32x4_t bias=vdupq_n_s32(0);
                    // CPU_REPACK MUL_MAT_ID uses GEMV with eight ordered FMAs.
                    for(int g=0;g<8;g++){
                        int32x4_t z=vmulq_s32(vld1q_s32(dots[t*8+g][r]+c),vld1q_s32(a->scale[g]+c));
                        v=vfmaq_f32(v,d,vcvtq_f32_s32(z));
                        bias=vmlaq_n_s32(bias,vld1q_s32(a->min[g]+c),in.sum[g][r]);
                    }
                    float32x4_t dm=vmulq_n_f32(vld1q_f32(a->dm+c),in.d[r]);
                    vst1q_f32(p,vsubq_f32(v,vmulq_f32(dm,vcvtq_f32_s32(bias))));
#else
                    int32x4_t sum=vdupq_n_s32(0),bias=vdupq_n_s32(0);
#pragma clang loop unroll(full)
                    for(int g=0;g<8;g++){
                        sum=vmlaq_s32(sum,vld1q_s32(dots[t*8+g][r]+c),vld1q_s32(a->scale[g]+c));
                        if(bits==6)sum=vmlaq_s32(sum,vld1q_s32(dots[g+8][r]+c),vld1q_s32(a->scale[g+8]+c));
                        else bias=vmlaq_n_s32(bias,vld1q_s32(a->min[g]+c),in.sum[g][r]);
                    }
                    float *p=out+(size_t)(j+r)*m+(tile+t)*32+c;
                    float32x4_t v=b?vld1q_f32(p):vdupq_n_f32(0);
                    if(bits!=6)v=vsubq_f32(v,vmulq_f32(vmulq_n_f32(vld1q_f32(a->dm+c),in.d[r]),vcvtq_f32_s32(bias)));
                    vst1q_f32(p,vaddq_f32(v,vmulq_f32(vmulq_n_f32(vld1q_f32(a->d+c),in.d[r]),vcvtq_f32_s32(sum))));
#endif
                }
            }
            tile+=count;
        }
    }
}
