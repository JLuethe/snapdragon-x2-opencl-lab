// Natural 256-element superblocks. Pack one weight tile for two activation tiles.
#define X2_K_MODULE
#include "sme-k.c"
#include "sme-k-stripe.c"
#ifdef X2_DIRECT_INPUT
#include "sme-direct-input.h"
#endif
DECL(q5_K);
DECL(q6_K);
extern void ggml_cpu_init(void);
typedef struct {
    Panel p[8];
    int scale[16][32],min[8][32];
    float d[32],dm[32];
} Block;
#ifndef X2_FUSED_TILE
static _Thread_local Block bank[16];
#endif
static void unpack(int bits,const uint8_t *w,int stride,Block *a){
#ifdef X2_BANK_UNPACK
    // Four rows per transpose. Recover the extra high bits before interleaving.
    for(int i=0;i<32;i+=4)for(int g=0;g<8;g++)for(int h=0;h<2;h++){
        int8x16_t rows[4];
        for(int r=0;r<4;r++){
            const uint8_t *p=w+(i+r)*stride;
            uint8x16_t lo,hi;
            if(bits==6){
                lo=vld1q_u8(p+(g/4)*64+(g%2)*32+h*16);
                lo=(g&2)?vshrq_n_u8(lo,4):vandq_u8(lo,vdupq_n_u8(15));
                hi=vld1q_u8(p+128+(g/4)*32+h*16);
                hi=vandq_u8(vshlq_u8(hi,vdupq_n_s8(4-2*(g%4))),vdupq_n_u8(48));
                rows[r]=vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(lo,hi),vdupq_n_u8(32)));
            }else{
                lo=vld1q_u8(p+(bits==4?16:48)+(g/2)*32+h*16);
                lo=(g&1)?vshrq_n_u8(lo,4):vandq_u8(lo,vdupq_n_u8(15));
                if(bits==5){
                    hi=vld1q_u8(p+16+h*16);
                    hi=vandq_u8(vshlq_u8(hi,vdupq_n_s8(4-g)),vdupq_n_u8(16));
                    lo=vorrq_u8(lo,hi);
                }
                rows[r]=vreinterpretq_s8_u8(lo);
            }
        }
        pack4(rows,a->p[g],4*h,i);
    }
#endif
    for(int i=0;i<32;i++,w+=stride){
        a->d[i]=fp(w+(bits==6?208:0));
        a->dm[i]=bits==6?0:fp(w+2);
        for(int g=0;g<8;g++){
            const uint8_t *s=w+4;
            if(bits==6){
                a->scale[2*g][i]=(int8_t)w[192+2*g];
                a->scale[2*g+1][i]=(int8_t)w[193+2*g];
                a->min[g][i]=0;
            }else{
                a->scale[g][i]=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                a->min[g][i]=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            }
#ifndef X2_BANK_UNPACK
            for(int l=0;l<32;l++){
                int v;
                if(bits==6){
                    int lo=w[(g/4)*64+(g%2)*32+l]>>(4*((g/2)%2));
                    int hi=w[128+(g/4)*32+l]>>(2*(g%4));
                    v=((lo&15)|((hi&3)<<4))-32;
                }else{
                    int lo=w[(bits==4?16:48)+(g/2)*32+l]>>(4*(g%2));
                    v=(lo&15)|(bits==5?((w[16+l]>>g)&1)<<4:0);
                }
                a->p[g][l/4][4*i+l%4]=v;
            }
#endif
        }
    }
}
#ifdef X2_FUSED_TILE
#include "sme-fused-tile.h"
#else
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void products(const Panel *x,const Block *a,int halves,Dot *dots){
    svbool_t p=svptrue_b8(),q=svptrue_b32();
    for(int g=0;g<8*halves;g++){
        svzero_za();
        for(int j=0;j<8/halves;j++){
            int k=j+(g%halves)*4;
            const int8_t *l=x[g/halves][k],*r=a->p[g/halves][k];
            svint8_t u=svld1_s8(p,l),v=svld1_s8(p,l+64),w=svld1_s8(p,r),z=svld1_s8(p,r+64);
            svmopa_za32_s8_m(0,p,p,u,w);svmopa_za32_s8_m(1,p,p,u,z);
            svmopa_za32_s8_m(2,p,p,v,w);svmopa_za32_s8_m(3,p,p,v,z);
        }
        for(int i=0;i<16;i++){
            svst1_hor_za32(0,i,q,dots[g][i]);svst1_hor_za32(1,i,q,dots[g][i]+16);
            svst1_hor_za32(2,i,q,dots[g][i+16]);svst1_hor_za32(3,i,q,dots[g][i+16]+16);
        }
    }
}
static void compute(int bits,int nb,const uint8_t *x,float *out){
    static _Thread_local Dot dots[16];
    int halves=bits==6?2:1;
    memset(out,0,4096);
    for(int b=0;b<nb;b++){
        Block *a=bank+b;
#ifdef X2_DIRECT_INPUT
#define in (((const Inputs *)x)[b])
#else
        Inputs in;
#ifdef X2_BANK_VECTOR
        for(int i=0;i<32;i+=4){
            for(int g=0;g<8;g++){
                int8x16_t lo[4],hi[4];
                for(int r=0;r<4;r++){
                    const uint8_t *p=x+((i+r)*nb+b)*292;
                    if(!g)memcpy(in.d+i+r,p,4);
                    int16_t t[2];memcpy(t,p+260+4*g,4);
                    in.sum[g][i+r]=t[0]+t[1];
                    lo[r]=vld1q_s8((const int8_t *)p+4+32*g);
                    hi[r]=vld1q_s8((const int8_t *)p+20+32*g);
                }
                pack4(lo,in.q[g],0,i);
                pack4(hi,in.q[g],4,i);
            }
        }
#else
        for(int i=0;i<32;i++){
            const uint8_t *p=x+(i*nb+b)*292;
            memcpy(in.d+i,p,4);
            for(int g=0;g<8;g++){
                int16_t t[2];memcpy(t,p+260+4*g,4);
                in.sum[g][i]=t[0]+t[1];
                for(int j=0;j<8;j++)memcpy(in.q[g][j]+4*i,p+4+32*g+4*j,4);
            }
        }
#endif
#endif
        products(in.q,a,halves,dots);
#ifdef X2_BANK_VECTOR
        for(int i=0;i<32;i++)for(int j=0;j<32;j+=4){
            int32x4_t s=vdupq_n_s32(0),m=vdupq_n_s32(0);
#pragma clang loop unroll(full)
            for(int g=0;g<8;g++){
                s=vmlaq_s32(s,vld1q_s32(dots[g][i]+j),vld1q_s32(a->scale[g]+j));
                if(bits==6)s=vmlaq_s32(s,vld1q_s32(dots[g+8][i]+j),vld1q_s32(a->scale[g+8]+j));
                else m=vmlaq_n_s32(m,vld1q_s32(a->min[g]+j),in.sum[g][i]);
            }
            float32x4_t d=vmulq_n_f32(vld1q_f32(a->d+j),in.d[i]);
            float32x4_t v=vld1q_f32(out+32*i+j);
            if(bits!=6){
                float32x4_t dm=vmulq_n_f32(vld1q_f32(a->dm+j),in.d[i]);
                v=vsubq_f32(v,vmulq_f32(dm,vcvtq_f32_s32(m)));
            }
            vst1q_f32(out+32*i+j,vaddq_f32(v,vmulq_f32(d,vcvtq_f32_s32(s))));
        }
#else
        for(int i=0;i<32;i++)for(int j=0;j<32;j++){
            int s=0,m=0;
            for(int g=0;g<8*halves;g++)s+=dots[g][i][j]*a->scale[g][j];
            if(bits!=6)for(int g=0;g<8;g++)m+=in.sum[g][i]*a->min[g][j];
            float d=in.d[i]*a->d[j],dm=in.d[i]*a->dm[j];
            float *v=out+i*32+j;
#ifdef X2_BANK_PACKED
            *v-=dm*m;
            *v+=d*s;
#else
            if(bits==5)*v+=fmaf(d,s,-dm*m);
#ifdef X2_BANK_MODULE
            // Pinned SVE128 two-row graph path applies the minimum last.
            else if(bits==4)*v=fmaf(-dm,m,fmaf(d,s,*v));
#endif
            else *v=fmaf(d,s,fmaf(-dm,m,*v));
#endif
        }
#endif
    }
#ifdef X2_DIRECT_INPUT
#undef in
#endif
}
#ifdef X2_BANK_MODULE
#include <arm_sve.h>
int x2_bank_vl(void){return svcntb()==16;}
void x2_bank_panel(int fmt,const unsigned char *w,const unsigned char *x,float *out,int m,int n,int k,int ith,int nth){
    int bits=fmt==12?4:fmt==13?5:6;
    int bytes=bits==4?144:bits==5?176:210;
    int nb=k/256;
    assert(fmt>=12 && fmt<=14 && k>0 && k<=4096 && !(k%256) && !(m%32) && !(n%32));
    for(int i=32*ith;i<m;i+=32*nth){
        for(int b=0;b<nb;b++)unpack(bits,w+((size_t)i*nb+b)*bytes,nb*bytes,bank+b);
        for(int j=0;j<n;j+=32){
            float block[1024];
            compute(bits,nb,x+(size_t)j*nb*292,block);
            for(int r=0;r<32;r++)memcpy(out+(size_t)(j+r)*m+i,block+r*32,128);
        }
    }
}
#else
static double us(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1e6+ts.tv_nsec/1e3;}
int main(void){
    ggml_cpu_init();if(!x2_available())return 77;
    static float raw[64*4096],result[2048],ref[2048];
    static unsigned char w[32*16*210],x[64*16*292];
    puts("bits,k,trial,changed,peak,fresh_us,reuse_us");
    srand(230);
    for(int bits=4;bits<=6;bits++)for(int nb=1;nb<=16;nb*=4)for(int trial=0;trial<6;trial++){
        int k=nb*256,bytes=bits==4?144:bits==5?176:210;
        for(int i=0;i<64*k;i++)raw[i]=i<k?0:(rand()%2001-1000)/293.f;
        quantize_row_q8_K_ref(raw,x,64*k);
        for(int i=0;i<32*k;i++)raw[i]=i<k?0:(rand()%2001-800)/537.f;
        (bits==4?quantize_row_q4_K_ref:bits==5?quantize_row_q5_K_ref:quantize_row_q6_K_ref)(raw,w,32*k);
        for(int r=0;r<64;r++)for(int j=0;j<32;j++)
            (bits==4?ggml_vec_dot_q4_K_q8_K:bits==5?ggml_vec_dot_q5_K_q8_K:ggml_vec_dot_q6_K_q8_K)
                (k,ref+r*32+j,0,w+j*nb*bytes,0,x+r*nb*292,0,1);
        double times[2];int changed=0;float peak=0;
        for(int h=0;h<2;h++){
            int reuse=h^(trial&1);
            double t=us();
            for(int r=0;r<2;r++){
                if(!reuse || !r)for(int b=0;b<nb;b++)unpack(bits,w+b*bytes,nb*bytes,bank+b);
                compute(bits,nb,x+r*32*nb*292,result+r*1024);
            }
            times[reuse]=us()-t;
            for(int i=0;i<2048;i++){
                assert(isfinite(result[i]) && isfinite(ref[i]));
                changed+=result[i]!=ref[i];peak=fmaxf(peak,fabsf(result[i]-ref[i]));
            }
        }
        printf("%d,%d,%d,%d,%.9g,%.2f,%.2f\n",bits,k,trial,changed,peak,times[0],times[1]);
    }
}
#endif
#endif
