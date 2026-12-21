// clang -O3 -march=armv9-a+sme -Wall -Wextra sme-scaled.c -o sme-scaled
#define main block_benchmark
#include "sme-block.c"
#undef main
#include <math.h>
#include <string.h>

enum { N=32, BLOCKS=8 };
static uint8_t q[BLOCKS][N][16];
static int8_t activations[BLOCKS][N][32], prepared[BLOCKS][8][N*4];
static float scales[BLOCKS][N],right[BLOCKS][N],result[N][N],expected[N][N];

static void unpack(int k) {
    for(int i=0;i<N;i++) {
        uint8x16_t u=vld1q_u8(q[k][i]);
        uint8x16_t bias=vdupq_n_u8(8);
        vst1q_s8(a[i],vreinterpretq_s8_u8(vsubq_u8(vandq_u8(u,vdupq_n_u8(15)),bias)));
        vst1q_s8(a[i]+16,vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(u,4),bias)));
    }
}

static __attribute__((noinline)) void product(int mode) {
    memset(result,0,sizeof(result));
    for(int k=0;k<BLOCKS;k++) {
        if(mode==2) {
            for(int j=0;j<8;j++) memcpy(pa[j],prepared[k][j],N*4);
        } else {
            unpack(k);
            if(mode) transpose(N,a,pa);
        }
        if(mode) {
            transpose(N,activations[k],pb);
            tile(1);
        } else {
            memcpy(b,activations[k],sizeof(activations[k]));
            neon(N);
        }
        for(int i=0;i<N;i++) for(int j=0;j<N;j+=4) {
            float32x4_t dots=vcvtq_f32_s32(vld1q_s32(output[i]+j));
            float32x4_t scale=vmulq_n_f32(vld1q_f32(right[k]+j),scales[k][i]);
            vst1q_f32(result[i]+j,vfmaq_f32(vld1q_f32(result[i]+j),scale,dots));
        }
    }
}

int main(int argc,char **argv) {
    (void)argv;
    if(!(getauxval(AT_HWCAP2)&HWCAP2_SME_I8I32) || 2*svcntsw()!=N) return 77;
    srand(73);
    for(int k=0;k<BLOCKS;k++) {
        for(int i=0;i<N;i++) {
            for(int j=0;j<16;j++) q[k][i][j]=rand()%256;
            for(int j=0;j<32;j++) activations[k][i][j]=rand()%256-128;
            scales[k][i]=(float)(_Float16)((rand()%1024-512)/3127.0f);
            right[k][i]=(float)(_Float16)((rand()%1024+1)/12207.0f);
        }
        unpack(k);
        transpose(N,a,pa);
        for(int j=0;j<8;j++) memcpy(prepared[k][j],pa[j],N*4);
        for(int i=0;i<N;i++) for(int j=0;j<N;j++) {
            int dot=0;
            for(int t=0;t<K;t++) {
                int w=((q[k][i][t%16]>>(t<16?0:4))&15)-8;
                dot+=w*activations[k][j][t];
            }
            expected[i][j]=fmaf((float)dot,scales[k][i]*right[k][j],expected[i][j]);
        }
    }
    puts("round,method,ns_per_matrix");
    const char *label[]={"neon","sme","sme_prepacked"};
    for(int r=0;r<(argc>1?10:1);r++) for(int t=0;t<3;t++) {
        int mode=(t+r)%3;
        int repetitions=r?500:1;
        double begin=ns();
        for(int z=0;z<repetitions;z++) {
            product(mode);
            __asm__ volatile("" ::: "memory");
        }
        double elapsed=ns()-begin;
        if(memcmp(expected,result,sizeof(result))) return 3;
        printf("%d,%s,%.2f\n",r,label[mode],elapsed/repetitions);
    }
    return 0;
}
