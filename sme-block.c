// Compare INT8 dot products for one 32-element Q4_0 block before applying scales.
// clang -O3 -march=armv9-a+sme -Wall -Wextra sme-block.c -o sme-block
#include <arm_neon.h>
#include <arm_sme.h>
#include <asm/hwcap.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/auxv.h>
#include <time.h>

enum { K=32, MAX=128 };
static int8_t a[MAX][K], b[MAX][K], pa[K/4][MAX*4], pb[K/4][MAX*4];
static int32_t output[MAX][MAX], ref[MAX][MAX];

__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void tile(int square) {
    const int v=svcntw();
    svbool_t p=svptrue_b8();
    const int step=square ? 2*v : v;
    for (int i=0;i<2*v;i+=step) for (int j=0;j<2*v;j+=step) {
        svzero_za();
        for (int k=0;k<K/4;++k) {
            svint8_t l=svld1_s8(p,pa[k]+4*i);
            svint8_t r=svld1_s8(p,pb[k]+4*j);
            svmopa_za32_s8_m(0,p,p,l,r);
            if (square) {
                svint8_t l2=svld1_s8(p,pa[k]+4*v);
                svint8_t r2=svld1_s8(p,pb[k]+4*v);
                svmopa_za32_s8_m(1,p,p,l,r2);
                svmopa_za32_s8_m(2,p,p,l2,r);
                svmopa_za32_s8_m(3,p,p,l2,r2);
            }
        }
        for (int z=0;z<v;++z) {
            svst1_hor_za32(0,z,svptrue_b32(),&output[i+z][j]);
            if (square) {
                svst1_hor_za32(1,z,svptrue_b32(),&output[z][v]);
                svst1_hor_za32(2,z,svptrue_b32(),&output[v+z][0]);
                svst1_hor_za32(3,z,svptrue_b32(),&output[v+z][v]);
            }
        }
    }
}

static __attribute__((noinline)) void neon(int n) {
    for (int i=0;i<n;i++) for (int j=0;j<n;j++) {
        int32x4_t s=vdotq_s32(vdupq_n_s32(0),vld1q_s8(a[i]),vld1q_s8(b[j]));
        output[i][j]=vaddvq_s32(vdotq_s32(s,vld1q_s8(a[i]+16),vld1q_s8(b[j]+16)));
    }
}
static __attribute__((noinline)) void pack(int n) {
    for (int i=0;i<n;i++) for (int k=0;k<K;k++) {
        pa[k/4][4*i+k%4]=a[i][k];
        pb[k/4][4*i+k%4]=b[i][k];
    }
}
static inline void transpose(int n,int8_t src[][K],int8_t dst[][MAX*4]) {
    for (int i=0;i<n;i+=4) for (int k=0;k<K;k+=16) {
        #define ROW(x) vreinterpretq_s32_s8(vld1q_s8(src[i+x]+k))
        int32x4x2_t x=vzipq_s32(ROW(0),ROW(1));
        int32x4x2_t y=vzipq_s32(ROW(2),ROW(3));
        #undef ROW
        for (int j=0;j<2;++j) {
            int64x2_t l=vreinterpretq_s64_s32(x.val[j]), r=vreinterpretq_s64_s32(y.val[j]);
            vst1q_s8(dst[k/4+j*2]+4*i,vreinterpretq_s8_s64(vzip1q_s64(l,r)));
            vst1q_s8(dst[k/4+j*2+1]+4*i,vreinterpretq_s8_s64(vzip2q_s64(l,r)));
        }
    }
}
static double ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e9*t.tv_sec+t.tv_nsec;
}
int main(int argc,char **argv) {
    (void)argv;
    if (!(getauxval(AT_HWCAP2)&HWCAP2_SME_I8I32)) return 77;
    int n=2*svcntsw();
    if (n<8 || n>MAX) return 2;
    srand(42);
    for (int i=0;i<n;i++) for (int k=0;k<K;k++) {
        a[i][k]=rand()%16-8;
        b[i][k]=rand()%255-127;
    }
    for (int i=0;i<n;i++) for (int j=0;j<n;j++)
        for (int k=0;k<K;k++) ref[i][j]+=a[i][k]*b[j][k];
    pack(n);
    puts("width,method,round,repetitions,ns_per_block");
    const char *names[]={"neon","one","four","pack_four","zip_four"};
    for (int round=0;round<(argc>1 ? 7 : 1);round++) {
        for (int m=0;m<5;m++) {
            int mode=round%2 ? 4-m : m;
            int iters=round==0 ? 1 : 2000;
            for (int i=0;i<n;i++) for (int j=0;j<n;j++) output[i][j]=12345678;
            if (mode>=3) {
                __builtin_memset(pa,0,sizeof(pa));
                __builtin_memset(pb,0,sizeof(pb));
            }
            double start=ns();
            for (int t=0;t<iters;t++) {
                if (mode==3) pack(n);
                if (mode==4) { transpose(n,a,pa); transpose(n,b,pb); }
                if (mode==0) neon(n);
                else tile(mode>=2);
                __asm__ volatile("" ::: "memory");
            }
            double elapsed=ns()-start;
            for (int i=0;i<n;i++) for (int j=0;j<n;j++)
                if (output[i][j]!=ref[i][j]) return 3;
            printf("%d,%s,%d,%d,%.3f\n",n,names[mode],round,iters,elapsed/iters);
        }
    }
    return 0;
}
