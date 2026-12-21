// Paired empty calls, with and without locally streaming ZA state.
#include <arm_sme.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <time.h>
#include <stdio.h>
static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e9+t.tv_nsec;
}
static __attribute__((noinline)) void control(void){
    __asm__ volatile("":::"memory");
}
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void stream(void){
    svzero_za(); __asm__ volatile("":::"memory");
}
int main(void){
    if(!(getauxval(AT_HWCAP2)&HWCAP2_SME))return 77;
    puts("pair,streaming,ns_per_call");
    const int n=50000;
    for(int pair=0;pair<8;pair++)for(int j=0;j<2;j++){
        int active=(pair+j)%2;
        double start=now();
        if(active)for(int i=0;i<n;i++)stream();
        else for(int i=0;i<n;i++)control();
        double duration=now()-start;
        printf("%d,%d,%.6f\n",pair,active,duration/n);
    }
}
