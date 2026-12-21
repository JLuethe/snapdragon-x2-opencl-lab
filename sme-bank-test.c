// Immutable 32-column tiles only. Pack a new bank for every weight change.
#include "sme-panel.c"
#include "sme-k-stripe.c"
#include <time.h>
#include <assert.h>
extern void ggml_cpu_init(void);
extern void quantize_row_q8_0_ref(const float*,void*,int64_t);
extern void quantize_row_iq4_nl_ref(const float*,void*,int64_t);
#define DECL(name) extern void ggml_vec_dot_##name##_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int)
DECL(q8_0);
DECL(iq4_nl);

enum { MAX_K=4096 };
typedef struct {
    Weights weights;
    float scales[8][32];
} Bank;
static Bank packed[MAX_K/256];
static float src[MAX_K*32],out[32][32],ref[32][32];
static unsigned char weights[34*MAX_K],input[34*MAX_K];
static double micros(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return 1e6*ts.tv_sec+.001*ts.tv_nsec;
}
static void pack(Bank *b,int fmt,int k,int block){
    for(int j=0;j<8;j++)
        panel(fmt,weights,k/32,block*8+j,b->weights.q[j],b->scales[j],NULL,NULL);
}
static void compute(int fmt,int k,int cached){
    memset(out,0,sizeof(out));
    for(int block=0;block<k/256;block++){
        Bank tmp;
        if(!cached)pack(&tmp,fmt,k,block);
        const Bank *b=cached?packed+block:&tmp;
        Inputs x;
        float scales[8][32];
        for(int j=0;j<8;j++)
            panel(F_Q8,input,k/32,block*8+j,x.q[j],scales[j],NULL,NULL);
        Dot dots[8];
        batch_dot(&x,&b->weights,dots);
        for(int r=0;r<32;r++)for(int c=0;c<32;c+=4){
            float32x4_t acc=vld1q_f32(out[r]+c);
            for(int t=0;t<8;t+=2){
                float32x4_t d0=vmulq_n_f32(vld1q_f32(b->scales[t]+c),scales[t][r]);
                float32x4_t d1=vmulq_n_f32(vld1q_f32(b->scales[t+1]+c),scales[t+1][r]);
                float32x4_t a0=vcvtq_f32_s32(vld1q_s32(dots[t][r]+c));
                float32x4_t a1=vcvtq_f32_s32(vld1q_s32(dots[t+1][r]+c));
                if(fmt==F_IQ)acc=vaddq_f32(acc,vfmaq_f32(vmulq_f32(a1,d1),a0,d0));
                else acc=vaddq_f32(vaddq_f32(acc,vmulq_f32(a0,d0)),vmulq_f32(a1,d1));
            }
            vst1q_f32(out[r]+c,acc);
        }
    }
}
static void reference(int fmt,int k){
    int n=fmt==F_Q8?2:1;
    size_t bx=k/32*bytes(fmt),by=k/32*34;
    for(int r=0;r<32;r+=n)for(int c=0;c<32;c+=n)
        (n==2?ggml_vec_dot_q8_0_q8_0:ggml_vec_dot_iq4_nl_q8_0)
            (k,&ref[r][c],32,weights+c*bx,bx,input+r*by,by,n);
}
int main(void){
    ggml_cpu_init();
    if(!x2_available() || !(getauxval(AT_HWCAP2)&HWCAP2_I8MM))return 77;
    srand(71);
    puts("format,k,trial,bytes,pack_us,fresh_us,reuse_us,changed");
    const int sizes[]={256,1536,2048,4096};
    for(int iq4=0;iq4<2;iq4++)for(int i=0;i<4;i++){
        int fmt=iq4?F_IQ:F_Q8,k=sizes[i];
        for(int j=0;j<32*k;j++)src[j]=j<k?0.f:(rand()%1001-400)/430.f;
        (iq4?quantize_row_iq4_nl_ref:quantize_row_q8_0_ref)(src,weights,32*k);
        double start=micros();
        for(int b=0;b<k/256;b++)pack(packed+b,fmt,k,b);
        double cost=micros()-start;
        for(int trial=-1;trial<8;trial++){
            for(int j=0;j<32*k;j++)src[j]=j<k?0.f:(rand()%513-256)/97.f;
            quantize_row_q8_0_ref(src,input,32*k);
            reference(fmt,k);
            double times[2];
            int changed=0;
            for(int pass=0;pass<2;pass++){
                int reuse=pass^(trial&1);
                start=micros();
                for(int it=0;it<12;it++){
                    compute(fmt,k,reuse);
                    __asm__ volatile("":::"memory");
                }
                times[reuse]=(micros()-start)/12;
                for(int r=0;r<32;r++)for(int c=0;c<32;c++){
                    assert(isfinite(ref[r][c]) && isfinite(out[r][c]));
                    changed+=ref[r][c]!=out[r][c];
                }
            }
            if(trial>=0 || changed) printf("%s,%d,%d,%zu,%.3f,%.3f,%.3f,%d\n",iq4?"IQ4_NL":"Q8_0",
                k,trial,sizeof(Bank)*(k/256),cost,times[0],times[1],changed);
            if(changed)return 2;
        }
    }
}
