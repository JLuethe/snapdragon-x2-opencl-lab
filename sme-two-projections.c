#define X2_FUSED_TILE
#define X2_DIRECT_INPUT
#define X2_BANK_MODULE
#define X2_BANK_PACKED
#define X2_BANK_VECTOR
#define X2_BANK_UNPACK
#include "sme-k-bank.c"

// Two independently allocated Q4_K projections sharing an activation block.
static void project(const float *x, const unsigned char *u,const unsigned char *g,
                    float *a,float *b,int n,int k){
    static _Thread_local Dot dots[16];
    static _Thread_local Block w[2];
    int nb=k/256;
    for(int j=0;j<n;j+=32)for(int h=0;h<nb;h++){
        int rows=n-j<32?n-j:32;
        Inputs in;
        pack_inputs(x+j*k,&in,32,k,h,nb,rows,h);
        unpack(4,u+144*h,144*nb,w);
        unpack(4,g+144*h,144*nb,w+1);
        tile_pair(&in,w,1,2,rows,dots);
        for(int t=0;t<2;t++)for(int i=0;i<rows;i++)for(int c=0;c<32;c+=4){
            int32x4_t sum=vdupq_n_s32(0),bias=vdupq_n_s32(0);
            for(int z=0;z<8;z++){
                sum=vmlaq_s32(sum,vld1q_s32(dots[t*8+z][i]+c),vld1q_s32(w[t].scale[z]+c));
                bias=vmlaq_n_s32(bias,vld1q_s32(w[t].min[z]+c),in.sum[z][i]);
            }
            float *y=(t?b:a)+(j+i)*32+c;
            float32x4_t v=h?vld1q_f32(y):vdupq_n_f32(0);
            v=vsubq_f32(v,vmulq_f32(vmulq_n_f32(vld1q_f32(w[t].dm+c),in.d[i]),vcvtq_f32_s32(bias)));
            vst1q_f32(y,vaddq_f32(v,vmulq_f32(vmulq_n_f32(vld1q_f32(w[t].d+c),in.d[i]),vcvtq_f32_s32(sum))));
        }
    }
}
static double wall_us(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1e6+ts.tv_nsec/1e3;
}
int main(void){
    ggml_cpu_init();
    if(!x2_available() || !x2_bank_vl())return 77;
    static float x[64*4096],w[32*4096],a[2][64*32],b[2][64*32];
    static unsigned char u[144*32*16],g[144*32*16];
    srand(572);
    puts("k,n,pair,separate_us,joint_us,values");
    for(int k=256;k<=4096;k*=4){
        for(int t=0;t<2;t++){
            for(int i=0;i<k*32;i++)w[i]=(rand()%2049-1024)/1024.f;
            quantize_row_q4_K_ref(w,t?g:u,k*32);
        }
        for(int n=4;n<=64;n*=2)for(int p=-1;p<12;p++){
            for(int i=0;i<k*n;i++)x[i]=(rand()%2049-1024)/1024.f;
            double us[2];
            memset(a,255,sizeof a);memset(b,255,sizeof b);
            for(int s=0;s<2;s++){
                int mode=(s+p+1)%2;
                double start=wall_us();
                if(mode)project(x,u,g,a[1],b[1],n,k);
                else{
                    x2_bank_panel(12,u,(unsigned char*)x,a[0],32,n,k,0,1);
                    x2_bank_panel(12,g,(unsigned char*)x,b[0],32,n,k,0,1);
                }
                us[mode]=wall_us()-start;
            }
            for(int i=0;i<n*32;i++){
                assert(isfinite(a[0][i]) && isfinite(b[0][i]));
                assert(a[0][i]==a[1][i] && b[0][i]==b[1][i]);
            }
            if(p>=0)printf("%d,%d,%d,%.3f,%.3f,%d\n",k,n,p,us[0],us[1],n*64);
        }
    }
}
