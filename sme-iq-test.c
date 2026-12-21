#include "sme-iq.c"
extern void ggml_cpu_init(void);
extern void quantize_row_iq4_nl_ref(const float*,void*,int64_t);
extern void quantize_row_q8_0_ref(const float*,void*,int64_t);
extern void ggml_vec_dot_iq4_nl_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);

static Weights bank[16];
static float data[32*4096],ref[32][32],out[32][32];
static _Alignas(64) unsigned char weights[32*16*144],inputs[32*16*292];
static double us(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1e6+ts.tv_nsec/1e3;
}
static __attribute__((noinline)) double measure(int xs,int nb,int opt,int *changed){
    double start=us();
    for(int i=0;i<12;i++){
        if(opt==3)iq_tile_cached(bank,weights,inputs,nb,xs,1,out);
        else if(opt==1)iq_tile(weights,inputs,nb,xs,1,out);
        else if(opt==2)iq_tile(weights,inputs,nb,xs,0,out);
        else if(xs)tile(weights,inputs,nb,1,out);
        else x2_panel(F_IQ,weights,inputs,&out[0][0],32,32,256*nb,0,1);
        __asm__ volatile("":::"memory");
    }
    double elapsed=(us()-start)/12;
    *changed=0;
    for(int i=0;i<32;i++)for(int j=0;j<32;j++){
        assert(isfinite(out[i][j]) && isfinite(ref[i][j]));
        *changed+=out[i][j]!=ref[i][j];
    }
    return elapsed;
}
int main(void){
    ggml_cpu_init();
    if(!x2_available())return 77;
    srand(184);
    puts("format,k,pair,prior_us,batch_us,prior_changed,batch_changed,serial_us,serial_changed,cached_us,cached_changed,pack_us");
    const int sizes[]={1,6,8,16};
    for(int xs=0;xs<2;xs++)for(int s=0;s<4;s++){
        int nb=sizes[s],k=256*nb;
        for(int trial=0;trial<6;trial++){
            for(int i=0;i<32*k;i++)data[i]=i<k?0:(rand()%513-256)/97.f;
            (xs?quantize_row_q8_K_ref:quantize_row_q8_0_ref)(data,inputs,32*k);
            for(int i=0;i<32*k;i++)data[i]=i<k?0:(rand()%1001-400)/430.f;
            (xs?quantize_row_iq4_xs_ref:quantize_row_iq4_nl_ref)(data,weights,32*k);
            for(int i=0;i<32;i++)for(int j=0;j<32;j++)
                (xs?ggml_vec_dot_iq4_xs_q8_K:ggml_vec_dot_iq4_nl_q8_0)(k,&ref[i][j],0,
                    weights+j*nb*(xs?136:144),0,inputs+i*nb*(xs?292:272),0,1);
            double t[4]={0};
            int changed[4]={0};
            double start=us();
            if(xs)for(int block=0;block<nb;block++)pack_xs_weights(weights+136*block,nb,bank+block);
            double pack=xs?us()-start:0;
            int modes=xs?4:3;
            for(int pass=0;pass<2;pass++){
                int order=(trial+pass)%modes;
                for(int v=0;v<modes;v++){
                    int m=(order+(trial%2?modes-1:1)*v)%modes;
                    t[m]=measure(xs,nb,m,&changed[m]);
                }
            }
            printf("%s,%d,%d,%.4f,%.4f,%d,%d,%.4f,%d,%.4f,%d,%.4f\n",xs?"IQ4_XS":"IQ4_NL",k,trial,t[0],t[1],changed[0],changed[1],t[2],changed[2],t[3],changed[3],pack);
            fflush(stdout);
            if(changed[1] || changed[2] || changed[3])return 2;
        }
    }
}
