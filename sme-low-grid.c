// Test packed grid expansion with pinned ggml tables, little endian AArch64.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#define X2_BANK_MODULE
#include "sme-k-bank.c"
extern void ggml_vec_dot_iq3_xxs_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
extern void ggml_vec_dot_iq2_xs_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);

static void expand(int bits,const uint8_t *w,int stride,Block *a){
    for(int i=0;i<32;i++,w+=stride){
        a->d[i]=fp(w);
        for(int g=0;g<8;g++){
            uint32_t aux=0;
            if(bits==3){
                memcpy(&aux,w+66+4*g,4);
                a->scale[g][i]=aux>>28;
            }else{
                a->scale[2*g][i]=1+2*(w[66+g]&15);
                a->scale[2*g+1][i]=1+2*(w[66+g]>>4);
            }
            for(int l=0;l<4;l++){
                uint8_t v[8],sign;
                if(bits==2){
                    uint16_t code;
                    memcpy(&code,w+2+8*g+2*l,2);
                    memcpy(v,iq2xs_grid+(code&511),8);
                    sign=ksigns_iq2xs[code>>9];
                }else{
                    const uint8_t *p=w+2+8*g+2*l;
                    memcpy(v,iq3xxs_grid+p[0],4);
                    memcpy(v+4,iq3xxs_grid+p[1],4);
                    sign=ksigns_iq2xs[(aux>>(7*l))&127];
                }
                for(int j=0;j<8;j++)a->p[g][l*2+j/4][4*i+j%4]=(sign&(1<<j))?-v[j]:v[j];
            }
        }
    }
}
static void run_grid(int bits,int nb,const unsigned char *w,const unsigned char *x,float out[32][32]){
    int bytes=bits==2?74:98;
    memset(out,0,4096);
    for(int b=0;b<nb;b++){
        static _Thread_local Dot dots[16];
        Block *a=bank+b;
        Panel input[8];
        float d[32];
        expand(bits,w+b*bytes,nb*bytes,a);
        for(int i=0;i<32;i++){
            const uint8_t *p=x+(i*nb+b)*292;
            memcpy(d+i,p,4);
            for(int g=0;g<8;g++)for(int j=0;j<8;j++)
                memcpy(input[g][j]+4*i,p+4+32*g+4*j,4);
        }
        products(input,a,bits==2?2:1,dots);
        for(int i=0;i<32;i++)for(int j=0;j<32;j++){
            float term;
            if(bits==2){
                int s=0;
                for(int g=0;g<16;g++)s+=dots[g][i][j]*a->scale[g][j];
                term=s;
            }else{
                float even=0,odd=0;
                for(int g=0;g<8;g+=2){
                    even+=dots[g][i][j]*(0.5f+a->scale[g][j]);
                    odd+=dots[g+1][i][j]*(0.5f+a->scale[g+1][j]);
                }
                term=even+odd;
            }
            out[i][j]=fmaf(term,d[i]*a->d[j],out[i][j]);
        }
    }
    for(int i=0;i<32;i++)for(int j=0;j<32;j++)out[i][j]*=bits==2?.125f:.5f;
}
static double now_us(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec/1e3;}
int main(void){
    ggml_cpu_init();if(!x2_available())return 77;
    static float raw[32*4096],ref[32][32],out[32][32];
    static uint8_t w[32*16*98],x[32*16*292];
    puts("bits,k,trial,changed,peak,stock_dots_us,sme_us");
    srand(194);
    for(int bits=2;bits<=3;bits++)for(int nb=1;nb<=16;nb*=4)for(int t=0;t<6;t++){
        int bytes=bits==2?74:98,k=nb*256;
        for(int i=0;i<32*nb;i++){
            _Float16 d=i<nb?0:(1+rand()%512)/16384.f;
            memcpy(w+i*bytes,&d,2);
            for(int j=2;j<bytes;j++)w[i*bytes+j]=rand()%256;
        }
        for(int i=0;i<32*k;i++)raw[i]=i<k?0:(rand()%2001-1000)/199.f;
        quantize_row_q8_K_ref(raw,x,32*k);
        double times[2];
        for(int h=0;h<2;h++){
            int mode=h^(t&1);
            double start=now_us();
            if(mode)run_grid(bits,nb,w,x,out);
            else for(int i=0;i<32;i++)for(int j=0;j<32;j++)
                (bits==2?ggml_vec_dot_iq2_xs_q8_K:ggml_vec_dot_iq3_xxs_q8_K)
                (k,&ref[i][j],0,w+j*nb*bytes,0,x+i*nb*292,0,1);
            times[mode]=now_us()-start;
        }
        int changed=0;float peak=0;
        for(int i=0;i<32;i++)for(int j=0;j<32;j++){
            assert(isfinite(ref[i][j]) && isfinite(out[i][j]));
            changed+=out[i][j]!=ref[i][j];peak=fmaxf(peak,fabsf(out[i][j]-ref[i][j]));
        }
        printf("%d,%d,%d,%d,%.9g,%.3f,%.3f\n",bits,k,t,changed,peak,times[0],times[1]);
    }
}
