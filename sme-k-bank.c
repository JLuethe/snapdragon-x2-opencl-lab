// Natural 256-element superblocks. Pack one weight tile for two activation tiles.
#define X2_K_MODULE
#include "sme-k.c"
#include "sme-k-stripe.c"
DECL(q5_K);
DECL(q6_K);
extern void ggml_cpu_init(void);
typedef struct {
    Panel p[8];
    int scale[16][32],min[8][32];
    float d[32],dm[32];
} Block;
static _Thread_local Block bank[16];
static void unpack(int bits,const uint8_t *w,int stride,Block *a){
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
        }
    }
}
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
        Inputs in;
        for(int i=0;i<32;i++){
            const uint8_t *p=x+(i*nb+b)*292;
            memcpy(in.d+i,p,4);
            for(int g=0;g<8;g++){
                int16_t t[2];memcpy(t,p+260+4*g,4);
                in.sum[g][i]=t[0]+t[1];
                for(int j=0;j<8;j++)memcpy(in.q[g][j]+4*i,p+4+32*g+4*j,4);
            }
        }
        products(in.q,a,halves,dots);
        for(int i=0;i<32;i++)for(int j=0;j<32;j++){
            int s=0,m=0;
            for(int g=0;g<8*halves;g++)s+=dots[g][i][j]*a->scale[g][j];
            if(bits!=6)for(int g=0;g<8;g++)m+=in.sum[g][i]*a->min[g][j];
            float d=in.d[i]*a->d[j],dm=in.d[i]*a->dm[j];
            float *v=out+i*32+j;
            if(bits==5)*v+=fmaf(d,s,-dm*m);
            else *v=fmaf(d,s,fmaf(-dm,m,*v));
        }
    }
}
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
