#define X2_DIRECT_INPUT
#define X2_BANK_MODULE
#define X2_BANK_PACKED
#define X2_BANK_VECTOR
#define X2_BANK_UNPACK
#include "sme-k-bank.c"

int main(void){
    ggml_cpu_init();
    static float x[96*4096];
    static unsigned char ref[96*16*292];
    static Inputs t[3*16];
    srand(392);
    int cases=0;
    for(int nb=1;nb<=16;nb*=4)for(int nt=1;nt<=4;nt++){
        for(int i=0;i<96*nb;i++){
            float *p=x+256*i;
            for(int j=0;j<256;j++)p[j]=(rand()%1001-500)/100.f;
            if(i%4==0)memset(p,0,256*sizeof(float));
            if(i%4==1){p[17]=127;p[42]=-127;p[100]=2.5f;p[166]=-3.5f;}
            if(i%4==2){p[34]=-127;p[49]=127;p[101]=-2.5f;p[167]=3.5f;}
        }
        memset(t,255,sizeof t);
        memset(ref,0,sizeof ref);
        quantize_row_q8_K_ref(x,ref,96*nb*256);
        for(int ith=0;ith<nt;ith++)x2_direct_input(x,t,96,nb*256,ith,nt);
        for(int i=0;i<96*nb;i++){
            const unsigned char *p=ref+i*292;
            Inputs *a=t+(i/nb/32)*nb+i%nb;
            int row=(i/nb)%32;
            assert(!memcmp(a->d+row,p,4));
            for(int g=0;g<8;g++){
                int sum=0;
                for(int j=0;j<32;j++){
                    int v=(int8_t)p[4+32*g+j];
                    assert(a->q[g][j/4][row*4+j%4]==v);
                    sum+=v;
                }
                assert(a->sum[g][row]==sum);
            }
            cases++;
        }
    }
    printf("blocks=%d\n",cases);
}
