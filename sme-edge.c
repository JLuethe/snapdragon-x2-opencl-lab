// Explicit padded copies isolate non-contiguous rows from the aligned 32x32 tile.
#define X2_K_MODULE
#include "sme-k.c"
extern void ggml_cpu_init(void);
extern void ggml_vec_dot_iq4_nl_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);

static int iq4_nl(void) {
    unsigned char w[32][18]={0},x[32][34]={0};
    float y[32][32];
    for(int i=0;i<32;i++){
        _Float16 d=i==0?0:(i%2?-.125f:.25f), scale=.0625f;
        memcpy(w[i],&d,2);
        memcpy(x[i],&scale,2);
        for(int k=0;k<16;k++) w[i][2+k]=(i+k)*17;
        for(int k=0;k<32;k++) x[i][2+k]=(unsigned char)((i+k)%17-8);
    }
    x2_panel(F_IQ,&w[0][0],&x[0][0],&y[0][0],32,32,32,0,1);
    int bad=0;
    for(int i=0;i<32;i++) for(int j=0;j<32;j++){
        float ref;
        ggml_vec_dot_iq4_nl_q8_0(32,&ref,0,w[j],0,x[i],0,1);
        bad+=!isfinite(ref)||ref!=y[i][j];
    }
    printf("IQ4_NL,32,32,32,1024,%d\n",bad);
    return bad;
}

static int xs(int m,int n) {
    // One superblock per row, eight bytes of nonzero padding per row.
    unsigned char w[65][144],x[65][300];
    memset(w,0x55,sizeof w);memset(x,0xbb,sizeof x);
    float a[256],out[65][66];
    for(int i=0;i<m;i++){
        for(int k=0;k<256;k++) a[k]=((k+7*i)%29-14)*.02f;
        quantize_row_iq4_xs_ref(a,w[i],256);
    }
    for(int i=0;i<n;i++){
        for(int k=0;k<256;k++) a[k]=((k+3*i)%53-26)*.01f;
        quantize_row_q8_K_ref(a,x[i],256);
        for(int j=0;j<66;j++) out[i][j]=NAN;
    }
    for(int r=0;r<n;r+=32)for(int c=0;c<m;c+=32){
        unsigned char wp[32][136]={0},xp[32][292]={0};
        float y[32][32];
        for(int i=0;i<32&&i+c<m;i++) memcpy(wp[i],w[c+i],136);
        for(int i=0;i<32&&i+r<n;i++) memcpy(xp[i],x[r+i],292);
        tile(&wp[0][0],&xp[0][0],1,1,y);
        for(int i=0;i<32&&i+r<n;i++)for(int j=0;j<32&&j+c<m;j++)out[r+i][c+j]=y[i][j];
    }
    int bad=0;
    for(int i=0;i<n;i++){
        for(int j=0;j<m;j++){
            float ref;
            ggml_vec_dot_iq4_xs_q8_K(256,&ref,0,w[j],0,x[i],0,1);
            bad+=!isfinite(ref)||out[i][j]!=ref;
        }
        for(int j=m;j<66;j++)bad+=!isnan(out[i][j]);
    }
    printf("IQ4_XS,%d,%d,256,%d,%d\n",m,n,m*n,bad);
    return bad;
}
int main(void){
    ggml_cpu_init();
    if(!x2_available())return 77;
    puts("format,m,n,k,outputs,errors");
    int errors=iq4_nl();
    errors+=xs(1,1);
    errors+=xs(31,17);
    errors+=xs(33,35);
    errors+=xs(65,63);
    return errors?1:0;
}
