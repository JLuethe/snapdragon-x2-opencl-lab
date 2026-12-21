// Per-call reuse for symmetric formats. Stage 32 blocks at a time for one worker.
static void reuse(int fmt,const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int blocks,int ith,int nth){
    enum { B=32 };
    Panel r[B],l;
    float xs[B][32],ws[32],bias[32],acc[32][32];
    Dot dots;
    for(int j=0;j<n;j+=32)for(int k=0;k<blocks;k+=B){
        int count=blocks-k<B?blocks-k:B;
        for(int b=0;b<count;b++)
            panel(F_Q8,x+(size_t)j*blocks*34,blocks,k+b,r[b],xs[b],NULL,NULL);
        const int begin=(m/32*ith/nth)*32,end=(m/32*(ith+1)/nth)*32;
        for(int i=begin;i<end;i+=32){
            if(k==0)memset(acc,0,sizeof(acc));
            else for(int a=0;a<32;a++)memcpy(acc[a],dst+(size_t)(a+j)*m+i,128);
            for(int b=0;b<count;b++){
                panel(fmt,w+(size_t)i*blocks*bytes(fmt),blocks,k+b,l,ws,bias,NULL);
                product(r[b],l,dots);
                for(int a=0;a<32;a++)for(int u=0;u<32;u+=4){
                    float32x4_t d=vcvtq_f32_s32(vld1q_s32(dots[a]+u));
                    float32x4_t val=vfmaq_f32(vld1q_f32(acc[a]+u),d,vmulq_n_f32(vld1q_f32(ws+u),xs[b][a]));
                    vst1q_f32(acc[a]+u,val);
                }
            }
            for(int a=0;a<32;a++) memcpy(dst+(size_t)(a+j)*m+i,acc[a],128);
        }
    }
}
