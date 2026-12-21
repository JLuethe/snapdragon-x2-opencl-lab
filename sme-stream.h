// Consume four 16x16 tiles directly in streaming mode. Never spill the integer tiles.
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void accumulate(Panel left,Panel right,float *a_scale,float *b_scale,float acc[32][32]){
    svbool_t p=svptrue_b8(),q=svptrue_b32();
    svzero_za();
    for(int j=0;j<8;j++){
        svint8_t a=svld1_s8(p,left[j]),b=svld1_s8(p,left[j]+64);
        svint8_t x=svld1_s8(p,right[j]),y=svld1_s8(p,right[j]+64);
        svmopa_za32_s8_m(0,p,p,a,x);
        svmopa_za32_s8_m(1,p,p,a,y);
        svmopa_za32_s8_m(2,p,p,b,x);
        svmopa_za32_s8_m(3,p,p,b,y);
    }
    svfloat32_t s=svld1_f32(q,b_scale),t=svld1_f32(q,b_scale+16);
    for(int i=0;i<16;i++){
#define ADD_TILE(id,row,col,scale) do { \
    svint32_t dots=svread_hor_za32_s32_m(svdup_s32(0),q,id,i); \
    svfloat32_t factor=svmul_n_f32_x(q,scale,a_scale[row]); \
    svfloat32_t old=svld1_f32(q,acc[row]+col); \
    svst1_f32(q,acc[row]+col,svmla_f32_x(q,old,svcvt_f32_s32_x(q,dots),factor)); \
} while(0)
        ADD_TILE(0,i,0,s);
        ADD_TILE(1,i,16,t);
        ADD_TILE(2,i+16,0,s);
        ADD_TILE(3,i+16,16,t);
#undef ADD_TILE
    }
}
// Each worker reuses a packed 32-column activation stripe across output rows.
static void stripe(int fmt,const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int blocks,int ith,int nth){
    Panel r[256],l;
    float scale[256][32],ws[32],bias[32];
    for(int j=0;j<n;j+=32){
        for(int b=0;b<blocks;b++)
            panel(F_Q8,x+(size_t)j*blocks*34,blocks,b,r[b],scale[b],NULL,NULL);
        for(int i=32*ith;i<m;i+=32*nth){
            float acc[32][32]={{0}};
            for(int b=0;b<blocks;b++){
                panel(fmt,w+(size_t)i*blocks*bytes(fmt),blocks,b,l,ws,bias,NULL);
                accumulate(r[b],l,scale[b],ws,acc);
            }
            for(int a=0;a<32;a++) memcpy(dst+(size_t)(a+j)*m+i,acc[a],128);
        }
    }
}

// Keep sixteen activation and weight blocks in L1. Amortize streaming-mode switches.
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void group_product(Panel *left,Panel *right,float a_scale[][32],float b_scale[][32],float acc[32][32],int count){
    svbool_t p=svptrue_b8(),q=svptrue_b32();
    for(int k=0;k<count;k++){
        svzero_za();
        for(int j=0;j<8;j++){
            svint8_t a=svld1_s8(p,left[k][j]),b=svld1_s8(p,left[k][j]+64);
            svint8_t x=svld1_s8(p,right[k][j]),y=svld1_s8(p,right[k][j]+64);
            svmopa_za32_s8_m(0,p,p,a,x);
            svmopa_za32_s8_m(1,p,p,a,y);
            svmopa_za32_s8_m(2,p,p,b,x);
            svmopa_za32_s8_m(3,p,p,b,y);
        }
        svfloat32_t s=svld1_f32(q,b_scale[k]),t=svld1_f32(q,b_scale[k]+16);
        for(int i=0;i<16;i++){
#define GROUP_TILE(id,row,col,scale) do { \
    svint32_t dots=svread_hor_za32_s32_m(svdup_s32(0),q,id,i); \
    svfloat32_t factor=svmul_n_f32_x(q,scale,a_scale[k][row]); \
    svfloat32_t old=svld1_f32(q,acc[row]+col); \
    svst1_f32(q,acc[row]+col,svmla_f32_x(q,old,svcvt_f32_s32_x(q,dots),factor)); \
} while(0)
            GROUP_TILE(0,i,0,s);
            GROUP_TILE(1,i,16,t);
            GROUP_TILE(2,i+16,0,s);
            GROUP_TILE(3,i+16,16,t);
#undef GROUP_TILE
        }
    }
}
static void grouped(int fmt,const unsigned char *w,const unsigned char *x,float *dst,int m,int n,int blocks,int ith,int nth){
    enum { B=16 };
    Panel r[B],l[B];
    float xs[B][32],ws[B][32],bias[32],acc[32][32];
    for(int j=0;j<n;j+=32)for(int k=0;k<blocks;k+=B){
        int count=blocks-k<B?blocks-k:B;
        for(int b=0;b<count;b++)
            panel(F_Q8,x+(size_t)j*blocks*34,blocks,k+b,r[b],xs[b],NULL,NULL);
        for(int i=32*ith;i<m;i+=32*nth){
            if(k==0)memset(acc,0,sizeof(acc));
            else for(int a=0;a<32;a++)memcpy(acc[a],dst+(size_t)(a+j)*m+i,128);
            for(int b=0;b<count;b++)
                panel(fmt,w+(size_t)i*blocks*bytes(fmt),blocks,k+b,l[b],ws[b],bias,NULL);
            group_product(r,l,xs,ws,acc,count);
            for(int a=0;a<32;a++) memcpy(dst+(size_t)(a+j)*m+i,acc[a],128);
        }
    }
}
