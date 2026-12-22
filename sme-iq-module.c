// Private b12973 natural-layout matrix adapter. Fits full tiles only.
#include "sme-iq.c"
// Only storage persists. Repack every active block for each new weight tile.
static __attribute__((noinline)) void iq_reuse(int xs,const unsigned char *w,const unsigned char *x,
        float *out,int m,int n,int nb,int ith,int nth){
    static _Thread_local Weights bank[16];
    const int wb=xs?136:144, ab=xs?292:272;
    assert(nb>0 && nb<=16);
    if(!ith && getenv("X2_SME_TRACE"))fprintf(stderr,"reuse_%s %d %d %d\n",xs?"xs":"nl",m,n,nb*256);
    for(int i=ith*32;i<m;i+=nth*32){
        const uint8_t *row=w+(size_t)i*nb*wb;
        for(int b=0;b<nb;b++){
            if(xs)pack_xs_weights(row+136*b,nb,bank+b);
            else for(int t=0;t<8;t++){
                float unused[32];
                panel(F_IQ,row,8*nb,8*b+t,bank[b].q[t],bank[b].iq_scale[t],unused,NULL);
            }
        }
        for(int j=0;j<n;j+=32){
            float block[32][32];
            iq_tile_cached(bank,row,x+(size_t)j*nb*ab,nb,xs,1,block);
            for(int r=0;r<32;r++)memcpy(out+(size_t)(j+r)*m+i,block[r],sizeof block[r]);
        }
    }
}
void x2_iq_panel(int xs,const unsigned char *weights,const unsigned char *activations,
                 float *output,int m,int n,int k,int ith,int nth){
    assert(!(m%32) && !(n%32) && !(k%256) && nth>0);
    const int nb=k/256;
    if(n>=64 && nb<=16 && m/32>=nth && (m/32)%nth==0 && getenv("X2_IQ_REUSE")){
        iq_reuse(xs,weights,activations,output,m,n,nb,ith,nth);
        return;
    }
    const size_t wb=(size_t)nb*(xs?136:144),ab=(size_t)nb*(xs?292:272);
    for(int tile=ith;tile<(m/32)*(n/32);tile+=nth){
        int i=32*(tile%(m/32)),j=32*(tile/(m/32));
        float block[32][32];
        iq_tile(weights+i*wb,activations+j*ab,nb,xs,1,block);
        for(int r=0;r<32;r++)memcpy(output+(size_t)(j+r)*m+i,block[r],sizeof block[r]);
    }
}
