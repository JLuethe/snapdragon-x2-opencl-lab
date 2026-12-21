// Private b12973 natural-layout matrix adapter. Fits full tiles only.
#include "sme-iq.c"
// Local lifetime prevents stale reuse across graph calls or model changes.
static __attribute__((noinline)) void xs_reuse(const unsigned char *w,const unsigned char *x,
        float *out,int m,int n,int nb,int ith,int nth){
    Weights bank[8];
    assert(nb>0 && nb<=8);
    if(!ith && getenv("X2_SME_TRACE"))fprintf(stderr,"reuse_xs %d %d %d\n",m,n,nb*256);
    for(int i=ith*32;i<m;i+=nth*32){
        const uint8_t *row=w+(size_t)i*nb*136;
        for(int b=0;b<nb;b++)pack_xs_weights(row+136*b,nb,bank+b);
        for(int j=0;j<n;j+=32){
            float block[32][32];
            iq_tile_cached(bank,row,x+(size_t)j*nb*292,nb,1,1,block);
            for(int r=0;r<32;r++)memcpy(out+(size_t)(j+r)*m+i,block[r],sizeof block[r]);
        }
    }
}
void x2_iq_panel(int xs,const unsigned char *weights,const unsigned char *activations,
                 float *output,int m,int n,int k,int ith,int nth){
    assert(!(m%32) && !(n%32) && !(k%256) && nth>0);
    const int nb=k/256;
    if(xs && n>=64 && nb<=8 && m/32>=nth && (m/32)%nth==0 && getenv("X2_IQ_REUSE")){
        xs_reuse(weights,activations,output,m,n,nb,ith,nth);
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
