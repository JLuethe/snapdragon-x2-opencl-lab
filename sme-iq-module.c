// Private b12973 natural-layout matrix adapter. Fits full tiles only.
#include "sme-iq.c"
void x2_iq_panel(int xs,const unsigned char *weights,const unsigned char *activations,
                 float *output,int m,int n,int k,int ith,int nth){
    assert(!(m%32) && !(n%32) && !(k%256) && nth>0);
    const int nb=k/256;
    const size_t wb=(size_t)nb*(xs?136:144),ab=(size_t)nb*(xs?292:272);
    for(int tile=ith;tile<(m/32)*(n/32);tile+=nth){
        int i=32*(tile%(m/32)),j=32*(tile/(m/32));
        float block[32][32];
        iq_tile(weights+i*wb,activations+j*ab,nb,xs,1,block);
        for(int r=0;r<32;r++)memcpy(output+(size_t)(j+r)*m+i,block[r],sizeof block[r]);
    }
}
