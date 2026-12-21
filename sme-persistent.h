// Test fixture for immutable symmetric-format weights. Rebuild before changing format.
enum { Blocks=K/32, PackedCount=(M/32)*Blocks };
static _Alignas(64) Panel bank[PackedCount];
static _Alignas(64) float scales[PackedCount][32];
static int bank_format;
static void prepare_bank(int fmt){
    if(fmt==F_K)abort();
    float bias[32];
    for(int i=0;i<M;i+=32)for(int k=0;k<Blocks;k++){
        int q=i/32*Blocks+k;
        panel(fmt,w+(size_t)i*Blocks*bytes(fmt),Blocks,k,bank[q],scales[q],bias,NULL);
    }
    bank_format=fmt;
}
static void persistent(int fmt,int ith,int nth){
    if(fmt!=bank_format)abort();
    const int group=getenv("X2_GROUP_SIZE")?atoi(getenv("X2_GROUP_SIZE")):Blocks;
    if(group<1 || group>Blocks)abort();
    Panel input[Blocks];
    float xs[Blocks][32],acc[32][32];
    for(int j=0;j<N;j+=32){
        for(int k=0;k<Blocks;k++)
            panel(F_Q8,x+(size_t)j*Blocks*34,Blocks,k,input[k],xs[k],NULL,NULL);
        for(int i=32*ith;i<M;i+=32*nth){
            memset(acc,0,sizeof(acc));
            int q=i/32*Blocks;
            for(int k=0;k<Blocks;k+=group){
                int n=Blocks-k<group?Blocks-k:group;
                group_product(input+k,bank+q+k,xs+k,scales+q+k,acc,n);
            }
            for(int a=0;a<32;a++)memcpy(c+(size_t)(j+a)*M+i,acc[a],128);
        }
    }
}
