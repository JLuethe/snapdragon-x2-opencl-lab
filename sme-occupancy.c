// Instrument useful ZA outputs with unit-valued real rows and zero-valued padding.
#include "sme-panel.c"
#include <stdio.h>
static int measure(int m,int n){
    int count=0,issued=0,tiles=0,used=0;
    for(int a=0;a<m;a+=32)for(int b=0;b<n;b+=32){
        Panel l,r;
        Dot out;
        for(int k=0;k<8;k++)for(int j=0;j<128;j++){
            l[k][j]=(a+j/4<m);
            r[k][j]=(b+j/4<n);
        }
        product(l,r,out);
        for(int tile=0;tile<4;tile++){
            int hits=0;
            for(int i=0;i<16;i++)for(int j=0;j<16;j++){
                int x=i+16*(tile/2),y=j+16*(tile%2);
                if(out[x][y]!=32*(a+x<m && b+y<n))return 1;
                hits+=out[x][y]!=0;
            }
            used+=hits!=0;
            count+=hits;
            issued+=256;
            tiles++;
        }
    }
    printf("%d,%d,%d,%d,%d,%d,%.6f\n",m,n,used,tiles,count,issued,(double)count/issued);
    return count!=m*n;
}
int main(void){
    if(!x2_available())return 77;
    puts("m,n,useful_tiles,issued_tiles,useful_cells,issued_cells,fill");
    int cases[][2]={{256,128},{1536,32},{1536,1},{1,1},{31,17},{33,35},{65,63}};
    for(int i=0;i<7;i++)if(measure(cases[i][0],cases[i][1]))return 1;
}
